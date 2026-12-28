from collections import deque
from pathlib import Path
import threading
import time

import numpy as np
import pytest

from legoscene.navigation.spatial import collection as batch
from legoscene.navigation.spatial.io import read, write, read_lines
from legoscene.navigation.spatial.profile_sampling import check_landing_exit


def task(i, goal):
    return dict(scene_id="home", collection_profile="journey", task="flat", start_floor=1, goal_floor=1,
                episode_id=f"flat_{i}", start_position_m=[i, 0, 0], goal_position_m=[2, 4, 0],
                navigation_source={"goal":{"prim_path": goal},
                                   "corridor_ground_path_xyz_m": [[i,0,0], [2,4,0]]})


def test_priority_and_duplicate_rejection_across_rounds():
    a, b, c, d = task(1, "table"), task(2, "table"), task(3, "sofa"), task(4,"lamp")
    assert list(batch.rank_candidates([a,a,b,c,d], [])) == [a,c,d,b]
    assert list(batch.rank_candidates([a,b,c,c,d], [a])) == [c,d,b]
    assert batch.endpoint_key(a) != batch.endpoint_key(b)


def test_stair_action_rejects_immediate_turn_at_exit():
    path = np.array([[0,0,0],[1.,0,0],[2.,0,.15],[3.,0,.3],[3.56,.56,.3]])
    with pytest.raises(ValueError, match="landing"):
        check_landing_exit(path)
    path[-1,:2] = [4.1,.28]
    check_landing_exit(path)
    check_landing_exit(path[::-1])


def test_unequal_scene_quotas_replace_physical_failures_without_overrun(monkeypatch):
    gpu_set = set()
    lock = threading.Lock()
    def simulate(candidate, gpu, spec):
        with lock:
            assert gpu not in gpu_set
            gpu_set.add(gpu)
        time.sleep(.015)
        with lock:
            gpu_set.remove(gpu)
        return dict(state="rejected" if candidate==0 else "success", gpu=gpu)
    monkeypatch.setattr(batch,"capture",simulate)
    work = [dict(name=name, pool=deque(range(7)), rollouts=[], success=0, target=n)
            for name,n in (("a",1), ("b",3))]
    batch.process_wave(work,[0,1],{},lambda:None)
    assert [w["success"] for w in work]==[1,3]
    assert [len(w["rollouts"]) for w in work]==[2,4]


def test_damaged_interrupted_attempt_then_rejection_is_not_replayed(tmp_path,monkeypatch):
    t = task(0,"x")
    obs = tmp_path/"captures"/t["episode_id"]/"attempt_000"/"observations"
    obs.mkdir(parents=True)
    (obs/"metadata.json").write_text("{")
    calls = []
    def simulate(cmd,log,timeout):
        calls.append(cmd)
        folder = log.parent/"observations"/"episodes"/t["episode_id"]
        folder.mkdir(parents=True)
        write(folder/"episode.json", {"status":"stuck"})
        return 1
    monkeypatch.setattr(batch,"run_worker",simulate)
    for _ in range(2):
        row=batch.capture((tmp_path/"tasks_001",t),0,{"retries":2})
        assert row["state"]=="rejected" and row["reason"]=="stuck"
    assert len(calls)==1


def test_scheduler_releases_environment_geometry():
    full = task(2, "chair")
    full["environment_corridor"] = {"cells": [{"id":"huge"}]}
    queued = batch.planning_record(full)
    assert "environment_corridor" not in queued
    assert batch.fingerprint(queued) == batch.fingerprint(full)
    assert batch.diversity_key(queued) == batch.diversity_key(full)
    assert not list(batch.rank_candidates([full], [queued]))


def test_camera_mount_failure_retries_then_rejects_only_that_candidate(tmp_path, monkeypatch):
    t = task(2, "table")
    attempts = []
    def simulate(cmd,log,timeout):
        attempts.append(cmd)
        logs = log.parent/"observations"/"logs"
        logs.mkdir(parents=True)
        (logs/"flat_2.log").write_text(
            "ValueError: Measured camera mount differs too far from the configured Go2 rig\n")
        return 1
    monkeypatch.setattr(batch, "run_worker", simulate)
    for _ in range(2):
        result = batch.capture((tmp_path/"tasks_001",t), 0, {"retries":1})
        assert result["state"] == "rejected"
        assert result["reason"] == "camera_mount_out_of_tolerance"
    assert len(attempts) == 2


def test_two_buildings_real_xyz_plans_and_resume(tmp_path):
    pytest.importorskip("pxr")
    from pxr import Usd, UsdGeom, UsdPhysics
    for i in (1,2):
        folder=tmp_path/"houses"/f"building_{i}"
        (folder/"floor_1").mkdir(parents=True)
        write(folder/"floor_1"/"scene.json",dict(floor_index=1,elevation_m=0.))
        stage=Usd.Stage.CreateNew(str(folder/"scene.usda"))
        stage.SetDefaultPrim(UsdGeom.Xform.Define(stage,"/World").GetPrim())
        UsdGeom.SetStageUpAxis(stage,"Z")
        UsdGeom.SetStageMetersPerUnit(stage,1.)
        cube=UsdGeom.Cube.Define(stage, "/World/Floor_1/Floors/Slab")
        cube.CreateSizeAttr(1.)
        cube.AddTranslateOp().Set((0., 0., -.05))
        cube.AddScaleOp().Set((4.+i,5.,.1))
        UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
        stage.GetRootLayer().Save()
        del cube,stage
    spec=dict(scene_root="houses",actions={"flat":1,"upstairs":1},candidate_factor=1)
    out=tmp_path/"output"
    out.mkdir()
    check=[]
    for resume in (False,True):
        result=batch.run(spec,tmp_path,out,gpus=[0],plan_only=True,resume=resume)
        assert not result["failed_scenes"], result
        assert not any(g.get("error") for g in result["groups"]), result
        assert result["candidates"]==2 and result["successes"]==0
        assert sum(bool(g.get("skipped")) for g in result["groups"])==2
        paths=sorted(out.glob("scenes/*/*/round_*/tasks_*/episodes.jsonl"))
        assert len(paths)==2
        assert {read_lines(f)[0]["scene_id"] for f in paths}=={"building_1","building_2"}
        check.append([(str(f),f.stat().st_mtime_ns) for f in paths])
    assert check[0]==check[1]
    with pytest.raises(ValueError,match="different batch"):
        batch.run(dict(spec,seed=123),tmp_path,out,gpus=[0],plan_only=True,resume=True)

@pytest.mark.parametrize("reason,retries,calls", [
    ("stuck", 1, 2), ("timeout", 2, 2), ("fallen", 1, 1),
    ("obstacle_contact", 1, 1), ("stuck", 0, 1)])
def test_uphill_resample_is_bounded_and_cannot_accept_a_failure(tmp_path,monkeypatch,reason,retries,calls):
    t = task(0,"up")
    t.update(task="upstairs",goal_position_m=[2.,0.,3.2])
    attempted = []
    def simulate(cmd,log,timeout):
        attempted.append(cmd)
        folder = log.parent/"observations"/"episodes"/t["episode_id"]
        folder.mkdir(parents=True)
        write(folder/"episode.json", {"status":reason,"route":{
            "progress_recovery":{"action_noise_std":[.2]*12}}})
        return 1
    monkeypatch.setattr(batch,"run_worker",simulate)
    for _ in range(2):
        r = batch.capture((tmp_path/"tasks_001",t),0,{"retries":retries})
        assert r["state"] == "rejected" and r["reason"] == reason
        (tmp_path/"captures"/t["episode_id"]/"result.json").unlink()
    assert len(attempted) == calls
    assert "--retry-ascent" not in attempted[0]
    if calls == 2:
        assert attempted[1][-1] == "--retry-ascent" and r["initial_rejection"] == reason
