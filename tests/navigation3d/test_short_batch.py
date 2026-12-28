"""Regression tests for independent short actions and the persistent renderer."""
import sys
from pathlib import Path

import pytest

from legoscene.navigation.spatial import collection,short_batch
from legoscene.navigation.spatial.io import read,write,write_lines
from legoscene.navigation.locomotion.session import Session


def episode(number=0, scene="home"):
    points=[[number,0.,0.],[3.,0.,0.]]
    return dict(scene_id=scene,collection_profile="action",task="flat",episode_id=f"flat_{number}",
                start_position_m=points[0],goal_position_m=points[-1],route={"waypoints":points},
                navigation_source={"corridor_ground_path_xyz_m":points})


def settings(root, n=2):
    cfg=dict(targets={"flat":n},scenes={"flat":["home"]},gpu_tasks={"0":["flat"],"1":["flat"]})
    write(root/"settings.json",cfg)
    return cfg


@pytest.mark.parametrize("failure",["warmup_failed","camera_occluded","recovery_used"])
def test_terminal_result_after_crash_is_never_relaunched(tmp_path,monkeypatch,failure):
    task=episode()
    eid=task["episode_id"]
    def unexpected(*args):
        pytest.fail("A terminal episode was re-launched")
    monkeypatch.setattr(collection,"run_worker",unexpected)
    obs=tmp_path/"captures"/eid/"attempt_000"/"observations"
    suffix="_warmup" if failure=="warmup_failed" else ""
    directory=obs/"episodes"/(eid+suffix)
    directory.mkdir(parents=True)
    write(directory/"episode.json",dict(status="success" if failure=="camera_occluded" else failure))
    if failure=="camera_occluded":
        write(obs/"metadata.json",dict(status="failed",episodes=[
            dict(episode_id=eid,status="failed",error="Crouch RGB-D start or exit frame is occluded at the camera")]))
    for _ in range(2):
        row=collection.capture((tmp_path/"tasks",task),0,dict(retries=1))
        assert row["state"]=="rejected"
        assert row["reason"]==failure
        assert len(row["attempts"])==1 and row["attempts"][0]["status"]==failure


def make_pool(root, items,seed):
    pool=root/"pools"/"flat"/"home"/str(seed)
    pool.mkdir(parents=True)
    write_lines(pool/"episodes.jsonl",items)
    write(pool/"complete.json",dict(plan=str(pool),count=len(items),seed=seed))


def test_global_reservation_cap_and_deduplication(tmp_path):
    cfg=settings(tmp_path)
    make_pool(tmp_path,[episode()],0)
    make_pool(tmp_path,[dict(episode(),episode_id="new_id"),episode(1),episode(2)],1)
    with short_batch.ledger(tmp_path) as db:
        first=short_batch.select(tmp_path,db,"0",cfg)
        second=short_batch.select(tmp_path,db,"1",cfg)
        assert first["key"]!=second["key"] and second["id"]=="flat_1"
        assert short_batch.select(tmp_path,db,"1",cfg)==second
    with short_batch.ledger(tmp_path) as db:
        first=db["active"].pop("0")
        db["records"][first["key"]]=dict(first,state="success",attempts=[
            dict(status="success",physical_status="success")])
        assert short_batch.select(tmp_path,db,"0",cfg) is None
        second=db["active"].pop("1")
        db["records"][second["key"]]=dict(second,state="rejected",reason="camera_occluded",
            attempts=[dict(status="camera_occluded",physical_status="success")])
        assert short_batch.select(tmp_path,db,"0",cfg)["id"]=="flat_2"
    stats=read(tmp_path/"progress.json")
    assert stats["groups"]["flat"]["arrived"]==2
    assert stats["groups"]["flat"]["eligible"]==1 and not stats["complete"]


def test_rotation_cost_is_local_to_landing():
    task=episode()
    task["route"]["waypoints"]=[[3,0,0],[2,.01,0],[1,0,.2],[0,.01,.2]]
    assert short_batch.alignment(task)<.05
    task["route"]["waypoints"][-1]=[1,-1,.2]
    assert short_batch.alignment(task)>1.4


def test_session_refuses_gui_or_shared_gpu():
    worker=Session()
    command=[sys.executable,"-m","legoscene.navigation.locomotion.run"]
    for args in [[],["--headless","--allow-shared-gpu"]]:
        with pytest.raises(ValueError,match="exclusive"):
            worker.render(command+args,Path.cwd(),{},None,1)


def test_session_cannot_accept_previous_output(tmp_path,monkeypatch):
    # Test the stream protocol without loading Isaac.
    import subprocess
    launcher=subprocess.Popen
    def subprocess_double(command,**kwargs):
        script="""import json,sys
print('LEGOSCENE_EPISODE_SAVED '+sys.argv[1],flush=True)
args=json.loads(input())
print('LEGOSCENE_EPISODE_SAVED '+sys.argv[1],flush=True)
"""
        return launcher([sys.executable,"-u","-c",script,command[command.index("--output")+1]],**kwargs)
    monkeypatch.setattr(subprocess,"Popen",subprocess_double)
    worker=Session()
    args=[sys.executable,"-m","legoscene.navigation.locomotion.run","--headless","--output"]
    with (tmp_path/"log").open("w") as log:
        env=dict(CUDA_VISIBLE_DEVICES="GPU-test")
        assert worker.render(args+[str(tmp_path/"a")],tmp_path,env,log,5)==0
        with pytest.raises(RuntimeError,match="exited"):
            worker.render(args+[str(tmp_path/"b")],tmp_path,env,log,5)
        assert not worker.active

@pytest.mark.parametrize("sign",[-1,1])
def test_short_stair_displacement_is_distinct_from_its_approaches(sign):
    import numpy as np
    from legoscene.navigation.spatial.route_language import _legs
    x=np.arange(0.,4.,.02)
    z=.32+sign*.27*np.clip((x-1.)/1.95,0.,1.)
    legs=list(_legs(np.column_stack((x, np.zeros_like(z), z)), True))
    assert [leg[2] for leg in legs]==[0,sign,0]
    assert all(not rise for _,_,rise in _legs(np.column_stack((x,x*0,z*.4)),True))
    # A continuous shallow change remains below the slope gate.
    assert all(not rise for _,_,rise in _legs(np.column_stack((x,x*0,x*.08)),True))


def test_async_recorder_freezes_buffers_and_commits_after_writes(tmp_path):
    import numpy as np
    from PIL import Image
    from legoscene.navigation.locomotion.trajectory import Recorder
    rec=Recorder(tmp_path/"track",{},background=True)
    rgb=np.empty((8,6,3),dtype=np.uint8)
    depth=np.empty((8,6),dtype=np.float32)
    for i in range(12):
        rgb.fill(i)
        depth.fill(i+.25)
        rec.append({"time":i},rgb,rgb,depth)
    rec.finish("success")
    assert read(tmp_path/"track"/"episode.json")["status"]=="success"
    for i in range(12):
        for sub in ("rgb","overview"):
            with Image.open(tmp_path/"track"/sub/f"{i:06d}.png") as image:
                assert np.all(np.asarray(image)==i)
        assert np.all(np.load(tmp_path/"track"/"depth"/f"{i:06d}.npy")==i+.25)


def test_failed_background_write_cannot_publish_success(tmp_path,monkeypatch):
    import numpy as np
    from legoscene.navigation.locomotion.trajectory import Recorder
    rec=Recorder(tmp_path/"track",{},background=True)
    def failed(*args):
        raise OSError("test write failed")
    monkeypatch.setattr(rec,"_write_frame",failed)
    rec.append({},np.full((2,2,3),255,dtype=np.uint8))
    with pytest.raises(OSError, match="test write failed"):
        rec.finish("success")
    assert read(tmp_path/"track"/"episode.json")["status"]=="incomplete"

def test_statistics_keep_validation_failures_and_count_each_route_once():
    from legoscene.navigation.spatial.short_statistics import summarize
    good=dict(state="success",action="flat",scene="home",attempts=[dict(physical_status="success")])
    bad=dict(good,state="rejected",reason="trajectory_quality",attempts=[
        dict(physical_status=None),dict(physical_status="success")],quality=dict(reasons=["excessive_rollback"]))
    ledger=dict(records={"1":good,"2":bad,"3":good},active={})
    published={"1":dict(task="flat",scene="home",key="1")}
    stats=summarize(ledger,published,{"flat":2})
    r=stats["by_scene"]["home"]["flat"]
    assert r["routes"]==3 and r["attempts"]==4 and r["arrived"]==3
    assert r["first_arrived"]==2 and r["validated"]==1 and r["awaiting_export"]==1
    assert r["validated_rate"]==pytest.approx(1/3)
    assert r["quality_reasons"]=={"excessive_rollback":1}
    published["1"]["scene"]="other"
    with pytest.raises(ValueError,match="ledger"):
        summarize(ledger,published,{"flat":2})

def test_progress_watch_ignores_sideways_and_vertical_sway_but_resets_at_turns():
    from legoscene.navigation.locomotion.run import ForwardProgress
    watch=ForwardProgress([[0.,0.,0.],[2.,0.,.4],[2.,2.,.4]])
    for i in range(200):
        assert not watch.stalled(i/50,[1.25 + .015*(i%3),i*.002,.4+.02*(i%2)],1,[.7,0.,.1])
    assert watch.stalled(4.,[1.25,.4,.41],1,[.7,0.,0.])
    assert not watch.stalled(4.1,[1.25,.4,.41],1,[0.,0.,.5])
    assert not watch.stalled(8.2,[1.25,.4,.41],1,[.5,0.,0.])
    for i in range(400):
        assert not watch.stalled(9.+i/50,[2.,i*.003,.4],2,[.15,0.,0.])



def test_exporter_reads_under_shared_lock_and_retries_missing_inode(tmp_path, monkeypatch):
    import errno
    import fcntl
    from legoscene.navigation.spatial import short_publish as pub

    original = {"records": {"persisted": {"state": "success"}}, "active": {}}
    write(tmp_path/"ledger.json", original)
    calls = []
    def flaky_read(path):
        with (tmp_path/"ledger.lock").open("a+") as contender:
            with pytest.raises(BlockingIOError):
                fcntl.flock(contender.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        calls.append(path)
        if len(calls) == 1:
            raise FileNotFoundError(errno.ENOENT, "stale directory entry")
        return read(path)
    def unlocked_wait(_):
        with (tmp_path/"ledger.lock").open("a+") as contender:
            fcntl.flock(contender.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    monkeypatch.setattr(pub, "read", flaky_read)
    monkeypatch.setattr(pub.time, "sleep", unlocked_wait)
    assert pub._read_ledger(tmp_path) == original
    assert calls == [tmp_path/"ledger.json"] * 2
    assert read(tmp_path/"ledger.json") == original


def test_exporter_never_substitutes_empty_or_corrupt_history(tmp_path, monkeypatch):
    from legoscene.navigation.spatial import short_publish as pub

    waits = []
    monkeypatch.setattr(pub.time, "sleep", waits.append)
    with pytest.raises(FileNotFoundError):
        pub._read_ledger(tmp_path)
    assert len(waits) == 4 and not (tmp_path/"ledger.json").exists()
    (tmp_path/"ledger.json").write_text("{")
    with pytest.raises(ValueError):
        pub._read_ledger(tmp_path)
    assert len(waits) == 4
