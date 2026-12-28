"""Regression tests for short-action data admission and statistics."""
import pytest

from legoscene.navigation.spatial import batch_statistics, collection
from legoscene.navigation.spatial.io import write, write_lines
from legoscene.navigation.spatial.quality import assess
from legoscene.navigation.spatial.route_language import recorded_instructions


def task():
    return dict(scene_id="home",episode_id="flat_0",task="flat",collection_profile="action",
                start_floor=1,goal_floor=1,route={"waypoints":[[0.,0.,0.],[2.,0.,0.]]},
                navigation_source={"corridor_ground_path_xyz_m":[[0.,0.,0.],[2.,0.,0.]]})


def rows(points=(0., .8, 1., 2.)):
    result = [dict(root_state=[x,0.,.32,1.,0.,0.,0.], waypoint_index=1, action_kind="forward")
              for x in points]
    result[-1]["action_kind"]="stop"
    return result


@pytest.mark.parametrize("event", [
    {"progress_recovery_active":True}, {"stochastic_recovery_active":True},
    {"corridor":{"turn_recovery_active":True}}, {"corridor":{"reverse_turn_recovery":True}},
    {"corridor":{"landing_recovery":True}}, {"front_step_assist":{"leg":"FR"}},
    {"rear_step_assist":{"leg":"RL"}},
])
def test_recovery_is_not_an_instruction(event):
    sample=rows()
    sample[1].update(event)
    assert assess(task(),sample)["reasons"]==["recovery_used"]
    with pytest.raises(ValueError,match="recovery_used"):
        recorded_instructions(task(),sample,"zh")


def test_planned_switchback_vs_within_leg_rollback():
    assert assess(task(),rows((0.,1.,.75,2.)))["accepted"]
    sample=rows((0.,1.,.54,2.))
    q=assess(task(),sample)
    assert q["max_rollback_m"]==pytest.approx(.46) and not q["accepted"]
    sample=rows((0.,1.,1.,0.))
    sample[2]["waypoint_index"]=sample[3]["waypoint_index"]=2
    item=task()
    item["route"]["waypoints"]=[[0.,0.,0.],[1.,0.,0.],[0.,0.,0.]]
    assert assess(item,sample)["accepted"]


def test_measured_stair_reversal_and_outside_states():
    item=task()
    item["task"]="upstairs"
    sample=rows((0.,1.,2.,3.))
    for r,z in zip(sample,(.3,.8,.46,1.)):
        r["root_state"][2]=z
    sample[1]["corridor"]={"inside":False}
    assert assess(item,sample)["reasons"]==["reverse_stair_leg","outside_environment"]


def test_batch_rejects_before_writing_text_and_resumes(tmp_path,monkeypatch):
    from legoscene.navigation.spatial import physics, pipeline
    t=task()
    attempt=tmp_path/"captures"/t["episode_id"]/"attempt_000"
    obs=attempt/"observations"
    folder=obs/"episodes"/t["episode_id"]
    folder.mkdir(parents=True)
    write(folder/"episode.json",dict(status="success"))
    write_lines(folder/"steps.jsonl",rows((0.,1.,.6,2.)))
    meta=dict(status="complete", tasks_identity="plan",episodes=[dict(
        episode_id=t["episode_id"],status="success",directory="episodes/flat_0")])
    write(obs/"metadata.json",meta)
    (tmp_path/"tasks").mkdir()
    write(tmp_path/"tasks"/"sampling_report.json",dict(identity="plan"))
    monkeypatch.setattr(physics,"load_observations",lambda path:(path,meta))
    monkeypatch.setattr(pipeline,"instructions",lambda *args:pytest.fail("dirty text generated"))
    for _ in range(2):
        result=collection.capture((tmp_path/"tasks",t),0,{})
        assert result["state"]=="rejected" and result["reason"]=="trajectory_quality"
        assert result["attempts"][0]["status"]=="success"
        assert result["quality"]["reasons"]==["excessive_rollback"]
    assert not list(attempt.glob("language_*"))


def test_rates_distinguish_attempts_routes_and_admission():
    def row(state,*statuses,**more):
        return dict(state=state,attempts=[dict(status=s) for s in statuses],**more)
    group=dict(name="office/action_upstairs",target=4,rounds=[dict(new=10)],rollouts=[
        row("success","stuck","success"),row("rejected","fallen",reason="fallen"),
        row("rejected","success",reason="trajectory_quality",quality=dict(reasons=["recovery_used"])),
        row("error","preflight_error",reason="preflight")])
    empty=dict(name="loft/action_upstairs",target=1,rounds=[dict(new=0)],rollouts=[])
    report=batch_statistics.report([group,empty])
    counts=report["overall"]
    assert (counts["routes"],counts["attempts"],counts["retries"])==(4,5,1)
    assert (counts["first_rate"],counts["final_rate"],counts["accepted_rate"])==(.25,.50,.25)
    assert counts["attempt_failures"]=={"stuck":1,"fallen":1,"preflight_error":1}
    assert counts["quality_flags"]=={"recovery_used":1}
    assert report["by_scene"]["loft"]["first_rate"] is None
    assert counts["no_candidate_groups"]==["loft/action_upstairs"]
