"""Counts use unique attempted routes, independent of sampling/acceptance quotas."""
from collections import Counter
from .io import read


def observation_rejection(meta, eid):
    """Known failures of an otherwise completed, recorded physical episode."""
    for item in meta.get("episodes", []):
        if item.get("episode_id") == eid and item.get("status") == "failed":
            return {
                "Crouch RGB-D start or exit frame is occluded at the camera": "camera_occluded",
                "Go2 did not start outside and fully exit the overhead obstacle": "passage_incomplete",
                "Measured trajectory did not cross beneath the required obstacle": "passage_missed",
                "Go2 rose above its certified low posture beneath the obstacle": "posture_failed",
            }.get(item.get("error"))
    return None


def attempts(folder, eid, rejections):
    """Reconstruct all attempts for this route, including a resumed worker."""
    result = []
    for d in sorted(folder.glob("attempt_*")):
        obs = d / "observations"
        def status(path):
            try:
                return read(path)
            except (FileNotFoundError, ValueError):
                return {}
        meta = status(obs / "metadata.json")
        record = status(obs / "episodes" / eid / "episode.json")
        physical = record.get("status")
        code = status(d / "exit.json").get("code")
        if physical == "success" and meta.get("status") == "complete":
            outcome = "success"
        elif physical in rejections:
            outcome = physical
        elif not record and status(obs / "episodes" / (eid+"_warmup") / "episode.json").get("status")=="warmup_failed":
            outcome = "warmup_failed"
        elif code == -1:
            outcome = "worker_timeout"
        elif physical == "success":
            outcome = observation_rejection(meta, eid) or "validation_error"
        elif meta.get("error", "").startswith("Preflight failed"):
            outcome = "preflight_error"
        elif code is None:
            outcome = "interrupted"
        else:
            outcome = "simulation_error"
        result.append(dict(id=d.name, status=outcome, physical_status=physical, exit_code=code,
                           seed=(record.get("effective_progress_recovery") or {}).get("sampling_seed")))
    return result


def summarize(groups):
    rows = [r for g in groups for r in g["rollouts"]]
    launches = [r for r in rows if r.get("attempts")]
    attempts = [a for r in launches for a in r["attempts"]]
    n = len(launches)
    first = Counter(r["attempts"][0]["status"] for r in launches)
    last = Counter(r["attempts"][-1]["status"] for r in launches)
    failures = Counter(a["status"] for a in attempts if a["status"] != "success")
    rejected = Counter(r["reason"] for r in rows if r["state"] == "rejected")
    quality = Counter(reason for r in rows for reason in r.get("quality", {}).get("reasons", []))
    accepted = sum(r["state"] == "success" for r in launches)
    planned = sum(t["new"] for g in groups for t in g["rounds"])
    return dict(target=sum(g["target"] for g in groups), planned=planned,
                no_candidate_groups=[g["name"] for g in groups if not g["skipped"] and not g["error"]
                                      and g["rounds"] and not any(t["new"] for t in g["rounds"])],
                skipped={g["name"]: g["skipped"] for g in groups if g["skipped"]},
                errors={g["name"]: g["error"] for g in groups if g["error"]},
                routes=n, attempts=len(attempts), retries=len(attempts)-n,
                first_success=first["success"], first_rate=first["success"]/n if n else None,
                final_success=last["success"], final_rate=last["success"]/n if n else None,
                accepted=accepted, accepted_rate=accepted/n if n else None,
                first_outcomes=dict(first), final_outcomes=dict(last),
                attempt_failures=dict(failures), rejections=dict(rejected), quality_flags=dict(quality))


def report(groups):
    clean = [dict(g, skipped=g.get("skipped"), error=g.get("error")) for g in groups]
    def keyed(i):
        return {v: summarize([g for g in clean if g["name"].split("/")[i] == v])
                for v in sorted({g["name"].split("/")[i] for g in clean})}
    return dict(overall=summarize(clean), by_scene=keyed(0), by_group=keyed(1),
                by_scene_group={g["name"]: summarize([g]) for g in clean})
