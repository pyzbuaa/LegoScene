"""Batch orchestration for the regular XYZ navigation stages.

One persistent plan per building, one isolated Go2 process per attempt. A
successful observation is the unit of resumption, independent of GPU number.
"""
import argparse
import collections
import concurrent.futures
import contextlib
import itertools
import math
import os
from pathlib import Path
import queue
import signal
import subprocess
import sys
import time

from .io import identity, read, safe_id, write
from .pipeline import load_map, load_tasks
from .scene_catalog import resolve_scenes
from . import batch_statistics
from .quality import VERSION as QUALITY_VERSION, assess_observation

ROOT = Path(__file__).resolve().parents[3]
ACTION_LIMITS = {"flat": (1., 4.), "upstairs": (1., 45.),
                 "downstairs": (1., 45.), "under_table": (1.5, 8.)}
TASKS = ["flat", "upstairs", "downstairs"]
REJECTIONS = {"recovery_used", "fallen", "stuck", "corridor_violation", "timeout",
              "goal_not_visible", "obstacle_contact", "posture_failed"}


def save(path, obj):
    tmp = path.with_name(path.name + ".tmp")
    write(tmp, obj)
    tmp.replace(path)


def fresh(directory, prefix):
    # Never overwrite incomplete artifacts, even after a power failure.
    return next(p for i in itertools.count(1)
                if not (p := directory / f"{prefix}_{i:03d}").exists())


def integer(n, key, minimum=0):
    if type(n) is not int or n < minimum:
        raise ValueError(f"{key} must be an integer >= {minimum}")
    return n


def groups(spec, scene):
    """Each quota is a count of unique measured successes in this building."""
    for kind, count in spec.get("actions", {}).items():
        if kind not in ACTION_LIMITS:
            raise ValueError(f"Unknown action {kind}")
        if integer(count, kind):
            lo, hi = ACTION_LIMITS[kind]
            yield "action_" + kind, count, dict(collection_profile="action", endpoint_mode="support",
                                               task_types=[kind], min_path_m=lo, max_path_m=hi)
    auto = dict(spec.get("journeys", {}))
    count = integer(auto.pop("count", 0), "journeys.count")
    if count:
        if set(auto) - {"endpoint_mode", "min_path_m", "max_path_m", "task_types", "episodes_per_target",
                        "target_ids", "planner", "min_goal_distance_m", "max_goal_distance_m"}:
            raise ValueError("Unknown journey option")
        kinds = auto.get("task_types", TASKS)
        if not kinds or set(kinds) - set(TASKS):
            raise ValueError("journeys.task_types must be a non-empty subset of flat/upstairs/downstairs")
        mode = "object" if auto.get("target_ids") else "support"
        yield "journey", count, {**dict(collection_profile="journey", endpoint_mode=mode,
                                      task_types=TASKS, episodes_per_target=1, min_path_m=6., max_path_m=80.), **auto}
    for i, row in enumerate(spec.get("fixed_journeys", [])):
        if row["scene_id"] == scene["id"]:
            task = {k: v for k, v in row.items() if k != "scene_id"}
            yield f"fixed_{i:04d}", 1, dict(collection_profile="journey", task_types=TASKS,
                                          fixed_tasks=[task])


def fingerprint(task):
    """Route identity independent of round, random seed and transient local ID."""
    points = task["navigation_source"]["corridor_ground_path_xyz_m"]
    return identity([task["scene_id"], task["collection_profile"], task["task"],
                     [[round(float(x), 3) for x in pt] for pt in points]])


def planning_record(task):
    """Keep only scheduling data. The renderer reads the sealed full plan from disk."""
    source = task["navigation_source"]
    result = {k:task[k] for k in ("episode_id", "scene_id", "collection_profile", "task",
                                 "start_floor", "goal_floor", "start_position_m", "goal_position_m")}
    result["navigation_source"] = {k:source[k] for k in
        ("corridor_ground_path_xyz_m", "goal", "overhead_passage") if k in source}
    return result


def endpoint_key(task):
    return (task["scene_id"], *(round(float(x), 3)
            for field in ("start_position_m", "goal_position_m") for x in task[field]))


def diversity_key(task):
    src = task["navigation_source"]
    # Different views of one object count as the same goal. For point-to-point
    # routes, prefer new floor pairs and goal regions. Shared stair flights are OK.
    obj = src.get("goal") or {}
    goal = (obj.get("prim_path") or obj.get("instance_id") or obj.get("goal_id")
            or (src.get("overhead_passage") or {}).get("prim_path"))
    if not goal:
        goal = tuple(math.floor(float(x)/2) for x in task["goal_position_m"])
    return task["task"], task["start_floor"], task["goal_floor"], goal


def rank_candidates(candidates, previous):
    """Round robin over goal groups, with fewest prior selections first."""
    seen = {fingerprint(t) for t in previous}
    counts = collections.Counter(map(diversity_key, previous))
    buckets = {}
    for item in candidates:
        key = fingerprint(item)
        if key in seen:
            continue
        seen.add(key)
        buckets.setdefault(diversity_key(item), collections.deque()).append(item)
    while buckets:
        key = min(buckets, key=counts.__getitem__)
        task = buckets[key].popleft()
        if not buckets[key]:
            del buckets[key]
        counts[key] += 1
        yield task


def map_for(scene, directory, spec, config_base):
    from .cli import build_map, DEFAULT_MAP
    from .surface_pipeline import PLANNER
    if scene["navigation"]:
        nav = Path(scene["navigation"])
    else:
        done = [p for p in sorted(directory.glob("map_*")) if (p/"metadata.json").is_file()]
        if done:
            nav = done[-1]
        else:
            nav = fresh(directory, "map")
            cfg = config_base / spec["map_config"] if spec.get("map_config") else DEFAULT_MAP
            catalog = (config_base / spec["asset_metadata"]) if spec.get("asset_metadata") else None
            build_map(argparse.Namespace(config=cfg, output=nav, scene=scene["floors"], usd=scene["usd"],
                                         asset_metadata=catalog, scene_id=scene["id"]))
    base, meta = load_map(nav)
    if meta.get("planner") != PLANNER or meta["scene_id"] != scene["id"]:
        raise ValueError("Expected an XYZ map of the selected building")
    return base, meta


def plan_round(base, meta, group, spec, options, remaining, number):
    from .surface_pipeline import sample_surface
    path = group / f"round_{number:03d}"
    path.mkdir(exist_ok=True)
    settings = dict(options, seed=(int(spec.get("seed", 1025)) + number) % 2**32)
    if "fixed_tasks" not in settings:
        settings["max_episodes"] = min(remaining * spec.get("candidate_factor", 2),
                                        spec.get("round_size", 32))
        # Ordered goal lists need a wider prefix before deduplication on refill.
        if number and (options["task_types"] == ["under_table"] or options["endpoint_mode"] == "object"):
            settings["max_episodes"] += number * read(group/"round_000"/"sampling.json")["max_episodes"]
    cfg = path / "sampling.json"
    if cfg.exists() and read(cfg) != settings:
        raise ValueError("Saved plan options differ from requested sampling")
    if not cfg.exists():
        save(cfg, settings)
    complete = [d for d in sorted(path.glob("tasks_*")) if (d/"sampling_report.json").is_file()]
    tasks = complete[-1] if complete else fresh(path, "tasks")
    if not complete:
        try:
            sample_surface(base, meta, tasks, cfg)
        except ValueError:
            if not (tasks/"sampling_report.json").is_file() or read(tasks/"sampling_report.json")["accepted_episodes"]:
                raise
    _, report, episodes = load_tasks(tasks)
    if report["navigation_directory"] != str(base) or report["scene_id"] != meta["scene_id"]:
        raise ValueError("Saved task map mismatch")
    return tasks, episodes, report


def run_worker(cmd, log, timeout_s):
    # A rollout's preflight and simulator inherit this private process group.
    with log.open("xb") as stream:
        proc = subprocess.Popen(cmd, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT,
                                stdin=subprocess.DEVNULL, start_new_session=True)
        save(log.parent/"worker.json", dict(pid=proc.pid, process_group=proc.pid))
        try:
            return proc.wait(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(proc.pid, signal.SIGTERM)
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                pass
            with contextlib.suppress(ProcessLookupError):
                os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()
            return -1


def _history(file):
    """A stopped worker may leave unsealed metadata truncated mid-write."""
    try:
        return read(file)
    except (FileNotFoundError, ValueError):
        return {}


def _warmup_failed(attempt, eid):
    """Distinguish a measured fall during settling from a broken worker."""
    folder=attempt/"observations"/"episodes"
    return (not (folder/eid/"episode.json").exists() and
            _history(folder/(eid+"_warmup")/"episode.json").get("status")=="warmup_failed")


def _bad_camera(attempt, eid):
    log = attempt/"observations"/"logs"/f"{eid}.log"
    if not log.is_file():
        return False
    with log.open("rb") as stream:
        stream.seek(max(0, log.stat().st_size - 8192))
        return b"ValueError: Measured camera mount differs too far from the configured Go2 rig" in stream.read()


def check_workers(root):
    """Do not overlap a surviving renderer or its simulator after an interruption."""
    prefix = os.fsencode(str(root/"scenes") + "/")
    for p in Path("/proc").glob("[0-9]*/cmdline"):
        try:
            cmd = p.read_bytes().split(b"\0")
        except OSError:
            continue
        if (any(x.endswith((b"/render_navigation3d.py", b"/render_navigation.py")) or x==b"legoscene.navigation.locomotion.run"
                for x in cmd) and any(x.startswith(prefix) for x in cmd)):
            raise RuntimeError(f"Previous worker {p.parent.name} still active, resume after it exits")


def _capture(job, gpu, spec):
    """One episode-identity namespace per candidate. Resume by validating artifacts."""
    from .physics import load_observations
    from .pipeline import instructions
    tasks, task = job
    eid = safe_id(task["episode_id"])
    if task.get("planning_only") or task.get("task") == "under_table":
        raise ValueError("Under-table routes are for geometric planning only")
    folder = tasks.parent / "captures" / eid
    folder.mkdir(parents=True, exist_ok=True)
    outcome = folder/"result.json"
    if outcome.is_file():
        result = read(outcome)
        if result["key"] != fingerprint(task):
            raise ValueError("Capture belongs to another plan")
        if result["state"] == "success":
            _, obs = load_observations(result["source"][1])
            if obs["tasks_identity"] != read(tasks/"sampling_report.json")["identity"]:
                raise ValueError("Observation plan mismatch")
            item, = obs["episodes"]
            if item["episode_id"] != eid or item["status"] != "success":
                raise ValueError("Cached observation does not match the selected episode")
            audit = assess_observation(task, Path(result["source"][1]), item)
            result["quality"] = audit
            if not audit["accepted"]:
                result.update(state="rejected", reason="trajectory_quality")
        return result
    result = dict(key=fingerprint(task), gpu=gpu, episode_id=eid, state="error")
    # Recover a sealed observation if the driver exited before recording the result.
    old = sorted(folder.glob("attempt_*"))
    recovered = []
    for d in old:
        meta = d/"observations"/"metadata.json"
        record = d/"observations"/"episodes"/eid/"episode.json"
        if (_history(meta).get("status") == "complete" or _history(record).get("status") in REJECTIONS
                or _warmup_failed(d, eid)
                or (_history(record).get("status") == "success"
                    and batch_statistics.observation_rejection(_history(meta), eid))):
            recovered.append(int(d.name.split("_")[-1]))
    retries = spec.get("retries", 1)
    # An interrupted driver may have just exhausted this candidate's calibration attempts.
    if not recovered and len(old) > retries and _bad_camera(old[-1], eid):
        recovered.append(int(old[-1].name.split("_")[-1]))
    # A sealed successful second attempt wins even if the driver stopped
    # before writing result.json. Revisit the last terminal attempt only.
    pending = [recovered[-1]] if recovered else list(range(len(old), len(old) + 1 + retries))
    retry_ascent = False
    if recovered and recovered[-1] > 0:
        first = folder/"attempt_000"/"observations"/"episodes"/eid/"episode.json"
        if _history(first).get("status") in ("stuck","timeout"):
            result["initial_rejection"] = _history(first)["status"]
    for i in pending:
        path = folder/f"attempt_{i:03d}"
        obs = path/"observations"
        if not path.exists():
            path.mkdir()
            cmd = [sys.executable, "-u", str(ROOT/"scripts/render_navigation3d.py"),
                   "--tasks", str(tasks), "--output", str(obs), "--gpu", str(gpu),
                   "--episode-id", eid]
            if retry_ascent:
                cmd.append("--retry-ascent")
            save(path/"launch.json", dict(gpu=gpu, command=cmd, started=time.time()))
            if spec.get("session") is None:
                code = run_worker(cmd, path/"log.txt", spec.get("timeout_s", 3600))
            else:
                from .physics import collect
                import traceback
                try:
                    collect(tasks,obs,episode_ids=[eid],gpu=gpu,retry_ascent=retry_ascent,
                            session=spec["session"],timeout=spec.get("timeout_s",900))
                    code=0
                except Exception:
                    with (path/"log.txt").open("a") as log:
                        traceback.print_exc(file=log)
                    code=1
            save(path/"exit.json", dict(code=code, ended=time.time()))
        if (path/"launch.json").is_file():
            result["gpu"] = read(path/"launch.json")["gpu"]
        result["log"] = str(path/"log.txt")
        meta = _history(obs/"metadata.json")
        if meta.get("status") == "complete":
            _, verified = load_observations(obs)
            if (verified["tasks_identity"] != read(tasks/"sampling_report.json")["identity"]
                    or [(r["episode_id"],r["status"]) for r in verified["episodes"]] != [(eid,"success")]):
                raise ValueError("Expected this one successful episode")
            audit = assess_observation(task, obs, verified["episodes"][0])
            save(path/"trajectory_quality.json", audit)
            result["quality"] = audit
            if not audit["accepted"]:
                result.update(state="rejected", reason="trajectory_quality")
                break
            ready = [x for x in sorted(path.glob("language_*")) if (x/"generation_report.json").is_file()]
            labels = ready[-1] if ready else fresh(path, "language")
            if not ready:
                instructions(tasks, obs, labels, spec.get("language","zh"))
            result.update(state="success", source=list(map(str, (tasks, obs, labels))),
                          uncovered=verified["episodes"][0].get("environment_uncovered_states"))
            result.pop("reason", None)
            break
        record = obs/"episodes"/eid/"episode.json"
        episode = _history(record)
        physical = episode.get("status")
        route = episode.get("route", {})
        # Re-run the same sealed uphill plan once, within the existing
        # retry budget. Never reclassify a physical failure as a success.
        if (physical in ("stuck", "timeout") and task["task"] == "upstairs"
                and i == 0 and retries > 0 and len(old) <= 1
                and task["goal_position_m"][2] - task["start_position_m"][2] > .15
                and not route.get("policy_sampling")
                and route.get("progress_recovery", {}).get("action_noise_std")):
            retry_ascent = True
            result["initial_rejection"] = physical
            if recovered:
                pending.extend(range(1, 1 + retries))
            continue
        if _warmup_failed(path, eid):
            result.update(state="rejected", reason="warmup_failed")
            break
        if physical in REJECTIONS:
            result.update(state="rejected", reason=physical)
            break
        validation = batch_statistics.observation_rejection(meta, eid)
        if physical == "success" and validation:
            result.update(state="rejected", reason=validation)
            break
        errors = [e.get("error") for e in meta.get("episodes", []) if e.get("episode_id")==eid and e.get("error")]
        result["reason"] = meta.get("error") or (errors[0] if errors else "interrupted or simulator error")
        if (path/"exit.json").is_file() and read(path/"exit.json")["code"] == -1:
            result["reason"] = "worker timeout"
    if result["state"] == "error" and _bad_camera(path, eid):
        result.update(state="rejected", reason="camera_mount_out_of_tolerance",
                      simulator_log=str(obs/"logs"/f"{eid}.log"))
    if result["state"] != "error":
        save(outcome, result)
    return result


def capture(job, gpu, spec):
    """Attach all observed attempts, even if an interrupted job was resumed."""
    tasks, task = job
    eid = safe_id(task["episode_id"])
    try:
        result = _capture(job, gpu, spec)
    except Exception as exc:
        result = dict(state="error", reason=str(exc), episode_id=eid)
    result["attempts"] = batch_statistics.attempts(tasks.parent / "captures" / eid, eid, REJECTIONS)
    return result


def _capture_next(job, resources, spec):
    gpu = resources.get()
    try:
        return capture(job, gpu, spec)
    finally:
        resources.put(gpu)


def process_wave(work, gpus, spec, checkpoint):
    """Bound in-flight work by both GPU count and remaining per-group quota."""
    resources = queue.Queue()
    for gpu in gpus:
        resources.put(gpu)
    active = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(gpus)) as pool:
        while True:
            for state in work:
                while (len(active) < len(gpus) and state["pool"] and not state.get("error")
                       and state["success"] + list(active.values()).count(state["name"]) < state["target"]):
                    job = state["pool"].popleft()
                    future = pool.submit(_capture_next, job, resources, spec)
                    active[future] = state["name"]
            if not active:
                break
            done, _ = concurrent.futures.wait(active, return_when=concurrent.futures.FIRST_COMPLETED)
            for f in done:
                name = active.pop(f)
                state = next(s for s in work if s["name"]==name)
                try:
                    result = f.result()
                except Exception as exc:
                    result = dict(state="error", reason=str(exc))
                state["rollouts"].append(result)
                if result["state"] == "success":
                    state["success"] += 1
                if result["state"] == "error":
                    state["error"] = result["reason"]
                print(name, result["state"], state["success"], "/", state["target"], flush=True)
                checkpoint()


def _skip(scene, nav, options):
    kinds = set(options["task_types"])
    if kinds <= {"upstairs","downstairs"} and (len(scene["levels"]) < 2 or nav["height_changing_edges"] == 0):
        return "no inter-floor edges"
    if options.get("endpoint_mode") == "object" and not nav.get("semantic_scene_files"):
        return "no semantic floor data"


def _summary(state):
    row = {k: v for k, v in state.items() if k not in ("pool","options","previous","scene","map")}
    remaining = row["target"] - row["success"]
    row["remaining"] = remaining
    row["available_candidates"] = len(state["pool"])
    return row


def export_run(states, root):
    from .dataset import NAVIGATION_LABEL_VERSION, SPLITS, export_dataset, validate_dataset
    sources = []
    splits = {k:set() for k in SPLITS}
    for state in states:
        for row in state["rollouts"]:
            if row["state"] == "success":
                sources.append(row["source"])
                splits[state["scene"]["split"]].add(state["scene"]["id"])
    if not sources:
        return None
    sources.sort()
    # A completed pre-navigation batch may be resumed with the same sources.
    # Publish a new dataset, keeping its original environment-only export intact.
    from .training_labels import VERSION as training_version
    key = {"sources": sources, "quality_version": QUALITY_VERSION,
           "navigation_label_version": NAVIGATION_LABEL_VERSION,
           "training_height_version": training_version}
    work = root/("dataset_" + identity(key)[:16])
    if not work.is_dir():
        tmp = fresh(root, "exporting")
        export_dataset(sources, tmp, splits={k: sorted(v) for k,v in splits.items()})
        tmp.rename(work)
    meta = validate_dataset(work)
    if meta["episode_count"] != len(sources):
        raise ValueError("Export must have exactly one record per verified rollout")
    return str(work)


def run(spec, config_base, root, *, gpus, plan_only, resume):
    """Coordinate bounded waves. Do not count a candidate as a successful rollout."""
    from .support_sampling import SamplingConfig
    for key, default in (("max_rounds", 3), ("round_size", 32), ("candidate_factor", 2),
                         ("timeout_s", 3600), ("retries", 1), ("seed", 1025)):
        integer(spec.get(key, default), key, 0 if key in ("retries", "seed") else 1)
    if not gpus or len(set(gpus)) != len(gpus) or min(gpus) < 0:
        raise ValueError("Use distinct non-negative GPU IDs")
    if spec.get("language", "zh") not in ("zh", "en"):
        raise ValueError("language must be zh or en")
    if not plan_only and (spec.get("actions", {}).get("under_table") or
                          any(t.get("passage_prim_path") for t in spec.get("fixed_journeys", []))):
        raise ValueError("Under-table routes require --plan-only. Use flat, upstairs or downstairs for collection.")
    scenes = resolve_scenes(spec, config_base)
    requests = spec.get("fixed_journeys", [])
    if any(t["scene_id"] not in {s["id"] for s in scenes} for t in requests):
        raise ValueError("Each fixed_journeys entry must identify a selected scene")
    reserved = {endpoint_key(t) for t in requests}
    if len(reserved) != len(requests):
        raise ValueError("Duplicate fixed endpoints")
    specs = {s["id"]:list(groups(spec, s)) for s in scenes}
    if not any(specs.values()):
        raise ValueError("No requested actions, journeys or fixed_journeys")
    for entries in specs.values():
        for _, _, options in entries:
            SamplingConfig.model_validate(options)
    manifest = dict(config=spec, scenes=scenes, config_base=str(config_base))
    plan = root/"manifest.json"
    if resume:
        check_workers(root)
        if not plan.exists() or read(plan) != manifest:
            raise ValueError("Cannot resume a different batch configuration or scene inventory")
        if (root/"progress.json").exists():
            old = read(root/"progress.json")
            if old.get("mode") == "capture" and plan_only:
                raise ValueError("Cannot replace capture progress with a preview")
    else:
        if plan.exists():
            raise FileExistsError("Use --resume for a previous batch")
        save(plan, manifest)

    states, errors = [], {}
    def snapshot(phase="planning", dataset=None):
        result = dict(mode="plan" if plan_only else "capture", phase=phase,
                      updated_unix=time.time(), failed_scenes=errors,
                      requested=sum(n for rows in specs.values() for _,n,_ in rows),
                      successes=sum(t["success"] for t in states),
                      candidates=sum(len(t["previous"]) for t in states),
                      groups=[_summary(t) for t in states], dataset=dataset)
        result["quota_met"] = bool(not plan_only and result["requested"]==result["successes"])
        statistics = batch_statistics.report(result["groups"])
        result["statistics"] = statistics["overall"]
        save(root/"statistics.json", dict(phase=phase, failed_scenes=errors, **statistics))
        save(root/"progress.json", result)
        return result

    for scene in scenes:
        name = scene["id"]
        if not specs[name]:
            continue
        directory = root/"scenes"/name
        directory.mkdir(exist_ok=True, parents=True)
        try:
            base, meta = map_for(scene, directory, spec, config_base)
        except Exception as exc:
            errors[name] = f"{type(exc).__name__}: {exc}"
            snapshot()
            continue
        for label, count, options in specs[name]:
            state = dict(name=name+"/"+label, target=count, success=0, options=options,
                         scene=scene, map=(base,meta), pool=collections.deque(), previous=[],
                         rounds=[], rollouts=[])
            skip = _skip(scene,meta,options)
            if skip:
                state["skipped"] = skip
            states.append(state)
        snapshot()

    for number in range(1 if plan_only else spec.get("max_rounds", 3)):
        active = []
        for state in states:
            if (state.get("skipped") or state.get("error") or state["success"] >= state["target"]
                    or number and "fixed_tasks" in state["options"]):
                continue
            name = state["name"]
            print("Planning", name, "round", number, flush=True)
            try:
                folder = root/"scenes"/name
                folder.mkdir(exist_ok=True, parents=True)
                tasks, episodes, report = plan_round(*state["map"], folder, spec, state["options"],
                                              state["target"]-state["success"], number)
                available = (t for t in episodes if "fixed_tasks" in state["options"]
                             or endpoint_key(t) not in reserved)
                ranked = [planning_record(t) for t in rank_candidates(available, state["previous"])]
                state["previous"].extend(ranked)
                state["pool"].extend((tasks, t) for t in ranked)
                state["rounds"].append(dict(tasks=str(tasks), new=len(ranked),
                    planned_ids=[x["episode_id"] for x in ranked],
                    duplicates=len(episodes)-len(ranked), rejected=report["rejected_candidates"]))
                if not episodes and state["options"]["task_types"] == ["under_table"]:
                    state["skipped"] = "no certified table passage"
                if state["pool"]:
                    active.append(state)
            except Exception as exc:
                state["error"] = f"{type(exc).__name__}: {exc}"
                print(name,state["error"],flush=True)
            snapshot()
        if not plan_only and active:
            snapshot("collecting")
            process_wave(active, gpus, spec, lambda: snapshot("collecting"))
        if not active and all(t.get("error") or t.get("skipped") or
                              t["success"] >= t["target"] or "fixed_tasks" in t["options"] for t in states):
            break

    if plan_only:
        return snapshot("preview")
    snapshot("exporting")
    dataset = export_run(states,root)
    return snapshot("finished", dataset)


def main():
    import fcntl
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gpus", default=os.environ.get("LEGOSCENE_GPU", "0"))
    parser.add_argument("--plan-only", action="store_true", help="Plan one wave per group without Isaac Sim")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    cfg = args.batch.resolve()
    root = args.output.resolve()
    if not args.resume:
        root.mkdir(parents=True, exist_ok=False)
    with (root/"batch.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        result = run(read(cfg), cfg.parent, root, gpus=[int(x) for x in args.gpus.split(",")],
                     plan_only=args.plan_only, resume=args.resume)
    print("Report", root/"progress.json")
    print({k:v for k,v in result.items() if k!="groups"})
    if result["failed_scenes"] or any(g.get("error") for g in result["groups"]):
        return 1
    if not args.plan_only and not result["quota_met"]:
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
