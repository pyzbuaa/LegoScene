"""Re-check a published snapshot from its self contained episode folders."""
import argparse
import collections
import concurrent.futures
import time
from pathlib import Path

from .collection import save
from .dataset import validate_dataset
from .io import read, read_lines, local_file, identity
from .quality import recovery_used
from .training_labels import VERSION


def check(row):
    base=Path(row["root"])
    report=validate_dataset(base)
    meta=read(base/"metadata.json")
    item,=read_lines(base/"episodes.jsonl")
    if (report["episode_count"]!=1 or meta["identity"]!=row["identity"] or item["scene_id"]!=row["scene"]
            or item["task"]!=row["task"] or item["episode_id"]!=row["episode_id"]
            or item["training_height_version"]!=VERSION or row["version"]!=VERSION
            or not item["robot_traversal_verified"] or not item["trajectory_quality"]["accepted"]
            or item["environment_uncovered_state_count"] or item["navigation_uncovered_state_count"]
            or item["training_uncovered_state_count"] or item["instruction"]!=row["instruction"]):
        raise ValueError("Training entry does not match its episode")
    states=read_lines(local_file(base,item["states"]))
    frames=read_lines(local_file(base,item["frames"]))
    if (not states or len(states)!=row["states"] or len(frames)!=row["frames"]
            or any(map(recovery_used,states)) or states[-1]["action_kind"]!="stop"):
        raise ValueError("Incomplete or contaminated trajectory")
    if any(not f.get("rgb") or not f.get("depth") for f in frames):
        raise ValueError("Missing RGB-D frames")
    return dict(key=row["key"],identity=row["identity"],task=row["task"],scene=row["scene"],
                states=len(states),frames=len(frames),duration_s=item["duration_s"])


def audit(source,output,workers):
    rows=read_lines(source/"train.jsonl")
    if len({v["key"] for v in rows})!=len(rows) or len({v["identity"] for v in rows})!=len(rows):
        raise ValueError("Duplicate training key or episode identity")
    ok,errors={},{}
    counts=collections.Counter(r["task"] for r in rows)
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
        jobs={pool.submit(check,r):r["key"] for r in rows}
        for job in concurrent.futures.as_completed(jobs):
            key=jobs[job]
            try:
                ok[key]=job.result()
            except Exception as e:
                errors[key]=str(e)
            print(time.strftime("%F %T"),len(ok),len(errors),key[:10],errors.get(key,"ok"),flush=True)
    save(output,dict(updated=time.time(),index_identity=identity(rows),counts=dict(counts),
         checked=len(rows),accepted=len(ok),errors=errors,episodes=ok,
         states=sum(r["states"] for r in ok.values()),frames=sum(r["frames"] for r in ok.values())))
    if errors:
        raise ValueError(f"{len(errors)} independent audits failed")


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--workers",type=int,choices=range(1,7),default=2)
    args=p.parse_args()
    audit(args.source.resolve(),args.output.resolve(),args.workers)


if __name__=="__main__":
    main()
