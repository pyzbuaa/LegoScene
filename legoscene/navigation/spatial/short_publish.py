"""Validate per-episode exports on the CPU. One owner publishes the training index."""
import argparse
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
from concurrent.futures.process import BrokenProcessPool
import errno
import fcntl
import multiprocessing
import os
from pathlib import Path
import time
import traceback

from .collection import export_run, save
from .io import read, read_lines, write_lines, identity
from .training_labels import VERSION
from .short_batch import ledger
from .short_statistics import summarize


def _read_ledger(root):
    """Read one complete ledger snapshot under the writers' lock.

    On a network mount the old inode may become unavailable between open
    and read when a worker replaces the file. Release the lock for retries
    and never substitute an empty history on read or validation errors.
    """
    for attempt in range(5):
        try:
            with (root/"ledger.lock").open("a+") as lock:
                fcntl.flock(lock.fileno(), fcntl.LOCK_SH)
                return read(root/"ledger.json")
        except OSError as exc:
            if exc.errno not in (errno.ENOENT, errno.ESTALE, errno.EIO) or attempt == 4:
                raise
            time.sleep(.2 * 2**attempt)


def validate_export(index, key, row):
    episode = index / key
    episode.mkdir(exist_ok=True)
    src = dict(scene=dict(id=row["scene"], split=row.get("dataset_split","train")), rollouts=[row])
    # An orphaned exporter might still be completing after the parent stopped.
    with (episode/"validation.lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        loc = Path(export_run([src], episode))
        item, = read_lines(loc/"episodes.jsonl")
        if (not item["trajectory_quality"]["accepted"] or item["trajectory_quality"]["recovery_states"]
                or item["task"] != row["action"] or item["scene_id"] != row["scene"]
                or item["training_height_version"] != VERSION):
            raise ValueError("Episode admission mismatch")
        nav = read(loc/item["training_corridor"])
        if not nav.get("outline") or nav["environment_identity"] != read(loc/item["environment_corridor"])["identity"]:
            raise ValueError("Missing or inconsistent training outline")
        rows = read_lines(loc/item["training_annotations"])
        if (not item["robot_traversal_verified"] or item["environment_uncovered_state_count"]
                or item["training_uncovered_state_count"] or item["navigation_uncovered_state_count"]
                or not rows or len(rows) != item["state_count"] or any(not t["covered"] for t in rows)):
            raise ValueError("Training coverage incomplete")
        return dict(version=VERSION, key=key, root=str(loc), episode_id=item["episode_id"],
                    task=row["action"], scene=row["scene"], instruction=item["instruction"],
                    states=item["state_count"], frames=item["frame_count"], seed=row["seed"],
                    identity=read(loc/"metadata.json")["identity"])


def update_index(root, checked):
    index = root/"published"
    limits = read(root/"settings.json")["targets"]
    stats = summarize(_read_ledger(root), checked, limits)
    counts = {k: stats["by_action"][k]["validated"] for k in limits}
    if sum(counts.values()) != len(checked) or any(counts[k] > limits[k] for k in limits):
        raise ValueError("Admission outside configured quotas")
    ordered = sorted(checked.values(), key=lambda r: (r["task"], r["key"]))
    tmp = index/"train.tmp"
    write_lines(tmp, ordered)
    os.replace(tmp, index/"train.jsonl")
    complete = counts == limits
    save(index/"statistics.json", stats)
    save(index/"status.json", dict(complete=complete, counts=counts, targets=limits, verified=len(checked),
        states=sum(r["states"] for r in ordered), frames=sum(r["frames"] for r in ordered),
        updated=time.time(), index_identity=identity(ordered)))
    return complete


def publish(root, workers=2):
    index = root/"published"
    index.mkdir(exist_ok=True)
    state = index/"verified.json"
    checked = read(state) if state.exists() else {}
    if any(v["version"] != VERSION for v in checked.values()):
        raise ValueError("Training schema changed. Use a separate output directory.")
    pending = {}
    failed_at = {}
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        while True:
            stopping = (root/"pause_export").exists()
            if stopping and not pending:
                return
            if not (root/"ledger.json").is_file():
                time.sleep(10)
                continue
            if not stopping:
                db = _read_ledger(root)
                for key, row in db["records"].items():
                    if len(pending) >= workers:
                        break
                    if (key in checked or key in pending.values() or row["state"] != "success"
                            or time.monotonic() < failed_at.get(key, 0)):
                        continue
                    pending[pool.submit(validate_export, index, key, row)] = key
            if pending:
                finished, _ = wait(pending, return_when=FIRST_COMPLETED, timeout=10)
                for future in finished:
                    key = pending.pop(future)
                    try:
                        item = future.result()
                    except BrokenProcessPool:
                        raise
                    except Exception as exc:
                        traceback.print_exc()
                        error = index/key/"error.json"
                        count = read(error)["count"]+1 if error.is_file() else 1
                        save(error, dict(count=count, error=str(exc)[:480], when=time.time()))
                        failed_at[key] = time.monotonic()+30
                        # A failed artifact cannot occupy a quota indefinitely.
                        # Retain the raw recording for diagnosis.
                        if count >= 3:
                            with ledger(root) as live:
                                live["records"][key].update(state="rejected", reason="export_validation_error",
                                                            export_error=str(exc)[:480])
                        continue
                    checked[key] = item
                    save(state, checked)
                    print(time.strftime("%F %T"), len(checked), item["task"], item["scene"], key[:8], flush=True)
            if update_index(root, checked):
                return
            if not pending and not stopping:
                time.sleep(5)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=2, choices=range(1, 5))
    args = parser.parse_args()
    root = args.root.resolve()
    with (root/"export.lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        publish(root, args.workers)


if __name__ == "__main__":
    main()
