"""Recording, inspection and NaVILA annotation export; no simulator imports."""
import argparse
import json
import math
from pathlib import Path


def yaw(quat):
    w, x, y, z = quat
    return math.atan2(2*(w*z+x*y), 1-2*(y*y+z*z))


def wrap(angle):
    return math.atan2(math.sin(angle), math.cos(angle))


def position_in_root(root_pose, world_position):
    """Express a measured world position in the articulation root frame."""
    import numpy as np

    root = np.asarray(root_pose, dtype=float)
    point = np.asarray(world_position, dtype=float)
    if root.size < 7 or point.shape != (3,) or not np.isfinite(root[:7]).all() or not np.isfinite(point).all():
        raise ValueError("Invalid camera/root calibration pose")
    w, x, y, z = root[3:7]
    q = -np.array([x, y, z])
    v = point - root[:3]
    return v + 2*np.cross(q, np.cross(q, v) + w*v)


class Recorder:
    def __init__(self, directory, metadata, *, background=False):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=False)
        (self.directory / "rgb").mkdir()
        self.metadata = dict(metadata, status="incomplete", schema_version=1)
        self._save_meta()
        self.stream = (self.directory / "steps.jsonl").open("x", buffering=1)
        self.count = 0
        self._writer = None
        self._subdirs = {"rgb"}
        if background:
            from concurrent.futures import ThreadPoolExecutor
            from collections import deque
            self._writer = ThreadPoolExecutor(max_workers=2, thread_name_prefix="observation")
            self._pending = deque()

    def _write_frame(self, directory, frames):
        from PIL import Image
        import numpy as np
        for name, array in frames:
            if name.endswith(".npy"):
                np.save(directory / name, np.asarray(array, dtype=np.float32), allow_pickle=False)
            else:
                Image.fromarray(array).save(directory / name, compress_level=2 if self._writer else -1)


    def _save_meta(self):
        target = self.directory / "episode.json"
        temp = target.with_suffix(".tmp")
        temp.write_text(json.dumps(self.metadata, indent=2)+"\n")
        temp.replace(target)

    def append(self, record, rgb=None, overview=None, depth=None):
        record = dict(record, index=self.count)
        frames = []
        for key, value, ext in (("rgb", rgb, "png"), ("overview", overview, "png"), ("depth", depth, "npy")):
            if value is None:
                continue
            if key not in self._subdirs:
                (self.directory / key).mkdir(exist_ok=True)
                self._subdirs.add(key)
            name = f"{key}/{self.count:06d}.{ext}"
            record[key] = name
            # The renderer can reuse host buffers on the very next simulation step.
            frames.append((name, value.copy() if self._writer else value))
        if frames:
            if self._writer is None:
                self._write_frame(self.directory, frames)
            else:
                if len(self._pending) >= 8:
                    self._pending[0].result()
                    self._pending.popleft()
                self._pending.append(self._writer.submit(self._write_frame, self.directory, frames))
        self.stream.write(json.dumps(record, allow_nan=False)+"\n")
        self.count += 1

    def finish(self, status):
        self.stream.close()
        if self._writer is not None:
            self._writer.shutdown(wait=True)
            for pending in self._pending:
                pending.result()
        self.metadata.update(status=status, num_steps=self.count)
        self._save_meta()


def load(directory):
    directory = Path(directory)
    metadata = json.loads((directory / "episode.json").read_text())
    records = [json.loads(line) for line in (directory / "steps.jsonl").read_text().splitlines()]
    if not records:
        raise ValueError("Empty episode")
    if metadata.get('num_steps',len(records)) != len(records):
        raise ValueError('Episode row count differs from metadata')
    times = [r["time_s"] for r in records]
    if not all(isinstance(t,(int,float)) and math.isfinite(t) and t>=0 for t in times):
        raise ValueError('Invalid timestamps')
    if any(b <= a for a,b in zip(times,times[1:])):
        raise ValueError("Non-monotonic timestamps")
    for i,r in enumerate(records):
        if r.get('index')!=i:
            raise ValueError('Non-sequential record indices')
        state=r.get('root_state',[])
        if len(state)!=13 or not all(isinstance(x,(int,float)) and math.isfinite(x) for x in state):
            raise ValueError(f'Invalid root state at index {i}')
        if abs(sum(x*x for x in state[3:7])-1)>0.02:
            raise ValueError(f'Invalid root quaternion at index {i}')
        if "rgb" in r:
            image_path=(directory/r['rgb']).resolve()
            if not image_path.is_relative_to(directory.resolve()):
                raise ValueError('RGB path must stay inside the episode directory')
            if not image_path.is_file():
                raise ValueError(f"Missing RGB: {r['rgb']}")
    return metadata, records


def export(directory, output):
    """Only successful demonstrated episodes become navigation supervision.

    Each label uses the motion AFTER the associated observation. History contains
    no future frames. Forward distance is horizontal displacement, matching VLN.
    Failed/partial episodes remain available for diagnosis but cannot enter SFT.
    """
    directory, output = Path(directory).resolve(), Path(output)
    metadata, records = load(directory)
    if metadata["status"] != "success":
        raise ValueError("Refusing SFT export: episode is not successful")
    if records[-1].get('action_kind')!='stop':
        raise ValueError('Successful episode must end with a recorded stop')
    samples, history = [], []
    i = 0
    while i < len(records)-1:
        current = records[i]
        if "rgb" in current:
            history.append(str(directory / current["rgb"]))
        kind = current["action_kind"]
        if kind not in ("forward", "left", "right") or "rgb" not in current:
            i += 1
            continue
        j = i+1
        while j < len(records)-1 and records[j]["action_kind"] == kind:
            if records[j]["time_s"]-current["time_s"] >= 2.0:
                break
            j += 1
        end = records[j]
        if kind == "forward":
            amount = round(100*math.hypot(end["root_state"][0]-current["root_state"][0],
                                        end["root_state"][1]-current["root_state"][1]))
            answer = f"The next action is move forward {amount} cm."
            keep = amount >= 5
        else:
            delta = wrap(yaw(end["root_state"][3:7])-yaw(current["root_state"][3:7]))
            amount = round(abs(math.degrees(delta)))
            answer = f"The next action is turn {kind} {amount} degrees."
            keep = amount >= 5 and ((delta > 0) == (kind == "left"))
        if keep:
            samples.append({"id": f"{directory.name}_{i}", "video_id": directory.name,
                            "frames": list(history), "q": metadata["instruction"], "a": answer})
        for r in records[i+1:j]:
            if "rgb" in r:
                history.append(str(directory / r["rgb"]))
        i = j
    terminal = records[-1]
    if "rgb" not in terminal:
        raise ValueError("Successful episode must contain a terminal RGB frame")
    history.append(str(directory / terminal["rgb"]))
    samples.append({"id": f"{directory.name}_stop", "video_id": directory.name,
                    "frames": history, "q": metadata["instruction"], "a": "The next action is stop."})
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x") as stream:
        json.dump(samples, stream, indent=2)
    return samples


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episode", type=Path)
    parser.add_argument("--export", type=Path)
    parser.add_argument("--video", type=Path, help="CPU-only first-person video playback artifact")
    parser.add_argument('--camera',choices=['rgb','overview'],default='rgb')
    args = parser.parse_args()
    meta, rows = load(args.episode)
    print(json.dumps(dict(meta, recorded_rows=len(rows)), indent=2))
    if args.export:
        print("Exported samples:", len(export(args.episode, args.export)))
    if args.video:
        import subprocess
        from PIL import Image
        frames = [(r["time_s"], args.episode/r[args.camera]) for r in rows if args.camera in r]
        if not frames:
            raise ValueError("No RGB frames")
        if args.video.exists():
            raise FileExistsError(args.video)
        args.video.parent.mkdir(parents=True,exist_ok=True)
        # Pipe RGB bytes to ffmpeg; repeat the latest available frame at fixed FPS.
        fps = 10
        with Image.open(frames[0][1]) as im:
            size = im.size
        cmd = ["ffmpeg", "-v", "error", "-n", "-f", "rawvideo", "-pixel_format", "rgb24",
               "-video_size", f"{size[0]}x{size[1]}", "-framerate", str(fps), "-i", "pipe:0",
               "-an", "-c:v", "libx264", "-threads", "1", "-pix_fmt", "yuv420p", str(args.video)]
        with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
            index = 0
            for k in range(max(1, math.ceil((frames[-1][0]-frames[0][0])*fps)+1)):
                t = frames[0][0]+k/fps
                while index+1 < len(frames) and frames[index+1][0] <= t:
                    index += 1
                with Image.open(frames[index][1]) as im:
                    proc.stdin.write(im.convert("RGB").tobytes())
            proc.stdin.close()
            if proc.wait():
                raise RuntimeError("ffmpeg failed")


if __name__ == "__main__":
    main()
