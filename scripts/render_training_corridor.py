"""Overlay the 3D training corridor and direction of travel on recorded RGB-D.

By default the output is the original camera view. Pass the corresponding raw
episode directory with --overview-dir for synchronized side-by-side playback.
This CPU-only command reads the dataset without changing its labels or images.
"""

import argparse
from functools import lru_cache
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import cv2 as cv
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from legoscene.navigation.spatial.corridor_overlay import CorridorOverlay
from legoscene.navigation.spatial.io import local_file, read, read_lines

INK, SOFT, DIM = (245, 247, 250), (163, 185, 201), (110, 143, 165)
BG, SLAB, LINE = (11, 21, 32), (21, 36, 51), (48, 69, 86)
TEAL, GOLD = (88, 230, 206), (255, 184, 69)
TASKS = {
    "flat": ("01", "平地行走"), "under_table": ("02", "低姿钻桌"),
    "upstairs": ("03", "上楼"), "downstairs": ("04", "下楼"),
}
PHASES = {
    "approach": "接近桌子", "lowering": "压低机身", "low": "低姿穿行",
    "rising": "抬高机身", "exit": "恢复站姿",
}


def _load(args):
    base = args.dataset
    items = [i for i in read_lines(base / "episodes.jsonl")
             if args.episode_id is None or i["episode_id"] == args.episode_id]
    if len(items) != 1:
        raise ValueError("Select exactly one exported episode using --episode-id")
    item = items[0]
    frame_file = local_file(base, item["frames"])
    frames = read_lines(frame_file)
    states = read_lines(local_file(base, item["states"]))
    nav = read(local_file(base, item["training_corridor"]))
    targets = read_lines(local_file(base, item["training_annotations"]))
    if (not frames or not states or not len(states) == len(targets) == nav["state_count"] == item["state_count"]
            or len(frames) != item["frame_count"] or nav["task"] != item["task"]):
        raise ValueError("Incomplete or inconsistent episode")
    raw = read_lines(args.overview_dir / "steps.jsonl") if args.overview_dir else None
    if raw is not None and len(raw) != len(states):
        raise ValueError("Overview duration differs from the exported rollout")
    for i, (state, target) in enumerate(zip(states, targets)):
        if (state["index"] != i or target["state_index"] != i or state["time_s"] != target["time_s"]
                or state["root_state"][:3] != target["root_xyz_m"]):
            raise ValueError(f"Misaligned training label at state {i}")
        if raw is not None and any(raw[i][k] != state[k] for k in ("index", "time_s", "root_state")):
            raise ValueError(f"Overview belongs to another recording at state {i}")
    last = -1
    for j, frame in enumerate(frames):
        i = frame["state_index"]
        if (not last < i < len(states) or frame["frame_index"] != j
                or any(frame[k] != states[i][k] for k in ("time_s", "camera_pose", "camera_intrinsics"))
                or (raw is not None and not raw[i].get("overview"))):
            raise ValueError(f"Misaligned RGB-D or overview at frame {j}")
        last = i
    return item, frame_file.parent, frames, states, nav, targets, raw


def _rgb(path):
    data = cv.imread(str(path), cv.IMREAD_COLOR)
    if data is None:
        raise ValueError(f"Unreadable camera frame: {path}")
    return cv.cvtColor(data, cv.COLOR_BGR2RGB)


def _floor(value):
    return {1: "一楼", 2: "二楼"}.get(value, f"{value}楼")


def _cm(value):
    return "—" if value is None or not np.isfinite(value) else f"{100 * value:.1f}"


class Panel:
    """A fixed 16:9 canvas with a time-indexed trace of the measured rollout."""

    def __init__(self, item, targets, font):
        self.font = font
        self.kind = item["task"]
        self.stairs = self.kind in ("upstairs", "downstairs")
        self.times = np.array([t["time_s"] for t in targets])
        self.duration = self.times[-1]
        level = np.array([t.get("support_z_m") for t in targets], float)
        self.root = np.array([t["root_xyz_m"][2] for t in targets]) - level
        self.signal = level if self.stairs else self.root * 100
        values = self.signal[np.isfinite(self.signal)]
        if not len(values):
            raise ValueError("A paired view requires at least one measured support height")
        low, high = ((values.min() - .1, values.max() + .1) if self.stairs else
                     (min(18 if self.kind == "under_table" else 26, values.min()), max(36, values.max())))
        xs = 327 + self.times * 1181 / max(self.duration, .001)
        ys = 826 - (self.signal - low) * 70 / (high - low)
        self.xy = list(zip(xs.tolist(), ys.tolist()))
        self.runs = np.flatnonzero(np.diff(np.r_[False, np.isfinite(ys), False])).reshape(-1, 2)
        self.canvas = Image.new("RGB", (1536, 864), BG)
        draw = ImageDraw.Draw(self.canvas)
        code, title = TASKS.get(self.kind, ("GO", self.kind))
        floors = _floor(item["start_floor"])
        if item["goal_floor"] != item["start_floor"]:
            floors += " → " + _floor(item["goal_floor"])
        draw.rounded_rectangle((24, 20, 81, 65), radius=9, fill=(26, 61, 66))
        self.text(draw, (52, 42), code, 24, TEAL, "-Bold", "mm")
        self.text(draw, (100, 40), title, 34)
        x = 126 + len(title) * 34
        draw.line((x, 27, x, 57), fill=LINE, width=2)
        self.text(draw, (x+22, 42), floors, 22, SOFT)
        self.text(draw, (1512, 41), f"Go2    /    Isaac Sim    /    {item['scene_id']}", 20, SOFT, "", "rm")
        draw.rounded_rectangle((1000, 612, 1512, 724), radius=10, fill=SLAB)
        for j, lab in enumerate(["通道宽度", "通道高度", "机身中心离地"]):
            if j:
                draw.line((1000+171*j, 631, 1000+171*j, 705), fill=LINE)
            self.text(draw, (1085+171*j, 639), lab, 18, SOFT, anchor="mm")
        draw.line((24, 743, 1512, 743), fill=LINE)
        self.text(draw, (24, 769), "楼层高度" if self.stairs else "机身中心离地", 17, SOFT)
        draw.line((327, 829, 1508, 829), fill=LINE)
        self._trace(draw, len(targets), (65, 88, 107))
        self.text(draw, (327, 844), "0 s", 13, DIM, "")
        self.text(draw, (1508, 844), f"{self.duration:.1f} s", 13, DIM, "", "rm")

    @lru_cache(maxsize=24)
    def _font(self, face, size):
        if face == "zh":
            return ImageFont.truetype(str(self.font), size)
        return ImageFont.truetype(f"DejaVuSans{face}.ttf", size)

    def text(self, draw, xy, text, size, color=INK, face="zh", anchor="lm"):
        draw.text(xy, text, font=self._font(face, size), fill=color, anchor=anchor)

    def _trace(self, draw, stop, color):
        for a, b in self.runs:
            if a + 1 < min(stop, b):
                draw.line(self.xy[a:min(stop, b)], fill=color, width=3)

    def compose(self, i, target, overview, front, phase):
        img = self.canvas.copy()
        img.paste(ImageOps.fit(Image.fromarray(overview), (960, 640)), (24, 84))
        img.paste(ImageOps.pad(Image.fromarray(front), (512, 512), color=BG), (1000, 84))
        d = ImageDraw.Draw(img)
        d.rounded_rectangle((41, 101, 41+len(phase)*19+40, 138), radius=7, fill=(12, 30, 40))
        d.ellipse((53, 116, 61, 124), fill=TEAL)
        self.text(d, (69, 118), phase, 19)
        d.rounded_rectangle((1014, 98, 1248, 134), radius=7, fill=(13, 30, 43))
        d.line((1028, 116, 1048, 116), fill=TEAL, width=3)
        self.text(d, (1057, 115), "训练通道", 17, TEAL)
        d.line((1141, 116, 1161, 116), fill=GOLD, width=3)
        d.line((1155, 110, 1161, 116, 1155, 122), fill=GOLD, width=3)
        self.text(d, (1168, 115), "实走方向", 17, GOLD)
        width = target["left_clearance_m"] + target["right_clearance_m"] if target["covered"] else None
        height = _cm(target.get("height_m"))
        if not target.get("height_mask"):
            height = "≥" + height if target.get("height_status") == "prior_lower_bound" else "—"
        for j, number in enumerate((_cm(width), height, _cm(self.root[i]))):
            self.text(d, (1106+171*j, 682), number, 28, (TEAL, GOLD, INK)[j], "-Bold", "rm")
            self.text(d, (1111+171*j, 685), "cm", 16, SOFT, "")
        value = self.signal[i]
        display = f"{value:.2f} m" if self.stairs else f"{value:.1f} cm"
        self.text(d, (24, 809), display if np.isfinite(value) else "—", 27, INK, "-Bold")
        t = round(10*self.times[i])
        self.text(d, (180, 809), f"{t//600:02d}:{t//10%60:02d}.{t%10}", 20, SOFT, "Mono")
        self._trace(d, i+1, TEAL)
        x, y = self.xy[i]
        d.line((x, 755, x, 829), fill=(51, 115, 117))
        if np.isfinite(y):
            d.ellipse((x-5, y-5, x+5, y+5), fill=TEAL, outline=INK, width=2)
        return img


def _images(args, item, folder, frames, states, nav, targets, raw):
    renderer = CorridorOverlay(nav, targets)
    panel = Panel(item, targets, args.font) if raw is not None else None
    tail = args.front_tail_s
    if tail is None:
        tail = 1.5 if item["task"] == "upstairs" else 0
    if args.preview:
        frames = [frames[j] for j in np.unique(np.rint(np.linspace(0, len(frames)-1, 9)).astype(int))]
    for frame in frames:
        i = frame["state_index"]
        rgb = _rgb(local_file(folder, frame["rgb"]))
        depth = np.load(local_file(folder, frame["depth"]), allow_pickle=False)
        front = renderer.render(rgb, depth, dict(frame, index=i))
        if panel is None:
            yield Image.fromarray(front)
            continue
        target = targets[i]
        phase = PHASES.get(states[i].get("posture_phase"))
        if not phase:
            phase = "楼梯段" if nav["segments"][target["segment_index"]]["kind"] == "stairs" else "平地行走"
        if i == len(states)-1:
            phase = "到达终点"
        if tail > 0 and panel.duration - frame["time_s"] <= tail:
            overview = rgb
            phase += " · 第一视角"
        else:
            overview = _rgb(local_file(args.overview_dir, raw[i]["overview"]))
        yield panel.compose(i, target, overview, front, phase)


def render(args):
    if args.output.exists():
        raise FileExistsError(args.output)
    data = _load(args)
    frames = data[2]
    images = _images(args, *data)
    if args.preview:
        args.output.mkdir(parents=True)
        for j, image in enumerate(images):
            image.save(args.output / f"{data[0]['task']}_{j}.jpg", quality=94)
        return
    if args.output.suffix.lower() != ".mp4":
        raise ValueError("Choose an .mp4 output file")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    times = [f["time_s"] for f in frames]
    fps = 1 / np.median(np.diff(times)) if len(times) > 1 else 10.
    first = next(images)
    width, height = first.size
    with TemporaryDirectory(dir=args.output.parent) as tmp:
        movie = Path(tmp) / "video.mp4"
        cmd = ["ffmpeg", "-nostdin", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
               "-s", f"{width}x{height}", "-r", f"{fps:.8f}", "-i", "pipe:0", "-an", "-c:v", "libx264",
               "-threads", "4", "-preset", "veryfast", "-crf", "17", "-pix_fmt", "yuv420p",
               "-movflags", "+faststart", str(movie)]
        with subprocess.Popen(cmd, stdin=subprocess.PIPE) as encoder:
            encoder.stdin.write(first.tobytes())
            for image in images:
                if image.size != first.size:
                    raise ValueError("Frame dimensions changed during recording")
                encoder.stdin.write(image.tobytes())
            encoder.stdin.close()
            if encoder.wait() != 0:
                raise RuntimeError("ffmpeg failed while encoding the corridor video")
        movie.rename(args.output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--episode-id", help="Exported episode ID from episodes.jsonl")
    parser.add_argument("--overview-dir", type=Path, help="Original episode directory with overview images and steps.jsonl")
    parser.add_argument("--font", type=Path, default=Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Medium.ttc"))
    parser.add_argument("--front-tail-s", type=float, help="Switch left view to the front camera at the end (upstairs 1.5s, otherwise 0)")
    parser.add_argument("--output", type=Path, required=True, help="New MP4 path, or a new directory for --preview")
    parser.add_argument("--preview", action="store_true", help="Write up to nine evenly spaced JPEGs")
    args = parser.parse_args()
    if args.front_tail_s is not None and (not np.isfinite(args.front_tail_s) or args.front_tail_s < 0):
        parser.error("--front-tail-s must be nonnegative")
    cv.setNumThreads(1)
    render(args)


if __name__ == "__main__":
    main()
