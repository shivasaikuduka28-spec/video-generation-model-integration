"""Helpers shared by the quote reels and the talking-photo reels."""
import datetime as dt
import json
import os
import subprocess
import sys
import time
from pathlib import Path

os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")  # read when cv2 loads: hides harmless warnings

ROOT = Path(__file__).resolve().parent
CONFIG = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
OUT = ROOT / "output"
W, H, FPS = 1080, 1920, 30
QUALITY = ["-preset", "medium"]  # final encodes; tests use a faster one


class Problem(Exception):
    """Something the user can fix. Shown as one plain message, without a traceback."""


def log(msg):
    print(f"[{dt.datetime.now():%H:%M:%S}] {msg}", flush=True)


def env(name):
    val = os.environ.get(name)
    if not val:
        raise Problem(f"Missing environment variable {name}. See README.md.")
    return val


def find_file(path, what):
    """The file at path. Forgives a wrong ending or capital letters, which are easy to mistype on a phone."""
    path = Path(path)
    if path.is_file():
        return path
    there = sorted(p for p in path.parent.glob("*") if p.is_file() and not p.name.startswith("."))
    alike = [p for p in there if p.stem.lower() == path.stem.lower()]
    if len(alike) != 1:
        raise Problem(f"{what} not found: {path.name}. The {path.parent.name} folder has: "
                      f"{', '.join(p.name for p in there) or 'nothing yet'}.")
    log(f"  there is no {path.name}, so I am using {alike[0].name}")
    return alike[0]


def poll(fn, what, every=5, timeout=900):
    """Call fn() until it returns a non-None value."""
    start = time.time()
    while time.time() - start < timeout:
        result = fn()
        if result is not None:
            return result
        time.sleep(every)
    raise TimeoutError(f"Timed out waiting for {what}")


def run_ffmpeg(args, cwd=None):
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", *map(str, args)], check=True, cwd=cwd)


def probe(path, entries, stream=None):
    cmd = ["ffprobe", "-v", "error", *(["-select_streams", stream] if stream else []),
           "-show_entries", entries, "-of", "csv=p=0", str(path)]
    out = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout.strip()
    return out.splitlines()[0].rstrip(",") if out else ""


def duration(path):
    return float(probe(path, "format=duration"))


def video_size(path):
    w, h = probe(path, "stream=width,height", "v:0").split(",")[:2]
    return int(w), int(h)


def font(kind="sans"):
    serif = kind == "serif"
    for p in [CONFIG["edit"].get("quote_font" if serif else "font", ""),
              "/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf" if serif else "",
              "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
              "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
              "C:/Windows/Fonts/arialbd.ttf"]:
        if p and Path(p).exists():
            return p.replace(":", r"\:")
    sys.exit("No font found: set edit.font in config.json")


def handle_filter():
    """Your Instagram name near the bottom. Skipped until you replace the example name."""
    handle = CONFIG["edit"].get("handle", "")
    if not handle or handle == "@yourhandle":
        return []
    return [f"drawtext=fontfile={font()}:text='{handle}':fontsize=30:fontcolor=white@0.55:"
            f"x=(w-tw)/2:y=h*0.92"]


def grade_filter(grade):
    """'dark' = crushed blacks, muted colour, vignette, film grain. Anything else = untouched."""
    if grade != "dark":
        return []
    return ["eq=contrast=1.18:brightness=-0.07:saturation=0.7:gamma=0.95",
            "vignette=angle=PI/3.2", "noise=alls=4:allf=t"]
