"""The free engine: a photo and a voice become a talking video on an ordinary computer.

Runs Ditto (Ant Group, Apache 2.0, https://github.com/antgroup/ditto-talkinghead), an open model built
like Microsoft's VASA-1: a diffusion model turns speech into lip and head motion, and a renderer applies
that motion to the photo. This is a compact rewrite of its photo pipeline that needs no graphics card.
"""
import os
import subprocess
import time

from common import ROOT, Problem, log  # before cv2, because it quietens it

import cv2
import numpy as np

import fal
import photo as photos

FOLDER = ROOT / "models" / "free_engine"
SOURCE = ("https://huggingface.co/digital-avatar/ditto-talkinghead/resolve/"
          "e4a2f60328ee7c32af585ac4b3cce299e4c8e254/ditto_onnx")
FILES = {  # official SHA-256 of each file; 2.3 GB together, downloaded once
    "hubert": "327a5b90c0bfb9df251c9af91d0bea5e6284dbb0a4d02814f1d3ace6b4c2b5aa",
    "lmdm_v0.4_hubert": "ea6664518746a1c2e13db496ffe97216da715742be83e069a02cc86873c6dcfc",
    "appearance_extractor": "9f5823888fc155209d69cf5b3ad69502c553eaa500d28f07fd39a340bc5b7eb6",
    "motion_extractor": "91bd0c05e9fa2cb4918d32cfe547db1d3f3fbbf79713ffbe207670f422e069a1",
    "landmark203": "babb139e95a783f0df5d296fc069badc4c7fcdacca0d202b21bcd409dfd2f556",
    "stitch_network": "d3629a08268f1125d60c194e6dbd495126424e8de1112f2fc368170660dde043",
    "warp_network_ori": "132e9cdbf0e208159d4fcea006272c3f24d7db9e5831e91e9b97fe16afcd40d5",
    "decoder": "94fca15fe5b67885edebfacbcadcac29e79238ac0d9ffbf0d688391cefb890be",
}
VERSION = b"1"  # change when the engine changes, so finished videos are made again
FPS = 25
SIZE = 512                             # the renderer always draws the head at 512x512
LIPS, EYES = [6, 12, 14, 17, 19, 20], [11, 13, 15, 16, 18]
LIVELY = 0.6                           # how much brows and cheeks join in, 0 to 1
ZOOM = 0.05                            # slow push-in over the whole clip, 0 to switch it off


# ------------------------------------------------------------------ the model

def _path(name):
    return fal.model_file(FOLDER / f"{name}.onnx", f"{SOURCE}/{name}.onnx", FILES[name], "the free engine")


def _exact(model):
    """Runs in full precision. Used wherever positions are calculated."""
    import onnxruntime as ort
    o = ort.SessionOptions()
    o.log_severity_level = 3
    s = ort.InferenceSession(model if isinstance(model, bytes) else str(model), o,
                             providers=["CPUExecutionProvider"])
    names = [i.name for i in s.get_inputs()]
    return lambda *a: s.run(None, dict(zip(names, a)))


def _fast(model):
    """Runs the heavy picture layers several times faster than the exact version."""
    os.environ["OPENVINO_TELEMETRY_OPTOUT"] = "1"  # no usage statistics to Intel
    import openvino as ov
    core = ov.Core()
    core.set_property({"CACHE_DIR": ""})
    m = core.read_model(model) if isinstance(model, bytes) else core.read_model(str(model))
    try:
        c = core.compile_model(m, "CPU", {"PERFORMANCE_HINT": "LATENCY"})
    except RuntimeError:  # its choice of number format can be wrong for older processors
        c = core.compile_model(m, "CPU", {"PERFORMANCE_HINT": "LATENCY", "INFERENCE_PRECISION_HINT": "f32"})

    def run(*a):
        r = c(list(a))
        return [r[o].copy() for o in c.outputs]
    return run


def _split_warper():
    """The warping network mixes heavy layers with exact position maths. Cut it so each part
    runs where it should: positions in full precision, heavy layers on the fast path."""
    import onnx
    from onnx.utils import Extractor
    d = "/dense_motion_network/"
    ex = Extractor(onnx.load(str(_path("warp_network_ori"))))
    maps, moves = d + "Reshape_10_output_0", d + "Transpose_output_0"
    mask, shade, feat = d + "Softmax_output_0", d + "Sigmoid_output_0", "/Reshape_output_0"

    def cut(inputs, outputs):
        return ex.extract_model(inputs, outputs).SerializeToString()
    prepare = _exact(cut(["feature_3d", "kp_source", "kp_driving"], [maps, moves]))
    think = _fast(cut([maps], [mask, shade]))
    move = _exact(cut(["feature_3d", moves, mask], [feat]))
    finish = _fast(cut([feat, shade], ["out"]))

    def warp(f3d, kp_s, kp_d):
        a, b = prepare(f3d, kp_s, kp_d)
        m, s = think(a)
        return finish(move(f3d, b, m)[0], s)[0]
    return warp


# ------------------------------------------------------------- reading a photo

def _degrees(p):
    """The model stores angles as 66 bins of 3 degrees."""
    if p.ndim > 1 and p.shape[1] == 66:
        e = np.exp(p - p.max(1, keepdims=True))
        return (e / e.sum(1, keepdims=True) * np.arange(66, dtype=np.float32)).sum(1) * 3 - 97.5
    return p


def _points(info):
    """The 21 control points of the face, after pose, expression and position."""
    x, y, z = (float(_degrees(info[k])[0]) * np.pi / 180 for k in ("pitch", "yaw", "roll"))
    rx = np.array([[1, 0, 0], [0, np.cos(x), -np.sin(x)], [0, np.sin(x), np.cos(x)]])
    ry = np.array([[np.cos(y), 0, np.sin(y)], [0, 1, 0], [-np.sin(y), 0, np.cos(y)]])
    rz = np.array([[np.cos(z), -np.sin(z), 0], [np.sin(z), np.cos(z), 0], [0, 0, 1]])
    kp = info["kp"].reshape(21, 3) @ (rz @ ry @ rx).T + info["exp"].reshape(21, 3)
    kp = kp * info["scale"].reshape(1, 1)
    kp[:, :2] += info["t"].reshape(1, 3)[:, :2]
    return kp[None].astype(np.float32)


def _crop(rgb, pts, eyes, mouth, out, scale, up):
    """Square, upright cut-out around the points. Returns it with the matrix back to the photo."""
    down = mouth - eyes
    down = down / max(np.linalg.norm(down), 1e-3)
    axes = np.array([[down[1], -down[0]], down])
    middle = pts.mean(0)
    rel = (pts - middle) @ axes.T
    lo, hi = rel.min(0), rel.max(0)
    size = (hi - lo).max() * scale
    centre = middle + (lo + hi) / 2 @ axes + down * (-up * size)
    s = out / size
    m = np.hstack([s * axes, (out / 2 - s * axes @ centre)[:, None]])
    src, k = rgb, 1.0
    if s < 0.7:  # shrink first, so fine detail does not turn into noise
        k = s * 1.2
        src = cv2.resize(rgb, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
    half = m[:, :2] @ np.full((2, 1), 0.5 / k - 0.5)  # pixel centres move when a picture is resized
    crop = cv2.warpAffine(src, np.hstack([m[:, :2] / k, m[:, 2:] + half]), (out, out), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_REPLICATE)
    return crop, np.linalg.inv(np.vstack([m, [0, 0, 1]]))[:2]


def _nchw(rgb):
    return (rgb.astype(np.float32) / 255).transpose(2, 0, 1)[None]


def read_photo(rgb, at=None):
    """Finds the face (the one nearest to `at`, if given) and turns it into the model's own description."""
    from PIL import Image
    faces = [f for f in photos.find_faces(Image.fromarray(rgb)) if f["score"] >= photos.SURE]
    if not faces:
        raise Problem("The free engine needs a clear human face, and none was found in this photo. "
                      "For pets, cartoons and statues, choose the budget quality.")
    if at:
        f = min(faces, key=lambda f: np.hypot(f["x"] + f["w"] / 2 - at[0], f["y"] + f["h"] / 2 - at[1]))
    else:
        f = photos.choose_face(faces, "main", rgb.shape[1])
    box = np.array([[f["x"], f["y"]], [f["x"] + f["w"], f["y"] + f["h"]]])
    turn = np.radians(f["tilt"])
    eyes, mouth = box.mean(0), box.mean(0) + [np.sin(turn), np.cos(turn)]
    marks = _exact(_path("landmark203"))
    pts, scale, up = box, 1.35, 0.0
    for _ in range(3):  # each pass cuts a tighter, straighter picture and so finds better points
        crop, back = _crop(rgb, pts, eyes, mouth, 224, scale, up)
        pts = marks(_nchw(crop))[0].reshape(-1, 2) * 224 @ back[:, :2].T + back[:, 2]
        eyes = (pts[[0, 6, 12, 18]].mean(0) + pts[[24, 30, 36, 42]].mean(0)) / 2
        mouth = (pts[48] + pts[66]) / 2
        scale, up = 1.5, 0.1
    crop, back = _crop(rgb, pts, eyes, mouth, SIZE, 2.3, 0.125)
    small = _nchw(cv2.resize(crop, (256, 256), interpolation=cv2.INTER_AREA))
    keys = ("pitch", "yaw", "roll", "t", "exp", "scale", "kp")
    info = {k: v.reshape(1, -1) for k, v in zip(keys, _exact(_path("motion_extractor"))(small))}
    mouth_open = np.linalg.norm(pts[90] - pts[102]) / max(np.linalg.norm(pts[48] - pts[66]), 1)
    return {"info": info, "look": _exact(_path("appearance_extractor"))(small)[0], "back": back,
            "eyes": eyes, "chin": pts.max(0)[1], "width": np.ptp(pts[:, 0]),
            "mouth_open": float(mouth_open)}


# ------------------------------------------------------------ voice to motion

def _listen(pcm):
    """25 sound descriptions per second of speech (16 kHz)."""
    hubert = _fast(_path("hubert"))
    n = int(np.ceil(len(pcm) / 640))
    pad = np.concatenate([np.zeros(6480 - 7 * 640), pcm, np.zeros(6480)]).astype(np.float32)
    out = []
    for i in range(0, n, 5):
        r = hubert(pad[i * 640:i * 640 + 6480][None])[0]
        out.append(r.reshape(-1, 1024)[-14:-4].reshape(5, 2, 1024).mean(1))
    return np.concatenate(out)[:n]


def _imagine(sound, style, rng, steps):
    """The diffusion model: from noise to head pose, position and expression for every frame."""
    net = _exact(_path("lmdm_v0.4_hubert"))
    n, clip, overlap = len(sound), 80, 10
    cond = np.concatenate([sound, style["emo"][np.arange(n) % len(style["emo"])],
                           np.tile(np.concatenate([style["eye_open"], style["eye_ball"], style["kp"]]), (n, 1))],
                          1).astype(np.float32)
    t = (np.arange(1001) / 1000 + 8e-3) / 1.008 * np.pi / 2
    alphas = np.cumprod(1 - np.clip(1 - np.cos(t[1:]) ** 2 / np.cos(t[:-1]) ** 2, 0, 0.999))
    times = np.linspace(-1, 999, steps + 1).astype(int)[::-1]
    noise = rng.standard_normal((steps, 1, clip, 265), dtype=np.float32)

    start = np.concatenate([style["scale"] - 1, style["pitch"], style["yaw"], style["roll"], style["t"],
                            style["exp"]]).astype(np.float32)[None]
    before, motion = start.copy(), None
    fade = (np.arange(overlap, dtype=np.float32) / overlap)[None, :, None]
    for at in range(0, n, clip - overlap):
        c = cond[at:at + clip]
        c = np.concatenate([c, np.tile(c[-1:], (clip - len(c), 1))])[None]
        x = rng.standard_normal((1, clip, 265), dtype=np.float32)
        for k, (now, then) in enumerate(zip(times[:-1], times[1:])):
            eps, x0 = net(x, before, c, np.array([now], dtype=np.int64))
            if then < 0:
                x = x0
                break
            a, b = alphas[now], alphas[then]
            sigma = np.sqrt((1 - a / b) * (1 - b) / (1 - a))
            x = (x0 * np.sqrt(b) + np.sqrt(1 - b - sigma ** 2) * eps + sigma * noise[k]).astype(np.float32)
        if motion is None:
            motion = x
        else:  # blend the overlap with the previous stretch
            motion[:, -overlap:] = motion[:, -overlap:] * (1 - fade) + x[:, :overlap] * fade
            motion = np.concatenate([motion, x[:, overlap:]], 1)
        # The next stretch continues from this pose, with a fresh expression.
        before = start.copy()
        before[:, :202] = motion[:, -overlap - 1, :202]
    motion = motion[0, :n]
    pose = np.pad(motion[:, :202], ((2, 2), (0, 0)), mode="edge")
    motion[:, :202] = np.mean([pose[i:len(pose) - 4 + i] for i in range(5)], 0)  # steady the head
    return np.clip(motion, style["low"], style["high"])


def _blinks(n, length, rng):
    """Which blink frame to show at each moment: one blink every 2.5 to 4 seconds."""
    idx, i = np.zeros(n, dtype=int), int(rng.integers(35, 80))
    while i < n - length - 5:
        idx[i:i + length] = np.arange(length)
        i += length + int(rng.integers(60, 100))
    return idx


def _directions(face, motion, style, rng):
    """Applies the motion to this particular face. Yields the control points of each frame."""
    info = face["info"]
    size = float(style["scale"][0] / info["scale"][0, 0])
    first, still = motion[0], _points(info)
    stitch = _exact(_path("stitch_network"))
    part = {"pitch": slice(1, 67), "yaw": slice(67, 133), "roll": slice(133, 199), "t": slice(199, 202),
            "exp": slice(202, 265)}

    def only(points):
        a = np.zeros((21, 3), np.float32)
        a[points] = 1
        return a.reshape(1, -1)
    lips, eye = only(LIPS), only(EYES)
    drive = lips + (1 - lips - eye) * LIVELY  # lips follow the voice fully, brows and cheeks partly
    # A smile or open mouth in the photo would never close while talking, so talking starts from rest.
    rest = np.clip((face["mouth_open"] - 0.03) / 0.10, 0, 1) * lips
    base = info["exp"] * (1 - rest) + style["exp"][None] * rest
    yaw0, pitch0 = _degrees(info["yaw"])[0], _degrees(info["pitch"])[0]
    blink = _blinks(len(motion), len(style["blink"]), rng)
    for i, m in enumerate(motion):
        d = {k: info[k] + (m[s] - first[s])[None] * (1 if k == "t" else size) for k, s in part.items()}
        ease = min(i / 6, 1)  # the first quarter second glides from the photo to the resting mouth
        d["exp"] = (info["exp"] * (1 - ease) + base * ease + (d["exp"] - info["exp"]) * drive
                    + style["blink"][blink[i]][None] * eye)
        d["pitch"] = _degrees(d["pitch"]) + 2 * ease
        # Eyes hold the viewer's gaze while the head moves.
        dx, dy = (_degrees(d["yaw"])[0] - yaw0) * 0.26, (d["pitch"][0] - pitch0) * 0.28
        d["exp"][0, 33] += dx * (0.0007 if dx > 0 else 0.001)
        d["exp"][0, 45] += dx * (0.001 if dx > 0 else 0.0007)
        d["exp"][0, [34, 46]] -= dy * 0.001
        yield still, stitch(still, _points({**d, "scale": info["scale"], "kp": info["kp"]}))[0]


# -------------------------------------------------------------------- picture

def _soft_edge(size=SIZE, border=0.05):
    """1 in the middle, fading to 0 at the rim, so the moving head melts into the photo."""
    ramp = np.clip(np.minimum(np.arange(size), np.arange(size)[::-1]) / (size * border), 0, 1)
    return np.minimum.outer(ramp, ramp).astype(np.float32)


def _grey(rgb):
    return cv2.cvtColor(rgb.astype(np.uint8), cv2.COLOR_RGB2GRAY)


class _Detail:
    """Puts the photo's real skin and hair back onto the drawn head.

    The model draws at 512x512, which looks airbrushed next to a sharp photo. What is missing is measured
    once on the still face, then carried along by following how the face moves. Anything new in the
    picture, such as the inside of the mouth, is left as the model drew it."""

    def __init__(self, rgb, back, still):
        q = min(max(np.linalg.norm(back[:, 0]), 1.0), 2.5)  # photo pixels per drawn pixel
        self.size = int(round(SIZE * q))
        q = self.size / SIZE
        shift = back[:, :2] @ np.full(2, 0.5 / q - 0.5) + back[:, 2]
        self.place = np.hstack([back[:, :2] / q, shift[:, None]])  # from this picture to the photo
        real = cv2.warpAffine(rgb.astype(np.float32), self.place, (self.size, self.size),
                              flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
        missing = real - self._big(still)
        self.missing = missing - cv2.GaussianBlur(missing, (0, 0), 6 * q)
        self.q, self.still, self.still_grey = q, still, _grey(still)
        self.follow = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
        self.y, self.x = np.mgrid[0:SIZE, 0:SIZE].astype(np.float32)
        self.big_y, self.big_x = np.mgrid[0:self.size, 0:self.size].astype(np.float32)

    def _big(self, a):
        return cv2.resize(a, (self.size, self.size), interpolation=cv2.INTER_CUBIC)

    def __call__(self, head):
        flow = self.follow.calc(_grey(head), self.still_grey, None)
        seen = cv2.remap(self.still, self.x + flow[..., 0], self.y + flow[..., 1], cv2.INTER_LINEAR)
        gap = (seen - head).mean(2)
        light = cv2.GaussianBlur(gap, (0, 0), 8)  # a change of light is fine, a change of content is not
        wrong = cv2.GaussianBlur(np.abs(gap - light), (0, 0), 2.5) + 0.35 * np.abs(light)
        trust = cv2.GaussianBlur(np.exp(-(wrong / 6) ** 2), (0, 0), 2)
        flow = self._big(flow) * self.q
        fine = cv2.remap(self.missing, self.big_x + flow[..., 0], self.big_y + flow[..., 1], cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_REPLICATE)
        return self._big(head) + fine * self._big(trust)[..., None]


class _Alive:
    """A still photo gives itself away below the neck. This adds breathing, shoulders that follow the
    head a little, and a slow push-in with a hint of handheld camera."""

    def __init__(self, w, h, face, n, rng):
        self.y, self.x = np.mgrid[0:h, 0:w].astype(np.float32)
        fw = face["width"]
        down = np.clip((self.y - face["chin"] - 0.15 * fw) / (0.9 * fw), 0, 1)
        side = np.clip(1.6 - np.abs(self.x - face["eyes"][0]) / (1.6 * fw), 0, 1)
        body = down * side
        self.body = cv2.GaussianBlur(body * body * (3 - 2 * body), (0, 0), max(fw * 0.06, 1))
        t = np.arange(n) / FPS

        def drift(size):  # slow and smooth, never repeating visibly
            return sum(size * a * np.sin(2 * np.pi * t / p + rng.uniform(0, 2 * np.pi))
                       for p, a in ((9.7, 0.6), (5.9, 0.3), (3.1, 0.1)))
        go = t / max(t[-1], 1)
        self.zoom = 1.014 + ZOOM * go * go * (3 - 2 * go)
        self.dx, self.dy, self.turn = drift(w * 0.0035), drift(w * 0.003), drift(0.0018)
        self.breath = 0.011 * fw * (0.5 - 0.5 * np.cos(2 * np.pi * t / 3.9 + rng.uniform(0, 6)))
        self.centre, self.lean = face["eyes"], np.zeros(2)

    def __call__(self, frame, i, head_shift):
        self.lean = self.lean * 0.85 + 0.15 * 0.3 * np.asarray(head_shift)
        c, s = np.cos(self.turn[i]) / self.zoom[i], np.sin(self.turn[i]) / self.zoom[i]
        cx, cy = self.centre
        x, y = self.x - cx, self.y - cy
        mx = c * x - s * y + cx + self.dx[i] - self.lean[0] * self.body
        my = s * x + c * y + cy + self.dy[i] - (self.lean[1] - self.breath[i]) * self.body
        return cv2.remap(frame, mx.astype(np.float32), my.astype(np.float32), cv2.INTER_CUBIC,
                         borderMode=cv2.BORDER_REFLECT)


def talk(photo, voice, dest, at=None, seed=7, steps=50):
    """photo + voice (any audio file) -> a silent talking video, 25 frames per second."""
    rgb = cv2.cvtColor(cv2.imread(str(photo)), cv2.COLOR_BGR2RGB)
    rgb = rgb[:rgb.shape[0] // 2 * 2, :rgb.shape[1] // 2 * 2]
    h, w = rgb.shape[:2]
    pcm = np.frombuffer(subprocess.run(["ffmpeg", "-loglevel", "error", "-i", str(voice), "-ac", "1", "-ar",
                                        "16000", "-f", "f32le", "-"], capture_output=True, check=True).stdout,
                        dtype=np.float32)
    with np.load(ROOT / "models" / "free_engine_style.npz") as z:
        style = dict(z)
    rng = np.random.default_rng(seed)
    face = read_photo(rgb, at)
    motion = _imagine(_listen(pcm), style, rng, steps)
    warp, decode = _split_warper(), _fast(_path("decoder"))

    def draw(still, moved):
        return decode(warp(face["look"], still, moved))[0][0].transpose(1, 2, 0).clip(0, 1) * 255
    still = _points(face["info"])
    detail = _Detail(rgb, face["back"], draw(still, still))

    # Only the area around the head is redrawn, so only that area is blended.
    n, place, side = len(motion), detail.place, detail.size
    corners = np.array([[0, 0], [side, 0], [side, side], [0, side]]) @ place[:, :2].T + place[:, 2]
    x0, y0 = np.clip(np.floor(corners.min(0)).astype(int), 0, [w - 1, h - 1])
    x1, y1 = np.clip(np.ceil(corners.max(0)).astype(int), 1, [w, h])
    place = np.hstack([place[:, :2], (place[:, 2] - [x0, y0])[:, None]])
    area = (int(x1 - x0), int(y1 - y0))
    mask = cv2.warpAffine(_soft_edge(side), place, area, flags=cv2.INTER_LINEAR)[:, :, None]
    under = rgb[y0:y1, x0:x1].astype(np.float32) * (1 - mask)
    alive = _Alive(w, h, face, n, rng)

    out = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s",
                            f"{w}x{h}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "veryfast",
                            "-crf", "14", "-pix_fmt", "yuv420p", str(dest)], stdin=subprocess.PIPE)
    frame, began = rgb.copy(), time.time()
    for i, (_, moved) in enumerate(_directions(face, motion, style, rng)):
        head = cv2.warpAffine(detail(draw(still, moved)), place, area, flags=cv2.INTER_LINEAR)
        frame[y0:y1, x0:x1] = (under + head * mask).clip(0, 255).astype(np.uint8)
        shift = face["back"][:, :2] @ (moved - still)[0, :, :2].mean(0) * SIZE / 2
        out.stdin.write(alive(frame, i, shift).tobytes())
        if i == 10:
            log(f"  drawing {n} frames, about {(time.time() - began) / 10 * n / 60:.0f} min")
    out.stdin.close()
    if out.wait():
        raise RuntimeError("ffmpeg could not write the talking video")
    return dest
