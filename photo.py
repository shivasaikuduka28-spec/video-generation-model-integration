"""Turn any gallery picture into a good starting frame for a talking video.

Handles iPhone HEIC, WebP/AVIF/PNG/GIF, sideways photos, transparency, black-and-white, huge and
tiny files, group shots, landscape shots, and pictures without a human face (pets, drawings).
"""
from common import H, ROOT, W, Problem  # before cv2, because it quietens it

import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

try:  # iPhone photos
    import pillow_heif
    pillow_heif.register_heif_opener()
except ImportError:
    pass

Image.MAX_IMAGE_PIXELS = 300_000_000  # allow 200-megapixel phone cameras
MAX_SIDE = 4096                       # working size; more detail than any engine uses
FRAMES = [9 / 16, 2 / 3, 3 / 4, 4 / 5, 1.0]  # allowed shapes, best first
SURE = 0.8                            # human faces score 0.9+; pets and objects mostly less


def load(path):
    """Open any picture as upright, solid RGB."""
    try:
        im = Image.open(path)
        im.draft("RGB", (MAX_SIDE, MAX_SIDE))  # decode huge JPEGs small, to save memory
        im = ImageOps.exif_transpose(im)
        if im.mode in ("RGBA", "LA", "PA") or "transparency" in im.info:
            rgba = im.convert("RGBA")
            im = Image.new("RGB", rgba.size, (28, 28, 30))
            im.paste(rgba, mask=rgba.getchannel("A"))
        elif im.mode.startswith(("I", "F")):  # 16-bit scans
            a = np.asarray(im, dtype=np.float32)
            a = (a - a.min()) / max(a.max() - a.min(), 1) * 255
            im = Image.fromarray(a.astype(np.uint8)).convert("RGB")
        else:
            im = im.convert("RGB")
    except FileNotFoundError:
        raise Problem(f"Photo not found: {path}. Put it in the photos folder and check the name.")
    except (UnidentifiedImageError, OSError) as e:
        raise Problem(f"Could not open {path} as a picture ({e}). Try sending it as JPG or PNG.")
    if min(im.size) < 64:
        raise Problem(f"{path} is only {im.width}x{im.height} pixels. Use the original photo.")
    im.thumbnail((MAX_SIDE, MAX_SIDE), Image.LANCZOS)
    return im


# --------------------------------------------------------------------- faces

def _overlap(a, b):
    """Shared area as a fraction of the smaller box."""
    ix = min(a["x"] + a["w"], b["x"] + b["w"]) - max(a["x"], b["x"])
    iy = min(a["y"] + a["h"], b["y"] + b["h"]) - max(a["y"], b["y"])
    return max(ix, 0) * max(iy, 0) / min(a["w"] * a["h"], b["w"] * b["h"])


def find_faces(im):
    """Every face, biggest first. Searches at three sizes to catch tiny and frame-filling faces."""
    bgr = np.asarray(im)[:, :, ::-1]
    h, w = bgr.shape[:2]
    det = cv2.FaceDetectorYN.create(str(ROOT / "models/face_yunet.onnx"), "", (320, 320), 0.6, 0.3, 200)
    found = []
    for side in (320, 640, 1280):
        s = side / max(h, w)
        if s > (4 if side == 320 else 2.5):  # do not blow small pictures up for nothing
            continue
        small = cv2.resize(bgr, None, fx=s, fy=s,
                           interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
        det.setInputSize((small.shape[1], small.shape[0]))
        _, rows = det.detect(small)
        for r in rows if rows is not None else []:
            x, y, fw, fh = (float(v) / s for v in r[:4])
            pts = (r[4:14].reshape(5, 2) / s).astype(float)
            eye_a, eye_b, nose, m1, m2 = pts
            eyes, mouth = (eye_a + eye_b) / 2, (m1 + m2) / 2
            down = mouth - eyes  # points down on an upright face
            found.append({
                "x": x, "y": y, "w": fw, "h": fh, "score": float(r[14]),
                "tilt": float(np.degrees(np.arctan2(down[0], down[1]))),
                # Eye spacing shrinks as a head turns: about 0.45 facing you, under 0.2 in profile.
                "front": float(np.linalg.norm(eye_a - eye_b) / max(fw, 1)),
            })
    found.sort(key=lambda f: -f["score"])
    keep = []
    for f in found:
        if all(_overlap(f, k) < 0.4 for k in keep):
            keep.append(f)
    if keep:
        biggest = max(f["w"] * f["h"] for f in keep)
        keep = [f for f in keep if f["w"] * f["h"] > 0.02 * biggest]
    return sorted(keep, key=lambda f: -f["w"] * f["h"])


def upright(im):
    """Some apps strip the rotation tag. If the face is sideways, turn the picture."""
    faces = find_faces(im)
    def upright_score(fs):
        return max((f["score"] for f in fs if abs(f["tilt"]) < 45), default=0)

    best = (upright_score(faces), im, faces, 0)
    if best[0] < 0.93:  # a normal upright face scores higher than this
        for deg in (90, 270, 180):
            turned = im.rotate(deg, expand=True)
            tf = find_faces(turned)
            score = upright_score(tf)
            if score > max(best[0] + 0.02, 0.9):  # only turn when it is clearly a person
                best = (score, turned, tf, deg)
    return best[1], [f for f in best[2] if f["score"] >= SURE], best[3]


def choose_face(faces, which, width):
    """which: 'main' (default), 'left', 'right', or a number counted from the left."""
    across = sorted(faces, key=lambda f: f["x"])
    if which in (None, "", "main"):  # big and central wins
        return max(faces, key=lambda f: f["w"] * f["h"]
                   * (1.3 - abs((f["x"] + f["w"] / 2) / width - 0.5)))
    if which == "left":
        return across[0]
    if which == "right":
        return across[-1]
    try:
        return across[int(which) - 1]
    except (ValueError, IndexError):
        raise Problem(f"face must be main, left, right or 1-{len(faces)}, not {which!r}.")


# --------------------------------------------------------------------- frame

def plan_frame(iw, ih, f, others):
    """Pick the crop: head and shoulders, 9:16 if it fits, never cutting into the head."""
    cx, cy = f["x"] + f["w"] / 2, f["y"] + f["h"] / 2
    head = (max(cx - 0.81 * f["w"], 0), max(f["y"] - 0.55 * f["h"], 0),
            min(cx + 0.81 * f["w"], iw), min(f["y"] + 1.35 * f["h"], ih))
    need_w, need_h = head[2] - head[0], head[3] - head[1]

    # Keep neighbours out of shot when there is room between the faces.
    lo = max([o["x"] + o["w"] for o in others if o["x"] + o["w"] / 2 < cx], default=0)
    hi = min([o["x"] for o in others if o["x"] + o["w"] / 2 > cx], default=iw)
    lo, hi = max(min(lo, head[0]), 0), min(max(hi, head[2]), iw)
    room = hi - lo if others else iw

    ideal = max(f["h"] / 0.30, min(ih, 640))  # face about 30% of the height, but stay sharp
    for ar in FRAMES:
        for width_limit in ([room, iw] if others else [iw]):
            ch = min(ih, max(ideal, need_h, need_w / ar))
            cw = ch * ar
            if cw > width_limit:
                cw, ch = width_limit, width_limit / ar
            if cw >= need_w * 0.98 and ch >= need_h * 0.98:
                left, right = (lo, hi) if width_limit < iw else (0, iw)
                x = min(max(cx - cw / 2, left), right - cw)
                y = min(max(cy - 0.40 * ch, 0), ih - ch)
                y = min(y, head[1])  # keep the hair in
                return x, max(y, 0), cw, ch
    return 0, 0, iw, ih  # face fills the picture: use all of it


def _centre_frame(iw, ih):
    """No face: keep as much of the picture as the nearest allowed shape permits."""
    ar = min(FRAMES, key=lambda a: abs(np.log((iw / ih) / a)))
    cw, ch = (ih * ar, ih) if iw / ih > ar else (iw, iw / ar)
    return (iw - cw) / 2, (ih - ch) / 2, cw, ch


def prepare(path, dest, which=None):
    """Write the ready-to-animate frame to dest. Returns facts and plain-language warnings."""
    im = load(path)
    size = im.size
    im, faces, turned = upright(im)
    info = {"original": size, "faces": len(faces), "turned": turned, "warnings": []}
    warn = info["warnings"].append

    if faces:
        f = choose_face(faces, which, im.width)
        x, y, cw, ch = plan_frame(im.width, im.height, f, [o for o in faces if o is not f])
        inside = [o for o in faces if o is not f
                  and x < o["x"] + o["w"] / 2 < x + cw and y < o["y"] + o["h"] / 2 < y + ch]
        if len(faces) > 1:
            warn(f"{len(faces)} faces found; using the one at {'left' if f['x'] + f['w']/2 < im.width/2 else 'right'}"
                 " of centre. Set face to left, right or a number to change it."
                 if which in (None, "", "main") else f"{len(faces)} faces found; using '{which}'.")
        if inside:
            warn("Another face is still in the frame and may move too. A solo photo works better.")
        if f["w"] < 110:
            warn(f"The face is only {f['w']:.0f} pixels wide, so the video will look soft. "
                 "Use the original photo or a closer one.")
        if f["front"] < 0.3:
            warn("The head is turned to the side. Photos facing the camera look far more real.")
        patch = np.asarray(im.crop([int(v) for v in (f["x"], f["y"], f["x"] + f["w"], f["y"] + f["h"])]).convert("L"))
        small = cv2.resize(patch, (160, 160), interpolation=cv2.INTER_AREA).astype(np.float32)
        # Edge energy relative to contrast, so a dark photo is not mistaken for a blurry one.
        sharp = float(cv2.Laplacian(small, cv2.CV_32F).var() / max(small.var(), 1) * 2000)
        light = float(patch.mean())
        info.update(face_px=round(f["w"]), score=round(f["score"], 2), front=round(f["front"], 2),
                    sharp=round(sharp), light=round(light))
        if sharp < 32:
            warn("The face is blurry. A sharper photo will look much more real.")
        im = im.crop([round(v) for v in (x, y, x + cw, y + ch)])
        if light < 60:  # lift very dark faces so the engine can see them
            g = min(np.log(max(light, 8) / 255) / np.log(95 / 255), 2.4)
            im = im.point([round(255 * (i / 255) ** (1 / g)) for i in range(256)] * 3)
            warn("The photo is very dark, so it was brightened a little.")
    else:
        x, y, cw, ch = _centre_frame(im.width, im.height)
        im = im.crop([round(v) for v in (x, y, x + cw, y + ch)])
        warn("No face found. Pets, statues and drawings can still work; "
             "if this is a person, use a photo where the face is clear.")

    ar = im.width / im.height
    out_w, out_h = (W, H) if abs(ar - W / H) < 0.02 else (W, round(W / ar / 2) * 2)
    im = im.resize((out_w, out_h), Image.LANCZOS)
    im.save(dest, quality=94, subsampling=0)
    info.update(frame=(out_w, out_h), full_bleed=(out_w, out_h) == (W, H), has_face=bool(faces))
    if faces:  # where the chosen face ended up
        info["face_at"] = ((f["x"] + f["w"] / 2 - x) * out_w / cw, (f["y"] + f["h"] / 2 - y) * out_h / ch)
    return info
