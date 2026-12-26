#!/usr/bin/env python3
"""Reels bot: makes reels from a simple queue and posts them to Instagram.

Two kinds of reel: quote reels (AI scenes + text) and talking photos (a picture that speaks).

Commands:
  python reelbot.py run            Make and post the next pending reel in queue.json
  python reelbot.py run --dry-run  Same, but free: stand-in visuals and no posting
  python reelbot.py make ID        Only build the video for one queue item (no posting)
  python reelbot.py check PHOTO    See how a photo will be framed, and whether it suits talking
  python reelbot.py talk --photo photos/me.jpg --photo-of me --script "What to say"
                                   Make one talking reel now (add --dry-run or --post).
                                   --engine free, budget, best or omnihuman
  python reelbot.py whoami         Check your Instagram token works
  python reelbot.py refresh-token  Get a fresh 60-day Instagram token (prints it)

Secrets come from environment variables, never from files:
  FAL_KEY            fal.ai API key (video generation)
  IG_ACCESS_TOKEN    Instagram User access token (Instagram API with Instagram Login)
"""
import argparse
import datetime as dt
import hashlib
import json
import os
import sys
import textwrap

import requests

import common
import fal
from common import (CONFIG, FPS, H, OUT, ROOT, W, Problem, duration, env, font, grade_filter,
                    handle_filter, log, poll, run_ffmpeg)

QUEUE_PATH = ROOT / "queue.json"
IG = "https://graph.instagram.com"


# ---------------------------------------------------------------- generation

def generate_clip_fal(prompt, dest):
    """Generate one clip on fal.ai and download it."""
    cfg = CONFIG["video"]
    result = fal.run(cfg["fal_model"], {"prompt": prompt, **cfg.get("model_args", {})})
    url = (result.get("video") or {}).get("url")
    if not url:
        raise Problem(f"fal returned no video: {str(result)[:200]}")
    fal.download(url, dest)


def generate_clip_placeholder(prompt, dest, seconds=5):
    """Free stand-in clip for --dry-run: moving test pattern + the prompt."""
    txt = dest.with_suffix(".txt")
    txt.write_text("\n".join(textwrap.wrap(prompt, 28)))
    run_ffmpeg([
        "-f", "lavfi", "-i", f"gradients=s={W}x{H}:r={FPS}:d={seconds}:c0=0x050505:"
                              "c1=0x3a2c14:c2=0x101418:speed=0.02",
        "-vf", f"drawtext=fontfile={font()}:textfile={txt}:fontsize=34:fontcolor=gray@0.7:"
               "x=(w-tw)/2:y=h*0.88",
        "-pix_fmt", "yuv420p", str(dest)])


# ------------------------------------------------------------------- editing

def edit_reel(clips, item, dest, workdir):
    """Join clips, fit to 9:16, add hook text and music, encode for Instagram."""
    ecfg = CONFIG["edit"]
    max_s = ecfg.get("max_seconds", 60)

    # 1. Normalise every clip to 1080x1920 @30fps (crop to fill, no black bars).
    norm = []
    for i, c in enumerate(clips):
        n = workdir / f"norm_{i}.mp4"
        run_ffmpeg(["-i", str(c), "-an", "-vf",
                    f"scale={W}:{H}:force_original_aspect_ratio=increase,crop={W}:{H},"
                    f"fps={FPS},setsar=1", "-c:v", "libx264", "-preset", "veryfast",
                    "-crf", "18", "-pix_fmt", "yuv420p", str(n)])
        norm.append(n)

    # 2. Join them.
    lst = workdir / "list.txt"
    lst.write_text("".join(f"file '{p.name}'\n" for p in norm))
    joined = workdir / "joined.mp4"
    run_ffmpeg(["-f", "concat", "-safe", "0", "-i", str(lst), "-c", "copy", str(joined)])
    total = min(duration(joined), max_s)

    # 3a. Colour grade.
    vf = grade_filter(item.get("grade") or ecfg.get("grade"))

    # 3b. Quote lines: each fades in, holds, fades out; they share the reel's length.
    lines = item.get("quote") or []
    if lines:
        start = ecfg.get("quote_start", 0.4)
        seg = (total - start) / len(lines)
        for i, line in enumerate(lines):
            a, b = start + i * seg, start + (i + 1) * seg - 0.15
            f = workdir / f"quote_{i}.txt"
            f.write_text("\n".join(textwrap.wrap(line, ecfg.get("quote_wrap", 20))))
            alpha = f"if(lt(t,{a}+0.5),(t-{a})/0.5,if(gt(t,{b}-0.35),({b}-t)/0.35,1))"
            vf.append(
                f"drawtext=fontfile={font('serif')}:textfile={f}:fontsize={ecfg.get('quote_size', 78)}:"
                f"fontcolor=white:shadowcolor=black@0.8:shadowx=0:shadowy=4:line_spacing=18:text_align=C:"
                f"x=(w-tw)/2:y=(h-th)/2:alpha='{alpha}':enable='between(t,{a},{b})'")
        author = item.get("author")
        if author:
            af = workdir / "author.txt"
            af.write_text(f"- {author.upper()}")
            a = start + (len(lines) - 1) * seg + 0.6
            vf.append(
                f"drawtext=fontfile={font()}:textfile={af}:fontsize=38:fontcolor=0xC9A961:"
                f"x=(w-tw)/2:y=h*0.66:enable='gte(t,{a})'")

    vf += handle_filter()

    # 3c. Hook text on screen for the first few seconds.
    hook = item.get("hook_text")
    if hook:
        hook_file = workdir / "hook.txt"
        hook_file.write_text("\n".join(textwrap.wrap(hook, ecfg.get("wrap_chars", 22))))
        vf.append(
            f"drawtext=fontfile={font()}:textfile={hook_file}:fontsize={ecfg.get('font_size', 72)}:"
            f"fontcolor=white:borderw=6:bordercolor=black:line_spacing=12:"
            f"x=(w-tw)/2:y=h*0.18:enable='lt(t,{ecfg.get('hook_seconds', 3.5)})'")
    vf.append("format=yuv420p")

    # 4. Music (royalty-free file you own) or silence, then final encode.
    music = item.get("music") or ecfg.get("default_music")
    inputs = ["-i", str(joined)]
    if music and (ROOT / music).exists():
        inputs += ["-stream_loop", "-1", "-i", str(ROOT / music)]
        afilter = ["-af", f"volume={ecfg.get('music_volume', 0.6)},afade=t=out:st={max(total - 1.5, 0)}:d=1.5"]
    else:
        inputs += ["-f", "lavfi", "-i", "anullsrc=channel_layout=stereo:sample_rate=44100"]
        afilter = []
    run_ffmpeg([*inputs, "-map", "0:v", "-map", "1:a", "-vf", ",".join(vf), *afilter,
                "-t", f"{total:.2f}", "-c:v", "libx264", *common.QUALITY, "-crf", "20",
                "-profile:v", "high", "-maxrate", "8M", "-bufsize", "16M", "-r", str(FPS), "-c:a", "aac", "-b:a", "128k",
                "-ar", "44100", "-movflags", "+faststart", str(dest)])
    log(f"  built {dest.name} ({total:.1f}s, {dest.stat().st_size / 1e6:.1f} MB)")


def make(item, dry_run):
    if item.get("video"):  # already made, only needs posting
        path = ROOT / item["video"]
        if not path.exists():
            raise Problem(f"Finished video not found: {item['video']}")
        return path
    if item.get("type") == "talk":
        import talking  # only needed for talking photos
        return talking.make_talk(item, dry_run)
    workdir = OUT / item["id"]
    workdir.mkdir(parents=True, exist_ok=True)
    clips = []
    for i, prompt in enumerate(item["prompts"]):
        style = CONFIG["video"].get("prompt_style", "")
        prompt = f"{prompt}. {style}" if style else prompt
        # The name depends on the prompt and model: a retry reuses the clip, an edit makes a new one.
        key = hashlib.sha256(json.dumps([prompt, CONFIG["video"]["fal_model"],
                                         CONFIG["video"].get("model_args")]).encode()).hexdigest()[:10]
        dest = workdir / (f"placeholder_{i}_{key}.mp4" if dry_run else f"paid_clip_{i}_{key}.mp4")
        if dest.exists():
            log(f"  clip {i + 1}: reusing {dest.name}")
        else:
            log(f"  clip {i + 1}/{len(item['prompts'])}: {prompt[:60]}...")
            (generate_clip_placeholder if dry_run else generate_clip_fal)(prompt, dest)
        clips.append(dest)
    final = workdir / "reel.mp4"
    edit_reel(clips, item, final, workdir)
    return final


# ----------------------------------------------------------------- instagram

def ig_url(path):
    return f"{IG}/{CONFIG['instagram']['graph_version']}/{path}"


def ig(method, path, **params):
    params["access_token"] = env("IG_ACCESS_TOKEN")
    r = requests.request(method, ig_url(path), params=params, timeout=60)
    if not r.ok:
        raise RuntimeError(f"Instagram {method} {path} -> {r.status_code}: {r.text}")
    return r.json()


def whoami():
    me = ig("GET", "me", fields="user_id,username")
    log(f"Token OK: @{me.get('username')} (id {me.get('user_id')})")
    return me


def caption_for(item):
    tags = " ".join(f"#{t.lstrip('#')}" for t in item.get("hashtags", []))
    return f"{item.get('caption', '').strip()}\n\n{tags}".strip()


def post_reel(video, item):
    """Resumable upload: send the file straight to Instagram (no hosting needed)."""
    user_id = whoami()["user_id"]
    # Every reel this bot makes contains realistic AI video, so it always carries Instagram's
    # AI label. Unlabelled ones are kept out of Explore and Reels recommendations.
    container = ig("POST", f"{user_id}/media", media_type="REELS", upload_type="resumable",
                   caption=caption_for(item), is_ai_generated="true",
                   share_to_feed=str(item.get("share_to_feed", True)).lower())
    cid, uri = container["id"], container["uri"]
    log(f"  container {cid}, uploading {video.stat().st_size / 1e6:.1f} MB")

    data = video.read_bytes()
    r = requests.post(uri, data=data, timeout=600, headers={
        "Authorization": f"OAuth {env('IG_ACCESS_TOKEN')}",
        "offset": "0", "file_size": str(len(data))})
    if not r.ok:
        raise RuntimeError(f"Upload failed {r.status_code}: {r.text}")

    def ready():
        s = ig("GET", cid, fields="status_code,status")
        code = s.get("status_code")
        if code == "FINISHED":
            return s
        if code in ("ERROR", "EXPIRED"):
            raise RuntimeError(f"Instagram rejected the video: {s}")
        log(f"  processing... ({code})")
        return None

    poll(ready, "Instagram processing", every=10, timeout=900)
    media = ig("POST", f"{user_id}/media_publish", creation_id=cid)
    log(f"  PUBLISHED media id {media['id']}")
    return media["id"]


def refresh_token():
    r = requests.get(f"{IG}/refresh_access_token",
                     params={"grant_type": "ig_refresh_token",
                             "access_token": env("IG_ACCESS_TOKEN")}, timeout=30)
    r.raise_for_status()
    d = r.json()
    days = d.get("expires_in", 0) // 86400
    print(f"New token (valid ~{days} days). Save it as IG_ACCESS_TOKEN:\n{d['access_token']}")


# --------------------------------------------------------------------- queue

def load_queue():
    return json.loads(QUEUE_PATH.read_text(encoding="utf-8"))


def save_queue(q):
    QUEUE_PATH.write_text(json.dumps(q, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def cmd_run(dry_run):
    q = load_queue()
    item = next((p for p in q["posts"] if p.get("status", "pending") == "pending"), None)
    if not item:
        log("Queue is empty: add more posts to queue.json.")
        return
    log(f"Next post: {item['id']}" + ("  [DRY RUN]" if dry_run else ""))
    if not dry_run:
        env("IG_ACCESS_TOKEN")  # do not pay for a video that cannot be posted
    try:
        video = make(item, dry_run)
    except Problem as e:  # needs a person to fix it, so do not let it block tomorrow's post
        if not dry_run and not str(e).startswith(("Missing environment", "fal.ai did not", "Your fal.ai")):
            item.update(status="failed", error=str(e)[:500])
            save_queue(q)
        raise
    if dry_run:
        log(f"Dry run done. Would post with caption:\n---\n{caption_for(item)}\n---")
        log(f"Preview the video: {video}")
        return
    try:
        media_id = post_reel(video, item)
        item.update(status="posted", media_id=media_id,
                    posted_at=dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"))
    except Exception as e:
        item.update(status="failed", error=str(e)[:500])
        save_queue(q)
        raise
    save_queue(q)


def cmd_check(path, face):
    import photo
    dest = OUT / "check" / "framed.jpg"
    dest.parent.mkdir(parents=True, exist_ok=True)
    info = photo.prepare(path, dest, face)
    log(f"{path}: {info['original'][0]}x{info['original'][1]}, {info['faces']} face(s) found")
    for w in info["warnings"] or ["Looks good for a talking video."]:
        log(f"  {w}")
    log(f"Framing preview: {dest}")


def cmd_talk(a):
    item = {"id": a.id or f"talk-{dt.datetime.now():%Y%m%d-%H%M%S}", "type": "talk", "photo": a.photo,
            "photo_of": a.photo_of, "script": a.script and a.script.replace("|", "\n"),
            "audio": a.audio or None, "voice": a.voice,
            "engine": a.engine, "face": a.face, "grade": a.grade, "acting": a.acting,
            "caption": a.caption or "", "hashtags": (a.hashtags or "").replace(",", " ").split()}
    item = {k: v for k, v in item.items() if v is not None}
    if a.post and not a.dry_run:
        env("IG_ACCESS_TOKEN")
    video = make(item, a.dry_run)
    log(f"Ready: {video}")
    if a.post and not a.dry_run:
        post_reel(video, item)


def main():
    ap = argparse.ArgumentParser(description="Makes reels and posts them to Instagram.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--dry-run", action="store_true")
    m = sub.add_parser("make")
    m.add_argument("id")
    m.add_argument("--dry-run", action="store_true")
    c = sub.add_parser("check")
    c.add_argument("photo")
    c.add_argument("--face")
    t = sub.add_parser("talk")
    t.add_argument("--photo", required=True)
    t.add_argument("--photo-of", required=True, choices=["me", "permission", "not_real"])
    t.add_argument("--script")
    t.add_argument("--audio", help="your own recording, instead of a computer voice")
    for opt in ("id", "voice", "engine", "face", "grade", "acting", "caption", "hashtags"):
        t.add_argument(f"--{opt}")
    t.add_argument("--post", action="store_true", help="post it to Instagram when it is ready")
    t.add_argument("--dry-run", action="store_true")
    sub.add_parser("whoami")
    sub.add_parser("refresh-token")
    a = ap.parse_args()

    if a.cmd == "run":
        cmd_run(a.dry_run)
    elif a.cmd == "make":
        item = next((p for p in load_queue()["posts"] if p["id"] == a.id), None)
        if not item:
            raise Problem(f"No post with id {a.id!r} in queue.json.")
        log(f"Built: {make(item, a.dry_run)}")
    elif a.cmd == "check":
        cmd_check(a.photo, a.face)
    elif a.cmd == "talk":
        cmd_talk(a)
    elif a.cmd == "whoami":
        whoami()
    elif a.cmd == "refresh-token":
        refresh_token()


if __name__ == "__main__":
    try:
        main()
    except Problem as e:
        if os.environ.get("GITHUB_ACTIONS"):  # show the reason on the run's page, not only in its log
            print("::error::" + str(e).replace("%", "%25").replace("\r", "%0D").replace("\n", "%0A"))
        sys.exit(f"Problem: {e}")
