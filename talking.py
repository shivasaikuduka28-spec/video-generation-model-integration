"""Talking photos: any picture + a script (or your own voice recording) -> a speaking reel."""
import hashlib
import json
import re

import numpy as np

import common
import fal
import photo as photos
from common import (CONFIG, H, OUT, ROOT, W, Problem, duration, env, grade_filter, handle_filter,
                    log, run_ffmpeg, video_size)

CFG = CONFIG["talk"]
KOKORO = "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.1"
KOKORO_FILES = {
    "kokoro-v1.0.onnx": "beb0d1848dee9a49da392cc3df26958d46cfa35d321edf434f52949153f0df3a",
    "voices-v1.0.bin": "bca610b8308e8d99f32e6fe4197e7ec01679264efed0cac9140fe9c29f1fbf7d",
}
KOKORO_LANG = {"a": "en-us", "b": "en-gb", "e": "es", "f": "fr-fr", "h": "hi", "i": "it",
               "j": "ja", "p": "pt-br", "z": "cmn"}
PHOTO_OF = {"me": "it is you",
            "permission": "an adult who agreed to this video",
            "not_real": "AI-made, a drawing, a statue, a pet or similar"}


def script_lines(item):
    s = item.get("script") or []
    lines = s.splitlines() if isinstance(s, str) else s
    return [ln.strip() for ln in lines if ln.strip()]


# --------------------------------------------------------------------- voice

def _natural(lines, name, dest):
    """The most human free voices. English only."""
    import human_voice
    import soundfile as sf
    if any(c.isalpha() and ord(c) > 0x24F for c in "".join(lines)):
        raise Problem("This voice only speaks English. For Hindi use the voice kokoro:hf_alpha; "
                      "README.md explains the other languages.")
    voice, sr = human_voice.Voice(name), human_voice.RATE
    counts = [len(spoken_words(ln)) for ln in lines]
    words = [w for ln in lines for w in spoken_words(ln)]
    for seed in (1, 2, 3):  # now and then a word gets swallowed: listen back, and say it again if so
        audio = voice.say(lines, seed)
        t = np.arange(0, len(audio) - 1, sr / 16000)
        pcm = (np.interp(t, np.arange(len(audio)), audio) * 32000).clip(-32767, 32767).astype(np.int16)
        times = _align_exact(words, pcm)  # None when a word is missing
        if times:
            break
    parts, at = [], 0
    if times:  # leave a little more room between the lines, at the quietest moment
        step = sr // 100
        level = np.array([np.abs(audio[i:i + step]).mean() for i in range(0, len(audio), step)])
        for last in np.cumsum(counts)[:-1] - 1:
            a, b = int(times[last][1] * 100) - 4, int(times[last + 1][0] * 100) + 5
            if last < 0 or b <= a:
                continue
            cut = (a + int(np.argmin(np.convolve(level, np.ones(3), "same")[a:b]))) * step
            parts += [audio[at:cut], np.zeros(int(sr * CFG.get("line_pause", 0.35)), audio.dtype)]
            at = cut
    sf.write(dest, np.concatenate([*parts, audio[at:]]), sr)


def _kokoro(lines, name, dest):
    """Simple free voices, in many languages. Each script line gets a short pause after it."""
    import soundfile as sf
    from kokoro_onnx import Kokoro
    k = Kokoro(*(str(fal.model_file(ROOT / "models" / f, f"{KOKORO}/{f}", sha, "the simple voices"))
                 for f, sha in KOKORO_FILES.items()))
    if name not in k.get_voices():
        raise Problem(f"Unknown free voice {name!r}. Choose from: {', '.join(k.get_voices())}")
    parts = []
    for ln in lines:
        audio, sr = k.create(ln, voice=name, speed=CFG.get("speed", 0.95),
                             lang=KOKORO_LANG.get(name[0], "en-us"))
        parts += [audio, np.zeros(int(sr * CFG.get("line_pause", 0.35)), dtype=audio.dtype)]
    sf.write(dest, np.concatenate(parts[:-1]), sr)


def _fal_voice(lines, model, name, dest):
    """Paid, more lifelike voices on fal.ai (a few cents per reel)."""
    args = CFG["voice_models"][model]
    res = fal.run(args["model"], {args["text_field"]: "\n\n".join(lines),
                                  **args.get("args", {}), **({"voice": name} if name else {})})
    url = (res.get("audio") or {}).get("url")
    if not url:
        raise Problem(f"The voice service returned no audio: {str(res)[:200]}")
    fal.download(url, dest)


def make_voice(item, workdir):
    """Returns a clean 44.1 kHz mono WAV with a breath of silence at both ends."""
    raw = workdir / "voice_raw.audio"
    own = item.get("audio")
    if own:
        src = ROOT / own
        if not src.exists():
            raise Problem(f"Recording not found: {own}. Put it in the voices folder.")
        # Your own recording: remove rumble and hiss, and trim silence at both ends.
        trim = "silenceremove=start_periods=1:start_threshold=-42dB:start_silence=0.08"
        clean = f"highpass=f=70,afftdn=nr=12:nf=-35,{trim},areverse,{trim},areverse,"
    else:
        lines = script_lines(item)
        if not lines:
            raise Problem("Give the photo something to say: add a script, or audio with your own recording.")
        voice = item.get("voice") or CFG["voice"]
        provider, _, name = CFG["voices"].get(voice, voice).partition(":")
        if provider in ("natural", "kokoro"):
            raw = workdir / "voice_raw.wav"
            (_natural if provider == "natural" else _kokoro)(lines, name, raw)
        elif provider in CFG.get("voice_models", {}):
            _fal_voice(lines, provider, name, raw)
        else:
            raise Problem(f"Unknown voice {voice!r}. Choose from: {', '.join(CFG['voices'])}")
        src, clean = raw, ""
    dest = workdir / "voice.wav"
    try:
        run_ffmpeg(["-i", src, "-vn", "-af",
                    f"{clean}loudnorm=I=-15:TP=-1.5:LRA=11,aresample=44100,adelay=200:all=1,apad=pad_dur=0.45,"
                    "apad=whole_dur=4.2",  # OmniHuman refuses anything under 4 seconds
                    "-ac", "1", "-ar", "44100", dest])
        secs = duration(dest)
    except Exception:
        raise Problem(f"Could not read the audio in {own or 'the generated voice'}.")
    if secs < 1.2:
        raise Problem("The voice is almost empty. Check the recording or the script.")
    return dest


# ------------------------------------------------------------- talking video

def engine_for(item):
    name = item.get("engine") or CFG["engine"]
    if name not in CFG["engines"]:
        raise Problem(f"Unknown engine {name!r}. Choose from: {', '.join(CFG['engines'])}")
    return name, CFG["engines"][name]


def _still_preview(photo, secs, dest):
    """Free stand-in for --dry-run: the framed photo without mouth movement."""
    run_ffmpeg(["-loop", "1", "-framerate", "25", "-t", f"{secs:.2f}", "-i", photo,
                "-vf", "crop=trunc(iw/2)*2:trunc(ih/2)*2,format=yuv420p", "-c:v", "libx264",
                "-preset", "veryfast", "-tune", "stillimage", dest])


def _free_video(photo, voice, workdir, at):
    import free_engine
    key = hashlib.sha256(photo.read_bytes() + voice.read_bytes() + free_engine.VERSION
                         + repr(at).encode()).hexdigest()[:12]
    dest = workdir / f"paid_free_{key}.mp4"  # "paid_" files are kept between runs: this one cost time
    if dest.exists():
        log("  reusing the talking video from last time")
        return dest
    part = workdir / "drawing.mp4"
    free_engine.talk(photo, voice, part, at)
    return part.rename(dest)


def _paid_video(name, item, photo, voice, workdir, secs):
    eng = CFG["engines"][name]
    args = {**eng.get("args", {})}
    if eng.get("prompt_field"):
        args[eng["prompt_field"]] = item.get("acting") or CFG["acting"]

    # The file name depends on everything that affects the video, so a retry reuses a paid video
    # and any change to the photo, voice, engine or acting makes a new one.
    key = hashlib.sha256(photo.read_bytes() + voice.read_bytes()
                         + json.dumps([eng["model"], args], sort_keys=True).encode()).hexdigest()[:12]
    dest = workdir / f"paid_talk_{key}.mp4"
    if dest.exists():
        log("  reusing the talking video you already paid for")
        return dest
    log(f"  making {secs:.1f}s of talking video with {name}, about ${secs * eng['usd_per_second']:.2f}")
    # Send a small MP3: same sound to the engine, quicker to upload.
    mp3 = workdir / "voice.mp3"
    run_ffmpeg(["-i", voice, "-b:a", "160k", mp3])
    res = fal.run(eng["model"], {"image_url": fal.upload(photo), "audio_url": fal.upload(mp3), **args})
    url = (res.get("video") or {}).get("url")
    if not url:
        raise Problem(f"The engine returned no video: {str(res)[:200]}")
    fal.download(url, dest)
    return dest


def make_video(item, photo, voice, workdir, dry_run, face_at=None):
    secs = duration(voice)
    if dry_run:
        dest = workdir / "preview.mp4"
        _still_preview(photo, secs, dest)
        return dest
    name, eng = engine_for(item)
    limit = min(eng.get("max_seconds", 60), CFG.get("max_seconds", 30))
    if secs > limit:
        raise Problem(f"The speech is {secs:.0f} seconds; the limit is {limit}. Shorten the script, "
                      "or raise talk.max_seconds in config.json.")
    if eng.get("free"):
        return _free_video(photo, voice, workdir, face_at)
    # The most real engines only do people. Anything else goes to one that also does pets and drawings.
    pets = CFG["engine_for_pets"]
    if eng.get("people_only") and face_at:
        try:
            return _paid_video(name, item, photo, voice, workdir, secs)
        except Problem as e:
            if "face" not in str(e).lower():
                raise
            log(f"  {name} could not use this face, so trying {pets}")
    return _paid_video(pets if eng.get("people_only") else name, item, photo, voice, workdir, secs)


# ------------------------------------------------------------------ captions

_SOUND = dict(a="AE", b="B", c="K", d="D", e="EH", f="F", g="G", h="HH", i="IH", j="JH", k="K",
              l="L", m="M", n="N", o="AA", p="P", q="K", r="R", s="S", t="T", u="AH", v="V", w="W",
              x="K S", y="IY", z="Z")
_DIGIT = "zero one two three four five six seven eight nine".split()


def spoken_words(text):
    """Words as shown on screen. Stage directions like [whispers] are not shown."""
    return re.sub(r"\[[^\]]*\]", " ", text).split()


def _align_exact(words, pcm):
    """Match the known words to the sound (English). Returns times, or None if it cannot."""
    from pocketsphinx import Decoder
    dec = Decoder(samprate=16000, loglevel="FATAL")
    keys = []
    for w in words:
        k = re.sub(r"[^a-z0-9']", "", w.lower().replace("’", "'")).strip("'")
        if not k:
            keys.append([])  # a lone dash or symbol: shown, but not spoken
            continue
        toks = re.findall(r"[a-z']+|\d", k)
        toks = [_DIGIT[int(t)] if t.isdigit() else t for t in toks]
        for t in toks:
            if dec.lookup_word(t) is None:  # names and slang: a rough pronunciation is enough
                dec.add_word(t, " ".join(_SOUND[c] for c in t if c in _SOUND) or "AH", True)
        keys.append(toks)
    flat = [t for ks in keys for t in ks]
    if not flat:
        return None
    dec.set_align_text(" ".join(flat))
    dec.start_utt()
    dec.process_raw(pcm.tobytes(), full_utt=True)
    dec.end_utt()
    segs = [(s.start_frame / 100, (s.end_frame + 1) / 100) for s in (dec.seg() or [])
            if not s.word.startswith(("<", "["))]
    if len(segs) != len(flat):
        return None
    out, i, last = [], 0, 0.0
    for ks in keys:
        out.append((segs[i][0], segs[i + len(ks) - 1][1]) if ks else (last, last))
        i += len(ks)
        last = out[-1][1]
    return out


def _align_by_pauses(words, pcm):
    """Any language: spread words over the voiced parts by length, skipping the pauses."""
    n = 160  # 10 ms
    x = pcm[: len(pcm) // n * n].astype(np.float32).reshape(-1, n)
    level = np.sqrt((x ** 2).mean(1) + 1)
    voiced = np.convolve(level > max(np.percentile(level, 95) * 0.06, 60), np.ones(9), "same") > 0
    clock = np.cumsum(voiced)
    weight = np.array([len(re.sub(r"\W", "", w)) + 1.5 for w in words])
    edges = np.concatenate([[0], np.cumsum(weight)]) / weight.sum() * clock[-1]
    t = np.searchsorted(clock, np.clip(edges, 1, clock[-1])) / 100
    return [(float(t[i]), float(t[i + 1])) for i in range(len(words))]


def time_words(text, voice, workdir):
    words = spoken_words(text)
    if not words:
        return []
    wav = workdir / "voice16k.raw"
    run_ffmpeg(["-i", voice, "-ac", "1", "-ar", "16000", "-f", "s16le", wav])
    pcm = np.fromfile(wav, dtype=np.int16)
    times = None
    if all(ord(c) < 0x250 or c in "’‘“”–—…" for c in text):  # Latin letters
        try:
            times = _align_exact(words, pcm)
        except Exception as e:
            log(f"  exact caption timing not available ({type(e).__name__}), using pauses instead")
    return [(w, *t) for w, t in zip(words, times or _align_by_pauses(words, pcm))]


def _stamp(t):
    cs = max(round(t * 100), 0)
    return f"{cs // 360000}:{cs // 6000 % 60:02d}:{cs // 100 % 60:02d}.{cs % 100:02d}"


def write_captions(words, dest, end):
    """Short phrases, with the word being spoken in gold."""
    c = CFG.get("caption_style", {})
    groups, cur = [], []
    for w in words:
        if cur and (len(cur) >= c.get("words", 4)
                    or len(" ".join(x[0] for x in cur)) + len(w[0]) > c.get("letters", 20)
                    or w[1] - cur[-1][2] > 0.35 or cur[-1][0][-1] in ".!?,;:—"):
            groups.append(cur)
            cur = []
        cur.append(w)
    if cur:
        groups.append(cur)

    def show(s):
        return s.replace("\\", "").replace("{", "(").replace("}", ")")

    gold, white = r"{\c&H42C5F5&}", r"{\c&HFFFFFF&}"
    events = []
    for g, group in enumerate(groups):
        after = groups[g + 1][0][1] if g + 1 < len(groups) else end
        stop = min(after, group[-1][2] + 0.5)  # stay up briefly, never over the next phrase
        for i, w in enumerate(group):
            a = w[1]
            b = group[i + 1][1] if i + 1 < len(group) else stop
            if b - a < 0.02:
                continue
            line = " ".join((gold + show(x[0]) + white) if j == i else show(x[0])
                            for j, x in enumerate(group))
            events.append(f"Dialogue: 0,{_stamp(a)},{_stamp(b)},Cap,,0,0,0,,{line}")
    dest.write_text(f"""[Script Info]
ScriptType: v4.00+
PlayResX: {W}
PlayResY: {H}
WrapStyle: 0
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Cap,{c.get("font", "Inter ExtraBold")},{c.get("size", 84)},&H00FFFFFF,&H00FFFFFF,&H00101010,&H90000000,-1,0,0,0,100,100,0,0,1,5,3,2,90,90,{c.get("from_bottom", 520)},1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
""" + "\n".join(events) + "\n", encoding="utf-8")


# ---------------------------------------------------------------- final edit

def finish(video, voice, words, item, dest, workdir):
    vw, vh = video_size(video)
    total = min(duration(video), duration(voice))
    if vw / vh <= 0.70:  # portrait: fill the screen
        base = f"[0:v]scale={W}:{H}:force_original_aspect_ratio=increase:flags=lanczos,crop={W}:{H},setsar=1"
    else:  # wider picture: full width on a blurred copy of itself
        base = (f"[0:v]split=2[a][b];[a]scale={W // 4}:{H // 4}:force_original_aspect_ratio=increase,"
                f"crop={W // 4}:{H // 4},gblur=sigma=14,scale={W}:{H},eq=brightness=-0.10:saturation=0.85[bg];"
                f"[b]scale={W}:-2:flags=lanczos[fg];[bg][fg]overlay=0:(H-h)/2-90,setsar=1")
    vf = [base, *grade_filter(item.get("grade", CFG.get("grade")))]
    if words and item.get("captions", True):
        write_captions(words, workdir / "captions.ass", total)
        vf.append("ass=captions.ass")
    vf += [*handle_filter(), "format=yuv420p[v]"]

    # Your voice is always the clean original; music sits low underneath it.
    inputs = ["-i", video, "-i", voice]
    music = item.get("music") or CONFIG["edit"].get("default_music")
    if music and (ROOT / music).exists():
        inputs += ["-stream_loop", "-1", "-i", ROOT / music]
        audio = (f"[2:a]volume={CFG.get('music_volume', 0.14)},afade=t=in:d=0.6,"
                 f"afade=t=out:st={max(total - 1.2, 0):.2f}:d=1.2[m];"
                 "[1:a][m]amix=inputs=2:duration=first:normalize=0,alimiter=limit=0.95[aud]")
    else:
        audio = "[1:a]anull[aud]"
    run_ffmpeg([*inputs, "-filter_complex", ",".join(vf) + ";" + audio, "-map", "[v]", "-map", "[aud]",
                "-t", f"{total:.2f}", "-c:v", "libx264", *common.QUALITY, "-crf", "18",
                "-profile:v", "high", "-maxrate", "12M", "-bufsize", "24M", "-c:a", "aac", "-b:a", "160k",
                "-ar", "44100", "-ac", "2", "-movflags", "+faststart", dest], cwd=workdir)
    log(f"  built {dest.name} ({total:.1f}s, {dest.stat().st_size / 1e6:.1f} MB)")


def make_talk(item, dry_run):
    who = item.get("photo_of")
    if who not in PHOTO_OF:
        raise Problem("Say who is in the photo by setting photo_of: "
                      + "; ".join(f"{k} ({v})" for k, v in PHOTO_OF.items()))
    if not dry_run and not engine_for(item)[1].get("free"):
        env("FAL_KEY")  # find out about a missing key before doing any work
    workdir = OUT / item["id"]
    workdir.mkdir(parents=True, exist_ok=True)
    pic = workdir / "photo.jpg"
    info = photos.prepare(ROOT / item["photo"], pic, item.get("face"))
    log(f"  photo ready: {info['frame'][0]}x{info['frame'][1]}, {info['faces']} face(s) found")
    for w in info["warnings"]:
        log(f"  note: {w}")
    voice = make_voice(item, workdir)
    video = make_video(item, pic, voice, workdir, dry_run, info.get("face_at"))
    words = time_words(" ".join(script_lines(item)), voice, workdir)
    final = workdir / "reel.mp4"
    finish(video, voice, words, item, final, workdir)
    return final
