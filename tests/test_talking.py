"""Talking photos, start to finish: python -m unittest discover tests"""
import json
import os
import re

from helpers import MONA, ROOT, BotTest, common, fal, ff, reelbot, unittest

import human_voice
from PIL import Image


class Talking(BotTest):
    def speech(self, name="rec.m4a", tail=1.5):
        """A phone-style recording: hiss, and dead air before and after."""
        p = self.tmp / name
        self.talking._kokoro(["Work in silence.", "Let results speak."], "am_onyx", self.tmp / "s.wav")
        ff("-i", self.tmp / "s.wav", "-f", "lavfi", "-i", "anoisesrc=a=0.004:d=20", "-filter_complex",
           f"[0:a]adelay=1500:all=1,apad=pad_dur={tail}[v];[v][1:a]amix=duration=first:normalize=0", "-ar", "48000", p)
        return p

    def item(self, **kw):
        return {"id": "t", "type": "talk", "photo": str(MONA), "photo_of": "not_real",
                "script": "Work in silence.\nLet results speak.", "caption": "Hi", "hashtags": ["a"],
                "engine": "best", "voice": "kokoro:am_michael", **kw}

    def models_used(self):
        """Every model that was asked for a video, in order."""
        names = {e["model"] for e in common.CONFIG["talk"]["engines"].values() if "model" in e}
        return [c["path"].strip("/") for c in self.fake.calls
                if c["method"] == "POST" and c["path"].strip("/") in names | {"test/fails"}]

    def test_full_run_and_post(self):
        self.fake_video(6)
        q = {"posts": [self.item()]}
        reelbot.QUEUE_PATH.write_text(json.dumps(q))
        reelbot.cmd_run(False)
        done = json.loads(reelbot.QUEUE_PATH.read_text())["posts"][0]
        self.assertEqual((done["status"], done["media_id"]), ("posted", "m1"))

        job = json.loads(self.sent("POST", common.CONFIG["talk"]["engines"]["best"]["model"])[0]["body"])
        self.assertTrue(job["image_url"].endswith("photo.jpg") and job["audio_url"].endswith("voice.mp3"))
        self.assertIn("camera", job["motion_prompt"])
        self.assertEqual(job["resolution"], "1080p")

        box = self.sent("POST", "/42/media")[0]["query"]
        self.assertEqual(box["is_ai_generated"], "true")      # Instagram's AI label
        self.assertEqual((box["media_type"], box["upload_type"]), ("REELS", "resumable"))
        up = self.sent("POST", "/upload/c1")[0]
        reel = self.tmp / "t/reel.mp4"
        self.assertEqual(up["body"], reel.read_bytes())
        self.assertEqual((up["auth"], up["headers"]["file_size"]), ("OAuth test-token", str(reel.stat().st_size)))
        self.assertEqual(common.video_size(reel), (1080, 1920))
        self.assertLess(abs(common.duration(reel) - common.duration(self.tmp / "t/voice.wav")), 0.15)

        # Running it again must not pay again; changing the script must.
        n = len(self.fake.calls)
        self.talking.make_talk(self.item(), False)
        self.assertEqual(len(self.fake.calls), n)
        self.talking.make_talk(self.item(script="Something else entirely today."), False)
        self.assertGreater(len(self.fake.calls), n)

    def test_own_recording(self):
        rec = self.speech()
        out = self.talking.make_talk(self.item(audio=str(rec)), True)
        self.assertLess(common.duration(out), common.duration(rec) - 1.5)   # dead air removed
        caps = (self.tmp / "t/captions.ass").read_text()
        self.assertEqual(caps.count("Dialogue"), 6)                         # one per word
        first = float(re.search(r"Dialogue: 0,0:00:(\d+\.\d+)", caps)[1])
        self.assertLess(first, 0.8)
        out = self.talking.make_talk(self.item(id="nocap", audio=str(rec), script=None), True)
        self.assertFalse((self.tmp / "nocap/captions.ass").exists())        # no script, no captions
        self.assertTrue(out.exists())

    @unittest.skipUnless((human_voice.FOLDER / "onnx/language_model_fp16.onnx_data").exists(),
                         "natural voices not downloaded")
    def test_natural_voice_says_every_word_and_pauses_between_lines(self):
        lines = ["Work in silence.", "Let results speak for you."]
        gaps = {}
        for pause in (0, 1.0):
            self.patch(self.talking, "CFG", {**self.talking.CFG, "line_pause": pause})
            self.talking._natural(lines, "mentor", self.tmp / "n.wav")
            words = self.talking.time_words(" ".join(lines), self.tmp / "n.wav", self.tmp)
            self.assertTrue(all(b - a > 0.05 for _, a, b in words), words)
            gaps[pause] = words[3][1] - words[2][2]
        self.assertAlmostEqual(gaps[1.0] - gaps[0], 1.0, delta=0.15)

    def test_natural_voice_explains_what_it_cannot_do(self):
        with self.assertRaisesRegex(common.Problem, "Unknown free voice"):
            self.talking._natural(["Hello."], "batman", self.tmp / "n.wav")
        with self.assertRaisesRegex(common.Problem, "only speaks English.*kokoro:hf_alpha"):
            self.talking._natural(["काम करो"], "mentor", self.tmp / "n.wav")

    def test_caption_timing_handles_names_numbers_and_other_languages(self):
        wav = self.tmp / "v.wav"
        text = "Epictetus worked 24/7 — not 9 to 5. Zorblax [whispers] did it {too}."
        self.talking._kokoro([text.replace("[whispers] ", "")], "bm_lewis", wav)
        words = self.talking.time_words(text, wav, self.tmp)
        self.assertEqual([w[0] for w in words], "Epictetus worked 24/7 — not 9 to 5. Zorblax did it {too}.".split())
        self.assertTrue(all(b >= a for _, a, b in words))
        self.assertEqual([w[1] for w in words], sorted(w[1] for w in words))
        self.assertGreater(words[-1][2], common.duration(wav) - 1.0)
        self.talking.write_captions(words, self.tmp / "c.ass", 9)
        self.assertIn("(too)", (self.tmp / "c.ass").read_text())            # braces are code in ASS
        hindi = self.talking.time_words("काम करो और चुप रहो", wav, self.tmp)
        self.assertEqual(len(hindi), 5)
        self.assertGreater(hindi[-1][2], common.duration(wav) - 1.2)

    def test_photos_without_a_person_go_to_the_pets_engine(self):
        self.fake_video(6)
        pets = common.CONFIG["talk"]["engines"]["pets"]["model"]
        Image.effect_noise((900, 1600), 40).convert("RGB").save(self.tmp / "pet.jpg")
        self.talking.make_talk(self.item(id="pet", photo=str(self.tmp / "pet.jpg")), False)
        self.assertEqual(self.models_used(), [pets])
        # A person-only engine that cannot use a face hands over too.
        self.patch(self.talking, "CFG", json.loads(json.dumps(self.talking.CFG)))
        self.talking.CFG["engines"]["best"]["model"] = "test/fails"
        self.talking.make_talk(self.item(id="odd"), False)
        self.assertEqual(self.models_used(), [pets, "test/fails", pets])

    def test_free_engine_needs_no_key_and_is_reused(self):
        import free_engine
        made = []

        def draw(photo, voice, dest, at):
            made.append(dest)
            ff("-loop", "1", "-r", "25", "-t", common.duration(voice), "-i", photo, "-pix_fmt", "yuv420p",
               "-preset", "ultrafast", dest)
            return dest
        self.patch(free_engine, "talk", draw)
        os.environ["FAL_KEY"] = ""
        self.addCleanup(os.environ.__setitem__, "FAL_KEY", "test-key")
        item = self.item(engine="free")
        out = self.talking.make_talk(item, False)
        self.assertEqual(common.video_size(out), (1080, 1920))
        self.talking.make_talk(item, False)
        self.assertEqual((len(made), self.fake.calls), (1, []))
        with self.assertRaisesRegex(common.Problem, "FAL_KEY"):  # the paid ones say what is missing
            self.talking.make_talk(self.item(), False)

    def test_very_short_speech_is_long_enough_for_every_engine(self):
        self.talking.make_voice(self.item(script="Begin."), self.tmp)
        self.assertGreater(common.duration(self.tmp / "voice.wav"), 4.0)

    def test_wide_photo_music_and_dark_grade(self):
        ff("-f", "lavfi", "-i", "sine=f=220:d=2", self.tmp / "m.mp3")
        self.fake_video(6, "1080x1080")
        out = self.talking.make_talk(self.item(music=str(self.tmp / "m.mp3"), grade="dark"), False)
        self.assertEqual(common.video_size(out), (1080, 1920))

    def test_clear_messages(self):
        def says(text, **kw):
            with self.assertRaisesRegex(common.Problem, text):
                self.talking.make_talk(self.item(**kw), kw.pop("dry", False))
        says("who is in the photo", photo_of=None)
        says("Photo not found", photo="photos/nope.jpg")
        says("something to say", script="  ")
        says("Recording not found", audio="voices/nope.m4a")
        says("Unknown free voice", voice="kokoro:batman")
        says("Unknown voice", voice="acme:bob")
        says("Unknown engine", engine="magic")
        says("limit is 30", script="\n".join(["This sentence goes on for a while, friend."] * 14))
        self.assertEqual(self.sent("POST", ""), [])                         # nothing was paid for

    def test_nothing_is_made_or_paid_for_without_an_instagram_token(self):
        queue = json.dumps({"posts": [self.item()]})
        reelbot.QUEUE_PATH.write_text(queue)
        os.environ["IG_ACCESS_TOKEN"] = ""
        self.addCleanup(os.environ.__setitem__, "IG_ACCESS_TOKEN", "test-token")
        with self.assertRaisesRegex(common.Problem, "IG_ACCESS_TOKEN"):
            reelbot.cmd_run(False)
        self.assertEqual((self.fake.calls, reelbot.QUEUE_PATH.read_text()), ([], queue))

    def test_unfixable_post_does_not_block_the_queue(self):
        reelbot.QUEUE_PATH.write_text(json.dumps({"posts": [self.item(photo="photos/nope.jpg")]}))
        with self.assertRaises(common.Problem):
            reelbot.cmd_run(False)
        self.assertEqual(json.loads(reelbot.QUEUE_PATH.read_text())["posts"][0]["status"], "failed")


class Fal(BotTest):
    def test_errors_are_readable(self):
        for model, text in {"test/no-credit": "out of credit", "test/bad-input": "audio too long",
                            "test/fails": "No face detected"}.items():
            with self.assertRaisesRegex(common.Problem, text):
                fal.run(model, {})
        self.patch(fal, "env", lambda n: "wrong")
        with self.assertRaisesRegex(common.Problem, "did not accept the FAL_KEY"):
            fal.run("test/any", {})

    def test_survives_dropped_connection(self):
        self.patch(fal.time, "sleep", lambda s: None)
        self.fake.files["video"] = b"x"
        self.assertIn("video", fal.run("test/flaky", {}))

    def test_download_waits_when_told_to_slow_down(self):
        waits = []
        self.patch(fal.time, "sleep", waits.append)
        fal.download(f"{self.fake.url}/files/busy", self.tmp / "f")
        self.assertEqual(((self.tmp / "f").read_bytes(), len(waits)), (b"done", 2))
        with self.assertRaises(Exception):  # a missing file is not worth waiting for
            fal.download(f"{self.fake.url}/files/none", self.tmp / "g")
        self.assertEqual(len(waits), 2)

    def test_upload_falls_back_to_inline(self):
        import importlib
        import fal_client
        self.patch(fal_client, "upload_file", lambda p: (_ for _ in ()).throw(OSError("offline")))
        real = importlib.util.spec_from_file_location("fal_real", ROOT / "fal.py")
        mod = importlib.util.module_from_spec(real)
        real.loader.exec_module(mod)
        self.assertTrue(mod.upload(MONA).startswith("data:image/jpeg;base64,"))


if __name__ == "__main__":
    unittest.main()
