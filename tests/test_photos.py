"""Every kind of picture a phone can hold: python -m unittest discover tests"""
import os
import subprocess
import sys

from helpers import MONA, BotTest, common, reelbot, unittest

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter

import photo


class Photos(BotTest):
    def setUp(self):
        super().setUp()
        self.im = Image.open(MONA).convert("RGB")

    def go(self, name, im=None, which=None, **save):
        p = self.tmp / name
        if im is not None:
            im.save(p, **save)
        return photo.prepare(p, self.tmp / "out.jpg", which)

    def test_formats(self):
        rgba = self.im.convert("RGBA")
        a = np.array(rgba)
        a[:60, :, 3] = 0
        exif = Image.Exif()
        exif[0x0112] = 6
        for name, im, kw in [("a.heic", self.im, {}), ("a.webp", self.im, {}), ("a.avif", self.im, {}),
                             ("a.gif", self.im, {}), ("a.png", Image.fromarray(a), {}),
                             ("grey.png", self.im.convert("L"), {}), ("cmyk.jpg", self.im.convert("CMYK"), {}),
                             ("scan.png", Image.fromarray(np.array(self.im.convert("L")).astype("uint16") * 180), {}),
                             ("tagged.jpg", self.im.rotate(90, expand=True), {"exif": exif}),
                             ("sideways.jpg", self.im.rotate(90, expand=True), {}),
                             ("upside.jpg", self.im.rotate(180), {})]:
            with self.subTest(name):
                r = self.go(name, im, **kw)
                self.assertEqual((r["faces"], r["frame"]), (1, (1080, 1920)))
                f = photo.find_faces(Image.open(self.tmp / "out.jpg"))[0]
                self.assertLess(abs(f["tilt"]), 20)                     # upright
                self.assertLess(abs(f["x"] + f["w"] / 2 - 540), 140)    # centred
                self.assertGreater(f["y"], 0)

    def test_group_photo_lets_you_choose(self):
        g = Image.new("RGB", (2100, 1280), (90, 110, 130))
        for i, s in enumerate((0.7, 1.0, 0.6)):
            t = self.im.resize((int(700 * s), int(1244 * s)))
            g.paste(t, (i * 700, 1280 - t.height))
        width = {w: self.go("g.jpg", g, w)["face_px"] for w in ("left", "main", "right", "2")}
        self.assertEqual(width["main"], width["2"])
        self.assertTrue(width["main"] > width["left"] > width["right"])
        with self.assertRaisesRegex(common.Problem, "1-3"):
            self.go("g.jpg", g, "9")

    def test_honest_warnings(self):
        def warns(text, im):
            self.assertRegex(" ".join(self.go("w.jpg", im)["warnings"]), text)
        warns("very dark", ImageEnhance.Brightness(self.im).enhance(0.15))
        warns("blurry", self.im.filter(ImageFilter.GaussianBlur(9)))
        warns("pixels wide", self.im.resize((216, 384)))
        warns("No face found", Image.effect_noise((900, 700), 40).convert("RGB"))
        self.assertEqual(self.go("ok.jpg", self.im)["warnings"], [])

    def test_broken_files(self):
        (self.tmp / "text.jpg").write_text("not a picture")
        (self.tmp / "cut.jpg").write_bytes(MONA.read_bytes()[:30000])
        Image.new("RGB", (40, 40)).save(self.tmp / "icon.png")
        for name, text in {"text.jpg": "Could not open", "cut.jpg": "Could not open", "icon.png": "only 40x40",
                           "none.jpg": "not found"}.items():
            with self.assertRaisesRegex(common.Problem, text):
                self.go(name)


    def test_forgives_a_mistyped_name(self):
        self.im.save(self.tmp / "IMG_2041.PNG")
        self.assertEqual(self.go("img_2041.jpeg")["faces"], 1)
        for name in ("a.png", "a.jpg"):
            self.im.save(self.tmp / name)
        with self.assertRaisesRegex(common.Problem, "Photo not found: a. .* has: .*IMG_2041.PNG, a.jpg, a.png"):
            self.go("a")

    def test_github_shows_the_reason_on_the_run_page(self):
        r = subprocess.run([sys.executable, "reelbot.py", "check", "photos/nope.jpg"], cwd=common.ROOT,
                           env=os.environ | {"GITHUB_ACTIONS": "true"}, capture_output=True, text=True)
        self.assertEqual(r.returncode, 1)
        self.assertRegex(r.stdout, r"(?m)^::error::Photo not found: nope.jpg. .* has: .*example-presenter.jpg")


class QuoteReels(BotTest):
    def test_quote_reel_still_works(self):
        item = {"id": "q", "prompts": ["A lion"], "quote": ["Be calm.", "Be strong."], "author": "Seneca"}
        self.fake_video(5, "720x1280")
        out = reelbot.make(item, False)
        self.assertEqual(common.video_size(out), (1080, 1920))
        n = len(self.fake.calls)
        reelbot.make(item, False)
        self.assertEqual(len(self.fake.calls), n)                # retry reuses the paid clip
        reelbot.make({**item, "prompts": ["A wolf"]}, False)
        self.assertGreater(len(self.fake.calls), n)              # an edited prompt makes a new one


if __name__ == "__main__":
    unittest.main()
