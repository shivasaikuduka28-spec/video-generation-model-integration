"""The free engine with its real models. Skipped until they have been downloaded once (2.3 GB)."""
from helpers import MONA, ROOT, BotTest, common, ff, unittest

import os
import subprocess
import sys

import cv2
import numpy as np
from PIL import Image

import free_engine
import photo


@unittest.skipUnless(all((free_engine.FOLDER / f"{n}.onnx").exists() for n in free_engine.FILES),
                     "free engine not downloaded")
class FreeEngine(BotTest):
    def test_the_mouth_moves_and_the_picture_stays(self):
        framed, voice = self.tmp / "p.jpg", self.tmp / "v.wav"
        photo.prepare(MONA, framed)
        self.talking._kokoro(["Work, always."], "am_michael", voice)
        ff("-i", voice, "-t", 0.8, self.tmp / "short.wav")
        out = free_engine.talk(framed, self.tmp / "short.wav", self.tmp / "o.mp4", steps=10)
        self.assertEqual(common.video_size(out), (1080, 1920))
        cap, frames = cv2.VideoCapture(str(out)), []
        while (f := cap.read())[0]:
            frames.append(f[1].astype(np.float32))
        self.assertEqual(len(frames), 20)                                   # 0.8 s at 25 per second
        f = photo.find_faces(Image.open(framed))[0]
        x, y, w, h = (int(f[k]) for k in "xywh")
        first, change = frames[0], np.max([np.abs(g - frames[0]).mean(2) for g in frames], 0)
        mouth = change[y + int(h * .62):y + int(h * .95), x + int(w * .25):x + int(w * .75)].mean()
        self.assertGreater(mouth, 2 * change[:200].mean())                  # it talks
        still = cv2.imread(str(framed)).astype(np.float32)
        self.assertLess(np.abs(first - cv2.resize(still, first.shape[1::-1])).mean(), 14)  # still that photo

    def test_the_chosen_person_speaks_even_beside_a_bigger_face(self):
        mona = Image.open(MONA).convert("RGB")
        both = Image.new("RGB", (1500, 1300), (90, 110, 130))
        both.paste(mona.resize((540, 960)), (0, 340))
        both.paste(mona.resize((731, 1300)), (700, 0))
        both.save(self.tmp / "g.jpg")
        info = photo.prepare(self.tmp / "g.jpg", self.tmp / "p.jpg", "left")
        rgb = np.asarray(Image.open(self.tmp / "p.jpg"))
        faces = photo.find_faces(Image.fromarray(rgb))
        small = min(faces, key=lambda f: f["w"])
        eyes = free_engine.read_photo(rgb, info["face_at"])["eyes"]
        self.assertTrue(small["x"] < eyes[0] < small["x"] + small["w"], (eyes, faces))

    def test_works_on_older_processors(self):
        code = "import numpy as np, free_engine as e; print(e._listen(np.zeros(16000, np.float32)).shape)"
        r = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True,
                           env={**os.environ, "ONEDNN_MAX_CPU_ISA": "AVX2"})
        self.assertIn("(25, 1024)", r.stdout, r.stderr[-600:])

    def test_says_so_when_there_is_no_person(self):
        p = self.tmp / "n.jpg"
        Image.effect_noise((900, 1600), 40).convert("RGB").save(p)
        ff("-f", "lavfi", "-i", "sine=d=1", self.tmp / "v.wav")
        with self.assertRaisesRegex(common.Problem, "clear human face"):
            free_engine.talk(p, self.tmp / "v.wav", self.tmp / "o.mp4")


if __name__ == "__main__":
    unittest.main()
