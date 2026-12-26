import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]
os.environ["FAL_KEY"], os.environ["IG_ACCESS_TOKEN"] = "test-key", "test-token"

import common  # noqa: E402
import fal  # noqa: E402
import reelbot  # noqa: E402
from fake_servers import Fake  # noqa: E402

MONA = ROOT / "photos/example-mona-lisa.jpg"


def ff(*args):
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", *map(str, args)], check=True)


class BotTest(unittest.TestCase):
    """Runs against the stand-in servers, with output in a temporary folder."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp)
        self.fake = Fake()
        self.addCleanup(self.fake.http.server_close)
        self.addCleanup(self.fake.http.shutdown)
        import talking
        self.talking = talking
        self.patch(common, "QUALITY", ["-preset", "ultrafast"])
        self.patch(fal, "QUEUE", self.fake.url)
        self.patch(reelbot, "IG", self.fake.url)
        for m in (reelbot, talking):
            self.patch(m, "OUT", self.tmp)
        self.patch(reelbot, "QUEUE_PATH", self.tmp / "queue.json")
        real_poll = common.poll
        for m in (fal, reelbot):
            self.patch(m, "poll", lambda fn, what, every=0, timeout=60: real_poll(fn, what, 0.05, timeout))
        self.patch(fal, "upload", lambda p: f"{self.fake.url}/uploaded/{p.name}")

    def patch(self, obj, name, value):
        old = getattr(obj, name)
        setattr(obj, name, value)
        self.addCleanup(setattr, obj, name, old)

    def fake_video(self, seconds=3, size="720x1280"):
        """What the engine 'returns': a short clip with a deliberately different sound track."""
        p = self.tmp / "engine.mp4"
        ff("-f", "lavfi", "-i", f"testsrc2=size={size}:rate=25:duration={seconds}", "-f", "lavfi", "-i",
           f"sine=f=900:d={seconds}", "-pix_fmt", "yuv420p", "-preset", "ultrafast", "-shortest", p)
        self.fake.files["video"] = p.read_bytes()

    def sent(self, method, ending):
        return [c for c in self.fake.calls if c["method"] == method and c["path"].endswith(ending)]
