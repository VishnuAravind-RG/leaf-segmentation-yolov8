import base64
import io
import re
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image

from evaluate_masks import demo
from inspect_pair import main, render


class PairReportTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        demo(self.root / "data")
        self.ref = self.root / "data/reference/partial.png"
        self.pred = self.root / "data/prediction/partial.png"

    def test_pixels_and_isolation(self):
        summary, html = render(self.ref, self.pred)
        self.assertEqual(summary, "IoU 0.3333 · Dice 0.5000")
        maps = re.findall('base64,([^"]+)', html)
        self.assertEqual(len(maps), 4)
        for encoded, white in zip(maps, [None, 2, 0, 1]):
            with Image.open(io.BytesIO(base64.b64decode(encoded))) as image:
                self.assertEqual(image.size, (4, 1))
                self.assertEqual([image.getpixel((i, 0)) for i in range(4)], [2, 3, 1, 0])
                if white is not None:
                    self.assertEqual(image.convert("RGB").getpixel((white, 0)), (255, 255, 255))

    def test_empty_and_escaped_filename(self):
        other = self.root / "data/prediction/a&b.png"
        other.write_bytes(self.pred.with_name("empty.png").read_bytes())
        summary, html = render(self.ref.with_name("empty.png"), other)
        self.assertIn("a&amp;b.png", html)
        self.assertIn("IoU 1.0000", summary)

    def test_invalid_pairs(self):
        for other in (self.ref, self.pred.with_name("empty.png")):
            with self.assertRaises(ValueError):
                render(self.ref, other)

    def test_exclusive_output(self):
        path = self.root / "report.html"
        with redirect_stdout(io.StringIO()):
            main([str(self.ref), str(self.pred), str(path)])
        original = path.read_bytes()
        for target in (path, self.ref.parent / "bad.html", self.root / "bad.txt"):
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                main([str(self.ref), str(self.pred), str(target)])
        self.assertEqual(path.read_bytes(), original)
