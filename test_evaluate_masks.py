"""Offline contract tests for evaluation and detector mask export."""
import io
import json
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

from evaluate_masks import evaluate, main
from export_masks import export_masks


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.ref = self.root / "ref"
        self.pred = self.root / "pred"
        self.ref.mkdir()
        self.pred.mkdir()

    def write(self, folder, pixels, name="leaf.png"):
        Image.fromarray(np.array(pixels, dtype=np.uint8)).save(folder / name)

    def test_demo_json_and_no_overwrite(self):
        data = self.root / "demo"
        report = self.root / "scores.json"
        with redirect_stdout(io.StringIO()):
            main(["--demo", str(data), "--json", str(report)])
        original = report.read_bytes()
        result = json.loads(original)
        self.assertEqual([r["name"] for r in result["images"]],
                         ["empty.png", "partial.png", "perfect.png"])
        self.assertEqual(result["both_empty"], 1)
        self.assertAlmostEqual(result["macro"]["iou"], 7 / 9)
        self.assertAlmostEqual(result["macro"]["dice"], 5 / 6)
        self.assertEqual(result["micro"], dict(tp=2, fp=1, fn=1, iou=0.5, dice=2 / 3))
        self.assertEqual(result, evaluate(data / "reference", data / "prediction"))
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            main([str(data / "reference"), str(data / "prediction"), "--json", str(report)])
        self.assertEqual(original, report.read_bytes())

    def test_one_sided_empty_and_disjoint(self):
        for ref, pred, fp, fn in [
            ([255, 0], [0, 0], 0, 1),
            ([0, 0], [255, 0], 1, 0),
            ([0, 255], [255, 0], 1, 1),
        ]:
            with self.subTest(ref=ref, pred=pred):
                self.write(self.ref, [ref])
                self.write(self.pred, [pred])
                result = evaluate(self.ref, self.pred)
                self.assertEqual(result["both_empty"], 0)
                self.assertEqual(result["micro"], dict(tp=0, fp=fp, fn=fn, iou=0, dice=0))

    def test_export_overlap(self):
        def fake(path, on_mask):
            on_mask(np.array([[True, True, False, False]]))
            on_mask(np.array([[False, True, True, False]]))
            return None, 2, 3, (4, 1)

        self.write(self.ref, [[255, 255, 0, 0]])
        dest = self.pred / "leaf.png"
        export_masks("leaf.jpg", self.root / "instances", fake, union_path=dest)
        self.assertEqual(evaluate(self.ref, self.pred)["micro"],
                         dict(tp=2, fp=1, fn=0, iou=2 / 3, dice=0.8))
        with self.assertRaises(ValueError):
            export_masks("leaf.jpg", self.root / "retry", fake, union_path=dest)

    def test_no_detection_is_a_real_mask(self):
        self.write(self.ref, [[0, 0, 0], [0, 0, 0]])
        export_masks("leaf.jpg", self.root / "instances",
                     lambda *a, **kw: (None, 0, 0, (3, 2)), union_path=self.pred / "leaf.png")
        result = evaluate(self.ref, self.pred)
        self.assertEqual(result["both_empty"], 1)
        self.assertEqual(result["micro"], dict(tp=0, fp=0, fn=0, iou=1, dice=1))

    def test_invalid_coverage_never_publishes_prediction(self):
        dest = self.pred / "leaf.png"
        with self.assertRaisesRegex(ValueError, "coverage"):
            export_masks("leaf.jpg", self.root / "instances",
                         lambda *a, **kw: (None, 0, 1, (2, 1)), union_path=dest)
        self.assertFalse(dest.exists())

    def test_missing_extra_and_empty(self):
        with self.assertRaisesRegex(ValueError, "No mask pairs"):
            evaluate(self.ref, self.pred)
        with self.assertRaisesRegex(ValueError, "distinct"):
            evaluate(self.ref, self.ref)
        self.write(self.ref, [[0]])
        self.write(self.pred, [[0]], "Leaf.png")
        with self.assertRaisesRegex(ValueError, "leaf.png.*Leaf.png"):
            evaluate(self.ref, self.pred)

    def test_wrong_geometry_fails_before_json(self):
        self.write(self.ref, [[0, 255]])
        self.write(self.pred, [[0], [255]])
        report = self.root / "scores.json"
        with redirect_stderr(io.StringIO()) as err, self.assertRaises(SystemExit) as status:
            main([str(self.ref), str(self.pred), "--json", str(report)])
        self.assertIn("leaf.png shape mismatch", err.getvalue())
        self.assertEqual(status.exception.code, 2)
        self.assertFalse(report.exists())

    def test_corrupt_color_and_nonbinary(self):
        self.write(self.ref, [[0]])
        (self.pred / "leaf.png").write_bytes(b"broken")
        with self.assertRaisesRegex(ValueError, "Invalid mask.*leaf.png"):
            evaluate(self.ref, self.pred)
        for bad in ([[1]], [[128]], [[[255, 255, 255]]]):
            self.write(self.pred, bad)
            with self.assertRaisesRegex(ValueError, "Invalid mask.*leaf.png"):
                evaluate(self.ref, self.pred)

    def test_reject_nested_data(self):
        (self.ref / "unpaired").mkdir()
        with self.assertRaisesRegex(ValueError, "flat PNG"):
            evaluate(self.ref, self.pred)

    def test_scene_rates_count_images_and_keep_total_misses(self):
        for name, truth, guess in [
            ("miss.png", [255, 0], [0, 0]),
            ("hit.png", [255, 255], [255, 255]),
            ("alarm.png", [0, 0], [255, 255]),
            ("clean.png", [0, 0], [0, 0]),
        ]:
            self.write(self.ref, [truth], name)
            self.write(self.pred, [guess], name)
        report = evaluate(self.ref, self.pred)
        self.assertEqual(report["scenes"], {
            "positive_images": 2, "positive_macro": {"iou": .5, "dice": .5},
            "empty_references": 2, "false_alarm_images": 1, "false_alarm_rate": .5,
        })

    def test_absent_groups_are_undefined(self):
        for pixel in (0, 255):
            self.write(self.ref, [[pixel]])
            self.write(self.pred, [[pixel]])
            scenes = evaluate(self.ref, self.pred)["scenes"]
            self.assertIsNone(scenes["false_alarm_rate" if pixel else "positive_macro"])
            output = io.StringIO()
            with redirect_stdout(output):
                main([str(self.ref), str(self.pred), "--scenes"])
            self.assertIn("n/a", output.getvalue())

    def test_scene_demo(self):
        output = io.StringIO()
        with redirect_stdout(output):
            main(["--demo", str(self.root / "fixture"), "--scenes"])
        self.assertIn("Leaf present (2)  IoU 0.6667  Dice 0.7500", output.getvalue())
        self.assertIn("Empty reference false alarms  0/1 (0.0%)", output.getvalue())
