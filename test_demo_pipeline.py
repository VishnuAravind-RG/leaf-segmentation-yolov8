import csv
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from demo_pipeline import demo
from evaluate_masks import evaluate, load_mask


class DemoTests(unittest.TestCase):
    def test_coverage_and_export_agree(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "sample"
            demo(path)
            with (path / "coverage.csv").open() as stream:
                row, = csv.DictReader(stream)
            a, b = map(load_mask, sorted((path / "instances").glob("*.png")))
            self.assertTrue((a & b).any())
            union = load_mask(path / "predictions" / "scene.png")
            np.testing.assert_array_equal(union, a | b)
            self.assertEqual(int(row["visible_pixels"]), int(union.sum()))
            self.assertEqual(row["instances"], "2")
            scores = json.loads((path / "scores.json").read_text())
            self.assertEqual(scores, evaluate(path / "reference", path / "predictions"))
            self.assertGreater(scores["micro"]["fp"], 0)
            self.assertGreater(scores["micro"]["fn"], 0)
            with self.assertRaises(FileExistsError):
                demo(path)
