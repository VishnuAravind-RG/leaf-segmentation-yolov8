import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

from export_masks import export_masks


class ExportTests(unittest.TestCase):
    def test_png_roundtrip_and_overlap(self):
        def simulate(path, on_mask):
            on_mask(np.array([[True, True, False, False]]))
            on_mask(np.array([[False, True, True, False]]))
            return None, 2, 3, (4, 1)

        with TemporaryDirectory() as tmp:
            folder = Path(tmp) / "sample"
            self.assertEqual(export_masks("sample.jpg", folder, simulate), (2, 3, 4))
            arrays = []
            for path in sorted(folder.glob("*.png")):
                with Image.open(path) as mask:
                    self.assertEqual(mask.mode, "L")
                    arrays.append(np.array(mask))
            np.testing.assert_array_equal(arrays[0], [[255, 255, 0, 0]])
            np.testing.assert_array_equal(arrays[1], [[0, 255, 255, 0]])
            with self.assertRaises(FileExistsError):
                export_masks("sample.jpg", folder, simulate)

    def test_no_detections(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp) / "empty"
            result = export_masks("empty.jpg", folder, lambda *a, **kw: (None, 0, 0, (4, 3)))
            self.assertEqual(result, (0, 0, 12))
            self.assertFalse(list(folder.iterdir()))
