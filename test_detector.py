"""Exercise the prediction boundary without importing a model runtime."""
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

import detector


class DetectorTests(unittest.TestCase):
    def setUp(self):
        self.image = np.zeros((2, 3, 3), dtype=np.uint8)
        self.model = Mock()
        self.cv = Mock()
        self.cv.imread.return_value = self.image

    def predict(self, *arrays):
        masks = []
        for array in arrays:
            item = Mock()
            item.cpu.return_value.numpy.return_value = np.array(array)
            masks.append(item)
        self.model.predict.return_value = [SimpleNamespace(
            masks=SimpleNamespace(data=masks) if masks else None)]

    def test_missing_weights_fail_before_runtime_import(self):
        with patch.object(detector.os.path, "isfile", return_value=False):
            with self.assertRaisesRegex(FileNotFoundError, "resources/model.pt"):
                detector.load_model()

    def test_measure_only_skips_rendering(self):
        self.predict([[1, .5, 0], [0, 0, 0]], [[1, 1, 0], [0, 0, 0]])
        masks = []
        with patch.dict(sys.modules, cv2=self.cv), patch.object(detector, "load_model", return_value=self.model):
            output = detector.measure_file("demo", on_mask=masks.append)
        self.assertEqual(output, (None, 2, 2, (3, 2)))
        self.assertEqual(len(masks), 2)
        self.assertFalse(masks[0][0, 1])
        self.assertTrue(self.model.predict.call_args.kwargs["retina_masks"])
        self.cv.putText.assert_not_called()

    def test_saturating_green_overlay(self):
        self.predict([[1, 0, 0], [0, 1, 0]])
        self.image[0, 0, 1] = 200
        with patch.dict(sys.modules, cv2=self.cv), patch.object(detector, "load_model", return_value=self.model):
            image, *_ = detector.detect_leaves("demo")
        np.testing.assert_array_equal(image[:, :, 1], [[255, 0, 0], [0, 128, 0]])

    def test_no_leaves_and_bad_geometry(self):
        self.predict()
        count, mask = detector.measure(self.image, self.model)
        self.assertEqual(count, 0)
        self.assertFalse(mask.any())
        self.predict([[1, 1, 1]])
        with self.assertRaisesRegex(ValueError, "dimensions"):
            detector.measure(self.image, self.model, self.fail)
