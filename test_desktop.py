"""Use QT_QPA_PLATFORM=offscreen to test the actual widgets without a display."""
import os
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
try:
    from PyQt5.QtGui import QImage
    from PyQt5.QtWidgets import QApplication, QFileDialog
    from main import LeafCounterApp
except ModuleNotFoundError as exc:
    if exc.name != "PyQt5":
        raise
    raise unittest.SkipTest("Install PyQt5 to run widget tests")


def result():
    return np.full((20, 40, 3), [0, 0, 255], dtype=np.uint8), 2, 200, (40, 20)


class DesktopTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = os.path.join(temp.name, "input.png")
        img = QImage(40, 20, QImage.Format_RGB32)
        img.fill(0)
        self.assertTrue(img.save(self.path))
        self.gate = threading.Event()
        self.window = LeafCounterApp(self.delayed)
        self.window.show()
        self.window.load_image(self.path)

    def delayed(self, path):
        self.thread = threading.get_ident()
        self.gate.wait(3)
        return result()

    def finish(self):
        self.gate.set()
        deadline = time.monotonic() + 5
        while self.window.job and time.monotonic() < deadline:
            self.app.processEvents()
            time.sleep(0.002)
        self.assertIsNone(self.window.job)

    def tearDown(self):
        self.finish()
        self.window.close()

    def test_nonblocking_compare_resize_save(self):
        w = self.window
        w.count_button.click()
        self.assertFalse(w.save_button.isEnabled())
        self.assertFalse(w.count_button.isEnabled())
        self.finish()
        self.assertNotEqual(self.thread, threading.get_ident())
        self.assertIn("25.00%", w.pixel_label.text())
        w.resize(670, 460)
        self.app.processEvents()
        self.assertLessEqual(w.image_label.pixmap().width(), w.image_label.width())
        w.compare_button.click()
        self.assertIn("Original", w.image_label.accessibleName())
        path = self.path + ".png"
        with patch.object(QFileDialog, 'getSaveFileName', return_value=(path, '')):
            w.save_button.click()
        saved = QImage(path)
        self.assertEqual((saved.width(), saved.height()), (40, 20))
        self.assertEqual(saved.pixelColor(0, 0).red(), 255)

    def test_reselection_discards_stale_result_even_for_same_path(self):
        w = self.window
        w.count_leaves()
        w.load_image(self.path)
        self.finish()
        self.assertIsNone(w.result_img)
        self.assertFalse(w.save_button.isEnabled())
        self.assertTrue(w.count_button.isEnabled())

    def test_failed_run_can_retry(self):
        w = self.window
        w.detect = lambda path: 1 / 0
        w.count_leaves()
        self.finish()
        self.assertIn("failed", w.status.text())
        self.assertFalse(w.save_button.isEnabled())
        w.detect = self.delayed
        w.count_button.click()
        self.finish()
        self.assertTrue(w.save_button.isEnabled())

    def test_close_waits_for_worker(self):
        w = self.window
        w.count_leaves()
        self.assertFalse(w.close())
        self.finish()
        self.assertFalse(w.isVisible())
        self.assertIsNone(w.result_img)
