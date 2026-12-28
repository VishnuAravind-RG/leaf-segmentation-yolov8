import csv
import io
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from tempfile import TemporaryDirectory

from batch_coverage import export, main


class ReportTests(unittest.TestCase):
    def test_folder_order_filter_and_bad_image(self):
        def detect(path):
            if path.endswith("a.png"):
                raise ValueError("unreadable")
            return None, 3, 6, (4, 3)

        with TemporaryDirectory() as folder:
            for name in ("b.JPG", "a.png", "skip.txt"):
                (Path(folder) / name).touch()
            report = Path(folder) / "results.csv"
            self.assertEqual(main([folder, str(report)], detect), 1)
            with report.open(newline="") as rows:
                first, second = csv.DictReader(rows)
            self.assertEqual(first["status"], "ValueError")
            self.assertEqual(second["image"], "b.JPG")
            self.assertEqual(second["coverage_percent"], "50.0000")
            original = report.read_bytes()
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                main([folder, str(report)], detect)
            self.assertEqual(report.read_bytes(), original)

    def test_zero_leaves_and_spreadsheet_safe_names(self):
        output = io.StringIO()
        self.assertEqual(export([Path("=1.png")], output, lambda _: (None, 0, 0, (2, 2))), 0)
        row = next(csv.DictReader(io.StringIO(output.getvalue())))
        self.assertEqual(row["image"], "'=1.png")
        self.assertEqual(row["coverage_percent"], "0.0000")

    def test_invalid_coverage(self):
        stream = io.StringIO()
        self.assertEqual(export([Path("x.jpg")], stream, lambda _: (None, 1, 5, (2, 2))), 1)
        self.assertIn("ValueError", stream.getvalue())
