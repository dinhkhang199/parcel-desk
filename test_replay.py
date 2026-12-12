"""Local regression tests. No model run, cloud DSN or account required."""
import contextlib
import io
import json
from pathlib import Path
import shutil
import tempfile
import unittest

from check_evidence import verify
from parcel import extract_ids

ROOT = Path(__file__).resolve().parent


class Replay(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.run_dir = Path(temp.name) / "fixture"
        shutil.copytree(ROOT / "recorded", self.run_dir)
        self.path = self.run_dir / "results.json"
        self.rows = json.loads(self.path.read_text(encoding="utf8"))

    def reject(self):
        csv = self.run_dir / "trace-index.csv"
        old = csv.read_bytes()
        with self.assertRaises(ValueError):
            verify(self.run_dir)
        self.assertEqual(csv.read_bytes(), old)

    def test_recording(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            verify(self.run_dir)
        self.assertIn("Verified 21 trace IDs and 44 spans", out.getvalue())

    def test_copy(self):
        self.path.write_text(json.dumps(self.rows + [self.rows[0]]))
        self.reject()

    def test_missing(self):
        self.path.write_text(json.dumps(self.rows[:-1]))
        self.reject()

    def test_duplicate_field(self):
        self.path.write_text(self.path.read_text().replace('"correct": false', '"correct": true, "correct": false', 1))
        self.reject()

    def test_alterations(self):
        for field, value in [("query", "unrelated"), ("expected", "yes"), ("correct", True),
                             ("tool_calls", True), ("elapsed_ms", -2), ("input_tokens", 99),
                             ("answer", "something else"), ("output_tokens", 4.5)]:
            with self.subTest(field=field):
                self.path.write_text(json.dumps([{**self.rows[0], field: value}] + self.rows[1:]))
                self.reject()

    def test_spans(self):
        folder = self.run_dir / "envelopes"
        item = next(folder.glob("*.envelope"))
        shutil.copy(item, folder / "copy.envelope")
        self.reject()

    def test_boundaries(self):
        for text in ["PX-1042９", "đPX-1042", "PX-1042\u0301", "PX-1042\u200d3",
                     "5PX-1042", "PX-1042-1", "_PX-1042", "PX-10421", "PX-１０４２"]:
            with self.subTest(text=text):
                self.assertEqual(extract_ids(text, "fixed"), [])
        self.assertEqual(extract_ids("“px-1042”, PX-1042。", "fixed"), ["PX-1042"])
        self.assertEqual(extract_ids("PX-1042, (PX-2186)", "fixed"), ["PX-1042", "PX-2186"])


if __name__ == "__main__":
    unittest.main()
