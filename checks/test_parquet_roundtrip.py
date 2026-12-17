"""Optional actual IO verification of the self-contained mock generator."""
import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

@unittest.skipUnless(importlib.util.find_spec("polars"), "Install Polars for Parquet roundtrip")
class ParquetRoundtripTests(unittest.TestCase):
    def check_fixture(self, case, scenario, expected):
        import polars as pl
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "fixture"
            cmd = [sys.executable, str(ROOT / "mock/generate.py"), "--case", case,
                   "--profile", "tiny", "--scenario", scenario, "--out", str(root)]
            p = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, check=True)
            report = json.loads(p.stdout)
            self.assertEqual(report, json.loads((root / "run_manifest.json").read_text()))
            self.assertEqual(report["status"], "complete")
            entries = [json.loads(line) for line in (root / "partitions.jsonl").read_text().splitlines()]
            counts = [0, 0, 0, 0]  # files, rows, committed-empty, declared missing
            seen = set()
            for e in entries:
                self.assertNotIn(e["snapshot_id"], seen)
                seen.add(e["snapshot_id"])
                if e["status"] == "missing":
                    self.assertIsNone(e["path"])
                    counts[3] += 1
                    continue
                self.assertEqual(e["status"], "committed")
                data = pl.read_parquet(root / e["path"])
                self.assertEqual(data.height, e["row_count"])
                self.assertIn("instrument_id", data.columns)
                self.assertEqual(data.schema["date"], pl.String)
                self.assertEqual(data.schema["available_time"], pl.String)
                self.assertEqual(data.schema["revision_id"], pl.String)
                if data.height:
                    self.assertEqual(data["date"].unique().to_list(), [e["file_day"]])
                    self.assertEqual(data["available_time"].unique().to_list(), [e["available_time"]])
                    self.assertEqual(data["revision_id"].unique().to_list(), [e["revision_id"]])
                counts[0] += 1
                counts[1] += data.height
                counts[2] += int(data.height == 0)
            self.assertEqual(tuple(counts), expected)
            self.assertEqual(len(list(root.rglob("*.parquet"))), counts[0])
            before = (root / "partitions.jsonl").read_bytes()
            self.assertNotEqual(subprocess.run(cmd, cwd=ROOT, capture_output=True).returncode, 0)
            self.assertEqual((root / "partitions.jsonl").read_bytes(), before)

    def test_barra_timing(self):
        self.check_fixture("barra", "timing", (25, 272, 1, 2))

    def test_ridge_timing(self):
        self.check_fixture("ridge", "timing", (67, 388, 1, 2))

    def test_barra_invalid(self):
        self.check_fixture("barra", "invalid", (26, 298, 0, 0))


if __name__ == "__main__":
    unittest.main()
