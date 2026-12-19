"""Deterministic mock arrays, timing faults and Parquet round trips."""

import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from mock.generate import Archive, barra_arrays, emit_daily_group, make_ridge_day, ridge_arrays, trading_calendar

from ..fixtures import ROOT, manifest


class MockTests(unittest.TestCase):
    def test_deterministic_per_day(self):
        for f, args in [(barra_arrays, (5, 16, 3, 6, 3, 0.75)), (ridge_arrays, (5, 16, 5, 0.8))]:
            a = f(*args)
            b = f(*args)
            for x, y in zip(a, b):
                np.testing.assert_array_equal(x, y)

    def test_shared_masks(self):
        _, _, _, y = barra_arrays(0, 12, 3, 6, 3, 0.75)
        np.testing.assert_array_equal(np.isnan(y[:, 0]), np.isnan(y[:, 3]))
        self.assertEqual(np.isfinite(y[:, 0]).sum(), 9)

    def test_calendar_holiday(self):
        cal = trading_calendar(20)
        self.assertTrue(all(d.weekday() < 5 for d in cal))
        self.assertNotIn("2020-01-20", [d.isoformat() for d in cal])

    def test_timing_fault_and_revision(self):
        cal = trading_calendar(20)
        a = Archive(Path("dry-only"), cal, "timing", True)
        data = {"instrument_id": np.arange(4), "alpha_000": np.arange(4.0)}
        emit_daily_group(a, "barra/raw_alpha", 2, data, timing_target=True)
        emit_daily_group(a, "barra/raw_alpha", 5, data, timing_target=True)
        emit_daily_group(a, "barra/raw_alpha", 6, data, timing_target=True)
        emit_daily_group(a, "barra/raw_alpha", 7, data, timing_target=True)
        missing, late, initial, revision, empty = a.first_entries
        self.assertEqual(missing["status"], "missing")
        self.assertIsNone(missing["path"])
        self.assertEqual(late["available_time"], cal[6].isoformat() + "T12:00:00+08:00")
        self.assertEqual(initial["file_day"], revision["file_day"])
        self.assertNotEqual(initial["path"], revision["path"])
        self.assertEqual(empty["status"], "committed")
        self.assertEqual(empty["row_count"], 0)

    def test_label_available_only_after_gap(self):
        cal = trading_calendar(25)
        a = Archive(Path("dry-only"), cal, "base", True)
        p = {"n": 6, "k": 3, "gap": 6}
        make_ridge_day(a, 0, p, 261218, 0.8)
        label = next(e for e in a.first_entries if e["dataset"] == "ridge/label")
        self.assertEqual(label["sample_data_day"], cal[0].isoformat())
        self.assertEqual(label["available_time"], cal[6].isoformat() + "T18:00:00+08:00")


@unittest.skipUnless(importlib.util.find_spec("polars"), "Install Polars for Parquet roundtrip")
class ParquetRoundtripTests(unittest.TestCase):
    def check_fixture(self, case, scenario, expected):
        import polars as pl

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "fixture"
            cmd = [
                sys.executable,
                str(ROOT / "mock/generate.py"),
                "--case",
                case,
                "--profile",
                "tiny",
                "--scenario",
                scenario,
                "--out",
                str(root),
            ]
            p = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, check=True)
            report = json.loads(p.stdout)
            self.assertEqual(report, json.loads((root / "run_manifest.json").read_text()))
            self.assertEqual(report["status"], "complete")
            entries = manifest(root)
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
