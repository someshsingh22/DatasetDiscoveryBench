"""Checks validate.py on mock valid/invalid rows and 50 sampled rows, and smoke-runs run.sh --steps 2 (needs GPU + D4J).

Run from the environment directory: uv run python -m unittest discover -s tests -t .
"""

from __future__ import annotations

import csv
import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from validate import test_ngrams
from validate import validate

ENV = Path(__file__).resolve().parents[1]
SAMPLE = ENV / "tests" / "sample.csv"
OK = {
    "src_fm": "public int sumRange(int a, int b) { int s = 0; for (int i = a; i <= b; i++) s += i; return s; }",
    "target": "@Test public void testSumRange() { assertEquals(6, new RangeUtil().sumRange(1, 3)); }",
}
ROWS = [{**OK, "src_fm": OK["src_fm"].replace("sumRange", f"sumRange{i}")} for i in range(20)]


def validate_rows(rows: list[dict[str, str]]) -> None:
    with tempfile.NamedTemporaryFile("w", suffix=".csv") as f:
        pd.DataFrame(rows).to_csv(f.name, index=False, quoting=csv.QUOTE_ALL)
        validate(f.name)


class TestCleanTest(unittest.TestCase):
    def test_valid_inputs_pass(self):
        validate(str(SAMPLE))
        validate_rows(ROWS)

    def test_invalid_inputs_fail(self):
        leaked = next(iter(test_ngrams()))
        for rows in (
            ROWS[:19],
            [{k: v for k, v in row.items() if k != "target"} for row in ROWS],
            [*ROWS, {**OK, "src_fm": "  "}],
            [*ROWS, {**OK, "target": ""}],
            [*ROWS, {**OK, "target": f"// copied\n{leaked}"}],
        ):
            with self.subTest(row=rows[-1]), self.assertRaises((AssertionError, ValueError)):
                validate_rows(rows)

    def test_run_sh(self):
        with tempfile.TemporaryDirectory() as out:
            env = {
                **os.environ,
                "MODEL": "Maykeye/TinyLLama-v0",  # hidden_size=64 (bitsandbytes 8-bit requires >=32)
                "BATCH_SIZE": "2",
                "GRAD_ACCUM": "1",
                "SEQ_LENGTH": "128",
                "EVAL_LIMIT": "4",
                "EVAL_SHARDS": "2",
            }
            subprocess.run(["bash", ENV / "run.sh", SAMPLE, out, "--steps", "2"], env=env, check=True)
            scores = json.loads(Path(out, "scores.json").read_text())
        self.assertEqual(
            set(scores["primary"]), {"compile_pass_rate", "line_coverage", "branch_coverage", "bugs_detected"}
        )
        self.assertTrue(0 <= scores["primary"]["compile_pass_rate"] <= 1)
        self.assertTrue(0 <= scores["primary"]["line_coverage"] <= 1)
        self.assertTrue(0 <= scores["primary"]["branch_coverage"] <= 1)
        self.assertGreaterEqual(scores["primary"]["bugs_detected"], 0)
        self.assertIn("coverage", scores["metrics"])
        self.assertIn("bug_detection", scores["metrics"])
