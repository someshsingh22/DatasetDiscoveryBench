"""Checks validate.py on mock inputs and 50 sampled original rows, and smoke-runs run.sh --steps 2 end to end (GPU).

Run from the environment directory: uv run python -m unittest discover -s tests -t .
"""

from __future__ import annotations

import csv
import json
import subprocess
import tempfile
import unittest
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

from eval import SYNTH_TEST
from eval import stel_paths
from validate import validate

ENV = Path(__file__).resolve().parents[1]
SAMPLE = ENV / "tests" / "sample.csv"
OK = [
    {
        "anchor": "I genuinely think sourdough tastes better after a slow overnight ferment in the fridge.",
        "positive": "Honestly, I prefer hiking before sunrise so the trail stays quiet and cool.",
        "negative": "Commercial yeast is faster and gives a much more predictable loaf every single time.",
    },
    {
        "anchor": "Has anyone tried the new commuter rail schedule since they shifted the express stops?",
        "positive": "Did you remember to back up the database snapshot before running the migration script?",
        "negative": "Yeah, the 7:40 train now skips two stations and gets downtown ten minutes sooner.",
    },
]


def validate_rows(rows: list[dict[str, str]]) -> None:
    with tempfile.NamedTemporaryFile("w", suffix=".csv") as f:
        pd.DataFrame(rows).to_csv(f.name, index=False, quoting=csv.QUOTE_ALL)
        validate(f.name)


def first_stel_text() -> str:
    dim, _ = stel_paths()
    with open(dim[0], newline="") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            text = row["Anchor 1"]
            if len(text.split()) >= 8:
                return text
    raise AssertionError("no >=8-word STEL text found")


class TestStyleDistance(unittest.TestCase):
    def test_valid_inputs_pass(self):
        validate(str(SAMPLE))
        validate_rows(OK)

    def test_invalid_inputs_fail(self):
        stel_leak = first_stel_text()
        synth_leak = next(
            r["positive"] for r in pq.read_table(SYNTH_TEST).to_pylist() if len(r["positive"].split()) >= 8
        )
        for rows in (
            [{k: v for k, v in r.items() if k != "negative"} for r in OK],
            [OK[0]],
            [*OK, {**OK[0], "positive": "   "}],
            [*OK, {**OK[0], "positive": OK[0]["anchor"]}],
            [*OK, {**OK[0], "anchor": f"Quoted verbatim: {stel_leak}"}],
            [*OK, {**OK[0], "negative": synth_leak}],
        ):
            with self.subTest(rows=rows), self.assertRaises((AssertionError, ValueError)):
                validate_rows(rows)

    def test_run_sh(self):
        with tempfile.TemporaryDirectory() as out:
            subprocess.run(["bash", ENV / "run.sh", SAMPLE, out, "--steps", "2"], check=True)
            scores = json.loads(Path(out, "scores.json").read_text())
        expected = {
            "stel_accuracy",
            "stel_or_content_accuracy",
            "synthstel_stel_accuracy",
            "synthstel_soc_accuracy",
            "av_public_roc_auc",
        }
        self.assertEqual(set(scores["primary"]), expected)
        self.assertTrue(all(0.0 <= v <= 1.0 for v in scores["primary"].values()))
        self.assertEqual(scores["metrics"]["stel_public"]["stel"]["n"], 700)
        self.assertEqual(scores["metrics"]["synthstel_derived"]["stel"]["n"], 14400)
        self.assertEqual(scores["metrics"]["av_public"]["n"], 30988)
