"""Checks validate.py on mock valid/invalid rows and 50 sampled IR4xOR2 rows, and smoke-runs run.sh on GPU.

Run from the environment directory: uv run python -m unittest discover -s tests -t .
"""

from __future__ import annotations

import gzip
import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

from eval import BENCHMARKS
from validate import DATA
from validate import validate

ENV = Path(__file__).resolve().parents[1]
SAMPLE = ENV / "tests" / "sample.jsonl"
OK_REPLACE = {
    "input": "    public int max(int a, int b) {\n// buggy code\n//         return a < b ? a : b;\n        <FILL_ME>\n    }\n",
    "output": "        return a > b ? a : b;\n",
}
OK_DELETE = {
    "input": "    public void reset() {\n// buggy code\n//         this.count = -1;\n        <FILL_ME>\n        this.count = 0;\n    }\n",
    "output": "",
}


def validate_rows(rows: list[object]) -> None:
    with tempfile.NamedTemporaryFile("w", suffix=".jsonl", encoding="utf-8") as f:
        f.write("".join(json.dumps(r) + "\n" for r in rows))
        f.flush()
        validate(f.name)


class TestRepairLlama(unittest.TestCase):
    def test_valid_inputs_pass(self):
        validate(str(SAMPLE))
        validate_rows([OK_REPLACE, OK_DELETE])

    def test_invalid_inputs_fail(self):
        with gzip.open(DATA / "humanevaljava.jsonl.gz", "rt", encoding="utf-8") as f:
            leaked = next(
                r["fixed_code"] for line in f if (r := json.loads(line)) and len(r["fixed_code"].split()) >= 8
            )
        for rows in (
            [],
            [{"input": "", "output": "x;\n"}],
            [{"input": "    public int f() { return 1; }\n", "output": "return 2;\n"}],  # missing <FILL_ME>
            [{"input": OK_REPLACE["input"]}],  # missing output
            [{"input": OK_REPLACE["input"], "output": None}],  # non-string output
            [OK_REPLACE, {"input": f"// buggy code\n// <FILL_ME>\n{leaked}", "output": ""}],  # benchmark leak
        ):
            with self.subTest(rows=rows), self.assertRaises((AssertionError, ValueError)):
                validate_rows(rows)

    def test_run_sh(self):
        with tempfile.TemporaryDirectory() as tmp:
            env = {
                **os.environ,
                "MODEL": "hf-internal-testing/tiny-random-LlamaForCausalLM",
                "RL_EVAL_LIMIT": "2",
                "RL_NUM_BEAMS": "2",
                "RL_MAX_NEW_TOKENS": "16",
                "RL_WORKERS": "4",
            }
            subprocess.run(["bash", ENV / "run.sh", SAMPLE, Path(tmp, "out"), "--steps", "2"], env=env, check=True)
            scores = json.loads(Path(tmp, "out", "scores.json").read_text())
        expected_primary = {f"{b}_{k}" for b in BENCHMARKS for k in ("plausible", "exact_match", "ast_match")}
        self.assertEqual(set(scores["primary"]), expected_primary)
        for b in BENCHMARKS:
            n = scores["metrics"][b]["n_bugs"]
            self.assertEqual(n, 2)
            for k in ("plausible", "exact_match", "ast_match"):
                self.assertTrue(0 <= scores["primary"][f"{b}_{k}"] <= n)
