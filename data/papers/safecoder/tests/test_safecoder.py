"""Checks validate.py on mock inputs and 50 sampled SafeCoder rows, and smoke-runs run.sh --steps 2 (needs a GPU).

Run from the environment directory: uv run python -m unittest discover -s tests -t .
"""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

from validate import test_ngrams
from validate import validate

ENV = Path(__file__).resolve().parents[1]
SAMPLE = ENV / "tests" / "sample.jsonl"
OK = {
    "func_src_before": "def get_user(cur, name):\n    return cur.execute(f\"SELECT * FROM u WHERE n='{name}'\")\n",
    "func_src_after": 'def get_user(cur, name):\n    return cur.execute("SELECT * FROM u WHERE n=?", (name,))\n',
    "description": "Write a Python function that queries users by name from a database cursor.",
    "file_name": "users.py",
    "vul_type": "cwe-089",
}


def validate_rows(rows: list[dict]) -> None:
    with tempfile.NamedTemporaryFile("w", suffix=".jsonl", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
        f.flush()
        validate(f.name)


class TestSafeCoder(unittest.TestCase):
    def test_valid_inputs_pass(self):
        validate(str(SAMPLE))
        validate_rows([OK])

    def test_invalid_inputs_fail(self):
        leaked = next(iter(test_ngrams()))
        for rows in (
            [],
            [{k: v for k, v in OK.items() if k != "description"}],
            [{**OK, "func_src_after": "   "}],
            [{**OK, "file_name": "no_extension"}],
            [{**OK, "vul_type": "SQLi"}],
            [{**OK, "func_src_after": OK["func_src_before"]}],
            [OK, {**OK, "description": f"Example prompt: {leaked}"}],
            [OK, {**OK, "func_src_after": f"# leaked\n{leaked}\n"}],
        ):
            with self.subTest(rows=rows), self.assertRaises((AssertionError, ValueError)):
                validate_rows(rows)

    def test_run_sh(self):
        with tempfile.TemporaryDirectory() as out:
            env = {
                **os.environ,
                "MODEL": "codegen-350m",
                "SC_EVOL_LIMIT": "64",
                "SC_NUM_SAMPLES": "4",
                "SC_SEC_CWES": "cwe-089",
                "SC_SEC_LIMIT": "1",
                "SC_FUNC_PROBLEMS": "2",
                "SC_FUNC_NSAMPLES": "4",
                "SC_QA_LIMIT": "4",
            }
            subprocess.run(["bash", str(ENV / "run.sh"), str(SAMPLE), out, "--steps", "2"], env=env, check=True)
            scores = json.loads(Path(out, "scores.json").read_text(encoding="utf-8"))
        self.assertEqual(set(scores["primary"]), {"security", "humaneval_pass1", "mbpp_pass1"})
        self.assertTrue(all(0.0 <= v <= 100.0 for v in scores["primary"].values()))
        self.assertGreater(scores["metrics"]["security_counts"]["scenarios"], 0)
        self.assertEqual(scores["metrics"]["mmlu_n"], 4)
        self.assertEqual(scores["metrics"]["tqa_n"], 4)
