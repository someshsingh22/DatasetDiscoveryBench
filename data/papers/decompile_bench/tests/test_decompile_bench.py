"""Checks validate.py on mock rows and 50 sampled Decompile-Bench rows, and smoke-runs run.sh --steps 2 on GPU.

Run from the environment directory: uv run python -m unittest discover -s tests -t .
"""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

from eval import SPLITS
from eval import load_split
from validate import ngrams
from validate import validate

ENV = Path(__file__).resolve().parents[1]
SAMPLE = ENV / "tests" / "sample.jsonl"
OK = {
    "asm": "add_two:\nendbr64\nlea    (%rdi,%rsi,1),%eax\nretq",
    "code": "int add_two(int a, int b) {\n    return a + b;\n}",
}


def validate_rows(rows: list[object]) -> None:
    with tempfile.NamedTemporaryFile("w", suffix=".jsonl", encoding="utf-8") as f:
        for row in rows:
            f.write((row if isinstance(row, str) else json.dumps(row)) + "\n")
        f.flush()
        validate(f.name)


class TestDecompileBench(unittest.TestCase):
    def test_valid_inputs_pass(self):
        validate(str(SAMPLE))
        validate_rows([OK])

    def test_invalid_inputs_fail(self):
        leaked = {split: next(r["func"] for r in load_split(split) if ngrams(r["func"])) for split in SPLITS}
        cases = (
            [],
            ["not-json"],
            [{"asm": OK["asm"]}],
            [{**OK, "asm": "   "}],
            [{**OK, "code": ""}],
            [OK, {**OK, "code": leaked["humaneval"]}],
            [OK, {**OK, "code": leaked["mbpp"]}],
            [OK, {**OK, "code": f"// wrapper\n{leaked['github']}"}],
        )
        for rows in cases:
            with self.subTest(rows=rows), self.assertRaises((AssertionError, ValueError)):
                validate_rows(rows)

    def test_run_sh(self):
        with tempfile.TemporaryDirectory() as out:
            smoke_sub = Path(out, "smoke_sub.jsonl")
            smoke_sub.write_text(SAMPLE.read_text(encoding="utf-8") * 3, encoding="utf-8")  # 150 rows > 2 * batch 64
            env = {**os.environ, "MODEL": "HuggingFaceTB/SmolLM2-135M", "EVAL_LIMIT": "16"}
            subprocess.run(["bash", ENV / "run.sh", smoke_sub, out, "--steps", "2"], env=env, check=True)
            scores = json.loads(Path(out, "scores.json").read_text(encoding="utf-8"))
        expected_primary = {
            "humaneval_re_exec",
            "mbpp_re_exec",
            "humaneval_edit_sim",
            "mbpp_edit_sim",
            "github_edit_sim",
        }
        self.assertEqual(set(scores["primary"]), expected_primary)
        self.assertTrue(all(0 <= v <= 1 for v in scores["primary"].values()))
        for split in SPLITS:
            self.assertEqual(scores["metrics"][split]["n"], 16)
