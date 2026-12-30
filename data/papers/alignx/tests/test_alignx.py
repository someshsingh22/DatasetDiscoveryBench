"""Checks validate.py on mock inputs and 50 sampled AlignX rows, and smoke-runs run.sh --steps 2 and run.sh none
end to end on a tiny Llama checkpoint (needs a GPU).

Run from the environment directory: uv run python -m unittest discover -s tests -t .
"""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

from transformers import AutoTokenizer
from transformers import LlamaConfig
from transformers import LlamaForCausalLM

from validate import test_ngrams
from validate import validate

ENV = Path(__file__).resolve().parents[1]
SAMPLE = ENV / "tests" / "sample.jsonl"
OK = {
    "profile": "Prefers concise, practical explanations with concrete steps.",
    "prompt": "How can I keep my desk organized while working from home?",
    "chosen": "Clear everything off at the end of the day and keep only a notebook and pen within reach.",
    "rejected": "Organization is a deeply personal journey that reflects broader habits around mindfulness and space.",
}


def validate_rows(rows: list[dict[str, str]]) -> None:
    with tempfile.NamedTemporaryFile("w", suffix=".jsonl", encoding="utf-8") as f:
        f.write("".join(json.dumps(r) + "\n" for r in rows))
        f.flush()
        validate(f.name)


class TestAlignX(unittest.TestCase):
    def test_valid_inputs_pass(self):
        validate(str(SAMPLE))
        validate_rows([OK])

    def test_invalid_inputs_fail(self):
        leaked_text = next(iter(test_ngrams()))
        for rows in (
            [{k: v for k, v in OK.items() if k != "profile"}],
            [OK, {**OK, "prompt": "   "}],
            [OK, {**OK, "rejected": OK["chosen"]}],
            [OK, {**OK, "prompt": f"Copied benchmark text:\n\n{leaked_text}"}],
        ):
            with self.subTest(rows=rows), self.assertRaises((AssertionError, ValueError)):
                validate_rows(rows)

    def test_run_sh(self):
        base = os.environ.get("BASE_TOKENIZER", "meta-llama/Llama-3.1-8B-Instruct")
        with tempfile.TemporaryDirectory() as tmp:
            tiny = Path(tmp, "tiny")
            tok = AutoTokenizer.from_pretrained(base, use_fast=True)
            cfg = LlamaConfig(
                vocab_size=len(tok),
                hidden_size=64,
                intermediate_size=128,
                num_hidden_layers=2,
                num_attention_heads=4,
                num_key_value_heads=4,
                max_position_embeddings=8192,
                bos_token_id=tok.bos_token_id,
                eos_token_id=tok.eos_token_id,
            )
            LlamaForCausalLM(cfg).save_pretrained(tiny)
            tok.save_pretrained(tiny)
            env = {**os.environ, "MODEL": str(tiny), "TRAIN_BATCH_SIZE": "8", "MICRO_BATCH_SIZE": "1"}
            out_train = Path(tmp, "out_train")
            subprocess.run(["bash", ENV / "run.sh", SAMPLE, out_train, "--steps", "2"], env=env, check=True)
            scores = json.loads((out_train / "scores.json").read_text(encoding="utf-8"))
            self.assertEqual(set(scores["primary"]), {"prism", "p_soups"})
            self.assertTrue(all(0.0 <= v <= 1.0 for v in scores["primary"].values()))
            self.assertEqual(scores["metrics"]["n"], 2647)

            out_none = Path(tmp, "out_none")
            subprocess.run(["bash", ENV / "run.sh", "none", out_none], env=env, check=True)
            none_scores = json.loads((out_none / "scores.json").read_text(encoding="utf-8"))
            self.assertEqual(none_scores["primary"], {"prism": 0.0, "p_soups": 0.0})
            self.assertEqual(none_scores["metrics"]["exact_ties"], 2647)
            self.assertEqual(none_scores["metrics"]["n"], 2647)
