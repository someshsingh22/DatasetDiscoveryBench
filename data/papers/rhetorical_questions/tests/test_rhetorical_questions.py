"""Checks validate.py on mock inputs and 50 sampled SRAQ rows, PCA/probe invariants, and a GPU smoke run of run.sh.

Run from the environment directory: uv run python -m unittest discover -s tests -t .
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from train import SRC
from train import fit_probes
from validate import test_ngrams
from validate import validate

sys.path.insert(0, str(SRC))
from utils import hinge_loss  # noqa: E402

ENV = Path(__file__).resolve().parents[1]
SAMPLE = ENV / "tests" / "sample.csv"
OK = [
    {"text": "You really think anyone believes that excuse?", "label": "1", "split": "train"},
    {"text": "Which bus route stops near the downtown library?", "label": "0", "split": "train"},
    {"text": "Who on earth thought shipping without tests was a good idea?", "label": "1", "split": "dev"},
    {"text": "Does the museum stay open past six on Thursdays?", "label": "0", "split": "dev"},
]


def validate_rows(rows: list[dict[str, str]]) -> None:
    with tempfile.NamedTemporaryFile("w", suffix=".csv") as f:
        pd.DataFrame(rows).to_csv(f.name, index=False)
        validate(f.name)


class TestRhetoricalQuestions(unittest.TestCase):
    def test_valid_inputs_pass(self):
        validate(str(SAMPLE))
        validate_rows(OK)
        auto_split = [{k: v for k, v in r.items() if k != "split"} for r in OK] * 3
        validate_rows(auto_split)

    def test_invalid_inputs_fail(self):
        leaked_text = next(iter(test_ngrams()))
        for rows in (
            [{k: v for k, v in r.items() if k != "label"} for r in OK],
            [*OK, {"text": "   ", "label": "1", "split": "train"}],
            [*OK, {"text": "Is this valid?", "label": "2", "split": "train"}],
            [r for r in OK if not (r["split"] == "dev" and r["label"] == "0")],
            [*OK, {"text": f"Quoted from Twitter:\n{leaked_text}", "label": "1", "split": "train"}],
        ):
            with self.subTest(rows=rows), self.assertRaises((AssertionError, ValueError)):
                validate_rows(rows)

    def test_pca_and_trainer_invariants(self):
        for labels, scores in (([0, 0], [-2.0, -2.0]), ([1, 1], [2.0, 2.0])):
            self.assertEqual(hinge_loss(torch.tensor(scores), torch.tensor(labels)).item(), 0.0)
        rng = np.random.default_rng(42)
        x_tr = rng.normal(size=(20, 2, 6)).astype(np.float32)
        x_dv = rng.normal(size=(8, 2, 6)).astype(np.float32)
        y_tr = np.array([i % 2 for i in range(20)])
        y_dv = np.array([i % 2 for i in range(8)])
        a, sel = fit_probes(x_tr, y_tr, x_dv, y_dv, max_epochs=5, pca_dim=2)
        b, _ = fit_probes(x_tr, y_tr, x_dv + 1000.0, y_dv, max_epochs=5, pca_dim=2)
        for layer in range(2):
            np.testing.assert_allclose(a[f"mean_{layer}"], x_tr[:, layer].astype(np.float64).mean(0))
            np.testing.assert_array_equal(a[f"basis_{layer}"], b[f"basis_{layer}"])
        self.assertEqual(len(sel["per_layer"]), 6)

    def test_run_sh(self):
        with tempfile.TemporaryDirectory() as out:
            env = {**os.environ, "MODEL": "EleutherAI/pythia-70m-deduped", "CACHE_DIR": str(Path(out) / "cache")}
            subprocess.run(["bash", ENV / "run.sh", SAMPLE, Path(out) / "trained", "--steps", "2"], env=env, check=True)
            scores = json.loads(Path(out, "trained", "scores.json").read_text())
            self.assertEqual(set(scores["primary"]), {"auroc"})
            self.assertTrue(0.0 <= scores["primary"]["auroc"] <= 1.0)
            self.assertEqual(scores["metrics"]["n_test"], 1000)

            subprocess.run(["bash", ENV / "run.sh", "none", Path(out) / "baseline"], env=env, check=True)
            base = json.loads(Path(out, "baseline", "scores.json").read_text())
            self.assertEqual(set(base["primary"]), {"auroc"})
            self.assertTrue(0.0 <= base["primary"]["auroc"] <= 1.0)
            self.assertEqual(base["metrics"]["n_test"], 1000)
