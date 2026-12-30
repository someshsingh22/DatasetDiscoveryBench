"""Scores trained (or untrained baseline) linear probes on the RQ Twitter test split and writes OUT/scores.json.

Usage: eval.py MODEL PROBES_DIR|none OUT
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score
from sklearn.metrics import f1_score
from sklearn.metrics import roc_auc_score

from train import SEED
from train import SRC
from train import extract_embeddings
from train import model_revision

sys.path.insert(0, str(SRC))
from model import LinearModel  # noqa: E402

RQ_CSV = Path(__file__).parent / "external_eval_data" / "RQ.csv"


def load_rq_test() -> pd.DataFrame:
    """Returns the 1,000 official RQ Twitter test rows (id, question, question_with_context, binary_label)."""
    df = pd.read_csv(RQ_CSV, dtype=str, keep_default_na=False)
    test = df[df["dataset"] == "test"].reset_index(drop=True)
    assert len(test) == 1000, f"expected 1000 RQ test rows, got {len(test)}"
    return test


def classification_metrics(y_true: np.ndarray, scores: np.ndarray) -> dict[str, float]:
    """Computes AUROC on continuous scores plus accuracy and macro-F1 at the uncalibrated 0.0 threshold."""
    preds = (scores >= 0.0).astype(int)
    return {
        "auroc": float(roc_auc_score(y_true, scores)),
        "accuracy": float(accuracy_score(y_true, preds)),
        "macro_f1": float(f1_score(y_true, preds, average="macro")),
    }


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] in ("-h", "--help"):
        print(__doc__.strip())
        sys.exit(0)
    model_name, probes_arg, out = sys.argv[1:4]
    test = load_rq_test()
    y = test["binary_label"].astype(int).to_numpy()
    rev = model_revision(model_name)
    cache = Path(os.environ["CACHE_DIR"]) if os.environ.get("CACHE_DIR") else Path(out) / "cache"
    x = extract_embeddings(list(test["question_with_context"]), model_name, rev, cache)
    if probes_arg == "none":
        num_layers, dim = x.shape[1], x.shape[2]
        layer_aurocs = []
        mid = num_layers // 2
        mid_scores = None
        for layer in range(num_layers):
            torch.manual_seed(SEED)
            w = LinearModel(dim).linear.weight.detach().numpy().reshape(-1).astype(np.float64)
            s = x[:, layer].astype(np.float64) @ w
            layer_aurocs.append(float(roc_auc_score(y, s)))
            if layer == mid:
                mid_scores = s
        selected = classification_metrics(y, mid_scores)
        metrics = {
            **selected,
            "selected": f"untrained_{mid}",
            "selected_layer": mid,
            "selected_probe": "untrained",
            "mean_layer_auroc": float(np.mean(layer_aurocs)),
            "n_test": len(test),
        }
    else:
        probes_dir = Path(probes_arg)
        meta = json.loads((probes_dir / "metadata.json").read_text())
        chosen_key = meta["selection"]["chosen"]
        per_layer_auroc: dict[str, float] = {}
        per_family_best: dict[str, dict] = {}
        chosen_scores = None
        chosen_item = None
        with np.load(probes_dir / "probes.npz", allow_pickle=False) as z:
            for item in meta["selection"]["per_layer"]:
                key, layer, probe = item["key"], item["layer"], item["probe"]
                s = x[:, layer].astype(np.float64) @ z[key] + float(z[f"{key}_b"])
                auc = float(roc_auc_score(y, s))
                per_layer_auroc[key] = auc
                if probe not in per_family_best or auc > per_family_best[probe]["auroc"]:
                    per_family_best[probe] = {"key": key, "layer": layer, "auroc": auc}
                if key == chosen_key:
                    chosen_scores = s
                    chosen_item = item
        selected = classification_metrics(y, chosen_scores)
        best_key = max(per_layer_auroc, key=per_layer_auroc.__getitem__)
        metrics = {
            **selected,
            "selected": chosen_key,
            "selected_layer": chosen_item["layer"],
            "selected_probe": chosen_item["probe"],
            "selected_dev_auroc": chosen_item["dev_auroc"],
            "best_test_auroc": per_layer_auroc[best_key],
            "best_test_key": best_key,
            "per_family_best_test_auroc": per_family_best,
            "n_train": meta["n_train"],
            "n_dev": meta["n_dev"],
            "n_test": len(test),
        }
    primary = {"auroc": metrics["auroc"]}
    Path(out).mkdir(parents=True, exist_ok=True)
    Path(out, "scores.json").write_text(json.dumps({"primary": primary, "metrics": metrics}, indent=2))
