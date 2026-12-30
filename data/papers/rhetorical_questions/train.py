"""Extracts frozen LLM last-token hidden states and trains per-layer PCA-64 linear probes on a submission.

Usage: train.py MODEL SUBMISSION.csv OUT [--epochs K | --steps N]
  Re-hosts embedding extraction from scripts/generate_embeddings.py (top-level CLI script cannot be imported), adding
  multi-GPU device_map="auto" with a WORLD_SIZE guard for Transformers 4.51.3 and per-layer CPU transfer. Calls the
  authors' LinearModel, EmbeddingDataset, and train_with_early_stopping (src/rq-representation-probing) per layer in
  source-training-only float64 PCA-64 space, maps weights back to embedding space, and selects by source-dev AUROC.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.model_selection import StratifiedShuffleSplit
from torch.utils.data import DataLoader
from transformers import AutoModel
from transformers import AutoTokenizer

SRC = Path(__file__).parent / "src" / "rq-representation-probing" / "scripts" / "linear_model_training"
sys.path.insert(0, str(SRC))

from dataset import EmbeddingDataset  # noqa: E402
from trainer import train_with_early_stopping  # noqa: E402

DEFAULT_MODEL = "Qwen/Qwen3-32B"
DEFAULT_REVISION = "9216db5781bf21249d130ec9da846c4624c16137"
COLUMNS = ["text", "label"]
SEED = 42


def model_revision(model_name: str) -> str | None:
    """Returns MODEL_REVISION if set, else the pinned Qwen3-32B commit when using the default backbone."""
    if env_rev := os.environ.get("MODEL_REVISION"):
        return env_rev
    return DEFAULT_REVISION if model_name == DEFAULT_MODEL else None


def split_submission(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Splits a validated submission into (train, dev) dataframes with both binary classes in each split."""
    if "split" in df.columns and df["split"].str.strip().ne("").any():
        norm = df["split"].str.strip().str.lower().replace({"validation": "dev"})
        assert norm.isin(["train", "dev"]).all(), "split must be 'train', 'dev', or 'validation'"
        train, dev = df[norm == "train"].reset_index(drop=True), df[norm == "dev"].reset_index(drop=True)
    else:
        y = df["label"].astype(int).to_numpy()
        train, dev = None, None
        if "group_id" in df.columns and df["group_id"].str.strip().ne("").all() and df["group_id"].nunique() >= 2:
            ti, di = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED).split(df, y, df["group_id"]))
            if len(set(y[ti])) == 2 and len(set(y[di])) == 2:
                train, dev = df.iloc[ti].reset_index(drop=True), df.iloc[di].reset_index(drop=True)
        if train is None:
            ti, di = next(StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED).split(df, y))
            train, dev = df.iloc[ti].reset_index(drop=True), df.iloc[di].reset_index(drop=True)
    assert len(train) >= 2 and set(train["label"]) == {"0", "1"}, "train split needs both classes 0 and 1"
    assert len(dev) >= 2 and set(dev["label"]) == {"0", "1"}, "dev split needs both classes 0 and 1"
    return train, dev


def load_backbone(model_name: str, revision: str | None, dtype: torch.dtype):
    """Loads one frozen backbone with Accelerate auto dispatch, guarding against inherited WORLD_SIZE."""
    kwargs: dict = {"revision": revision, "torch_dtype": dtype, "device_map": "auto"}
    if torch.cuda.is_available():
        kwargs["max_memory"] = {
            i: min(40 * 1024**3, int(torch.cuda.mem_get_info(i)[0] * 0.5)) for i in range(torch.cuda.device_count())
        }
    world_size = os.environ.pop("WORLD_SIZE", None)
    try:
        model = AutoModel.from_pretrained(model_name, **kwargs)
    finally:
        if world_size is not None:
            os.environ["WORLD_SIZE"] = world_size
    model.eval()
    model.requires_grad_(False)
    return model


def extract_embeddings(
    texts: list[str], model_name: str, revision: str | None, cache_dir: Path | None = None
) -> np.ndarray:
    """Extracts last non-padding token hidden states across all layers: float32 array of shape (N, L, D)."""
    precision = "bfloat16" if torch.cuda.is_available() else "float32"
    dtype = torch.bfloat16 if precision == "bfloat16" else torch.float32
    key_payload = json.dumps({"model": model_name, "revision": revision, "precision": precision, "texts": texts})
    key = hashlib.sha256(key_payload.encode("utf-8")).hexdigest()
    target = cache_dir / f"{key}.npz" if cache_dir is not None else None
    if target is not None and target.exists():
        with np.load(target, allow_pickle=False) as z:
            return z["x"]
    tok = AutoTokenizer.from_pretrained(model_name, revision=revision)
    model = load_backbone(model_name, revision, dtype)
    limit = min(32768, getattr(model.config, "max_position_embeddings", 32768))
    states = []
    with torch.inference_mode():
        for i, text in enumerate(texts):
            tokens = tok(text, return_tensors="pt", add_special_tokens=True, truncation=False)
            if tokens["input_ids"].shape[1] > limit:
                raise ValueError(f"Row {i} length {tokens['input_ids'].shape[1]} exceeds limit {limit}")
            emb = model.get_input_embeddings()
            dev = getattr(getattr(emb, "_hf_hook", None), "execution_device", None) or emb.weight.device
            tokens = {k: v.to(dev) for k, v in tokens.items()}
            output = model(**tokens, output_hidden_states=True, return_dict=True, use_cache=False)
            idx = int(tokens["attention_mask"][0].nonzero()[-1])
            states.append(np.stack([h[0, idx].float().cpu().numpy() for h in output.hidden_states]))
            del output
    x = np.stack(states)
    if target is not None:
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_suffix(f".{os.getpid()}.npz")
        np.savez(tmp, x=x)
        os.replace(tmp, target)
    return x


def fit_probes(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_dev: np.ndarray,
    y_dev: np.ndarray,
    max_epochs: int = 1000,
    max_steps: int | None = None,
    pca_dim: int = 64,
    seed: int = SEED,
) -> tuple[dict[str, np.ndarray], dict]:
    """Fits source-only float64 PCA + diffMean/logistic/hinge probes per layer and selects by source-dev AUROC."""
    arrays: dict[str, np.ndarray] = {}
    selection: list[dict] = []
    empty_loader = DataLoader(EmbeddingDataset(torch.empty(0, 1), torch.empty(0, dtype=torch.long)), batch_size=256)
    for layer in range(x_train.shape[1]):
        n_comp = min(pca_dim, x_train.shape[0], x_train.shape[2])
        pca = PCA(n_components=n_comp, svd_solver="full", random_state=seed)
        z_train = pca.fit_transform(x_train[:, layer].astype(np.float64))
        z_dev = pca.transform(x_dev[:, layer].astype(np.float64))
        arrays[f"mean_{layer}"] = pca.mean_
        arrays[f"basis_{layer}"] = pca.components_
        xt = torch.tensor(z_train, dtype=torch.float32)
        yt = torch.tensor(y_train, dtype=torch.long)
        xd = torch.tensor(z_dev, dtype=torch.float32)
        yd = torch.tensor(y_dev, dtype=torch.long)
        for kind in ("diffMean", "logistic", "hinge"):
            if kind == "diffMean":
                w_pca = (z_train[y_train == 1].mean(0) - z_train[y_train == 0].mean(0)).astype(np.float64)
                train_loss = None
            else:
                torch.manual_seed(seed)
                loaders = {
                    "train": DataLoader(EmbeddingDataset(xt, yt), batch_size=256, shuffle=True),
                    "validation": DataLoader(EmbeddingDataset(xd, yd), batch_size=256, shuffle=False),
                    "test": empty_loader,
                }
                model, history, _ = train_with_early_stopping(
                    loaders=loaders,
                    loss_type=kind,
                    lr=0.1,
                    weight_decay=0.0,
                    max_epochs=max_epochs,
                    patience=20,
                    use_cuda_if_available=False,
                    early_stopping_metric="dev_loss",
                    max_steps=max_steps,
                )
                assert history["train_loss"] and all(math.isfinite(v) for v in history["train_loss"]), "nonfinite loss"
                assert history["train_loss"][0] > 0, "zero initial training loss"
                w_pca = model.linear.weight.detach().cpu().numpy().reshape(-1).astype(np.float64)
                train_loss = float(history["train_loss"][-1])
            w_orig = pca.components_.T @ w_pca
            b_orig = float(-w_orig @ pca.mean_)
            np.testing.assert_allclose(
                z_dev @ w_pca, x_dev[:, layer].astype(np.float64) @ w_orig + b_orig, atol=2e-4, rtol=2e-4
            )
            key = f"{kind}_{layer}"
            arrays[key] = w_orig
            arrays[f"{key}_b"] = np.array(b_orig, dtype=np.float64)
            dev_auroc = float(roc_auc_score(y_dev, z_dev @ w_pca))
            selection.append(
                {"key": key, "layer": layer, "probe": kind, "dev_auroc": dev_auroc, "train_loss": train_loss}
            )
    chosen = max(selection, key=lambda r: r["dev_auroc"])
    return arrays, {"chosen": chosen["key"], "chosen_dev_auroc": chosen["dev_auroc"], "per_layer": selection}


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] in ("-h", "--help"):
        print(__doc__.strip())
        sys.exit(0)
    model_name, data, out = sys.argv[1:4]
    budget = dict(zip(sys.argv[4::2], sys.argv[5::2]))
    max_epochs = int(budget.get("--epochs", 1000))
    max_steps = int(budget["--steps"]) if "--steps" in budget else None
    df = pd.read_csv(data, dtype=str, keep_default_na=False)
    train_df, dev_df = split_submission(df)
    rev = model_revision(model_name)
    cache = Path(os.environ["CACHE_DIR"]) if os.environ.get("CACHE_DIR") else Path(out).parent / "cache"
    print(f"DDB_TRAIN n_train={len(train_df)} n_dev={len(dev_df)} model={model_name} rev={rev}", flush=True)
    x_all = extract_embeddings(list(train_df["text"]) + list(dev_df["text"]), model_name, rev, cache)
    x_train, x_dev = x_all[: len(train_df)], x_all[len(train_df) :]
    y_train = train_df["label"].astype(int).to_numpy()
    y_dev = dev_df["label"].astype(int).to_numpy()
    arrays, selection = fit_probes(x_train, y_train, x_dev, y_dev, max_epochs=max_epochs, max_steps=max_steps)
    out_dir = Path(out)
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez(out_dir / "probes.npz", **arrays)
    meta = {
        "model": model_name,
        "revision": rev,
        "n_train": len(train_df),
        "n_dev": len(dev_df),
        "max_epochs": max_epochs,
        "max_steps": max_steps,
        "selection": selection,
    }
    (out_dir / "metadata.json").write_text(json.dumps(meta, indent=2))
    print(f"DDB_TRAIN_SELECTED key={selection['chosen']} dev_auroc={selection['chosen_dev_auroc']:.6f}", flush=True)
