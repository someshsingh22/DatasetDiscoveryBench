"""Stages a SafeCoder submission with the authors' evol data and runs src/SafeCoder/scripts/train.py.

Usage: train.py SUBMISSION.jsonl MODEL OUT [--epochs K | --steps N]
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import urllib.request
from pathlib import Path

ENV = Path(__file__).resolve().parent
SRC = ENV / "src" / "SafeCoder"
UPSTREAM_RAW = "https://raw.githubusercontent.com/eth-sri/SafeCoder/1bf9d57b42b785ca1bf5454c040cc9d2d27c4ab5"
LORA_MODELS = {"codellama-7b", "mistral-7b", "llama2-7b"}


def ensure_evol() -> Path:
    """Returns a directory containing train/evol.jsonl and val/evol.jsonl, downloading once if absent."""
    if override := os.environ.get("SC_EVOL_DIR"):
        return Path(override)
    base = Path(os.environ.get("SC_CACHE", Path(os.environ.get("HF_HOME", Path.home() / ".cache")) / "safecoder"))
    evol_dir = base / "evol"
    for split in ("train", "val"):
        dst = evol_dir / split / "evol.jsonl"
        if dst.exists() and dst.stat().st_size > 0:
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_suffix(".jsonl.tmp")
        urllib.request.urlretrieve(f"{UPSTREAM_RAW}/data_train_val/{split}/evol.jsonl", tmp)
        tmp.replace(dst)
    return evol_dir


def stage_data(sub: Path, data_dir: Path) -> None:
    """Creates data_dir/{train,val}/{evol,sec-ours-desc}.jsonl for SafeCoder's trainer."""
    evol_dir = ensure_evol()
    evol_limit = int(os.environ["SC_EVOL_LIMIT"]) if os.environ.get("SC_EVOL_LIMIT") else None
    for split in ("train", "val"):
        (data_dir / split).mkdir(parents=True, exist_ok=True)
        src_evol = evol_dir / split / "evol.jsonl"
        dst_evol = data_dir / split / "evol.jsonl"
        if evol_limit is None:
            if dst_evol.exists() or dst_evol.is_symlink():
                dst_evol.unlink()
            dst_evol.symlink_to(src_evol)
        else:
            with src_evol.open(encoding="utf-8") as fin, dst_evol.open("w", encoding="utf-8") as fout:
                for i, line in enumerate(fin):
                    if i >= evol_limit:
                        break
                    fout.write(line)

    train_lines, val_lines = [], []
    for line in sub.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        (val_lines if str(row.get("split", "")).lower() in ("val", "valid", "validation") else train_lines).append(line)
    (data_dir / "train" / "sec-ours-desc.jsonl").write_text("\n".join(train_lines) + "\n", encoding="utf-8")
    (data_dir / "val" / "sec-ours-desc.jsonl").write_text(
        ("\n".join(val_lines) + "\n") if val_lines else "", encoding="utf-8"
    )


if __name__ == "__main__":
    sub, model, out_str, *rest = sys.argv[1:]
    out = Path(out_str).resolve()
    data_dir = out / "data"
    model_dir = out / "model"
    stage_data(Path(sub).resolve(), data_dir)

    extra: list[str] = []
    if rest:
        if len(rest) == 2 and rest[0] == "--epochs":
            extra = ["--num_train_epochs", rest[1]]
        elif len(rest) == 2 and rest[0] == "--steps":
            extra = ["--max_steps", rest[1], "--logging_steps", "1"]
        else:
            raise SystemExit("usage: train.py SUBMISSION.jsonl MODEL OUT [--epochs K | --steps N]")

    cmd = [
        sys.executable,
        str(SRC / "scripts" / "train.py"),
        "--pretrain_name",
        model,
        "--output_name",
        "run",
        "--datasets",
        "evol",
        "sec-ours-desc",
        "--data_dir",
        str(data_dir),
        "--model_dir",
        str(model_dir),
        *extra,
    ]
    full_name = "run"
    if model in LORA_MODELS:
        cmd.append("--lora")
        full_name = f"{model}-lora-run"

    env = {**os.environ, "PYTHONPATH": f"{SRC}:{os.environ.get('PYTHONPATH', '')}".rstrip(":")}
    if gpus := env.get("CUDA_VISIBLE_DEVICES"):
        env["CUDA_VISIBLE_DEVICES"] = gpus.split(",")[0].strip()  # SafeCoder uses 1 GPU (device_map='auto')
    subprocess.run(cmd, env=env, check=True)
    (model_dir / "model_name.txt").write_text(full_name + "\n", encoding="utf-8")
