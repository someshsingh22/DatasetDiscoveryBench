"""Splits a CleanTest CSV, runs the authors' 8-bit LoRA trainer across visible GPUs, and merges the adapter.

Usage: train.py SUBMISSION.csv MODEL OUT_DIR [--epochs K | --steps N]
"""

from __future__ import annotations

import csv
import os
import socket
import subprocess
import sys
from pathlib import Path

import pandas as pd
import torch

from validate import COLUMNS

csv.field_size_limit(10**9)

SRC = Path(__file__).parent / "src" / "cleantest"
GLOBAL_BATCH = 2048  # authors' README recipe: 4 GPUs x 32 x 16 = 2,048 packed 1,024-token sequences/step


def free_port() -> int:
    """Returns an available localhost TCP port for torchrun."""
    with socket.socket() as s:
        s.bind(("", 0))
        return int(s.getsockname()[1])


def prepare_split(sub: str, data_dir: Path) -> tuple[int, int, int]:
    """Writes deterministic train.csv / valid.csv and returns (n_train, n_valid, train_chars)."""
    df = pd.read_csv(sub, usecols=COLUMNS, dtype=str, keep_default_na=False)
    df = df.sample(frac=1.0, random_state=0).reset_index(drop=True)
    n_valid = min(70000, max(5, len(df) // 20))
    valid_df, train_df = df.iloc[:n_valid], df.iloc[n_valid:]
    data_dir.mkdir(parents=True, exist_ok=True)
    train_df.to_csv(data_dir / "train.csv", index=False, quoting=csv.QUOTE_ALL)
    valid_df.to_csv(data_dir / "valid.csv", index=False, quoting=csv.QUOTE_ALL)
    chars = int((train_df["src_fm"].str.len() + train_df["target"].str.len() + 30).sum())
    return len(train_df), len(valid_df), chars


def main() -> None:
    """CLI entry point."""
    if len(sys.argv) < 4 or sys.argv[1] in ("-h", "--help"):
        print("Usage: train.py SUBMISSION.csv MODEL OUT_DIR [--epochs K | --steps N]")
        sys.exit(0 if len(sys.argv) >= 2 and sys.argv[1] in ("-h", "--help") else 2)
    sub, model, out_str, *extra = sys.argv[1:]
    out = Path(out_str)
    data_dir, adapter_dir, merged_dir = out / "data", out / "adapter", out / "model"
    _, n_valid, train_chars = prepare_split(sub, data_dir)

    n_gpus = max(1, torch.cuda.device_count())
    seq_length = int(os.environ.get("SEQ_LENGTH", "1024"))
    batch_size = int(os.environ.get("BATCH_SIZE", "8"))
    grad_accum = int(os.environ.get("GRAD_ACCUM", str(max(1, GLOBAL_BATCH // (batch_size * n_gpus)))))
    max_steps = int(os.environ.get("MAX_STEPS", "250"))
    if extra:
        flag, val = extra[0], extra[1]
        if flag == "--steps":
            max_steps = int(val)
        elif flag == "--epochs":
            est_seqs = max(1.0, train_chars / (3.6 * seq_length))
            max_steps = max(1, round(float(val) * est_seqs / (n_gpus * batch_size * grad_accum)))
        else:
            sys.exit(f"unknown option: {flag}")

    warmup = min(50, max(1, max_steps // 5)) if max_steps < 250 else 50
    eval_freq = 30 if max_steps >= 30 else max_steps + 1
    save_freq = min(5, max_steps)
    torchrun = str(Path(sys.executable).with_name("torchrun"))
    train_cmd = [
        torchrun,
        "--standalone",
        f"--nproc_per_node={n_gpus}",
        f"--master_port={free_port()}",
        str(SRC / "run_gen_llama.py"),
        f"--model_path={model}",
        "--train_file=train.csv",
        "--valid_file=valid.csv",
        "--test_file=valid.csv",
        f"--dataset_name={data_dir}",
        f"--size_valid_set={n_valid}",
        "--streaming",
        f"--seq_length={seq_length}",
        f"--max_steps={max_steps}",
        f"--batch_size={batch_size}",
        f"--gradient_accumulation_steps={grad_accum}",
        "--learning_rate=1e-4",
        "--lr_scheduler_type=cosine",
        f"--num_warmup_steps={warmup}",
        "--weight_decay=0.05",
        "--input_column_name=src_fm",
        "--output_column_name=target",
        "--log_freq=1",
        f"--eval_freq={eval_freq}",
        f"--save_freq={save_freq}",
        f"--output_dir={adapter_dir}",
        "--checkpoint=checkpoint_final",
        "--wandb_name=cleantest",
    ]
    env = {**os.environ, "WANDB_MODE": "disabled", "WANDB_DISABLED": "true", "TOKENIZERS_PARALLELISM": "false"}
    subprocess.run(train_cmd, env=env, check=True)
    assert (adapter_dir / "checkpoint_final" / "adapter_model.safetensors").exists(), "missing final LoRA adapter"

    merge_cmd = [
        sys.executable,
        str(SRC / "merge_peft_adapters_codellama.py"),
        f"--base_model_name_or_path={model}",
        f"--peft_model_path={adapter_dir / 'checkpoint_final'}",
        f"--output_dir={merged_dir}",
    ]
    subprocess.run(merge_cmd, env=env, check=True)
    assert (merged_dir / "config.json").exists(), "merged model missing config.json"


if __name__ == "__main__":
    main()
