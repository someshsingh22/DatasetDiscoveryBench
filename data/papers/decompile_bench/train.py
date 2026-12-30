"""Prepares LLaMA-Factory SFT inputs/config from a submission and checks that training logged finite non-zero loss.

Follows the authors' train/run_training.sh (albertan017/LLM4Decompile@85b364bf) and paper Sec. 5.1 recipe:
full SFT from LLM4Binary/llm4decompile-1.3b-v1.5, template empty, cutoff_len 4096, lr 5e-6, cosine, warmup_ratio 0.025,
max_grad_norm 1.0, bf16, gradient_checkpointing, global batch 64 across 1/2/4/8 GPUs, DeepSpeed ZeRO-2, 1 epoch.

Usage:
  train.py prepare SUBMISSION.jsonl MODEL OUT_DIR N_GPUS [--epochs K | --steps N]
  train.py check MODEL_DIR
"""

from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

import yaml

from eval import make_prompt

GLOBAL_BATCH = 64
PER_DEVICE_BATCH = 2
DATASET_NAME = "decompile_bench"
DS_CONFIG = Path(__file__).resolve().parent / "src" / "LLM4Decompile" / "train" / "ds_z2_config.json"


def prepare(sub_path: str, model: str, out_dir: str, n_gpus: int, extra: list[str]) -> None:
    """Writes alpaca train.json, dataset_info.json and train_config.yaml under `out_dir`."""
    epochs = 1.0
    max_steps = int(os.environ["MAX_STEPS"]) if os.environ.get("MAX_STEPS") else None
    if extra:
        if len(extra) == 2 and extra[0] == "--epochs":
            epochs = float(extra[1])
        elif len(extra) == 2 and extra[0] == "--steps":
            max_steps = int(extra[1])
        else:
            sys.exit("usage: run.sh SUBMISSION.jsonl OUT_DIR [--epochs K | --steps N]")
    assert GLOBAL_BATCH % (PER_DEVICE_BATCH * n_gpus) == 0, f"global batch {GLOBAL_BATCH} not divisible by 2 * {n_gpus}"

    data_dir = Path(out_dir) / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    with Path(sub_path).open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            rows.append({"instruction": "", "input": make_prompt(r["asm"]), "output": r["code"].strip()})
    (data_dir / "train.json").write_text(json.dumps(rows), encoding="utf-8")
    (data_dir / "dataset_info.json").write_text(
        json.dumps({DATASET_NAME: {"file_name": "train.json"}}, indent=2), encoding="utf-8"
    )

    cfg: dict[str, object] = {
        "model_name_or_path": model,
        "stage": "sft",
        "do_train": True,
        "finetuning_type": "full",
        "template": "empty",
        "dataset": DATASET_NAME,
        "dataset_dir": str(data_dir),
        "cutoff_len": 4096,
        "overwrite_cache": True,
        "preprocessing_num_workers": min(16, os.cpu_count() or 4),
        "output_dir": str(Path(out_dir) / "model"),
        "overwrite_output_dir": True,
        "per_device_train_batch_size": PER_DEVICE_BATCH,
        "gradient_accumulation_steps": GLOBAL_BATCH // (PER_DEVICE_BATCH * n_gpus),
        "learning_rate": 5.0e-6,
        "num_train_epochs": epochs,
        "lr_scheduler_type": "cosine",
        "warmup_ratio": 0.025,
        "max_grad_norm": 1.0,
        "bf16": True,
        "gradient_checkpointing": True,
        "flash_attn": "auto",
        "deepspeed": str(DS_CONFIG),
        "logging_steps": 1 if (max_steps is not None and max_steps <= 20) else 10,
        "save_strategy": "no",
        "plot_loss": False,
        "report_to": "none",
        "seed": int(os.environ.get("SEED", "42")),
    }
    if max_steps is not None:
        cfg["max_steps"] = max_steps
    Path(out_dir, "train_config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")


def check(model_dir: str) -> None:
    """Asserts that training ran at least one optimizer step and logged finite non-zero loss."""
    state = json.loads(Path(model_dir, "trainer_state.json").read_text(encoding="utf-8"))
    assert state.get("global_step", 0) > 0, f"no optimizer steps completed in {model_dir}/trainer_state.json"
    losses = [entry["loss"] for entry in state.get("log_history", []) if "loss" in entry]
    assert losses, f"no training loss entries in {model_dir}/trainer_state.json"
    assert all(math.isfinite(x) and x > 0 for x in losses), f"non-finite or zero training loss: {losses[:10]}"


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "prepare":
        prepare(sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5]), sys.argv[6:])
    elif cmd == "check":
        check(sys.argv[2])
    else:
        sys.exit("usage: train.py {prepare|check} ...")
