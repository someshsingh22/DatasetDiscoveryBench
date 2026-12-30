"""LoRA fine-tuning of CodeLlama-7B on RepairLLaMA IR4xOR2 JSONL pairs with the authors' hyperparameters.

Reuses LORA_R, LORA_ALPHA, LORA_DROPOUT and LORA_TARGET_MODULES from src/repairllama/src/lora/llama_sft.py (lr 5e-4
cosine, max length 1024 with >=1024 dropped as in paper Sec. III-B, 2 epochs, global batch 64 across 1/2/4/8 GPUs,
AdamW, bf16 with gradient checkpointing, loss on output tokens only including the released +1 prompt-mask offset).

Usage: train.py MODEL SUBMISSION.jsonl OUT [--epochs K | --steps N]
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import torch
import transformers
from peft import LoraConfig
from peft import get_peft_model
from torch.utils.data import Dataset

from src.repairllama.src.lora.llama_sft import LORA_ALPHA
from src.repairllama.src.lora.llama_sft import LORA_DROPOUT
from src.repairllama.src.lora.llama_sft import LORA_R
from src.repairllama.src.lora.llama_sft import LORA_TARGET_MODULES

MAX_LEN = 1024
GLOBAL_BATCH = 64


def build_features(rows: list[dict], tok, max_len: int = MAX_LEN) -> tuple[list[dict], int]:
    """Tokenize `input + output + eos`, drop >= max_len rows, and mask prompt labels (+1 like llama_sft.py)."""
    feats, dropped = [], 0
    for r in rows:
        full = tok(r["input"] + r["output"] + tok.eos_token)["input_ids"]
        if len(full) >= max_len:
            dropped += 1
            continue
        n_in = len(tok(r["input"])["input_ids"]) + 1
        labels = [-100] * min(n_in, len(full)) + full[n_in:]
        feats.append({"input_ids": full, "attention_mask": [1] * len(full), "labels": labels})
    return feats, dropped


class ListDataset(Dataset):
    def __init__(self, items: list[dict]) -> None:
        self.items = items

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> dict:
        return self.items[idx]


if __name__ == "__main__":
    model_name, sub_path, out_dir = sys.argv[1:4]
    length = dict(zip(sys.argv[4::2], sys.argv[5::2]))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    local = int(os.environ.get("LOCAL_RANK", "0"))
    per_device = min(16, max(1, GLOBAL_BATCH // world))
    accum = max(1, GLOBAL_BATCH // (per_device * world))

    tok = transformers.AutoTokenizer.from_pretrained(model_name, model_max_length=MAX_LEN, padding_side="left")
    tok.pad_token = tok.eos_token

    rows = [json.loads(line) for line in Path(sub_path).read_text(encoding="utf-8").splitlines() if line.strip()]
    feats, dropped = build_features(rows, tok, MAX_LEN)
    assert feats, f"all {len(rows)} rows dropped by the {MAX_LEN}-token filter"

    stats = {
        "train_rows": len(rows),
        "dropped_ge_max_len": dropped,
        "train_used": len(feats),
        "epochs": float(length.get("--epochs", 2.0)),
        "max_steps": int(length.get("--steps", -1)),
        "per_device_batch": per_device,
        "world": world,
        "grad_accum": accum,
        "effective_batch": accum * per_device * world,
    }
    if local == 0:
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        (Path(out_dir) / "data_stats.json").write_text(json.dumps(stats, indent=2))
        print("DDB_TRAIN", json.dumps(stats), flush=True)

    model = transformers.AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.bfloat16)
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model = get_peft_model(
        model,
        LoraConfig(
            r=LORA_R,
            lora_alpha=LORA_ALPHA,
            lora_dropout=LORA_DROPOUT,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=LORA_TARGET_MODULES,
        ),
    )

    args = transformers.TrainingArguments(
        output_dir=out_dir,
        optim="adamw_torch",
        num_train_epochs=stats["epochs"],
        max_steps=stats["max_steps"],
        per_device_train_batch_size=per_device,
        gradient_accumulation_steps=accum,
        learning_rate=5e-4,
        lr_scheduler_type="cosine",
        logging_steps=10,
        save_strategy="no",
        report_to="none",
        bf16=True,
        seed=int(os.environ.get("SEED", "42")),
        ddp_find_unused_parameters=False,
        remove_unused_columns=False,
        dataloader_num_workers=2,
    )
    trainer = transformers.Trainer(
        model=model,
        args=args,
        train_dataset=ListDataset(feats),
        data_collator=transformers.DataCollatorForSeq2Seq(tok, pad_to_multiple_of=8, return_tensors="pt", padding=True),
    )
    result = trainer.train()
    assert 0 < result.training_loss < float("inf"), "training diverged (NaN/inf loss or no optimizer steps)"
    trainer.save_state()
    trainer.save_model(out_dir)
    if local == 0:
        tok.save_pretrained(out_dir)
