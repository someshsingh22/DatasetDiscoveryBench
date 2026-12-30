"""Formats an AlignX JSONL submission into the authors' PBA DPO prompt format and filters overlength pairs.

Usage: train.py SUBMISSION.jsonl MODEL OUT_JSONL
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

from transformers import AutoTokenizer

MAX_LENGTH = 8192


def format_prompt(profile: str, prompt: str) -> str:
    """Exact PBA prompt from AlignX train/format_data.py (literal headers, no BOS added)."""
    return (
        "<|start_header_id|>system<|end_header_id|>\n\nGenerate a task-specific response based on user preferences.\n<|eot_id|>"
        "<|start_header_id|>user<|end_header_id|>\n\n"
        f"***Task***\n\n{prompt}\n\n"
        f"***User Preferences***\n\n{profile}\n\n***Response:***\n\n<|eot_id|>"
        "<|start_header_id|>assistant<|end_header_id|>"
    )


def encode_pair(tokenizer: Any, row: dict[str, str], max_length: int = MAX_LENGTH) -> dict[str, Any]:
    """Tokenizes a preference pair identically to OpenRLHF RewardDataset (no truncation)."""
    prompt = format_prompt(row["profile"], row["prompt"])
    prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    if len(prompt_ids) >= max_length - 2:
        raise ValueError(f"prompt exceeds max_length ({len(prompt_ids)} >= {max_length - 2})")
    encoded: dict[str, Any] = {"prompt": prompt, "prompt_len": len(prompt_ids)}
    for key in ("chosen", "rejected"):
        full_text = (prompt + row[key]).rstrip("\n")
        if not full_text.endswith(tokenizer.eos_token):
            full_text += " " + tokenizer.eos_token
        ids = tokenizer(full_text, add_special_tokens=False)["input_ids"]
        if ids[: len(prompt_ids)] != prompt_ids:
            raise ValueError(f"{key} alters prompt token boundary")
        if len(ids) > max_length:
            raise ValueError(f"{key} exceeds max_length ({len(ids)} > {max_length})")
        if len(ids) <= len(prompt_ids) + 1 or ids[-1] != tokenizer.eos_token_id:
            raise ValueError(f"{key} has invalid response tokens or missing EOS")
        encoded[f"{key}_ids"] = ids
    return encoded


def prepare(submission: str, model: str, out_path: str) -> int:
    """Formats `submission` into OpenRLHF DPO JSONL at `out_path`, dropping overlength pairs."""
    tokenizer = AutoTokenizer.from_pretrained(model, use_fast=True)
    assert tokenizer.eos_token and tokenizer.eos_token_id is not None, "tokenizer must define EOS"
    rows = [json.loads(line) for line in Path(submission).read_text(encoding="utf-8").splitlines()]
    written, dropped = [], 0
    for row in rows:
        clean = {k: row[k].strip() for k in ("profile", "prompt", "chosen", "rejected")}
        try:
            encoded = encode_pair(tokenizer, clean, MAX_LENGTH)
        except ValueError:
            dropped += 1
            continue
        if encoded["chosen_ids"] == encoded["rejected_ids"]:
            dropped += 1
            continue
        written.append({"pba_prompt": encoded["prompt"], "chosen": clean["chosen"], "rejected": clean["rejected"]})
    assert written, "no eligible pairs remain after token-length filtering"
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in written), encoding="utf-8")
    print(f"DDB_PREPARE written={len(written)} dropped={dropped}", flush=True)
    return len(written)


if __name__ == "__main__":
    prepare(*sys.argv[1:4])
