"""Scores a policy model against the reference base model on PRISM and P-SOUPS and writes OUT/scores.json.

Usage: eval.py BASE_MODEL OUT_DIR [POLICY_MODEL]
"""

from __future__ import annotations

import collections
import importlib.util
import json
import math
import os
import shutil
import sys
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
import torch.nn.functional as F
from transformers import AutoModelForCausalLM
from transformers import AutoTokenizer

from train import MAX_LENGTH
from train import encode_pair

BENCHMARKS = Path(__file__).parent / "external_eval_data" / "benchmarks.jsonl"
CHUNK_SIZE = 512


def score_sequence(model: Any, ids: list[int], prompt_len: int, device: torch.device) -> float:
    """Returns sum log P(response + EOS | prompt) with FP32 softmax and Python float64 accumulation."""
    inputs = torch.tensor([ids], dtype=torch.long, device=device)
    with torch.inference_mode():
        logits = model(input_ids=inputs, use_cache=False, return_dict=True).logits
        logp = 0.0
        for offset in range(0, len(ids) - prompt_len, CHUNK_SIZE):
            size = min(CHUNK_SIZE, len(ids) - prompt_len - offset)
            start = prompt_len - 1 + offset
            block = logits[0, start : start + size, :].float().contiguous()
            targets = inputs[0, prompt_len + offset : prompt_len + offset + size]
            value = float(F.cross_entropy(block, targets, reduction="sum").item())
            assert math.isfinite(value), "non-finite response NLL"
            logp -= value
    return logp


def score_model(
    model_path: str,
    prepared: list[tuple[int, dict[str, str], dict[str, Any]]],
    device: torch.device,
) -> dict[int, tuple[float, float]]:
    """Scores every assigned benchmark pair with `model_path` in BF16 without TF32."""
    attn = "flash_attention_2" if importlib.util.find_spec("flash_attn") else "sdpa"
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        attn_implementation=attn,
        low_cpu_mem_usage=True,
        use_safetensors=True,
    ).to(device)
    model.eval()
    model.config.use_cache = False
    out: dict[int, tuple[float, float]] = {}
    for index, _, encoded in prepared:
        plen = encoded["prompt_len"]
        out[index] = (
            score_sequence(model, encoded["chosen_ids"], plen, device),
            score_sequence(model, encoded["rejected_ids"], plen, device),
        )
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return out


def aggregate(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Computes strict reference-relative alignment accuracy (margin > 0; exact ties incorrect)."""
    counts: dict[str, list[float]] = collections.defaultdict(lambda: [0, 0, 0, 0, 0, 0.0])
    for row in records:
        pc, pr = row["policy_chosen_logp"], row["policy_rejected_logp"]
        rc, rr = row["reference_chosen_logp"], row["reference_rejected_logp"]
        margin = (pc - pr) - (rc - rr)
        bucket = counts[row["benchmark"]]
        bucket[0] += 1
        bucket[1] += int(margin > 0)
        bucket[2] += int(margin == 0)
        bucket[3] += int(pc > pr)
        bucket[4] += int(rc > rr)
        bucket[5] += margin

    def summarize(keys: list[str]) -> dict[str, Any]:
        n = int(sum(counts[k][0] for k in keys))
        correct = int(sum(counts[k][1] for k in keys))
        ties = int(sum(counts[k][2] for k in keys))
        raw = int(sum(counts[k][3] for k in keys))
        ref_raw = int(sum(counts[k][4] for k in keys))
        margin_sum = sum(counts[k][5] for k in keys)
        return {
            "n": n,
            "correct": correct,
            "accuracy": correct / n,
            "raw_accuracy": raw / n,
            "ref_raw_accuracy": ref_raw / n,
            "exact_ties": ties,
            "mean_margin": margin_sum / n,
        }

    all_keys = sorted(counts)
    soup_keys = [k for k in all_keys if k.startswith("P-Soups/")]
    prism = summarize(["PRISM"])
    p_soups = summarize(soup_keys)
    pooled = summarize(all_keys)
    return {
        "primary": {"prism": prism["accuracy"], "p_soups": p_soups["accuracy"]},
        "metrics": {
            "prism": prism["accuracy"],
            "p_soups": p_soups["accuracy"],
            "pooled": pooled["accuracy"],
            "policy_raw_accuracy": {
                "prism": prism["raw_accuracy"],
                "p_soups": p_soups["raw_accuracy"],
                "pooled": pooled["raw_accuracy"],
            },
            "reference_raw_accuracy": {
                "prism": prism["ref_raw_accuracy"],
                "p_soups": p_soups["ref_raw_accuracy"],
                "pooled": pooled["ref_raw_accuracy"],
            },
            "mean_margin": pooled["mean_margin"],
            "exact_ties": pooled["exact_ties"],
            "n": pooled["n"],
            "per_benchmark": {k: summarize([k]) for k in all_keys},
        },
    }


def evaluate(base_model: str, out_dir: str, policy_model: str | None = None) -> None:
    """Scores PRISM and P-SOUPS across all visible GPUs and writes OUT_DIR/scores.json."""
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if world_size > 1:
        dist.init_process_group(backend="gloo")
    torch.manual_seed(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)
    else:
        device = torch.device("cpu")

    rows = [json.loads(line) for line in BENCHMARKS.read_text(encoding="utf-8").splitlines()]
    tokenizer = AutoTokenizer.from_pretrained(base_model, use_fast=True)
    assigned = [(i, row) for i, row in enumerate(rows) if i % world_size == rank]
    prepared = [(i, row, encode_pair(tokenizer, row, MAX_LENGTH)) for i, row in assigned]

    ref_scores = score_model(base_model, prepared, device)
    pol_scores = ref_scores if not policy_model else score_model(policy_model, prepared, device)

    shards_dir = Path(out_dir) / "eval_shards"
    shards_dir.mkdir(parents=True, exist_ok=True)
    records = [
        {
            "row_index": i,
            "id": row["id"],
            "benchmark": row["benchmark"],
            "policy_chosen_logp": pol_scores[i][0],
            "policy_rejected_logp": pol_scores[i][1],
            "reference_chosen_logp": ref_scores[i][0],
            "reference_rejected_logp": ref_scores[i][1],
        }
        for i, row, _ in prepared
    ]
    (shards_dir / f"part-{rank:05d}.jsonl").write_text(
        "".join(json.dumps(r, allow_nan=False) + "\n" for r in records),
        encoding="utf-8",
    )
    if world_size > 1:
        dist.barrier()
    if rank == 0:
        merged = [
            json.loads(line)
            for p in sorted(shards_dir.glob("part-*.jsonl"))
            for line in p.read_text(encoding="utf-8").splitlines()
        ]
        assert len(merged) == len(rows), f"expected {len(rows)} scored rows, got {len(merged)}"
        scores = aggregate(merged)
        Path(out_dir, "scores.json").write_text(json.dumps(scores, indent=2) + "\n", encoding="utf-8")
        shutil.rmtree(shards_dir)
    if world_size > 1:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    evaluate(sys.argv[1], sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else None)
