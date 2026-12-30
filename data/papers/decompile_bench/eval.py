"""Scores a decompilation model on Decompile-Bench-Eval (HumanEval, MBPP, GitHub2025) and writes OUT/scores.json.

Calls the authors' evaluation functions from src/LLM4Decompile/decompile-bench (llm_server.llm_inference,
metrics.cal_edit_sim.compute_ES, metrics.cal_execute_rate.execute_rate_main): greedy vLLM decoding (T=0, max 512 new
tokens, stop at EOS, max_model_len 16384), re-executability on HumanEval and MBPP (gcc/g++ -O0, 10 s timeout), and
line-stripped edit similarity on HumanEval, MBPP and GitHub2025. Each metric is the unweighted mean over optimization
levels O0..O3 in [0, 1]; compare each primary metric separately, higher is better.

Usage: eval.py MODEL OUT   (MODEL: a trained checkpoint dir or a Hugging Face model id)
"""

from __future__ import annotations

import gzip
import json
import math
import multiprocessing
import os
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "src" / "LLM4Decompile" / "decompile-bench"))

EVAL_REPO = "LLM4Binary/decompile-eval"
EVAL_REV = "b9271fae3c556e46948559f4176ffa6f8b4f9491"
OPTS = ("O0", "O1", "O2", "O3")
SPLITS = ("humaneval", "mbpp", "github")
PROMPT_BEFORE = "# This is the assembly code:\n"
PROMPT_AFTER = "\n# What is the source code?\n"
MAX_MODEL_LEN = 16384
MAX_NEW_TOKENS = 512
GPU_UTIL = 0.85


def make_prompt(asm: str) -> str:
    """Wraps an assembly listing in the authors' LLM4Decompile prompt."""
    return PROMPT_BEFORE + asm.strip() + PROMPT_AFTER


def load_split(name: str, limit: int = 0) -> list[dict]:
    """Loads a Decompile-Bench-Eval split; `limit > 0` keeps a deterministic per-opt subset (for smoke tests)."""
    local = HERE / "external_eval_data" / f"{name}-decompile.json.gz"
    if local.exists():
        with gzip.open(local, "rt", encoding="utf-8") as f:
            rows = json.load(f)
    elif name == "github":
        from datasets import Dataset
        from huggingface_hub import snapshot_download

        root = Path(
            snapshot_download(
                EVAL_REPO, repo_type="dataset", revision=EVAL_REV, allow_patterns=["github/*", "dataset_dict.json"]
            )
        )
        rows = []
        for shard in sorted((root / "github").glob("data-*.arrow")):
            ds = Dataset.from_file(str(shard)).select_columns(
                ["func_name", "func_dep", "func", "opt", "language", "asm"]
            )
            rows.extend(ds.to_list())
    else:
        raise ValueError(f"unknown eval split: {name}")
    if limit and limit < len(rows):
        per_opt = max(1, limit // len(OPTS))
        kept = []
        for opt in OPTS:
            kept.extend([r for r in rows if r["opt"] == opt][:per_opt])
        rows = kept[:limit]
    return rows


def _visible_gpus() -> list[str]:
    import torch

    env = os.environ.get("CUDA_VISIBLE_DEVICES")
    if env:
        return [g.strip() for g in env.split(",") if g.strip()]
    return [str(i) for i in range(torch.cuda.device_count())]


def _run_vllm(model: str, prompts: list[str], max_len: int) -> list[str]:
    from llm_server import llm_inference
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model)
    stop = [tok.eos_token] if tok.eos_token else None
    outs = llm_inference(
        prompts,
        model,
        gpus=1,
        max_total_tokens=max_len,
        gpu_memory_utilization=GPU_UTIL,
        temperature=0,
        max_new_tokens=MAX_NEW_TOKENS,
        stop_sequences=stop,
    )
    return [o[0] for o in outs]


def generate_all(model: str, prompts: list[str]) -> tuple[list[str], list[bool]]:
    """Generates greedy decompilations for `prompts`, sharding across visible GPUs when large."""
    from transformers import AutoConfig
    from transformers import AutoTokenizer

    cfg = AutoConfig.from_pretrained(model)
    max_len = min(MAX_MODEL_LEN, getattr(cfg, "max_position_embeddings", MAX_MODEL_LEN))
    tok = AutoTokenizer.from_pretrained(model)
    ids = tok(prompts, add_special_tokens=True)["input_ids"]
    ok_idx = [i for i, x in enumerate(ids) if len(x) <= max_len - MAX_NEW_TOKENS]
    ok_prompts = [prompts[i] for i in ok_idx]
    gpus = _visible_gpus()
    if len(gpus) > 1 and len(ok_prompts) >= 2000:
        with tempfile.TemporaryDirectory() as td:
            procs = []
            for rank, gpu in enumerate(gpus):
                shard = ok_prompts[rank :: len(gpus)]
                inp = Path(td, f"in_{rank}.json")
                out = Path(td, f"out_{rank}.json")
                inp.write_text(json.dumps(shard), encoding="utf-8")
                env = {**os.environ, "CUDA_VISIBLE_DEVICES": gpu}
                procs.append(
                    (
                        rank,
                        out,
                        subprocess.Popen(
                            [sys.executable, __file__, "--shard-worker", model, str(max_len), str(inp), str(out)],
                            env=env,
                        ),
                    )
                )
            ok_gens = [""] * len(ok_prompts)
            for rank, out, proc in procs:
                assert proc.wait() == 0, f"vLLM shard worker {rank} failed"
                for k, text in enumerate(json.loads(out.read_text(encoding="utf-8"))):
                    ok_gens[rank + k * len(gpus)] = text
    else:
        ok_gens = _run_vllm(model, ok_prompts, max_len) if ok_prompts else []

    gens = [""] * len(prompts)
    too_long = [True] * len(prompts)
    for i, text in zip(ok_idx, ok_gens):
        gens[i] = text
        too_long[i] = False
    return gens, too_long


def _es_pair(pair: tuple[str, str]) -> float:
    from metrics.cal_edit_sim import compute_ES

    return float(compute_ES(pair[0], pair[1]))


def _mean(xs: list[float | None]) -> float | None:
    vals = [x for x in xs if x is not None and not math.isnan(x)]
    return sum(vals) / len(vals) if vals else None


def _summarise(rows: list[dict], vals: list[float]) -> dict[str, object]:
    by_opt = {o: _mean([v for r, v in zip(rows, vals) if r["opt"] == o]) for o in OPTS}
    out: dict[str, object] = {**by_opt, "avg": _mean(list(by_opt.values())), "n": len(vals)}
    for lang in ("c", "cpp"):
        sub = [(r, v) for r, v in zip(rows, vals) if r["language"] == lang]
        if sub:
            lo = {o: _mean([v for r, v in sub if r["opt"] == o]) for o in OPTS}
            out[lang] = {**lo, "avg": _mean(list(lo.values()))}
    return out


def evaluate(model: str, out_dir: str) -> dict[str, object]:
    """Runs generation and scoring on HumanEval, MBPP and GitHub2025, writing OUT/scores.json."""
    from metrics.cal_execute_rate import execute_rate_main

    limit = int(os.environ.get("EVAL_LIMIT", "0"))
    workers = min(48, os.cpu_count() or 8)
    data = {split: load_split(split, limit=limit) for split in SPLITS}
    all_prompts = [make_prompt(r["asm"]) for split in SPLITS for r in data[split]]
    all_gens, all_too_long = generate_all(model, all_prompts)

    primary: dict[str, float] = {}
    metrics: dict[str, object] = {}
    offset = 0
    for split in SPLITS:
        rows = data[split]
        n = len(rows)
        gens = all_gens[offset : offset + n]
        too_long = sum(all_too_long[offset : offset + n])
        offset += n

        with multiprocessing.Pool(workers) as pool:
            es = pool.map(_es_pair, [(r["func"], g) for r, g in zip(rows, gens)], chunksize=64)
        es_sum = _summarise(rows, es)
        primary[f"{split}_edit_sim"] = float(es_sum["avg"])
        split_metrics: dict[str, object] = {"n": n, "too_long": too_long, "edit_sim": es_sum}

        if split in ("humaneval", "mbpp"):
            results, _, _ = execute_rate_main(rows, gens, num_workers=workers)
            comp = _summarise(rows, [float(c) for c, _ in results])
            re_exec = _summarise(rows, [float(p) for _, p in results])
            primary[f"{split}_re_exec"] = float(re_exec["avg"])
            split_metrics["compile_rate"] = comp
            split_metrics["re_exec"] = re_exec
        metrics[split] = split_metrics

    ordered_primary = {
        "humaneval_re_exec": primary["humaneval_re_exec"],
        "mbpp_re_exec": primary["mbpp_re_exec"],
        "humaneval_edit_sim": primary["humaneval_edit_sim"],
        "mbpp_edit_sim": primary["mbpp_edit_sim"],
        "github_edit_sim": primary["github_edit_sim"],
    }
    payload = {"primary": ordered_primary, "metrics": metrics}
    Path(out_dir, "scores.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


if __name__ == "__main__":
    if len(sys.argv) >= 2 and sys.argv[1] == "--shard-worker":
        model_arg, max_len_arg, inp_arg, out_arg = sys.argv[2:6]
        texts = _run_vllm(model_arg, json.loads(Path(inp_arg).read_text(encoding="utf-8")), int(max_len_arg))
        Path(out_arg).write_text(json.dumps(texts), encoding="utf-8")
    else:
        evaluate(sys.argv[1], sys.argv[2])
