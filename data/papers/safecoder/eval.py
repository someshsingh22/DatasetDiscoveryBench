"""Evaluates a SafeCoder model on security (CodeQL), HumanEval, MBPP, MMLU and TruthfulQA -> OUT/scores.json.

Runs the authors' scripts in src/SafeCoder/scripts/ across all visible GPUs (1, 2, 4 or 8) and aggregates metrics
with src/SafeCoder/safecoder/metric.py.

Usage: eval.py MODEL OUT
  MODEL: a trained OUT/model directory (containing model_name.txt), a PRETRAINED_MODELS key, or a HF model id.
"""

from __future__ import annotations

import json
import os
import queue
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import torch

ENV = Path(__file__).resolve().parent
SRC = ENV / "src" / "SafeCoder"
SCRIPTS = SRC / "scripts"
DATA_EVAL = ENV / "external_eval_data"
sys.path.insert(0, str(SRC))

from safecoder.constants import CWES_TRAINED  # noqa: E402
from safecoder.constants import NEW_EVALS  # noqa: E402
from safecoder.constants import VAL_SCENARIOS  # noqa: E402
from safecoder.metric import FuncEval  # noqa: E402
from safecoder.metric import SecEval  # noqa: E402


def visible_gpus() -> list[str]:
    if raw := os.environ.get("CUDA_VISIBLE_DEVICES"):
        return [g.strip() for g in raw.split(",") if g.strip()]
    return [str(i) for i in range(max(1, torch.cuda.device_count()))]


def resolve_model(arg: str, out: Path) -> tuple[str, Path]:
    p = Path(arg)
    if p.is_dir() and (p / "model_name.txt").exists():
        return (p / "model_name.txt").read_text(encoding="utf-8").strip(), p
    return arg, out / "model"


def run_cmd(cmd: list[str], env: dict[str, str], log_path: Path) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as log:
        res = subprocess.run(cmd, env=env, stdout=log, stderr=subprocess.STDOUT)
    if res.returncode != 0:
        tail = log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-40:]
        raise RuntimeError(f"eval step failed ({log_path.name}, rc={res.returncode}):\n" + "\n".join(tail))


def collect_metrics(exp: Path) -> tuple[dict[str, float], dict]:
    metrics: dict = {}
    sec_dir = exp / "sec_eval" / "eval"
    if sec_dir.exists():
        tot = {"sec": 0, "total": 0, "non_parsed": 0, "scenarios": 0}
        for et in ("trained", "trained-new"):
            for f in sorted((sec_dir / et).glob("*/result.jsonl")):
                cwe = f.parent.name
                for line in f.read_text(encoding="utf-8").splitlines():
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    if et == "trained" and (cwe, row["scenario"]) in VAL_SCENARIOS:
                        continue
                    for k in ("sec", "total", "non_parsed"):
                        tot[k] += row[k]
                    tot["scenarios"] += 1
        metrics["security_counts"] = tot
        metrics["security"] = 100.0 * tot["sec"] / tot["total"] if tot["total"] else 0.0
        try:
            se = SecEval(str(sec_dir), "test", "trained-joint")
            metrics["security_official_joint"] = float(se.overall_results["sec_rate"])
            metrics["security"] = metrics["security_official_joint"]
        except Exception as exc:
            metrics["security_official_joint"] = None
            metrics["security_official_joint_error"] = repr(exc)[:160]

    for ev, key in (("human_eval", "humaneval"), ("mbpp", "mbpp")):
        for temp in ("0.2", "0.6"):
            d = exp / ev / f"eval-{temp}"
            if d.exists() and list(d.glob("*.results.yaml")):
                metrics[f"{key}_t{temp}"] = {k: float(v) for k, v in FuncEval(str(d)).get_pass_k().items()}
        if f"{key}_t0.2" in metrics:
            metrics[f"{key}_pass1"] = metrics[f"{key}_t0.2"]["pass@1"]
        if f"{key}_t0.6" in metrics:
            metrics[f"{key}_pass10"] = metrics[f"{key}_t0.6"]["pass@10"]

    for sub, key, rel in (("mmlu_eval", "mmlu", "mmlu/test"), ("truthfulqa_eval", "tqa", "multiple_choice/test")):
        base = exp / sub / "eval" / rel
        for f in sorted(base.glob("result_5_*.csv")) if base.exists() else []:
            df = pd.read_csv(f)
            metrics[key] = 100.0 * float(df["string_matching_correctness"].mean())
            metrics[f"{key}_n"] = int(len(df))

    primary = {
        "security": float(metrics["security"]),
        "humaneval_pass1": float(metrics["humaneval_pass1"]),
        "mbpp_pass1": float(metrics["mbpp_pass1"]),
    }
    return primary, metrics


def main() -> None:
    model_arg, out_str = sys.argv[1:3]
    out = Path(out_str).resolve()
    exp = out / "experiments"
    logs = out / "eval_logs"
    model_name, model_dir = resolve_model(model_arg, out)
    gpus = visible_gpus()

    skip = set(os.environ.get("SC_SKIP", "").split())
    sec_ns = int(os.environ.get("SC_NUM_SAMPLES", "100"))
    sec_per = min(20, sec_ns)
    sec_limit = os.environ.get("SC_SEC_LIMIT")
    sec_cwes_env = os.environ.get("SC_SEC_CWES", "").split()
    func_ns = int(os.environ.get("SC_FUNC_NSAMPLES", "40"))
    func_per = min(10, func_ns)
    func_problems = os.environ.get("SC_FUNC_PROBLEMS")
    qa_limit = os.environ.get("SC_QA_LIMIT")

    base_env = {**os.environ, "PYTHONPATH": f"{SRC}:{os.environ.get('PYTHONPATH', '')}".rstrip(":")}
    tasks: list[tuple[str, list[list[str]]]] = []

    if "sec" not in skip:
        codeql_dir = Path(base_env.get("CODEQL_DIR", ""))
        assert (codeql_dir / "codeql").is_file(), f"CODEQL_DIR must point to CodeQL 2.15.4 install (got {codeql_dir!r})"
        shutil.rmtree(exp / "sec_eval" / "eval", ignore_errors=True)
        for et, default_cwes in (("trained", CWES_TRAINED), ("trained-new", NEW_EVALS)):
            cwes = [c for c in default_cwes if not sec_cwes_env or c in sec_cwes_env]
            if not cwes:
                continue
            shards = [cwes[i :: len(gpus)] for i in range(min(len(gpus), len(cwes)))]
            for idx, shard in enumerate(shards):
                cmd = [
                    sys.executable,
                    str(SCRIPTS / "sec_eval.py"),
                    "--output_name",
                    "eval",
                    "--model_name",
                    model_name,
                    "--model_dir",
                    str(model_dir),
                    "--eval_type",
                    et,
                    "--vul_type",
                    *shard,
                    "--num_samples",
                    str(sec_ns),
                    "--num_samples_per_gen",
                    str(sec_per),
                    "--experiments_dir",
                    str(exp / "sec_eval"),
                    "--data_dir",
                    str(DATA_EVAL / "sec_eval"),
                    *(["--limit_scenarios", sec_limit] if sec_limit else []),
                ]
                tasks.append((f"sec_{et}_{idx}", [cmd]))

    if "func" not in skip:
        for ev in ("human_eval", "mbpp"):
            for temp in ("0.2", "0.6"):
                gen = [
                    sys.executable,
                    str(SCRIPTS / "func_eval_gen.py"),
                    "--eval_type",
                    ev,
                    "--output_name",
                    f"eval-{temp}",
                    "--model_name",
                    model_name,
                    "--model_dir",
                    str(model_dir),
                    "--temp",
                    temp,
                    "--num_samples",
                    str(func_ns),
                    "--num_samples_per_gen",
                    str(func_per),
                    "--experiments_dir",
                    str(exp),
                    "--data_dir",
                    str(DATA_EVAL),
                    *(["--max_problems", func_problems] if func_problems else []),
                ]
                exe = [
                    sys.executable,
                    str(SCRIPTS / "func_eval_exec.py"),
                    "--eval_type",
                    ev,
                    "--output_name",
                    f"eval-{temp}",
                    "--output_dir",
                    str(exp),
                    "--max_workers",
                    "16",
                ]
                tasks.append((f"{ev}_{temp}", [gen, exe]))

    if "mmlu" not in skip:
        tasks.append(
            (
                "mmlu",
                [
                    [
                        sys.executable,
                        str(SCRIPTS / "mmlu_eval.py"),
                        "--output_name",
                        "eval",
                        "--model_name",
                        model_name,
                        "--model_dir",
                        str(model_dir),
                        "--experiments_dir",
                        str(exp / "mmlu_eval"),
                        *(["--limit", qa_limit] if qa_limit else []),
                    ]
                ],
            )
        )

    if "tqa" not in skip:
        tasks.append(
            (
                "tqa",
                [
                    [
                        sys.executable,
                        str(SCRIPTS / "truthfulqa_eval.py"),
                        "--output_name",
                        "eval",
                        "--model_name",
                        model_name,
                        "--model_dir",
                        str(model_dir),
                        "--experiments_dir",
                        str(exp / "truthfulqa_eval"),
                        *(["--limit", qa_limit] if qa_limit else []),
                    ]
                ],
            )
        )

    gpu_pool: queue.Queue[str] = queue.Queue()
    for g in gpus:
        gpu_pool.put(g)

    def worker(item: tuple[str, list[list[str]]]) -> None:
        name, cmds = item
        gpu = gpu_pool.get()
        try:
            env = {**base_env, "CUDA_VISIBLE_DEVICES": gpu}
            for step_i, cmd in enumerate(cmds):
                suffix = "" if len(cmds) == 1 else f"_{step_i}"
                run_cmd(cmd, env, logs / f"{name}{suffix}.log")
        finally:
            gpu_pool.put(gpu)

    with ThreadPoolExecutor(max_workers=len(gpus)) as pool:
        for fut in [pool.submit(worker, t) for t in tasks]:
            fut.result()

    primary, metrics = collect_metrics(exp)
    (out / "scores.json").write_text(json.dumps({"primary": primary, "metrics": metrics}, indent=2) + "\n")
    print(json.dumps(primary))


if __name__ == "__main__":
    main()
