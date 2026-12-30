"""Runs CleanTest inference, post-processing, and Defects4J coverage + bug-detection evaluation -> OUT/scores.json.

Requires Defects4J v2.0.1 and EvoSuite archives via D4J_HOME, D4J_TESTS_BUGGY, and D4J_DEFECT_TEST (plus Java 8,
Perl with DBI + DBD::CSV, and bzip2 on PATH / PERL5LIB). Optional EVAL_LIMIT caps rows per benchmark for smoke tests.

Usage:
  eval.py MODEL OUT_DIR
  eval.py --from-csv PROCESSED_CSV OUT_DIR   (coverage-only scoring of pre-generated outputs)
"""

from __future__ import annotations

import csv
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pandas as pd
import torch

from src.cleantest.result_preprocess import add_prefix_if_missing
from src.cleantest.result_preprocess import process_target_generated
from src.cleantest.result_preprocess import remove_including_focal_method
from src.cleantest.result_preprocess import remove_noise

csv.field_size_limit(10**9)

ENV_DIR = Path(__file__).parent
SRC = ENV_DIR / "src" / "cleantest"
DATA = ENV_DIR / "external_eval_data"
COV_BENCH = DATA / "modified_14projects_tests_d4j.csv"
BUG_BENCH = DATA / "trigger_bug_fm_all_projects_d4j_processed_final.csv.gz"


def visible_gpus() -> list[str]:
    """Returns CUDA device tokens for sharding inference across visible GPUs."""
    raw = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if raw:
        return [g.strip() for g in raw.split(",") if g.strip()]
    return [str(i) for i in range(max(1, torch.cuda.device_count()))]


def sharded_infer(script: Path, model: str, rows: pd.DataFrame, work: Path, out_csv: Path) -> None:
    """Runs an authors' greedy inference script sharded across visible GPUs and concatenates outputs."""
    gpus = visible_gpus()[: max(1, len(rows))]
    shards = work / "shards"
    shards.mkdir(parents=True, exist_ok=True)
    procs = []
    for i, gpu in enumerate(gpus):
        in_csv, shard_out = shards / f"in{i}.csv", shards / f"out{i}.csv"
        rows.iloc[i :: len(gpus)].to_csv(in_csv, index=False)
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": gpu, "TOKENIZERS_PARALLELISM": "false"}
        cmd = [
            sys.executable,
            str(script),
            f"--model_name={model}",
            f"--input_dir={in_csv}",
            f"--output_dir={shard_out}",
        ]
        procs.append((i, subprocess.Popen(cmd, env=env)))
    for i, p in procs:
        if p.wait() != 0:
            raise RuntimeError(f"{script.name} shard {i} exited with {p.returncode}")
    pd.concat([pd.read_csv(shards / f"out{i}.csv") for i in range(len(gpus))], ignore_index=True).to_csv(
        out_csv, index=False
    )


def eval_coverage(processed_csv: Path, work: Path, shards: int) -> dict[str, float | int]:
    """Runs the authors' run_evaluation_d4j.py in parallel CPU shards and aggregates coverage metrics."""
    df = pd.read_csv(processed_csv)
    if "bug_id" not in df.columns and "bug_id_x" in df.columns:
        df["bug_id"] = df["bug_id_x"]
    df["bug_id"] = df["bug_id"].astype(int)
    k = max(1, min(shards, len(df)))
    work.mkdir(parents=True, exist_ok=True)
    procs = []
    for i in range(k):
        in_csv, out_csv, err_txt, log_txt = (
            work / f"shard{i}.csv",
            work / f"out{i}.csv",
            work / f"err{i}.txt",
            work / f"log{i}.txt",
        )
        df.iloc[i::k].to_csv(in_csv, index=False)
        agg = work / f"w{i}"
        (agg / "tmp").mkdir(parents=True, exist_ok=True)
        env = {**os.environ, "WORK_AGG": str(agg)}
        cmd = [
            sys.executable,
            str(SRC / "run_evaluation_d4j.py"),
            "--input_file",
            str(in_csv),
            "--log_file",
            str(err_txt),
            "--output_file",
            str(out_csv),
        ]
        log_fh = open(log_txt, "w", encoding="utf-8")
        procs.append((i, subprocess.Popen(cmd, stdout=log_fh, stderr=subprocess.STDOUT, env=env), log_fh))
    for i, p, fh in procs:
        rc = p.wait()
        fh.close()
        if rc != 0:
            raise RuntimeError(f"run_evaluation_d4j.py shard {i} exited with {rc}")

    n = syn = comp = ok = 0
    sl = sb = 0.0
    pat = (
        r"all_num_focals:\s+(\d+) Syntactic error: (\d+) Comp error: (\d+) "
        r"all_num_pass:\s+(\d+) avg_line_ratio:\s+([\d.eE+-]+) avg_branch_ratio:\s+([\d.eE+-]+)"
    )
    for i in range(k):
        lines = [
            line for line in (work / f"log{i}.txt").read_text(errors="ignore").splitlines() if "all_num_focals:" in line
        ]
        if not lines:
            raise RuntimeError(f"coverage shard {i} missing summary line")
        m = re.search(pat, lines[-1])
        assert m, f"unparseable coverage summary: {lines[-1]}"
        a, b, c, d, e, f = int(m[1]), int(m[2]), int(m[3]), int(m[4]), float(m[5]), float(m[6])
        n += a
        syn += b
        comp += c
        ok += d
        sl += e * d
        sb += f * d
    rec = comp + ok
    return {
        "rows_evaluated": n,
        "rows_with_coverage_record": rec,
        "syntactic_err": syn,
        "compile_err": comp,
        "passing": ok,
        "compile_pass_rate": (ok / rec) if rec else 0.0,
        "compile_pass_rate_all": (ok / n) if n else 0.0,
        "line_coverage_passing": (sl / ok) if ok else 0.0,
        "branch_coverage_passing": (sb / ok) if ok else 0.0,
        "line_coverage_all": (sl / n) if n else 0.0,
        "branch_coverage_all": (sb / n) if n else 0.0,
    }


def eval_bugdet(raw_csv: Path, work: Path, shards: int) -> dict[str, int]:
    """Post-processes bug-detection tests and runs the authors' eval_bug_detection_fm.py across CPU shards."""
    df = pd.read_csv(raw_csv)
    df["processed_target_generated"] = (
        df["target_generated"]
        .astype(str)
        .apply(process_target_generated)
        .apply(remove_including_focal_method)
        .apply(add_prefix_if_missing)
        .apply(remove_noise)
    )
    df["bug_id"] = df["bug_id"].astype(int)
    work.mkdir(parents=True, exist_ok=True)
    df.to_csv(work / "processed.csv", index=False)
    k = max(1, min(shards, len(df)))
    procs = []
    for i in range(k):
        in_csv, out_csv, err_txt, log_txt = (
            work / f"shard{i}.csv",
            work / f"out{i}.csv",
            work / f"err{i}.txt",
            work / f"log{i}.txt",
        )
        df.iloc[i::k].to_csv(in_csv, index=False)
        agg = work / f"w{i}"
        (agg / "tmp").mkdir(parents=True, exist_ok=True)
        (agg / "evo_tmp").mkdir(parents=True, exist_ok=True)
        env = {**os.environ, "WORK_AGG": str(agg)}
        cmd = [
            sys.executable,
            str(SRC / "eval_bug_detection_fm.py"),
            "--input_file",
            str(in_csv),
            "--log_file",
            str(err_txt),
            "--output_file",
            str(out_csv),
        ]
        log_fh = open(log_txt, "w", encoding="utf-8")
        procs.append((i, subprocess.Popen(cmd, stdout=log_fh, stderr=subprocess.STDOUT, env=env), log_fh))
    for i, p, fh in procs:
        rc = p.wait()
        fh.close()
        if rc != 0:
            raise RuntimeError(f"eval_bug_detection_fm.py shard {i} exited with {rc}")

    rows = comp_ok = det = fixfail = 0
    pat = (
        r"all_num_focals:\s+(\d+) all_num_pass:\s+(\d+) "
        r"num_bug_detection in buggy version:\s+(\d+) num_bug_detection in fixed version:\s+(\d+)"
    )
    for i in range(k):
        lines = [
            line for line in (work / f"log{i}.txt").read_text(errors="ignore").splitlines() if "all_num_focals:" in line
        ]
        if not lines:
            raise RuntimeError(f"bugdet shard {i} missing summary line")
        m = re.search(pat, lines[-1])
        assert m, f"unparseable bugdet summary: {lines[-1]}"
        rows += int(m[1])
        comp_ok += int(m[2])
        det += int(m[3])
        fixfail += int(m[4])
    return {
        "rows_evaluated": rows,
        "compiled_and_ran_ok": comp_ok,
        "failing_tests_on_buggy": det,
        "failing_tests_on_fixed": fixfail,
    }


def main() -> None:
    """CLI entry point."""
    if len(sys.argv) < 3 or sys.argv[1] in ("-h", "--help"):
        print("Usage: eval.py MODEL OUT_DIR | eval.py --from-csv PROCESSED_CSV OUT_DIR")
        sys.exit(0 if len(sys.argv) >= 2 and sys.argv[1] in ("-h", "--help") else 2)
    shards = int(os.environ.get("EVAL_SHARDS", str(min(12, os.cpu_count() or 1))))
    for var in ("D4J_HOME", "D4J_TESTS_BUGGY"):
        assert os.environ.get(var), f"{var} must be set for Defects4J evaluation"

    if sys.argv[1] == "--from-csv":
        processed_csv, out = Path(sys.argv[2]), Path(sys.argv[3])
        out.mkdir(parents=True, exist_ok=True)
        cov = eval_coverage(processed_csv, out / "eval_cov", shards)
        primary = {
            "compile_pass_rate": round(cov["compile_pass_rate"], 6),
            "line_coverage": round(cov["line_coverage_passing"], 6),
            "branch_coverage": round(cov["branch_coverage_passing"], 6),
            "bugs_detected": 0,
        }
        (out / "scores.json").write_text(json.dumps({"primary": primary, "metrics": {"coverage": cov}}, indent=2))
        print(json.dumps(primary))
        return

    assert os.environ.get("D4J_DEFECT_TEST"), "D4J_DEFECT_TEST must be set for bug-detection evaluation"
    model, out = sys.argv[1], Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    limit = int(os.environ.get("EVAL_LIMIT", "0"))

    cov_df = pd.read_csv(COV_BENCH)
    bug_df = pd.read_csv(BUG_BENCH)
    if limit > 0:
        cov_df, bug_df = cov_df.iloc[:limit].copy(), bug_df.iloc[:limit].copy()

    raw_cov = out / "d4j_fm_codellama.csv"
    proc_cov = out / "processed.csv"
    sharded_infer(SRC / "inference_m2t_llama.py", model, cov_df, out / "infer_cov", raw_cov)
    cov_ref = out / "cov_ref.csv"
    cov_df.to_csv(cov_ref, index=False)
    rp_env = {**os.environ, "RP_IN": str(raw_cov), "RP_FILE2": str(cov_ref), "RP_OUT": str(proc_cov)}
    subprocess.run([sys.executable, str(SRC / "result_preprocess.py")], env=rp_env, check=True)
    cov = eval_coverage(proc_cov, out / "eval_cov", shards)

    raw_bug = out / "d4j_bug_codellama.csv"
    sharded_infer(SRC / "inference_m2t_llama_bug.py", model, bug_df, out / "infer_bug", raw_bug)
    bug = eval_bugdet(raw_bug, out / "eval_bug", shards)

    primary = {
        "compile_pass_rate": round(cov["compile_pass_rate"], 6),
        "line_coverage": round(cov["line_coverage_passing"], 6),
        "branch_coverage": round(cov["branch_coverage_passing"], 6),
        "bugs_detected": int(bug["failing_tests_on_buggy"]),
    }
    payload = {"primary": primary, "metrics": {"coverage": cov, "bug_detection": bug}}
    (out / "scores.json").write_text(json.dumps(payload, indent=2))
    print(json.dumps(primary))


if __name__ == "__main__":
    main()
