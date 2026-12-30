#!/usr/bin/env bash
# Scores a CleanTest-format Java unit-test dataset: run.sh SUBMISSION.csv OUT_DIR [--epochs K | --steps N] -> OUT_DIR/scores.json
# Fine-tunes $MODEL (default codellama/CodeLlama-7b-hf) on the submission with the authors' 8-bit LoRA recipe
# (src/cleantest/run_gen_llama.py, effective batch 2,048 packed 1,024-token sequences across all visible GPUs,
# default 250 steps), merges the adapter, generates tests on Defects4J, and scores coverage and bug detection
# with the authors' Defects4J harness (eval.py). SUBMISSION=none scores $MODEL as is.
set -euo pipefail
OUT=$(mkdir -p "$2" && realpath "$2") MODEL=${MODEL:-codellama/CodeLlama-7b-hf}
[[ $1 == none ]] || SUB=$(realpath "$1")
cd "$(dirname "$0")"
if [[ $1 != none ]]; then
  uv run python validate.py "$SUB"
  uv run python train.py "$SUB" "$MODEL" "$OUT" "${@:3}"
  MODEL=$OUT/model
fi
uv run python eval.py "$MODEL" "$OUT"
