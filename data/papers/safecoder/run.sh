#!/usr/bin/env bash
# Scores a SafeCoder JSONL dataset: run.sh SUBMISSION.jsonl OUT_DIR [--epochs K | --steps N] -> OUT_DIR/scores.json
# Validates SUBMISSION.jsonl, mixes it with the authors' evol instruction data, fine-tunes $MODEL (default phi-2;
# full FT for phi-2/starcoder/codegen, LoRA r=16/a=32/d=0.1 for codellama-7b/mistral-7b/llama2-7b via src/SafeCoder),
# and evaluates across visible GPUs on CodeQL security (60 scenarios), HumanEval, MBPP, MMLU and TruthfulQA.
# SUBMISSION=none evaluates $MODEL untuned.
set -euo pipefail
OUT=$(mkdir -p "$2" && realpath "$2") MODEL=${MODEL:-phi-2}
export SC_TF32=${SC_TF32:-1}
[[ $1 == none ]] || SUB=$(realpath "$1")
cd "$(dirname "$0")"
if [[ $1 != none ]]; then
  uv run python validate.py "$SUB"
  uv run python train.py "$SUB" "$MODEL" "$OUT" "${@:3}"
  MODEL=$OUT/model
fi
uv run python eval.py "$MODEL" "$OUT"
