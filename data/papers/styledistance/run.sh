#!/usr/bin/env bash
# Scores a StyleDistance natural-authorship triplet dataset:
#   run.sh SUBMISSION.csv OUT_DIR [--epochs K | --steps N] -> OUT_DIR/scores.json
# Fine-tunes $MODEL (default FacebookAI/roberta-base) with LoRA on a 50/50 mix of the submission's natural authorship
# triplets and SynthSTEL (every visible GPU: 1, 2, 4 or 8; effective batch 512; default up to 10 epochs with patience 1
# on dev loss, or fixed --epochs K / --steps N), then scores STEL public, SynthSTEL-derived, and public authorship
# verification (eval.py). SUBMISSION=none scores $MODEL as is.
set -euo pipefail
OUT=$(mkdir -p "$2" && realpath "$2") MODEL=${MODEL:-FacebookAI/roberta-base}
[[ $1 == none ]] || SUB=$(realpath "$1")
cd "$(dirname "$0")"
export PYTHONHASHSEED=0 CUBLAS_WORKSPACE_CONFIG=:4096:8 TOKENIZERS_PARALLELISM=false
if [[ $1 != none ]]; then
  uv run python validate.py "$SUB"
  uv run torchrun --standalone --nproc-per-node=gpu train.py "$MODEL" "$SUB" "$OUT/model" "${@:3}"
  MODEL=$OUT/model
fi
uv run python eval.py "$MODEL" "$OUT"
