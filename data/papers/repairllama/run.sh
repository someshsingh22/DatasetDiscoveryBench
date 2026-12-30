#!/usr/bin/env bash
# Scores a RepairLLaMA IR4xOR2 JSONL dataset: run.sh SUBMISSION.jsonl OUT_DIR [--epochs K | --steps N] -> OUT_DIR/scores.json
# LoRA-fine-tunes $MODEL (default TheBloke/CodeLlama-7B-fp16) on the submission (train.py on every visible GPU: 1, 2, 4
# or 8, global batch 64, 2 epochs default), then evaluates 10-beam patches on Defects4J v2 and HumanEval-Java (eval.py).
# SUBMISSION=none evaluates $MODEL without an adapter (untuned baseline).
set -euo pipefail
OUT=$(mkdir -p "$2" && realpath "$2") MODEL=${MODEL:-TheBloke/CodeLlama-7B-fp16}
[[ $1 == none ]] || SUB=$(realpath "$1")
BUDGET=()
case ${3:-} in
  --epochs | --steps) BUDGET=("$3" "$4") ;;
  "") ;;
  *) echo "usage: run.sh SUBMISSION.jsonl OUT_DIR [--epochs K | --steps N]" >&2 && exit 2 ;;
esac
cd "$(dirname "$0")"
if [[ $1 != none ]]; then
  uv run python validate.py "$SUB"
  uv run torchrun --standalone --nproc-per-node=gpu train.py "$MODEL" "$SUB" "$OUT/adapter" "${BUDGET[@]}"
fi
bash setup_harness.sh
uv run python eval.py "$MODEL" "$OUT" ${SUB:+"$OUT/adapter"}
