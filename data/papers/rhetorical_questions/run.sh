#!/usr/bin/env bash
# Scores a rhetorical-question dataset: run.sh SUBMISSION.csv OUT_DIR [--epochs K | --steps N] -> OUT_DIR/scores.json
# Extracts frozen $MODEL (default Qwen/Qwen3-32B) last-token hidden states across all visible GPUs (device_map=auto),
# fits source-only PCA-64 diffMean/logistic/hinge linear probes per layer (train.py -> src/rq-representation-probing),
# selects by source-dev AUROC, and scores on the RQ Twitter test split (eval.py).
# SUBMISSION=none scores an untrained LinearModel probe (random N(0, 0.02) init) on $MODEL's middle layer.
set -euo pipefail
OUT=$(mkdir -p "$2" && realpath "$2") MODEL=${MODEL:-Qwen/Qwen3-32B} PROBES=none
[[ $1 == none ]] || SUB=$(realpath "$1")
cd "$(dirname "$0")"
if [[ $1 != none ]]; then
  uv run python validate.py "$SUB"
  uv run python train.py "$MODEL" "$SUB" "$OUT/probes" "${@:3}"
  PROBES=$OUT/probes
fi
uv run python eval.py "$MODEL" "$PROBES" "$OUT"
