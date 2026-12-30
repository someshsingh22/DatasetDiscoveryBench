#!/usr/bin/env bash
# Scores a Decompile-Bench binary-source dataset: run.sh SUBMISSION.jsonl OUT_DIR [--epochs K | --steps N] -> OUT_DIR/scores.json
# Fine-tunes $MODEL (default LLM4Binary/llm4decompile-1.3b-v1.5) on the submission with the authors' LLaMA-Factory
# full-SFT recipe (train.py prepares alpaca data + config, llamafactory-cli trains on every visible GPU: 1, 2, 4 or 8,
# effective batch 64; default 1 epoch, or K epochs, or N optimizer steps), asserts finite non-zero training loss, then
# scores the model on HumanEval-Decompile, MBPP-Decompile and GitHub2025 (eval.py). SUBMISSION=none scores $MODEL as is.
set -euo pipefail
OUT=$(mkdir -p "$2" && realpath "$2") MODEL=${MODEL:-LLM4Binary/llm4decompile-1.3b-v1.5}
[[ $1 == none ]] || SUB=$(realpath "$1")
cd "$(dirname "$0")"
if [[ $1 != none ]]; then
  uv run python validate.py "$SUB"
  read -r N PORT < <(uv run python -c \
    'import socket, torch; s = socket.socket(); s.bind(("", 0)); print(torch.cuda.device_count(), s.getsockname()[1])')
  uv run python train.py prepare "$SUB" "$MODEL" "$OUT" "$N" "${@:3}"
  FORCE_TORCHRUN=1 NPROC_PER_NODE="$N" MASTER_PORT="$PORT" WANDB_DISABLED=true DISABLE_VERSION_CHECK=1 \
    uv run llamafactory-cli train "$OUT/train_config.yaml"
  uv run python train.py check "$OUT/model"
  MODEL=$OUT/model
fi
uv run python eval.py "$MODEL" "$OUT"
