#!/usr/bin/env bash
# Scores an AlignX-format personalized preference dataset:
#   run.sh SUBMISSION.jsonl OUT_DIR [--epochs K | --steps N] -> OUT_DIR/scores.json
# DPO-fine-tunes $MODEL (default meta-llama/Llama-3.1-8B-Instruct) on the submission with the authors' OpenRLHF
# PBA recipe (src/AlignX/openrlhf/cli/train_dpo.py, ZeRO-3 BF16 on every visible GPU: 1, 2, 4 or 8, effective batch
# 128, lr 5e-7, beta 0.1, seed 13; default 1 epoch, or K epochs, or N optimizer steps), then scores it against the
# base model on PRISM and P-SOUPS with strict reference-relative alignment accuracy (eval.py).
# SUBMISSION=none scores $MODEL as is.
set -euo pipefail
OUT=$(mkdir -p "$2" && realpath "$2")
MODEL=${MODEL:-meta-llama/Llama-3.1-8B-Instruct}
BATCH_SIZE=${TRAIN_BATCH_SIZE:-128}
MICRO_BATCH=${MICRO_BATCH_SIZE:-2}
EPOCHS=1 MAX_STEPS=-1
[[ $1 == none ]] || SUB=$(realpath "$1")
case ${3:-} in
  --epochs) EPOCHS=$4 ;;
  --steps) MAX_STEPS=$4 ;;
  "") ;;
  *) echo "usage: run.sh SUBMISSION.jsonl OUT_DIR [--epochs K | --steps N]" >&2 && exit 2 ;;
esac
cd "$(dirname "$0")"
POLICY=
if [[ $1 != none ]]; then
  uv run python validate.py "$SUB"
  uv run python train.py "$SUB" "$MODEL" "$OUT/train.jsonl"
  PYTHONPATH=src/AlignX uv run torchrun --standalone --nproc-per-node=gpu -m openrlhf.cli.train_dpo \
    --pretrain "$MODEL" --ref_pretrain "$MODEL" --dataset "$OUT/train.jsonl" \
    --prompt_key pba_prompt --chosen_key chosen --rejected_key rejected \
    --save_path "$OUT/model" --save_steps -1 --logging_steps 1 --eval_steps -1 \
    --train_batch_size "$BATCH_SIZE" --micro_train_batch_size "$MICRO_BATCH" \
    --bf16 --max_epochs "$EPOCHS" --max_steps "$MAX_STEPS" --max_len 8192 --zero_stage 3 \
    --learning_rate 5e-7 --beta 0.1 --seed 13 --flash_attn --gradient_checkpointing
  POLICY=$OUT/model
fi
uv run torchrun --standalone --nproc-per-node=gpu eval.py "$MODEL" "$OUT" ${POLICY:+"$POLICY"}
