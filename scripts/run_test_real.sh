#!/usr/bin/env bash
# Real-captured data test: bash scripts/run_test_real.sh
set -e
cd "$(dirname "$0")/.."

GPU=${GPU:-0}
SD_PATH=${SD_PATH:-./pretrained/stable-diffusion-2-1-base/}
CKPT=${CKPT:-./checkpoints/realcassi.pkl}

CUDA_VISIBLE_DEVICES=$GPU python Test_Real.py \
    --pretrained_model_name_or_path "$SD_PATH" \
    --osediff_path "$CKPT" \
    --save_dir ./results/real \
    --gpu "$GPU"
