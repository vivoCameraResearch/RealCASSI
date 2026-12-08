#!/usr/bin/env bash
# KAIST degraded test: bash scripts/run_test_kaist.sh
set -e
cd "$(dirname "$0")/.."

GPU=${GPU:-0}
SD_PATH=${SD_PATH:-./pretrained/stable-diffusion-2-1-base/}
CKPT=${CKPT:-./checkpoints/realcassi.pkl}

CUDA_VISIBLE_DEVICES=$GPU python Test_KAIST_metric.py \
    --pretrained_model_name_or_path "$SD_PATH" \
    --osediff_path "$CKPT" \
    --save_dir ./results/kaist_deg_quick \
    --gpu "$GPU"
