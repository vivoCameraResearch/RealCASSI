#!/usr/bin/env bash
# Final paper evaluation on degraded data (PSF + noise); output: results/paper_degraded
# Usage: bash scripts/run_paper_eval.sh
set -e
cd "$(dirname "$0")/.."

GPU=${GPU:-0}
SD_PATH=${SD_PATH:-./pretrained/stable-diffusion-2-1-base/}
CKPT=${CKPT:-./checkpoints/realcassi.pkl}

python Test_Benchmark.py --gpu "$GPU" \
    --pretrained_model_name_or_path "$SD_PATH" \
    --osediff_path "$CKPT" \
    --result_name paper_degraded
