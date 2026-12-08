#!/usr/bin/env bash
# Train: bash scripts/run_train.sh
set -e
cd "$(dirname "$0")/.."

GPU=${GPU:-0}
SD_PATH=${SD_PATH:-./pretrained/stable-diffusion-2-1-base/}

CUDA_VISIBLE_DEVICES=$GPU python train.py \
    --cave_data_path ./data/CAVE_512_28/ \
    --kaist_data_path ./data/KAIST_CVPR2021/ \
    --mask_path ./data/mask.mat \
    --pretrained_model_name_or_path "$SD_PATH" \
    --save_dir ./Results/Conventional_ours/ours/ \
    --epochs 300 --batch_size 2 --lr 4e-4 --diff_lr 5e-5 \
    --gpu "$GPU"
