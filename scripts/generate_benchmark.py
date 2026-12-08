#!/usr/bin/env python
"""Generate fixed inputs for RealCASSI-Benchmark (Option A).

It reuses ``Dataset_Deg2.FixedDegTestDataset2`` to run the *same* degradation
pipeline used at evaluation time, but generates the measurements **once** with a
fixed per-scene seed and writes them to disk:

    <out_root>/
    ├── meas/scene{id}.mat        # key='meas',  (H, W + (C-1)*len_shift)
    ├── label_deg/scene{id}.mat   # key='label', (H, W, C), PSF-blurred GT
    ├── mask_deg.mat              # key='mask_deg', (H, W, C) effective mask
    └── benchmark.json            # metadata / exact degradation parameters

NOTE: The officially released benchmark was frozen from the original online evaluation
via ``Test_Benchmark.py --force_online --dump_inputs`` (global seed 42). This script
generates an *alternative* fixed set with per-scene seeds and may therefore give slightly
different metrics. Use it only when you want to create a new fixed set from scratch.

After this, ``Test_Benchmark.py`` automatically loads the fixed inputs through
``Dataset_Deg2.PrecomputedDegTestDataset`` (unless ``--force_online`` is given).

Usage:
    python scripts/generate_benchmark.py --gpu 0
"""
import os
import sys
import json
import random
import argparse
import datetime

# Parse --gpu before importing torch so CUDA_VISIBLE_DEVICES takes effect.
_pre = argparse.ArgumentParser(add_help=False)
_pre.add_argument('--gpu', default=None)
_known, _ = _pre.parse_known_args()
if _known.gpu is not None:
    os.environ["CUDA_VISIBLE_DEVICES"] = str(_known.gpu)
os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")

import numpy as np
import scipy.io as sio

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import torch
from Utils import prepare_data6
from Dataset_Deg2 import FixedDegTestDataset2


INCLUDE_IDS = (3, 4, 5, 8, 11, 12, 14, 21, 23, 24)


def load_kaist_test(data_path1):
    """List the benchmark GT files (same selection as Test_Benchmark.py)."""
    mat_files1 = []
    for f in os.listdir(data_path1):
        if f.endswith('.mat'):
            try:
                idx = int(os.path.splitext(f)[0])
            except ValueError:
                continue
            if idx in INCLUDE_IDS:
                mat_files1.append(os.path.join(data_path1, f))
    mat_files1.sort(key=lambda x: int(os.path.splitext(os.path.basename(x))[0]))
    return mat_files1


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def main():
    parser = argparse.ArgumentParser(description="Generate fixed RealCASSI-Benchmark inputs")
    parser.add_argument('--gt_path', default=os.path.join(REPO_ROOT, 'data/KAIST_512_Test'),
                        type=str, help='folder with the 10 clean GT .mat files')
    parser.add_argument('--mask_path',
                        default=os.path.join(REPO_ROOT, 'data/KAIST_512_Test/mat/mask.mat'),
                        type=str, help='raw coded mask')
    parser.add_argument('--out_root', default=os.path.join(REPO_ROOT, 'data/KAIST_512_Test'),
                        type=str, help='where meas/, label_deg/ and benchmark.json are written')
    parser.add_argument('--size', default=512, type=int)
    parser.add_argument('--bands', default=28, type=int)
    parser.add_argument('--len_shift', default=2, type=int)
    parser.add_argument('--scene_num', default=10, type=int)
    parser.add_argument('--enable_psf', type=int, default=1, choices=[0, 1])
    parser.add_argument('--fixed_psf_sigma', default=1.0, type=float)
    parser.add_argument('--fixed_noise_std', default=0.03, type=float)
    parser.add_argument('--scale', default=1.2, type=float)
    parser.add_argument('--seed', default=42, type=int,
                        help='base seed; per-scene seed = seed + scene_id')
    parser.add_argument('--gpu', default='0', type=str)
    opt = parser.parse_args()

    if not os.path.isfile(opt.mask_path):
        raise FileNotFoundError(opt.mask_path)
    gt_files = load_kaist_test(opt.gt_path)
    if len(gt_files) < opt.scene_num:
        raise RuntimeError(
            "found %d GT files but need %d: %s" % (len(gt_files), opt.scene_num, opt.gt_path)
        )
    gt_files = gt_files[:opt.scene_num]
    scene_ids = [int(os.path.splitext(os.path.basename(f))[0]) for f in gt_files]

    meas_dir = os.path.join(opt.out_root, 'meas')
    label_dir = os.path.join(opt.out_root, 'label_deg')
    os.makedirs(meas_dir, exist_ok=True)
    os.makedirs(label_dir, exist_ok=True)

    print("Loading GT ...")
    HR_HSI = prepare_data6(gt_files, opt.scene_num)
    print("GT cube:", HR_HSI.shape)

    # Same class as evaluation -> exactly the same degradation logic.
    dataset = FixedDegTestDataset2(opt, HR_HSI, opt.scene_num)

    for index, sid in enumerate(scene_ids):
        seed = opt.seed + int(sid)
        seed_everything(seed)
        g, _, label, Phi_batch, Phi_s_batch = dataset[index]
        meas = g[0].detach().cpu().numpy().astype(np.float32)              # (H, Wg)
        label_hwc = label.detach().cpu().permute(1, 2, 0).numpy().astype(np.float32)
        sio.savemat(os.path.join(meas_dir, 'scene%d.mat' % sid),
                    {'meas': meas}, do_compression=True)
        sio.savemat(os.path.join(label_dir, 'scene%d.mat' % sid),
                    {'label': label_hwc}, do_compression=True)
        print("[scene %2d] seed=%d meas=%s label=%s"
              % (sid, seed, tuple(meas.shape), tuple(label_hwc.shape)))

    # Effective (degraded) mask, useful for full transparency.
    mask_deg = dataset.mask_3d_deg.astype(np.float32)
    sio.savemat(os.path.join(opt.out_root, 'mask_deg.mat'),
                {'mask_deg': mask_deg}, do_compression=True)

    meas_h = int(opt.size)
    meas_w = int(opt.size + (opt.bands - 1) * opt.len_shift)
    meta = {
        "name": "RealCASSI-Benchmark",
        "version": "1.0",
        "created": datetime.datetime.now().isoformat(timespec='seconds'),
        "scenes": scene_ids,
        "num_scenes": len(scene_ids),
        "spatial_size": [int(opt.size), int(opt.size)],
        "bands": int(opt.bands),
        "len_shift": int(opt.len_shift),
        "measurement_shape": [meas_h, meas_w],
        "wavelength_nm": [450, 650],
        "files": {
            "gt": "*.mat (key='HSI')",
            "mask": "mat/mask.mat (key='mask')",
            "measurement": "meas/scene{id}.mat (key='meas')",
            "reference": "label_deg/scene{id}.mat (key='label')",
            "mask_deg": "mask_deg.mat (key='mask_deg')"
        },
        "degradation": {
            "psf_sigma": float(opt.fixed_psf_sigma),
            "noise_std": float(opt.fixed_noise_std),
            "qe": 0.4,
            "bit": 2048,
            "scale": float(opt.scale),
            "mask_edge_soft_px": 0.2,
            "mask_poly_tx": [0.0, 0.005, 0.0],
            "mask_poly_ty": [0.0, 0.0, 0.0],
            "t_open": 0.98,
            "t_close": 0.01
        },
        "generation_seed": int(opt.seed),
        "per_scene_seed": "seed + scene_id",
        "metrics": {
            "PSNR": "full-cube MSE",
            "SSIM": "mean of per-band 2D SSIM",
            "SAM": "pixel-wise spectral angle in degrees"
        },
        "reference_note": "Metrics are computed against label_deg (PSF-blurred GT)."
    }
    with open(os.path.join(opt.out_root, 'benchmark.json'), 'w', encoding='utf-8') as fp:
        json.dump(meta, fp, indent=2, ensure_ascii=False)

    print("\n[Done] benchmark written to: %s" % opt.out_root)
    print("  meas/        : %d files" % len(scene_ids))
    print("  label_deg/   : %d files" % len(scene_ids))
    print("  mask_deg.mat : %s" % (tuple(mask_deg.shape),))
    print("  benchmark.json")


if __name__ == '__main__':
    main()
