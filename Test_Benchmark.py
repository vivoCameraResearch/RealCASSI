
# 在导入 torch / 初始化 CUDA 之前解析 --gpu
import os
import sys
import argparse
_pre = argparse.ArgumentParser(add_help=False)
_pre.add_argument('--gpu', default=None)
_known, _ = _pre.parse_known_args()
if _known.gpu is not None:
    os.environ["CUDA_VISIBLE_DEVICES"] = str(_known.gpu)

import torch.utils.data as tud
from torch import optim
from torch.optim.lr_scheduler import MultiStepLR
import time
import datetime
import argparse
import pandas as pd
from torch.autograd import Variable
import torch
import torch.nn as nn
from torchvision.transforms import ToPILImage
from Utils import *


# SD Progressive
from architecture.SDCASSI_vis_SD_pro_diagnostics import SDCASSI


import os
import glob
import re
import traceback
import numpy as np
import random
import scipy.io as sio
from datetime import datetime

import matplotlib.pyplot as plt
import cv2
import colour
from torch.autograd import Variable
from PIL import Image
from skimage.metrics import structural_similarity
from Dataset_Deg2 import FixedDegTestDataset2, PrecomputedDegTestDataset


os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")

# 仓库根目录：所有默认路径都相对于本文件
REPO_ROOT = os.path.dirname(os.path.abspath(__file__))

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Model param
parser = argparse.ArgumentParser(description="Paper evaluation (degraded CASSI)")
parser.add_argument('--gt_path', default=os.path.join(REPO_ROOT, 'data/KAIST_512_Test/'), type=str, help='Path of data')
parser.add_argument('--mask_path', default=os.path.join(REPO_ROOT, 'data/KAIST_512_Test/mat/mask.mat'), type=str, help='Path of mask')
parser.add_argument("--size", default=512, type=int, help='The training image size')
parser.add_argument("--enable_psf", type=int, default=1, choices=[0, 1])
parser.add_argument("--fixed_psf_sigma", type=float, default=1.0)
parser.add_argument("--fixed_noise_std", type=float, default=0.03)
parser.add_argument("--add_gauss_noise_in_test", type=int, default=1, choices=[0, 1])
parser.add_argument("--result_name", type=str, default="paper_degraded",
                    help="result subdir under results/ (default: paper_degraded)")
parser.add_argument("--benchmark_root", type=str,
                    default=os.path.join(REPO_ROOT, 'data/KAIST_512_Test'),
                    help="root with precomputed meas/, label_deg/ and benchmark.json")
parser.add_argument("--force_online", action="store_true",
                    help="ignore precomputed inputs and generate degraded measurements online")
parser.add_argument("--dump_inputs", action="store_true",
                    help="save the exact g/label seen by the model (freeze the benchmark)")
parser.add_argument("--dump_inputs_dir", type=str, default=None,
                    help="output dir for --dump_inputs (default: --benchmark_root)")

parser.add_argument("--save_diagnostics_mat", action="store_true",
                    help="Save per-scene diagnostics to MATLAB .mat (large files)")
parser.add_argument("--max_checkpoints", type=int, default=0,
                    help="0 means evaluate all checkpoints; otherwise evaluate first N")
parser.add_argument("--stage", default=5, type=int, help='Model scale')
parser.add_argument("--trainset_num", default=20000, type=int, help='The number of training samples of each epoch')
parser.add_argument("--testset_num", default=10*1, type=int, help='Total number of testset')
parser.add_argument("--seed", default=42, type=int, help='Random_seed')
parser.add_argument("--gpu", default="0", type=str, help='CUDA_VISIBLE_DEVICES')
parser.add_argument("--batch_size", default=1, type=int, help='Batch_size')
parser.add_argument("--isTrain", default=False, type=bool, help='Train or test')
parser.add_argument("--bands", default=28, type=int, help='The number of channels of Datasets')
parser.add_argument("--scene_num", default=10, type=int, help='The number of scenes of Datasets')
parser.add_argument("--len_shift", default=2, type=int, help=' shift length among bands')
parser.add_argument("--out_path", default='./Results/Ours_SD_SAM', type=str, help=' shift length among bands')
parser.add_argument("--pretrained_model_name_or_path", default=os.path.join(REPO_ROOT, 'pretrained/stable-diffusion-2-1-base/'), type=str)
parser.add_argument("--lora_rank", default=4, type=int)
# precision setting
parser.add_argument("--mixed_precision", type=str, choices=['fp16', 'fp32'], default="fp32")
# merge lora
parser.add_argument("--merge_and_unload_lora", default=False) # merge lora weights before inference
# tile setting
parser.add_argument("--vae_decoder_tiled_size", type=int, default=384) 
parser.add_argument("--vae_encoder_tiled_size", type=int, default=768) 
parser.add_argument("--latent_tiled_size", type=int, default=64) 
parser.add_argument("--latent_tiled_overlap", type=int, default=16) 
parser.add_argument("--osediff_path", type=str,
                    default=os.path.join(REPO_ROOT, 'checkpoints/realcassi.pkl'),
                    help="Checkpoint to evaluate")
parser.add_argument("--osediff_dir", type=str, default=os.path.join(REPO_ROOT, 'checkpoints'))


opt = parser.parse_args()

# =========================================
# 标准 HSI→RGB 所需工具
# =========================================
START_NM = 450   # 起始波长 (nm)
END_NM   = 650   # 终止波长 (nm)
NUM_BANDS = 28
ILLUMINANT = "D65"



def generate_srgb_filters(num_channels=28, start_nm=450, end_nm=650,
                          illuminant_name="D65", include_normalization=True):
    """
    生成 [num_channels, 3] 的“等效线性 sRGB”滤波矩阵 S：
    已包含照明 E(λ)、Δλ、XYZ→线性 sRGB（D65）。
    """
    import colour
    from colour import SpectralShape

    assert num_channels >= 2
    delta = (end_nm - start_nm) / (num_channels - 1)
    shape = SpectralShape(start_nm, end_nm, delta)

    cmfs = colour.MSDS_CMFS["CIE 1931 2 Degree Standard Observer"].copy().interpolate(shape)
    illum = colour.SDS_ILLUMINANTS[illuminant_name].copy().align(cmfs.shape)

    XYZ_bar = cmfs.values               # [N,3]
    E = illum.values[:, None]           # [N,1]

    if include_normalization:
        k = 100.0 / float((E * XYZ_bar[:, 1:2]).sum() * delta)  # ȳ
    else:
        k = 1.0

    M = colour.RGB_COLOURSPACES["sRGB"].matrix_XYZ_to_RGB  # 3x3, D65
    S_lambda = (XYZ_bar @ M.T) * (E * k)   # [N,3]
    S_lambda *= delta                      # 吸收 Δλ
    return torch.from_numpy(S_lambda.astype(np.float32))   # [N,3]

@torch.no_grad()
def hsi_to_linear_srgb(hsi_bchw: torch.Tensor, S_28x3: torch.Tensor) -> torch.Tensor:
    """
    HSI [B,28,H,W]  ->  线性 sRGB [B,3,H,W]（非负）
    """
    B, C, H, W = hsi_bchw.shape
    assert C == S_28x3.shape[0], "HSI 通道数与滤波器不匹配"
    x_flat = hsi_bchw.permute(0, 2, 3, 1).contiguous().view(B, H * W, C)  # [B,HW,28]
    rgb_lin = torch.matmul(x_flat, S_28x3)                                 # [B,HW,3]
    rgb_lin = rgb_lin.view(B, H, W, 3).permute(0, 3, 1, 2)                # [B,3,H,W]
    return rgb_lin.clamp_min_(0.0)


def auto_expose_linear(rgb_lin: torch.Tensor, p=99.5, eps=1e-6, use_luma=True):
    """
    rgb_lin: [B,3,H,W] 线性 sRGB
    返回：rgb_lin_exposed, gain  （gain 形状 [B,1,1,1]）
    """
    if use_luma:
        # Rec.709 luma：更稳定，不易偏色
        luma = 0.2126*rgb_lin[:,0:1] + 0.7152*rgb_lin[:,1:2] + 0.0722*rgb_lin[:,2:3]  # [B,1,H,W]
        x = luma
    else:
        # 对所有像素/通道一起取分位
        x = rgb_lin

    B = rgb_lin.shape[0]
    q = torch.quantile(x.detach().reshape(B, -1), q=p/100.0, dim=1)  # [B]
    gain = (1.0 / (q + eps)).view(B,1,1,1)
    rgb_lin_exposed = torch.clamp(rgb_lin * gain, max=10.0)
    return rgb_lin_exposed, gain

def linear_to_srgb(rgb_lin: torch.Tensor):
    a, thr = 0.055, 0.0031308
    y = torch.where(rgb_lin <= thr, 12.92*rgb_lin, (1+a)*torch.pow(rgb_lin, 1/2.4) - a)
    return y.clamp_(0.0, 1.0)


@torch.no_grad()
def save_rgb_image(rgb_bchw: torch.Tensor, save_path: str):
    """
    保存 [B,3,H,W] 的显示 sRGB 到 PNG（仅取 B=0）
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    rgb_np = rgb_bchw[0].detach().cpu().numpy()               # [3,H,W]
    img = np.moveaxis(rgb_np, 0, -1)                          # [H,W,3]
    img_u8 = (img * 255.0 + 0.5).clip(0, 255).astype(np.uint8)
    Image.fromarray(img_u8).save(save_path)



def load_kaist_test(data_path1):
    # 保留的编号
    include_ids = {3, 4, 5, 8, 11, 12, 14, 21, 23, 24}

    mat_files1 = []
    for f in os.listdir(data_path1):
        if f.endswith('.mat'):
            # 提取编号（假设文件名形如 "1.mat", "12.mat"）
            try:
                idx = int(os.path.splitext(f)[0])
            except ValueError:
                continue  # 文件名不是数字就跳过
            if idx in include_ids:   # 只保留 include_ids
                mat_files1.append(os.path.join(data_path1, f))

    # 按编号排序
    mat_files1.sort(key=lambda x: int(os.path.splitext(os.path.basename(x))[0]))
    return mat_files1


def prepare_data6(file_list, file_num):
    HSI = np.zeros((512, 512, 28, file_num), dtype=np.float32)
    # HSI = np.zeros((2704, 3376, 28, file_num), dtype=np.float32)
    for idx in range(file_num):
        path1 = file_list[idx]
        print(path1)
        data = sio.loadmat(path1)
        
        # 判断 key
        if 'img_expand' in data:
            cur = data['img_expand']
        elif 'HSI' in data:
            cur = data['HSI']
        else:
            raise KeyError(f"{path1} 里既没有 'img_expand' 也没有 'hsi'")

        # HSI[:, :, :, idx] = cur / 65535.0
        HSI[:, :, :, idx] = cur 

    # 归一化裁剪
    HSI[HSI < 0.] = 0.
    HSI[HSI > 1.] = 1.
    return HSI


def prepare_data(file_list, file_num):
    HSI = np.zeros((512, 566, file_num), dtype=np.float32)
    for idx in range(file_num):
        path1 = file_list[idx]
        print(path1)
        data = sio.loadmat(path1)
        cur = data['meas']
        HSI[:, :, idx] = cur 

    # 归一化裁剪
    HSI[HSI < 0.] = 0.
    HSI[HSI > 1.] = 1.
    return HSI

def load_mask(path, bands, len_shift=2):
    """
    path: .mat 文件，里面有 'mask'，形状 (H, W)
    bands: 光谱维数，比如 28
    len_shift: 每个谱段的水平移位步长（像素）
    """
    data = sio.loadmat(path)
    mask2d = data['mask']  # (H, W)

    # 扩展到 3D
    mask_3d = np.tile(mask2d[:, :, None], (1, 1, bands))   # (H, W, C)

    # 转换为 torch，并调维度 -> (C,H,W)
    mask_3d = torch.from_numpy(mask_3d.copy()).float().permute(2, 0, 1)

    # 对每个谱段做 roll
    for i in range(bands):
        mask_3d[i, :, :] = torch.roll(mask_3d[i, :, :], shifts=(-len_shift) * i, dims=1)

    # 计算 Φ_s = Σ Φ^2
    mask_s = torch.sum(mask_3d ** 2, dim=0, keepdim=True)  # (1,H,W)
    mask_s[mask_s == 0] = 1

    return mask_3d.unsqueeze(0), mask_s.unsqueeze(0)

def shift_back(self, x, len_shift=2):
    # shift_back 操作：对每个通道沿水平方向逆向移动 len_shift * i 个像素
    for i in range(self.nC):
        x[:, i, :, :] = torch.roll(x[:, i, :, :], shifts=(-1) * len_shift * i, dims=2)
    return x[:, :, :, :self.size]

def vis(inp, path, flag):
    inp = inp.clamp(min=0., max=1.)
    inp = inp.detach().cpu().permute(2, 3, 1, 0).squeeze(3).numpy()
    fig = plt.figure(figsize=(10, 10))
    for i in range(9):
        plt.subplot(3, 3, i+1)
        plt.imshow(inp[:,:,(i+1)*3], cmap=plt.cm.gray, vmin=0, vmax=1)
        plt.axis('off')
        plt.savefig(os.path.join(path, '{}_results.png').format(flag))

def vis_rgb(inp_list, path, flag):
    for i in range(len(inp_list)):
        inp = inp_list[i]
        inp = ((inp - inp.min())/(inp.max()-inp.min())).permute(2,3,1,0)
        
        img = inp.detach().cpu().squeeze(3).numpy()
        os.makedirs(path, exist_ok=True)
        save_path = os.path.join(path, f'{flag}_stage{i+1}_results.png')
        plt.imsave(save_path, img)

def vis_rgb2(inp, path, flag):
    print(inp.shape)
    inp = ((inp - inp.min())/(inp.max()-inp.min()))
    
    inp = inp.permute(2,3,1,0)
    
    img = inp.detach().cpu().squeeze(3).numpy()
    os.makedirs(path, exist_ok=True)
    save_path = os.path.join(path, f'{flag}_results.png')
    plt.imsave(save_path, img)


print("Random Seed: ", opt.seed)
torch.manual_seed(opt.seed)
torch.cuda.manual_seed(opt.seed)
random.seed(opt.seed)
np.random.seed(opt.seed)
print(opt)

# 读取 groundtruth
GT_HSI_list = load_kaist_test(opt.gt_path)
file_num = len(GT_HSI_list)
HR_HSI = prepare_data6(GT_HSI_list, 10)
print("Loaded HSI Data: ", HR_HSI.shape)

# 退化测试：优先使用预生成的固定 benchmark 输入（meas/ + label_deg/）；
# 若不存在或指定 --force_online，则回退到在线生成（FixedDegTestDataset2）。
_pre_root = opt.benchmark_root
_has_precomputed = (
    os.path.isdir(os.path.join(_pre_root, 'meas')) and
    os.path.isdir(os.path.join(_pre_root, 'label_deg')) and
    os.path.isfile(os.path.join(_pre_root, 'benchmark.json'))
)
if _has_precomputed and not opt.force_online:
    print("[Benchmark] Using precomputed inputs from:", _pre_root)
    Dataset = PrecomputedDegTestDataset(opt, _pre_root)
else:
    print("[Benchmark] Using online degradation (FixedDegTestDataset2)")
    Dataset = FixedDegTestDataset2(opt, HR_HSI, opt.scene_num)
loader_test = tud.DataLoader(Dataset, batch_size=opt.batch_size, shuffle=False, num_workers=0)

# 自动遍历目录下全部 .pkl 文件（不递归扫描子目录）。
# 文件名示例：model_all_121_34.9133.pkl
def checkpoint_sort_key(ckpt_path):
    name = os.path.basename(ckpt_path)
    match = re.search(r"model_all_(\d+)(?:_|\.pkl$)", name)
    epoch_num = int(match.group(1)) if match else float("inf")
    return (epoch_num, name)


def checkpoint_epoch(ckpt_path):
    match = re.search(r"model_all_(\d+)(?:_|\.pkl$)", os.path.basename(ckpt_path))
    return int(match.group(1)) if match else None


def ensure_dir(path):
    os.makedirs(path, exist_ok=True)


# 只测试指定的 checkpoint
target_ckpt = opt.osediff_path

if not os.path.isfile(target_ckpt):
    raise FileNotFoundError(
        f"Checkpoint 不存在: {target_ckpt}"
    )

pkl_files = [target_ckpt]

# 初始化光谱到 RGB 的转换参数。
S_filters = generate_srgb_filters(
    num_channels=NUM_BANDS,
    start_nm=START_NM,
    end_nm=END_NM,
    illuminant_name=ILLUMINANT,
    include_normalization=True,
).to(device)

# 两份统计文件分别记录 checkpoint 均值及逐场景结果。
_result_name = opt.result_name or "paper_degraded"
result_root = os.path.join(REPO_ROOT, "results", _result_name)
ensure_dir(result_root)
metrics_txt = os.path.join(result_root, "metrics_all_pkl.txt")
metrics_detail_txt = os.path.join(result_root, "metrics_per_scene.txt")
failed_txt = os.path.join(result_root, "failed_checkpoints.txt")

# 每次运行都重新生成文件，避免多次执行导致重复统计。
with open(metrics_txt, "w", encoding="utf-8") as f:
    f.write("epoch\tPSNR(dB)\tSSIM\tSAM\tckpt_path\tdate\n")
with open(metrics_detail_txt, "w", encoding="utf-8") as f:
    f.write("checkpoint\tscene\tPSNR(dB)\tSSIM\tSAM\n")
with open(failed_txt, "w", encoding="utf-8") as f:
    f.write("checkpoint\terror\n")


# =====================================================================
# Standard spectral fidelity evaluation (pixel-wise SAM, in degrees,
# mean band-wise SSIM). The legacy per-band SAM has been removed.
# =====================================================================
import csv

DIAG_KEYS = [
    "hsi_pre_sd", "hsi_post_pgsf", "hsi_final",
    "hsi_rgb_roundtrip", "hsi_post_sd",
]
FULL_HSI_KEYS = ["hsi_pre_sd", "hsi_post_pgsf", "hsi_final"]
RGB_PATH_KEYS = ["hsi_rgb_roundtrip", "hsi_post_sd"]
# Separate domains: before/after RGB-to-HSI operates on mask-modulated input.

def _to_numpy4(t):
    if torch.is_tensor(t):
        t = t.detach().float().cpu().numpy()
    return np.asarray(t, dtype=np.float64)

def standard_sam(gt, pred, valid_mask=None, eps=1e-8):
    """Per-pixel angle between spectral vectors across the channel axis."""
    a, b = _to_numpy4(gt), _to_numpy4(pred)
    if a.shape != b.shape or a.ndim != 4:
        raise ValueError(f"SAM shapes differ: {a.shape} vs {b.shape}")
    dot = np.sum(a * b, axis=1)
    na = np.linalg.norm(a, axis=1)
    nb = np.linalg.norm(b, axis=1)
    valid = (na > eps) & (nb > eps)
    if valid_mask is not None:
        m = _to_numpy4(valid_mask)
        if m.ndim == 4:
            # One 2D original mask, repeated for all spectral bands.
            m = m[:, 0]
        valid &= (m > eps)
    if not np.any(valid):
        return float("nan")
    cosine = np.clip(dot[valid] / (na[valid] * nb[valid]), -1.0, 1.0)
    return float(np.degrees(np.arccos(cosine)).mean())

def cube_metrics(gt, pred, valid_mask=None):
    """Standard full-cube PSNR, mean band-wise SSIM and pixel-wise SAM."""
    a, b = _to_numpy4(gt), _to_numpy4(pred)
    if a.shape != b.shape or a.ndim != 4:
        raise ValueError(f"Metric shapes differ: {a.shape} vs {b.shape}")
    # Consistent with original final evaluation: clamp predictions only.
    b = np.clip(b, 0, 1)
    if valid_mask is not None:
        mask = _to_numpy4(valid_mask)
        valid = np.broadcast_to(mask > 1e-8, a.shape)
        if not valid.any():
            return {"psnr": float("nan"), "ssim": float("nan"),
                    "sam": float("nan"), "rmse": float("nan")}
        mse = float(np.mean((a[valid] - b[valid]) ** 2))
    else:
        mse = float(np.mean((a - b) ** 2))
    psnr = float(-10 * np.log10(max(mse, 1e-16)))
    if valid_mask is None:
        vals = [structural_similarity(a[n,c], b[n,c], data_range=1.0)
                for n in range(a.shape[0]) for c in range(a.shape[1])]
        ssim = float(np.mean(vals))
    else:
        # SSIM restricted to nonrectangular mask is not directly well-defined.
        ssim = float("nan")
    return {"psnr": psnr, "ssim": ssim,
            "sam": standard_sam(a, b, valid_mask),
            "rmse": float(np.sqrt(mse))}

def summarize_diagnostics(diag, label, stages, phi):
    """Return separate full-HSI and mask-domain evaluations."""
    rows = []
    for key in FULL_HSI_KEYS:
        if key in diag:
            rows.append((key, "full_hsi", cube_metrics(label, diag[key])))
    # The rgb2hsi output is NOT guaranteed to be the same spectral domain as
    # Phi*GT. Report this solely as a proxy, never directly compare its
    # SAM numerically with the full-HSI lines.
    masked_ref = label * phi
    mask_valid = (phi[:, 0:1] > 1e-8)
    for key in RGB_PATH_KEYS:
        if key in diag:
            rows.append((key, "masked_proxy", cube_metrics(
                masked_ref, diag[key], valid_mask=mask_valid
            )))
    for i, tensor in enumerate(stages):
        rows.append((f"stage_{i+1}", "full_hsi", cube_metrics(label, tensor)))
    return rows

def save_diagnostic_mat(filename, diagnostics, label):
    needed = ["hsi_pre_sd", "rgb_pre_sd", "rgb_post_sd",
              "hsi_rgb_roundtrip", "hsi_post_sd", "hsi_post_pgsf",
              "hsi_final", "mask", "rgb_post_pgsf", "rgb_final"]
    payload = {"GT": label.detach().float().cpu().numpy()}
    for key in needed:
        if key in diagnostics:
            payload[key] = diagnostics[key].detach().float().cpu().numpy()
    sio.savemat(filename, payload, do_compression=True)


# =====================================================================
# RGB spatial fidelity metrics, computed against a FIXED reference for
# each comparison group.  No-reference IQA is not used as primary evidence.
# =====================================================================
def rgb_spatial_metrics(pred, ref):
    """
    pred/ref: [B,3,H,W] sRGB in [0,1].
    Returns scene-mean RGB PSNR, SSIM, gradient MAE, HFEN and tolerant Edge F1.
    HFEN: LoG-style filtered error / filtered reference norm.
    Edge F1: one-pixel-tolerant Canny edge agreement.
    """
    p = _to_numpy4(pred).clip(0, 1)
    r = _to_numpy4(ref).clip(0, 1)
    if p.shape != r.shape or p.ndim != 4 or p.shape[1] != 3:
        raise ValueError(f"RGB shape mismatch: {p.shape} vs {r.shape}")
    values = {"RGB_PSNR": [], "RGB_SSIM": [], "Gradient_MAE": [],
              "HFEN": [], "Edge_F1": [], "Edge_Precision": [], "Edge_Recall": []}
    for n in range(p.shape[0]):
        x, y = p[n], r[n]
        mse = float(np.mean((x-y)**2))
        values["RGB_PSNR"].append(-10 * np.log10(max(mse, 1e-12)))
        values["RGB_SSIM"].append(float(structural_similarity(
            y.transpose(1,2,0), x.transpose(1,2,0),
            data_range=1.0, channel_axis=2
        )))
        dx = np.mean(np.abs(np.diff(x, axis=2) - np.diff(y, axis=2)))
        dy = np.mean(np.abs(np.diff(x, axis=1) - np.diff(y, axis=1)))
        values["Gradient_MAE"].append(float((dx + dy) / 2))

        # High-frequency error norm, normalized by the reference response.
        xgray = cv2.cvtColor(x.transpose(1,2,0).astype(np.float32), cv2.COLOR_RGB2GRAY)
        ygray = cv2.cvtColor(y.transpose(1,2,0).astype(np.float32), cv2.COLOR_RGB2GRAY)
        # 9x9 Gaussian, sigma 1.5 then Laplacian approximates LoG.
        lx = cv2.Laplacian(cv2.GaussianBlur(xgray, (9,9), 1.5),
                           cv2.CV_32F, ksize=3)
        ly = cv2.Laplacian(cv2.GaussianBlur(ygray, (9,9), 1.5),
                           cv2.CV_32F, ksize=3)
        values["HFEN"].append(float(
            np.linalg.norm(lx-ly) / (np.linalg.norm(ly) + 1e-8)
        ))
        # Fixed Canny thresholds in 8-bit sRGB; tolerate 1 pixel alignment.
        ex = cv2.Canny((xgray * 255).round().astype(np.uint8), 100, 200) > 0
        ey = cv2.Canny((ygray * 255).round().astype(np.uint8), 100, 200) > 0
        kernel = np.ones((3,3), dtype=np.uint8)
        ex_near = cv2.dilate(ex.astype(np.uint8), kernel) > 0
        ey_near = cv2.dilate(ey.astype(np.uint8), kernel) > 0
        tp_pred = int(np.count_nonzero(ex & ey_near))
        tp_gt = int(np.count_nonzero(ey & ex_near))
        npred = int(ex.sum())
        ngt = int(ey.sum())
        precision = tp_pred / npred if npred else float(ngt == 0)
        recall = tp_gt / ngt if ngt else float(npred == 0)
        f1 = (2*precision*recall/(precision+recall)
              if precision+recall else 0.0)
        values["Edge_Precision"].append(float(precision))
        values["Edge_Recall"].append(float(recall))
        values["Edge_F1"].append(float(f1))
    return {k: float(np.mean(v)) for k,v in values.items()}


def rgb_diagnostic_rows(model, diag, label, phi):
    # Network's actual SD input is sRGB(HSI * Phi).
    # So separately record a masked reference and a complete-scene reference.
    label = label.to(device)
    phi = phi.to(device)
    reference = {
        "masked_gt": model.s2srgb(label * phi),
        "full_gt": model.s2srgb(label),
    }
    cases = [
        ("rgb_pre_sd", "masked_gt"),
        ("rgb_post_sd", "masked_gt"),
        ("rgb_pre_sd", "full_gt"),
        ("rgb_post_sd", "full_gt"),
        ("rgb_post_pgsf", "full_gt"),
        ("rgb_final", "full_gt"),
    ]
    rows = []
    for state, domain in cases:
        if state not in diag:
            raise KeyError(f"Network diagnostics is missing {state}; "
                           "use the modified RGB network file")
        rows.append((state, domain, rgb_spatial_metrics(diag[state], reference[domain])))
    return rows


def evaluate_one_checkpoint(ckpt_path, ckpt_index):
    """加载一个 checkpoint，计算全部测试样本的 PSNR / SSIM / SAM。"""
    ckpt_name = os.path.splitext(os.path.basename(ckpt_path))[0]
    epoch = checkpoint_epoch(ckpt_path)
    # 发布权重 realcassi.pkl 不含 epoch 信息，用 "final" 标记。
    epoch_str = f"{epoch:03d}" if epoch is not None else "final"

    print("\n" + "=" * 80)
    print(f"[{ckpt_index}/{len(pkl_files)}] Testing: {ckpt_name}")
    print(f"Checkpoint path: {ckpt_path}")
    print("=" * 80)

    # SDCASSI(opt) 中若依赖 osediff_path，须在实例化模型前更新。
    opt.osediff_path = ckpt_path

    model = SDCASSI(opt).cuda()
    try:
        
        ckpt = torch.load(ckpt_path, map_location="cuda")
        model.load_state_dict(ckpt["model_dpu"], strict=False)
        del ckpt
        model.eval()

        # diagnostics CSV 放在 diagnostics/<ckpt>/；最终图与 HSI 放在 result_root。
        save_root = os.path.join(result_root, "diagnostics", ckpt_name)
        fig_path = os.path.join(save_root, "RGB_vis")
        fig_path_final = os.path.join(result_root, "Final")
        real_path = os.path.join(result_root, "Real")
        for path in (save_root, fig_path, fig_path_final, real_path):
            ensure_dir(path)

        psnr_list = []
        ssim_list = []
        sam_list = []
        diag_rows = []
        rgb_rows = []
        res_list = []

        with torch.no_grad():
            for step, (g, g_2, label, Phi_batch, Phi_s_batch) in enumerate(loader_test):
                print(
                    f"[{ckpt_name}] sample {step}: "
                    f"max={g.max():.6f} min={g.min():.6f} mean={g.mean():.6f}"
                )

                # Optionally freeze the exact measurements/reference seen by the model.
                if getattr(opt, 'dump_inputs', False):
                    _sid = int(os.path.splitext(os.path.basename(GT_HSI_list[step]))[0])
                    _dump_root = opt.dump_inputs_dir or opt.benchmark_root
                    _meas_dir = os.path.join(_dump_root, 'meas')
                    _label_dir = os.path.join(_dump_root, 'label_deg')
                    os.makedirs(_meas_dir, exist_ok=True)
                    os.makedirs(_label_dir, exist_ok=True)
                    _g_np = g[0, 0].detach().cpu().numpy().astype(np.float32)
                    _l_np = label[0].detach().cpu().permute(1, 2, 0).numpy().astype(np.float32)
                    sio.savemat(os.path.join(_meas_dir, 'scene%d.mat' % _sid),
                                {'meas': _g_np}, do_compression=True)
                    sio.savemat(os.path.join(_label_dir, 'scene%d.mat' % _sid),
                                {'label': _l_np}, do_compression=True)

                # 推理接口与最后一个 stage 的选择方式。
                outputs = model(
                    g.to(device),
                    input_mask=(Phi_batch.to(device), Phi_s_batch.to(device)),
                    return_diagnostics=True
                )
                (out, hsi_init, Res1, Res2, before_f, transfer_hsi,
                 rgb_now, f_refine_rgb_list, diagnostics) = outputs
                if len(out) != opt.stage:
                    raise RuntimeError("Stage count mismatch")
                result = out[opt.stage - 1].clamp(min=0.0, max=1.0)
                result_compute = result.detach().cpu().numpy()

                # Full-cube metrics: PSNR / band-wise SSIM / pixel-wise SAM.
                final_metrics = cube_metrics(label, result)
                psnr = final_metrics["psnr"]
                ssim = final_metrics["ssim"]
                sam = final_metrics["sam"]

                # Measurements and returned diagnostics must share device.
                eval_rows = summarize_diagnostics(
                    diagnostics, label.to(device), out, Phi_batch.to(device)
                )
                for name, domain, m in eval_rows:
                    diag_rows.append({
                        "checkpoint": ckpt_name, "scene": step,
                        "state": name, "domain": domain,
                        "psnr": m["psnr"], "ssim": m["ssim"],
                        "sam": m["sam"], "rmse": m["rmse"],
                    })

                # RGB-domain spatial fidelity, two references kept separate.
                for state, ref_name, scores in rgb_diagnostic_rows(
                    model, diagnostics, label, Phi_batch
                ):
                    rgb_rows.append({
                        "checkpoint": ckpt_name, "scene": step,
                        "state": state, "reference": ref_name, **scores
                    })
                pre = next(r for r in rgb_rows
                           if r["scene"] == step and r["state"] == "rgb_pre_sd"
                           and r["reference"] == "masked_gt")
                post = next(r for r in rgb_rows
                            if r["scene"] == step and r["state"] == "rgb_post_sd"
                            and r["reference"] == "masked_gt")
                print(f"scene={step} RGB(masked GT) pre/post SD: "
                      f"PSNR {pre['RGB_PSNR']:.3f}/{post['RGB_PSNR']:.3f}, "
                      f"SSIM {pre['RGB_SSIM']:.4f}/{post['RGB_SSIM']:.4f}, "
                      f"EdgeF1 {pre['Edge_F1']:.4f}/{post['Edge_F1']:.4f}")

                if opt.save_diagnostics_mat:
                    mat_dir = os.path.join(save_root, "diagnostic_mat")
                    ensure_dir(mat_dir)
                    save_diagnostic_mat(
                        os.path.join(mat_dir, f"scene_{step:03d}.mat"),
                        diagnostics, label
                    )
                print(f"scene={step} final SAM(pixel)={sam:.4f}")

                psnr_list.append(psnr)
                ssim_list.append(ssim)
                sam_list.append(sam)

                # 保存最终 RGB 与 HSI（放在 result_root/Final 与 result_root/Real）
                try:
                    with torch.no_grad():
                        rgb_final = model.s2srgb(result)
                    rgb_np = rgb_final[0].detach().cpu().numpy()
                    img = np.moveaxis(rgb_np, 0, -1)
                    img_u8 = (img * 255.0 + 0.5).clip(0, 255).astype(np.uint8)
                    Image.fromarray(img_u8).save(
                        os.path.join(fig_path_final, f"{step}.png")
                    )
                except Exception as e:
                    print(f"[{ckpt_name}] save final RGB scene {step} failed: {e}")
                res_list.append(result.detach().cpu().permute(0, 2, 3, 1).numpy())

                # 每一条记录都带 checkpoint 名称，避免不同模型的逐场景结果混淆。
                with open(metrics_detail_txt, "a", encoding="utf-8") as f_step:
                    f_step.write(
                        f"{ckpt_name}\t{step}\t{psnr:.4f}\t{ssim:.4f}\t{sam:.4f}\n"
                    )

        if res_list:
            res_np = np.concatenate(res_list, axis=0)
            mat_path = os.path.join(real_path, "output.mat")
            sio.savemat(mat_path, {"res": res_np}, do_compression=True)
            print(f"[{ckpt_name}] Saved: {mat_path} shape={res_np.shape}")

        # Save per-scene RGB spatial results and grouped means.
        rgb_detail_csv = os.path.join(save_root, "rgb_spatial_per_scene.csv")
        rgb_cols = ["checkpoint", "scene", "state", "reference", "RGB_PSNR",
                    "RGB_SSIM", "Gradient_MAE", "HFEN", "Edge_F1",
                    "Edge_Precision", "Edge_Recall"]
        with open(rgb_detail_csv, "w", newline="", encoding="utf-8") as fp:
            writer = csv.DictWriter(fp, fieldnames=rgb_cols)
            writer.writeheader()
            writer.writerows(rgb_rows)
        rgb_groups = {}
        for row in rgb_rows:
            rgb_groups.setdefault((row["state"], row["reference"]), []).append(row)
        rgb_mean_csv = os.path.join(save_root, "rgb_spatial_mean.csv")
        with open(rgb_mean_csv, "w", newline="", encoding="utf-8") as fp:
            writer = csv.writer(fp)
            writer.writerow(["state", "reference", "samples", *rgb_cols[4:]])
            for (state, reference), rows in rgb_groups.items():
                writer.writerow([state, reference, len(rows),
                                 *[float(np.mean([r[key] for r in rows]))
                                   for key in rgb_cols[4:]]])
        print("\\n" + "="*78)
        print("RGB SPATIAL FIDELITY: MEAN OVER TEST SCENES")
        print("="*78)
        print("State                    Reference   PSNR     SSIM    GradMAE    HFEN   EdgeF1")
        for (state, ref_name), rows in rgb_groups.items():
            m = {k: float(np.mean([r[k] for r in rows])) for k in rgb_cols[4:]}
            print(f"{state:<24} {ref_name:<10} "
                  f"{m['RGB_PSNR']:7.3f} {m['RGB_SSIM']:8.4f} "
                  f"{m['Gradient_MAE']:9.5f} {m['HFEN']:8.4f} {m['Edge_F1']:8.4f}")
        print(f"Saved RGB CSV: {rgb_detail_csv}, {rgb_mean_csv}")
        print("="*78+"\\n")

        # One CSV per checkpoint plus a per-state averaged CSV.
        diagnostic_csv = os.path.join(save_root, "diagnostics_per_scene.csv")
        with open(diagnostic_csv, "w", newline="", encoding="utf-8") as fp:
            writer = csv.DictWriter(fp, fieldnames=[
                "checkpoint", "scene", "state", "domain",
                "psnr", "ssim", "sam", "rmse"
            ])
            writer.writeheader()
            writer.writerows(diag_rows)

        groups = {}
        for r in diag_rows:
            groups.setdefault((r["state"], r["domain"]), []).append(r)
        summary_csv = os.path.join(save_root, "diagnostics_mean.csv")
        with open(summary_csv, "w", newline="", encoding="utf-8") as fp:
            writer = csv.writer(fp)
            writer.writerow(["state", "domain", "samples", "PSNR", "SSIM", "SAM", "RMSE"])
            for (name, domain), rr in sorted(groups.items()):
                averages = [
                    float(np.nanmean([r[k] for r in rr]))
                    if np.isfinite([r[k] for r in rr]).any() else float("nan")
                    for k in ("psnr", "ssim", "sam", "rmse")
                ]
                writer.writerow([name, domain, len(rr), *averages])
        print(f"Saved diagnostic tables: {diagnostic_csv}, {summary_csv}")
        print("\\n" + "=" * 78)
        print("INTERMEDIATE SPECTRAL RESULTS (per-scene averages)")
        print("=" * 78)
        for (name, domain), rr in sorted(groups.items()):
            mean_sam = float(np.nanmean([r["sam"] for r in rr]))
            mean_psnr = float(np.nanmean([r["psnr"] for r in rr]))
            print(f"{name:<23} {domain:<14} "
                  f"PSNR={mean_psnr:8.4f}  SAM={mean_sam:8.4f}")
        print("Full-HSI metrics and masked-proxy metrics have DIFFERENT references.")
        print("=" * 78 + "\\n")

        if not psnr_list:
            raise RuntimeError(f"没有测试样本：{ckpt_name}")

        # 用实际测试的样本数平均，而不是写死除以 10。
        test_avg_psnr = float(np.mean(psnr_list))
        test_avg_ssim = float(np.mean(ssim_list))
        test_avg_sam = float(np.mean(sam_list))

        print(
            f"[{ckpt_name}] test Avg PSNR = {test_avg_psnr:.4f}, "
            f"test Avg SSIM = {test_avg_ssim:.4f}, "
            f"test Avg SAM = {test_avg_sam:.4f}"
        )

        with open(metrics_txt, "a", encoding="utf-8") as f:
            f.write(
                f"{epoch_str}\t{test_avg_psnr:.4f}\t"
                f"{test_avg_ssim:.4f}\t{test_avg_sam:.4f}\t"
                f"{ckpt_path}\t{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n"
            )

        return {
            "name": ckpt_name,
            "epoch": epoch_str,
            "psnr": test_avg_psnr,
            "ssim": test_avg_ssim,
            "sam": test_avg_sam,
        }
    finally:
        # 每个 checkpoint 推理完释放模型，降低连续评测时的 GPU 内存压力。
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


all_results = []
failed_results = []

for ckpt_index, ckpt_path in enumerate(pkl_files, start=1):
    try:
        item = evaluate_one_checkpoint(ckpt_path, ckpt_index)
        all_results.append(item)
    except Exception as exc:
        # 单个 checkpoint 加载/评测失败时，继续测试其余文件。
        print(f"\n[ERROR] {os.path.basename(ckpt_path)}: {exc}")
        traceback.print_exc()
        failed_results.append(os.path.basename(ckpt_path))
        with open(failed_txt, "a", encoding="utf-8") as f:
            f.write(
                f"{os.path.basename(ckpt_path)}\t"
                f"{str(exc).replace(chr(10), ' ')}\n"
            )
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

print("\n" + "=" * 80)
print(f"全部测试结束：共 {len(pkl_files)} 个 checkpoint，"
      f"成功 {len(all_results)} 个，失败 {len(failed_results)} 个。")
print(f"平均指标汇总：{metrics_txt}")
print(f"逐场景指标：{metrics_detail_txt}")
if failed_results:
    print(f"失败记录：{failed_txt}")

if all_results:
    best = max(all_results, key=lambda item: item["psnr"])
    print(
        f"最高 PSNR：{best['name']} | "
        f"PSNR={best['psnr']:.4f} "
        f"SSIM={best['ssim']:.4f} SAM={best['sam']:.4f}"
    )
