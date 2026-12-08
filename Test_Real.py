# infer.py
import os
import sys
import glob
import argparse
import time
import datetime
from pathlib import Path

# 在导入 torch / 初始化 CUDA 之前解析 --gpu，保证 CUDA_VISIBLE_DEVICES 生效
_pre = argparse.ArgumentParser(add_help=False)
_pre.add_argument('--gpu', default=None)
_known, _ = _pre.parse_known_args()
if _known.gpu is not None:
    os.environ["CUDA_VISIBLE_DEVICES"] = str(_known.gpu)
os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")

import numpy as np
import scipy.io as sio
import torch
import torch.nn as nn
from torch.autograd import Variable

import matplotlib.pyplot as plt
from PIL import Image

from architecture.SDCASSI_vis import SDCASSI

# 仓库根目录：所有默认路径都相对于本文件
REPO_ROOT = os.path.dirname(os.path.abspath(__file__))

# ------------------------------
# 工具与依赖
# ------------------------------
import random
from torchvision.transforms import ToPILImage

# ===== Utils 工具 =====
from Utils import *
import glob, os, re

# ------------------------------
# 解析参数（批处理相关参数）
# ------------------------------
def build_parser():
    parser = argparse.ArgumentParser(description="Real CASSI inference (Ours)")

    # 数据 / 掩膜
    parser.add_argument('--data_path', default=os.path.join(REPO_ROOT, 'data/TSA_real/Measurements/'), type=str)
    parser.add_argument('--mask_path', default=os.path.join(REPO_ROOT, 'data/TSA_real/mask_3d_shift.mat'), type=str)
    parser.add_argument("--size", default=660, type=int)
    parser.add_argument("--stage", default=5, type=int)
    parser.add_argument("--trainset_num", default=20000, type=int)
    parser.add_argument("--testset_num", default=10*1, type=int)
    parser.add_argument("--seed", default=42, type=int)
    parser.add_argument("--batch_size", default=1, type=int)
    parser.add_argument("--isTrain", default=False, type=bool)
    parser.add_argument("--bands", default=28, type=int)
    parser.add_argument("--scene_num", default=5, type=int, help="真实场景数量（scene1..scene5）")
    parser.add_argument("--len_shift", default=2, type=int)
    parser.add_argument("--out_path", default=os.path.join(REPO_ROOT, 'results/real'), type=str)
    parser.add_argument("--save_dir", default=os.path.join(REPO_ROOT, 'results/real'), type=str, help="结果保存目录")
    parser.add_argument("--save_mat", type=int, default=1, choices=[0, 1], help="是否保存重建 HSI 的 .mat")

    # SD / LoRA
    parser.add_argument("--pretrained_model_name_or_path", default=os.path.join(REPO_ROOT, 'pretrained/stable-diffusion-2-1-base/'), type=str)
    parser.add_argument("--lora_rank", default=4, type=int)
    parser.add_argument("--mixed_precision", type=str, choices=['fp16', 'fp32'], default="fp32")
    parser.add_argument("--merge_and_unload_lora", default=False)
    parser.add_argument("--save_merge", default=True)
    parser.add_argument("--vae_decoder_tiled_size", type=int, default=384)
    parser.add_argument("--vae_encoder_tiled_size", type=int, default=768)
    parser.add_argument("--latent_tiled_size", type=int, default=64)
    parser.add_argument("--latent_tiled_overlap", type=int, default=16)

    # 模型权重（单个 checkpoint 推理）
    parser.add_argument("--osediff_path", type=str,
                        default=os.path.join(REPO_ROOT, 'checkpoints/realcassi.pkl'))
    parser.add_argument("--osediff_dir", type=str, default=os.path.join(REPO_ROOT, 'checkpoints'))
    parser.add_argument("--gpu", type=str, default="0", help="CUDA_VISIBLE_DEVICES 设置，如 '0' 或 '0,1'")

    return parser

# ------------------------------
# HSI -> sRGB 工具
# ------------------------------
START_NM = 450
END_NM   = 650
NUM_BANDS = 28
ILLUMINANT = "D65"

def generate_srgb_filters(num_channels=28, start_nm=450, end_nm=650,
                          illuminant_name="D65", include_normalization=True):
    import colour
    from colour import SpectralShape

    assert num_channels >= 2
    delta = (end_nm - start_nm) / (num_channels - 1)
    shape = SpectralShape(start_nm, end_nm, delta)

    cmfs = colour.MSDS_CMFS["CIE 1931 2 Degree Standard Observer"].copy().interpolate(shape)
    illum = colour.SDS_ILLUMINANTS[illuminant_name].copy().align(cmfs.shape)

    XYZ_bar = cmfs.values
    E = illum.values[:, None]

    if include_normalization:
        k = 100.0 / float((E * XYZ_bar[:, 1:2]).sum() * delta)
    else:
        k = 1.0

    M = colour.RGB_COLOURSPACES["sRGB"].matrix_XYZ_to_RGB
    S_lambda = (XYZ_bar @ M.T) * (E * k)
    S_lambda *= delta
    return torch.from_numpy(S_lambda.astype(np.float32))

@torch.no_grad()
def hsi_to_linear_srgb(hsi_bchw: torch.Tensor, S_28x3: torch.Tensor) -> torch.Tensor:
    B, C, H, W = hsi_bchw.shape
    assert C == S_28x3.shape[0], "HSI 通道数与滤波器不匹配"
    x_flat = hsi_bchw.permute(0, 2, 3, 1).contiguous().view(B, H * W, C)
    rgb_lin = torch.matmul(x_flat, S_28x3)
    rgb_lin = rgb_lin.view(B, H, W, 3).permute(0, 3, 1, 2)
    return rgb_lin.clamp_min_(0.0)

def auto_expose_linear(rgb_lin: torch.Tensor, p=99.5, eps=1e-6, use_luma=True):
    if use_luma:
        luma = 0.2126*rgb_lin[:,0:1] + 0.7152*rgb_lin[:,1:2] + 0.0722*rgb_lin[:,2:3]
        x = luma
    else:
        x = rgb_lin
    B = rgb_lin.shape[0]
    q = torch.quantile(x.detach().reshape(B, -1), q=p/100.0, dim=1)
    gain = (1.0 / (q + eps)).view(B,1,1,1)
    rgb_lin_exposed = torch.clamp(rgb_lin * gain, max=10.0)
    return rgb_lin_exposed, gain

def linear_to_srgb(rgb_lin: torch.Tensor):
    a, thr = 0.055, 0.0031308
    y = torch.where(rgb_lin <= thr, 12.92*rgb_lin, (1+a)*torch.pow(rgb_lin, 1/2.4) - a)
    return y.clamp_(0.0, 1.0)

# ------------------------------
# 保存与可视化函数
# ------------------------------
@torch.no_grad()
def save_rgb_image(rgb_bchw: torch.Tensor, save_path: str):
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    rgb_np = rgb_bchw[0].detach().cpu().numpy()
    img = np.moveaxis(rgb_np, 0, -1)
    img = np.rot90(img, 2)
    img_u8 = (img * 255.0 + 0.5).clip(0, 255).astype(np.uint8)
    Image.fromarray(img_u8).save(save_path)

def prepare_data(path, file_num, height=660):
    HR_HSI = np.zeros((((height,714,file_num))))
    for idx in range(file_num):
        path1 = os.path.join(path) + 'scene' + str(idx+1) + '.mat'
        data = sio.loadmat(path1)
        HR_HSI[:,:,idx] = data['meas_real'][:height, :]
        HR_HSI[HR_HSI < 0] = 0.0
        HR_HSI[HR_HSI > 1] = 1.0
    return HR_HSI

def load_mask(path):
    data = sio.loadmat(path)
    mask_3d_shift = data['mask_3d_shift']
    mask_3d_shift_s = np.sum(mask_3d_shift ** 2, axis=2, keepdims=False)
    mask_3d_shift_s[mask_3d_shift_s == 0] = 1
    mask_3d_shift = torch.FloatTensor(mask_3d_shift.copy()).permute(2, 0, 1)
    for i in range(28):
        mask_3d_shift[i, :, :] = torch.roll(mask_3d_shift[i, :, :], shifts=(-1) * 2 * i, dims=1)
    mask_3d_shift = mask_3d_shift[:,:,:660]
    mask_3d_shift_s = torch.FloatTensor(mask_3d_shift_s.copy())
    mask_3d_shift_s = mask_3d_shift_s.unsqueeze(0)
    return mask_3d_shift.unsqueeze(0), mask_3d_shift_s.unsqueeze(0)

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
        img = np.rot90(img, 2)
        os.makedirs(path, exist_ok=True)
        save_path = os.path.join(path, f'{flag}_stage{i+1}_results.png')
        plt.imsave(save_path, img)

def vis_rgb2(inp, path, flag):
    print(inp.shape)
    inp = ((inp - inp.min())/(inp.max()-inp.min()))
    inp = inp.permute(2,3,1,0)
    img = inp.detach().cpu().squeeze(3).numpy()
    img = np.rot90(img, 2)
    os.makedirs(path, exist_ok=True)
    save_path = os.path.join(path, f'{flag}_results.png')
    plt.imsave(save_path, img)

def ensure_dir(p):
    os.makedirs(p, exist_ok=True)

# ------------------------------
# 工具：从 variant 推断结果名
# ------------------------------
def derive_result_name(variant: str) -> str:
    # 例如 Ours1_vis -> Ours1
    return variant.split("_")[0]

# 自动扫描当前结果目录（opt.osediff_dir）下的 model_all_*.pkl
def get_existing_epochs(result_dir, step=5):
    pattern = os.path.join(result_dir, "model_all_*.pkl")
    files = glob.glob(pattern)
    epochs = []
    for f in files:
        name = os.path.basename(f)
        m = re.search(r"model_all_(\d{3})_", name)
        if m:
            epochs.append(int(m.group(1)))
    epochs = sorted(set(epochs))
    # 只保留能被 step 整除的
    if step and step > 1:
        epochs = [e for e in epochs if e % step == 0]
    return epochs

# ------------------------------
# 主流程
# ------------------------------
def main():
    parser = build_parser()
    opt = parser.parse_args()

    # 注意：--gpu 已在文件顶部的预解析阶段设置到 CUDA_VISIBLE_DEVICES，
    # 此处不再覆盖，以免忽略外部传入的 CUDA_VISIBLE_DEVICES。

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 随机种子
    print("Random Seed: ", opt.seed)
    torch.manual_seed(opt.seed)
    torch.cuda.manual_seed(opt.seed)
    random.seed(opt.seed)
    np.random.seed(opt.seed)
    print(opt)

    # ===== 数据与掩膜 =====
    HR_HSI = prepare_data(opt.data_path, opt.scene_num, height=opt.size)
    mask_3d_shift, mask_3d_shift_s = load_mask(opt.mask_path)

    # sRGB 滤波器（放到 GPU）
    S_filters = generate_srgb_filters(
        num_channels=NUM_BANDS,
        start_nm=START_NM,
        end_nm=END_NM,
        illuminant_name=ILLUMINANT,
        include_normalization=True
    ).to(device)

    # ===== 加载单个 checkpoint 并推理 =====
    ckpt_path = opt.osediff_path
    if not os.path.isfile(ckpt_path):
        raise SystemExit(f"[Error] checkpoint not found: {ckpt_path}")
    print(f"\n===> Loading Checkpoint: {ckpt_path}")
    opt.osediff_path = ckpt_path

    model = SDCASSI(opt).cuda()
    ckpt = torch.load(ckpt_path, map_location='cuda')
    model.load_state_dict(ckpt['model_dpu'], strict=False)
    model.eval()

    # 输出目录
    save_root = opt.save_dir
    fig_path = os.path.join(save_root, 'RGB_vis')
    fig_path_final = os.path.join(save_root, 'Final')
    real_path = os.path.join(save_root, 'Real')
    for p in (save_root, fig_path, fig_path_final, real_path):
        ensure_dir(p)

    res_list = []
    before_f_list = []

    with torch.no_grad():
        for j in range(opt.scene_num):
            meas = HR_HSI[:, :, j]
            # 真实场景的曝光缩放：scene 1 / 3 使用 0.4，其余使用 0.6
            exposure = 0.4 if j in (1, 3) else 0.6
            meas = meas / meas.max() * exposure

            print(f"[scene {j}] exposure={exposure:.1f} "
                  f"max={np.max(meas):.6f} min={np.min(meas):.6f} mean={np.mean(meas):.6f}")

            inp = torch.FloatTensor(meas).unsqueeze(0).unsqueeze(0)  # [1,1,H,W]
            inp = Variable(inp).to(device)

            mask_a = mask_3d_shift.to(device)
            mask_b = mask_3d_shift_s.to(device)

            out, hsi_init, Res1, Res2, before_f, transfer_hsi, f_rgb, f_refine_rgb_list = model(
                inp, input_mask=(mask_a, mask_b)
            )

            # 最终 stage 结果
            result = out[opt.stage - 1].clamp(min=0., max=1.)

            # 中间结果可视化
            vis_rgb2(f_rgb, fig_path, f'coarse_rgb_1_{j}')
            vis_rgb(f_refine_rgb_list, fig_path, f'refine_rgb_{j}')

            # 各 stage 的 HSI -> RGB，最后一个 stage 同时写入 Final
            final_rgb = None
            for i in range(opt.stage):
                hsi = out[i].clamp(min=0.0)
                rgb_lin = hsi_to_linear_srgb(hsi, S_filters)
                rgb_lin, _ = auto_expose_linear(rgb_lin, p=99.5, use_luma=False)
                rgb = linear_to_srgb(rgb_lin)
                save_rgb_image(rgb, os.path.join(fig_path, f'outRGB_{j}_stage{i+1}.png'))
                if i == opt.stage - 1:
                    final_rgb = rgb

            # 最终重建 RGB（与 outRGB 最后一 stage 一致）
            if final_rgb is not None:
                save_rgb_image(final_rgb, os.path.join(fig_path_final, f'{j}.png'))

            # transfer_hsi / before_f / initial hsi / 残差 可视化
            hsi_t = transfer_hsi[0].clamp(min=0.0)
            rgb_lin_t = hsi_to_linear_srgb(hsi_t, S_filters)
            rgb_lin_t, _ = auto_expose_linear(rgb_lin_t, p=99.5, use_luma=False)
            save_rgb_image(linear_to_srgb(rgb_lin_t), os.path.join(fig_path, f'transfer_hsi_{j}_stage1.png'))

            hsi_bf = before_f.clamp(min=0.0)
            rgb_lin_bf = hsi_to_linear_srgb(hsi_bf, S_filters)
            rgb_lin_bf, _ = auto_expose_linear(rgb_lin_bf, p=99.5, use_luma=False)
            save_rgb_image(linear_to_srgb(rgb_lin_bf), os.path.join(fig_path, f'before_f_RGB_{j}.png'))

            hsi_init = hsi_init.clamp(min=0.0)
            rgb_lin_init = hsi_to_linear_srgb(hsi_init, S_filters)
            rgb_lin_init, _ = auto_expose_linear(rgb_lin_init, p=99.5, use_luma=False)
            save_rgb_image(linear_to_srgb(rgb_lin_init), os.path.join(fig_path, f'initial_hsi_RGB_{j}.png'))

            hsi_Res1 = Res1.clamp(min=0.0)
            rgb_lin_Res1 = hsi_to_linear_srgb(hsi_Res1, S_filters)
            rgb_lin_Res1, _ = auto_expose_linear(rgb_lin_Res1, p=99.5, use_luma=False)
            save_rgb_image(linear_to_srgb(rgb_lin_Res1), os.path.join(fig_path, f'Res1_RGB_{j}.png'))

            hsi_Res2 = Res2.clamp(min=0.0)
            rgb_lin_Res2 = hsi_to_linear_srgb(hsi_Res2, S_filters)
            rgb_lin_Res2, _ = auto_expose_linear(rgb_lin_Res2, p=99.5, use_luma=False)
            save_rgb_image(linear_to_srgb(rgb_lin_Res2), os.path.join(fig_path, f'Res2_RGB_{j}.png'))

            # 收集数组（B,H,W,28）
            res_list.append(result.detach().cpu().permute(0, 2, 3, 1).numpy())
            before_f_list.append(before_f.detach().cpu().permute(0, 2, 3, 1).numpy())

    # 保存 .mat（重建 HSI）
    if opt.save_mat and res_list:
        res_np = np.concatenate(res_list, axis=0)
        mat_path = os.path.join(real_path, 'output.mat')
        sio.savemat(mat_path, {'res': res_np}, do_compression=True)
        print(f"[Saved] {mat_path}  shape={res_np.shape}")

    # 记录本次推理信息
    info_path = os.path.join(save_root, 'info.txt')
    with open(info_path, 'w', encoding='utf-8') as f:
        f.write(f"checkpoint: {ckpt_path}\n")
        f.write(f"scenes: {opt.scene_num}\n")
        f.write(f"size: {opt.size}\n")
        f.write("exposure: scene 1/3 = 0.4, others = 0.6\n")
        f.write(f"date: {datetime.datetime.now()}\n")

    print(f"\n[Done] Outputs: {save_root}")

if __name__ == "__main__":
    main()
