
# 在导入 torch / 初始化 CUDA 之前解析 --gpu，保证 CUDA_VISIBLE_DEVICES 生效
import os
import sys
import glob
import re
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

from architecture.SDCASSI_vis import SDCASSI

import os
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
from Dataset_Deg2 import FixedDegTestDataset2


os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")

# 仓库根目录：所有默认路径都相对于本文件
REPO_ROOT = os.path.dirname(os.path.abspath(__file__))

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Model param
parser = argparse.ArgumentParser(description="PyTorch Spectral Compressive Imaging")
parser.add_argument('--gt_path', default=os.path.join(REPO_ROOT, 'data/KAIST_512_Test/'), type=str, help='Path of data')
parser.add_argument('--mask_path', default=os.path.join(REPO_ROOT, 'data/KAIST_512_Test/mat/mask.mat'), type=str, help='Path of mask')
parser.add_argument("--size", default=512, type=int, help='The training image size')

parser.add_argument("--stage", default=5, type=str, help='Model scale')
parser.add_argument("--trainset_num", default=20000, type=int, help='The number of training samples of each epoch')
parser.add_argument("--testset_num", default=10*1, type=int, help='Total number of testset')
parser.add_argument("--seed", default=42, type=int, help='Random_seed')
parser.add_argument("--gpu", default="0", type=str, help='CUDA_VISIBLE_DEVICES')
parser.add_argument("--batch_size", default=1, type=int, help='Batch_size')
parser.add_argument("--isTrain", default=False, type=bool, help='Train or test')
parser.add_argument("--bands", default=28, type=int, help='The number of channels of Datasets')
parser.add_argument("--scene_num", default=10, type=int, help='The number of scenes of Datasets')
parser.add_argument("--len_shift", default=2, type=int, help=' shift length among bands')
parser.add_argument("--out_path", default=os.path.join(REPO_ROOT, 'results/kaist_deg'), type=str, help=' shift length among bands')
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
parser.add_argument("--osediff_path", type=str, default=os.path.join(REPO_ROOT, 'checkpoints/realcassi.pkl'))
parser.add_argument("--osediff_dir", type=str, default=os.path.join(REPO_ROOT, 'checkpoints'))
parser.add_argument("--save_dir", type=str, default=os.path.join(REPO_ROOT, 'results/kaist_deg_quick'), help='快速测试输出目录（不纳入论文结果）')
parser.add_argument("--epochs_to_test", type=int, nargs='+', default=[202], help='要测试的 epoch（默认 202，论文最终模型）')
# —— 退化相关（与 dataset 中的参数一一对应）——
parser.add_argument('--enable_psf', type=int, default=1, choices=[0, 1],
                    help='是否启用按谱段的高斯PSF模糊；1=启用, 0=关闭')
parser.add_argument('--fixed_psf_sigma', type=float, default=1.0,
                    help='Test PSF模糊sigma值')
parser.add_argument('--fixed_noise_std', type=float, default=0.03,
                    help='叠加读出高斯噪声std作用在[0,1]灰度域）')
parser.add_argument('--add_gauss_noise_in_test', type=int, default=1, choices=[0, 1],
                    help='测试阶段是否也叠加高斯噪声；1=是, 0=否（建议测试置0）')


opt = parser.parse_args()

def compute_ssim_band(label, pred):
    """论文指标：对 28 个波段分别计算 2D SSIM，再取平均（mean band-wise SSIM）。"""
    vals = []
    for n in range(label.shape[0]):
        for c in range(label.shape[1]):
            vals.append(structural_similarity(label[n, c], pred[n, c], data_range=1.0))
    return float(np.mean(vals))


def compute_sam_pixel(label, pred, eps=1e-8):
    """论文指标：逐像素光谱角（度），对有效像素取平均（standard SAM）。"""
    B, C, H, W = label.shape
    a = np.transpose(label, (0, 2, 3, 1)).reshape(-1, C).astype(np.float64)
    b = np.transpose(pred, (0, 2, 3, 1)).reshape(-1, C).astype(np.float64)
    na = np.linalg.norm(a, axis=1)
    nb = np.linalg.norm(b, axis=1)
    valid = (na > eps) & (nb > eps)
    cosine = np.clip((a[valid] * b[valid]).sum(axis=1) / (na[valid] * nb[valid]), -1.0, 1.0)
    return float(np.degrees(np.arccos(cosine)).mean())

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


mask_3d_shift, mask_3d_shift_s = load_mask(opt.mask_path, 28)

Dataset = FixedDegTestDataset2(opt, HR_HSI, opt.scene_num)
loader_test = tud.DataLoader(Dataset, batch_size=opt.batch_size, shuffle=False, num_workers=0)

# 要测试的 epochs（默认只测试最终模型 202，可用 --epochs_to_test 覆盖）
# 若显式给出 --osediff_path，则以该权重为准（epoch 由文件名解析）
EPOCHS_TO_TEST = opt.epochs_to_test
_explicit_ckpt = None
if opt.osediff_path and os.path.isfile(opt.osediff_path):
    _explicit_ckpt = opt.osediff_path
    # 从文件名解析 epoch（如 model_all_202_36.2877.pkl -> 202）；
    # 正式发布的权重 realcassi.pkl 不含 epoch，回退到 --epochs_to_test 的第一个值。
    _match = re.search(r'(\d{2,})', os.path.basename(_explicit_ckpt))
    _ep = int(_match.group(1)) if _match else EPOCHS_TO_TEST[0]
    EPOCHS_TO_TEST = [_ep]

def ensure_dir(p):
    os.makedirs(p, exist_ok=True)

S_filters = generate_srgb_filters(
    num_channels=NUM_BANDS,
    start_nm=START_NM,
    end_nm=END_NM,
    illuminant_name=ILLUMINANT,
    include_normalization=True
).to(device)


result_root = opt.save_dir
ensure_dir(result_root)
metrics_txt = os.path.join(result_root, 'metrics.txt')
metrics_detail_txt = os.path.join(result_root, 'metrics_per_scene.txt')

# 论文口径指标（mean band-wise SSIM + pixel-wise SAM）
if not os.path.exists(metrics_txt):
    with open(metrics_txt, 'w', encoding='utf-8') as f:
        f.write("# epoch\tPSNR(dB)\tSSIM\tSAM\tckpt_path\tdate\n")
if not os.path.exists(metrics_detail_txt):
    with open(metrics_detail_txt, 'w', encoding='utf-8') as f:
        f.write("# scene\tPSNR(dB)\tSSIM\tSAM\n")

for epoch in EPOCHS_TO_TEST:
    if _explicit_ckpt is not None:
        ckpt_path = _explicit_ckpt
    else:
        # 仅一种命名：model_all_026_33.7751.pkl -> 用通配符匹配唯一文件
        pattern = os.path.join(opt.osediff_dir, f"model_all_{epoch:03d}_*.pkl")
        matches = glob.glob(pattern)
        if len(matches) == 0:
            print(f"[Skip] Epoch {epoch:03d}: not found by pattern {pattern}")
            continue
        ckpt_path = matches[0]  # 每个 epoch 只有一个结果
    print(f"\n===> Loading Checkpoint for epoch {epoch:03d}: {ckpt_path}")
    opt.osediff_path = ckpt_path
    model = SDCASSI(opt).cuda()

    ckpt = torch.load(ckpt_path, map_location='cuda')
    model.load_state_dict(ckpt['model_dpu'], strict=False)
    model.eval()

    # 输出目录
    save_root = os.path.join(opt.save_dir, f'epoch_{epoch:03d}')
    ensure_dir(save_root)
    fig_path = os.path.join(save_root, 'RGB_vis')
    fig_path_final = os.path.join(save_root, 'Final')
    real_path = os.path.join(save_root, 'Real')
    ensure_dir(fig_path)
    ensure_dir(fig_path_final)
    ensure_dir(real_path)

    res_list = []
    before_f_list = []

    with torch.no_grad():
        psnr_list = []
        ssim_list = []
        sam_list = []
        epoch_loss = 0
        psnr_total = 0
        psnr_total_scene = 0

        ssim_total = 0
        ssim_total_scene = 0

        sam_total = 0
        sam_total_scene = 0

        with torch.no_grad():
            psnr_list = []
            ssim_list = []
            sam_list = []
            epoch_loss = 0
            psnr_total = 0
            psnr_total_scene = 0

            ssim_total = 0
            ssim_total_scene = 0

            sam_total = 0
            sam_total_scene = 0

            for step, (g, g_2, label, Phi_batch, Phi_s_batch) in enumerate(loader_test):

                print(f"[epoch {epoch:03d}] sample {step}: "
                    f"max={g.max():.6f} min={g.min():.6f} mean={g.mean():.6f}")

                out, hsi_init,  Res1, Res2, before_f, transfer_hsi, rgb_now, f_refine_rgb_list = model(g, input_mask=(Phi_batch, Phi_s_batch))            
                # 最终 stage 结果
                result = out[opt.stage - 1].clamp(min=0., max=1.)
                result = result.permute(0,1,2,3)
                result_compute = result.detach().cpu().numpy()
                label = label.detach().cpu().numpy()
                psnr = compare_psnr(result_compute, label, data_range=1.0)
                # 论文口径：mean band-wise SSIM + pixel-wise SAM
                ssim = compute_ssim_band(label, result_compute)
                sam = compute_sam_pixel(label, result_compute)
                psnr_total += psnr
                psnr_total_scene += psnr
                ssim_total += ssim
                ssim_total_scene += ssim
                sam_total += sam
                sam_total_scene += sam

                # 每样本记录（论文口径）
                with open(metrics_txt, 'a', encoding='utf-8') as f_step:
                    f_step.write(f"{step}\t{psnr:.4f}\t{ssim:.4f}\t{sam:.4f}\n")
                with open(metrics_detail_txt, 'a', encoding='utf-8') as f_step:
                    f_step.write(f"{step}\t{psnr:.4f}\t{ssim:.4f}\t{sam:.4f}\n")

                psnr_list.append(psnr)
                ssim_list.append(ssim)
                sam_list.append(sam)

                # ===== 保存最终重建结果（RGB 图 + HSI）=====
                res_list.append(result.detach().cpu().permute(0, 2, 3, 1).numpy())
                try:
                    with torch.no_grad():
                        rgb_final = model.s2srgb(result)          # [1,3,H,W], 已做自动曝光
                    rgb_np = rgb_final[0].detach().cpu().numpy()
                    img = np.moveaxis(rgb_np, 0, -1)
                    img_u8 = (img * 255.0 + 0.5).clip(0, 255).astype(np.uint8)
                    Image.fromarray(img_u8).save(os.path.join(fig_path_final, f'{step}.png'))
                except Exception as e:
                    print(f"[epoch {epoch:03d}] save final RGB for scene {step} failed: {e}")


    n_scenes = max(1, len(loader_test))
    test_avg_psnr = float(np.mean(psnr_list))
    test_avg_ssim = float(np.mean(ssim_list))
    test_avg_sam = float(np.mean(sam_list))
    print("test Avg PSNR = %.4f, test Avg SSIM = %.4f, test Avg SAM = %.4f"
          % (test_avg_psnr, test_avg_ssim, test_avg_sam))

    # 追加写入全局汇总文件（论文口径）
    with open(metrics_txt, 'a', encoding='utf-8') as f:
        f.write(f"{epoch:03d}\t{test_avg_psnr:.4f}\t{test_avg_ssim:.4f}\t{test_avg_sam:.4f}\t{ckpt_path}\t{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")

    # 保存 .mat（最终 stage 的 HSI 重建结果，形状 [N,H,W,28]）
    if res_list:
        res_np = np.concatenate(res_list, axis=0)
        mat_path = os.path.join(real_path, 'output.mat')
        sio.savemat(mat_path, {'res': res_np}, do_compression=True)
        print(f"[epoch {epoch:03d}] Saved: {mat_path}  shape={res_np.shape}")
