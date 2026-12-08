import os
import time
import datetime
import argparse

# 在导入 torch 之前解析 --gpu，保证 CUDA_VISIBLE_DEVICES 生效
_pre = argparse.ArgumentParser(add_help=False)
_pre.add_argument('--gpu', default=None)
_known, _ = _pre.parse_known_args()
if _known.gpu is not None:
    os.environ["CUDA_VISIBLE_DEVICES"] = str(_known.gpu)

import random
import numpy as np
import torch
import torch.nn as nn
import torch.utils.data as tud
from torch import optim
from torch.autograd import Variable
from tqdm import tqdm
from Utils import *
from colour import SpectralShape, MSDS_CMFS
import torch, numpy as np
import shutil
import sys
import torch.fft
import torch.nn.functional as F
from architecture.SDCASSI import SDCASSI


from Dataset_Deg import dataset
import sys
from accelerate.utils import set_seed, ProjectConfiguration
from accelerate import DistributedDataParallelKwargs
from diffusers.utils.import_utils import is_xformers_available
from diffusers.optimization import get_scheduler
from scipy.io import loadmat
from torch.utils.tensorboard import SummaryWriter
from torch.utils.data import ConcatDataset, DataLoader
import lpips
# 设置CUDA设备（可用环境变量覆盖，默认第 0 块 GPU）
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")

# 仓库根目录：所有默认路径都相对于本文件，保证 clone 后可直接运行
REPO_ROOT = os.path.dirname(os.path.abspath(__file__))

# 解析命令行参数
parser = argparse.ArgumentParser(description="PyTorch Spectral Compressive Imaging")
# 解析命令行参数
parser.add_argument('--cave_data_path', type=str, default=os.path.join(REPO_ROOT, 'data/CAVE_512_28/'), help='训练数据路径')
parser.add_argument('--kaist_data_path', type=str, default=os.path.join(REPO_ROOT, 'data/KAIST_CVPR2021/'), help='测试数据路径')
parser.add_argument('--mask_path', type=str, default=os.path.join(REPO_ROOT, 'data/mask.mat'), help='掩码路径')
parser.add_argument('--save_dir', type=str, default=os.path.join(REPO_ROOT, 'Results/Conventional_ours/ours/'), help='模型保存目录')
parser.add_argument('--size', type=int, default=256, help='图像尺寸')
parser.add_argument('--stage', type=int, default=5, help='模型阶段数')
parser.add_argument('--cave_scene_num', type=int, default=30, help='训练场景数量1') # 30
parser.add_argument('--kaist_scene_num', type=int, default=20, help='训练场景数量2') # 20
parser.add_argument('--ntire_scene_num', type=int, default=450, help='训练场景数量3') # 450
parser.add_argument("--testset_num", default=10*1, type=int, help='Total number of testset')
parser.add_argument("--trainset_num", default=5000, type=int, help='The number of training samples of each epoch 5000')
parser.add_argument('--batch_size', type=int, default=2, help='批大小')
parser.add_argument("--bands", default=28, type=int, help='The number of channels of Datasets')
parser.add_argument('--epochs', type=int, default=300, help='训练轮数')
parser.add_argument('--lr', type=float, default=4e-4, help='学习率')
parser.add_argument('--diff_lr', type=float, default=5e-5, help='学习率')
parser.add_argument('--len_shift', type=int, default=2, help='波段间偏移长度')
parser.add_argument("--isTrain", default=True, type=bool, help='train or test')
parser.add_argument('--resume_ckpt_path', type=str, default='', help='恢复训练的模型路径')
parser.add_argument('--warm_main_epochs', type=int, default=0, help='训练轮数')
parser.add_argument('--model_pth', type=str, default=os.path.join(REPO_ROOT, 'train.py'), help='当前使用的模型的路径')
parser.add_argument('--warmup_epochs', type=int, default=0, help='Clean data warmup epochs before degradation starts')
parser.add_argument("--pretrained_model_name_or_path", default=os.path.join(REPO_ROOT, 'pretrained/stable-diffusion-2-1-base/'), type=str)
parser.add_argument("--lora_rank", default=4, type=int)
parser.add_argument("--seed", default=42, type=int, help='Random_seed')
parser.add_argument("--gpu", default="0", type=str, help='CUDA_VISIBLE_DEVICES')
parser.add_argument("--mixed_precision", type=str, choices=['fp16', 'fp32'], default="fp32")
# —— 退化相关（与 dataset 中的参数一一对应）——
parser.add_argument('--enable_psf', type=int, default=1, choices=[0, 1],
                    help='是否启用按谱段的高斯PSF模糊；1=启用, 0=关闭')
parser.add_argument('--psf_sigma_min', type=float, default=0.2,
                    help='PSF模糊sigma的最小值（像素）')
parser.add_argument('--psf_sigma_max', type=float, default=1.5,
                    help='PSF模糊sigma的最大值（像素）')

parser.add_argument('--gauss_noise_std_min', type=float, default=0.0,
                    help='叠加读出高斯噪声std下限（作用在[0,1]灰度域）')
parser.add_argument('--gauss_noise_std_max', type=float, default=0.05,
                    help='叠加读出高斯噪声std上限（作用在[0,1]灰度域）')
parser.add_argument('--add_gauss_noise_in_test', type=int, default=0, choices=[0, 1],
                    help='测试阶段是否也叠加高斯噪声；1=是, 0=否（建议测试置0）')

opt = parser.parse_args()

def prepare_testdata(file_list, file_num):
    HSI = np.zeros((512, 512, 28, file_num), dtype=np.float32)
    for idx in range(file_num):
        path1 = file_list[idx]
        data = sio.loadmat(path1)
        full_hsi = data['HSI']   # shape: (2704, 3376, 28)

        # 中心裁剪
        h, w, _ = full_hsi.shape
        ch, cw = 512, 512
        start_h = (h - ch) // 2
        start_w = (w - cw) // 2
        crop_hsi = full_hsi[start_h:start_h+ch, start_w:start_w+cw, :]

        HSI[:, :, :, idx] = crop_hsi / 65535.0   # 归一化

    # 限制范围 [0,1]
    HSI[HSI < 0.] = 0.
    HSI[HSI > 1.] = 1.
    return HSI

# 创建保存目录
if not os.path.exists(opt.save_dir):
    os.makedirs(opt.save_dir)

# 设置随机种子
def set_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    random.seed(seed)
    np.random.seed(seed)

set_seed(opt.seed)

def generate_cie_filters(num_channels=28, start_nm=450, end_nm=650):
    interval = (end_nm - start_nm) / (num_channels - 1)
    shape = SpectralShape(start_nm, end_nm, interval)
    cmfs = MSDS_CMFS['CIE 1931 2 Degree Standard Observer']
    cmfs_interp = cmfs.copy().interpolate(shape)
    filters = cmfs_interp.values  # ndarray [28,3]
    return torch.from_numpy(filters.astype(np.float32))

# 定义损失函数
def loss_f(loss_func, pred, lbl):
    return torch.sqrt(loss_func(pred, lbl))

def loss_f_l1(loss_func, pred, lbl):
    return loss_func(pred, lbl)

def loss_rgb(loss_func, rergb, gt_rgb, use_rmse=True):
    loss = loss_func(rergb, gt_rgb)
    if use_rmse: loss = torch.sqrt(loss + 1e-8)
    return loss

def loss_rgb_l1(rergb, gt_rgb):
    # 计算L1 loss
    loss = torch.abs(rergb - gt_rgb).mean()
    return loss

def loss_dpo_pairwise(
    y_score,            # 打分用的模型输出（如最终阶段 out[-1]）
    y_pos,              # 正样: f_refine_rgb_list[0]
    y_negs,             # 负样列表: DPO_list
    beta=1.5,           # DPO温度
    weights=None,       # 每个负样的权重(按 y_negs 顺序)，None则自动递减
    tau=1.0,            # 负MSE温度(可保持1.0)
    y_score_ref=None    # 可选: 参考模型的"打分"输出(EMA等)，默认None
):
    """
    计算 DPO 风格的 pairwise 偏好损失:
    L = - E[ log σ( β( logπθ(y+) - logπθ(y-) ) - (logπref(y+) - logπref(y-) ) ) ]
    其中 logπ 由 -MSE/tau 作为单调代理。
    """
    # 保证不回传到候选图像（正/负样）上
    y_pos = y_pos.detach()
    y_negs = [yn.detach() for yn in y_negs]

    # 负 MSE → log prob 代理（对 batch 求均值得到每个样本一个标量得分）
    def logp_proxy(y_pred, y_cand):
        mse = F.mse_loss(y_pred, y_cand, reduction="none")
        mse = mse.flatten(1).mean(dim=1)  # (B,)
        return -mse / tau                  # (B,)

    logp_pos_theta = logp_proxy(y_score, y_pos)  # (B,)
    ref_term = 0.0
    if y_score_ref is not None:
        logp_pos_ref = logp_proxy(y_score_ref, y_pos)  # (B,)

    # 负样权重：按列表顺序递减（示例：1.0, 0.8, 0.6, ...）
    if weights is None:
        if len(y_negs) > 0:
            base = 1.0
            decay = 0.8  # 衰减系数
            weights = [base * (decay ** i) for i in range(len(y_negs))]
        else:
            weights = []

    losses = []
    for i, y_neg in enumerate(y_negs):
        logp_neg_theta = logp_proxy(y_score, y_neg)
        term = beta * (logp_pos_theta - logp_neg_theta)  # (B,)

        if y_score_ref is not None:
            logp_neg_ref = logp_proxy(y_score_ref, y_neg)
            ref_delta = (logp_pos_ref - logp_neg_ref)     # (B,)
            term = term - ref_delta

        # -log σ(term)
        # 可加权：越靠前的负样权重越大（更难/更重要）
        loss_i = F.binary_cross_entropy_with_logits(term, torch.ones_like(term), reduction="none")  # (B,)
        w = float(weights[i])
        losses.append(w * loss_i)

    if len(losses) == 0:
        return torch.tensor(0.0, device=y_score.device, dtype=y_score.dtype)

    loss = torch.stack(losses, dim=0).mean()  # 平均所有负样与batch
    return loss


def _center_crop_to_min(a, b):
    _,_,h1,w1 = a.shape
    _,_,h2,w2 = b.shape
    th = min(h1, h2)
    tw = min(w1, w2)
    i1 = (h1 - th) // 2
    j1 = (w1 - tw) // 2
    i2 = (h2 - th) // 2
    j2 = (w2 - tw) // 2
    return a[:,:,i1:i1+th, j1:j1+tw], b[:,:,i2:i2+th, j2:j2+tw]

def gradient_loss(img1, img2, mode='l2', auto_align=True, debug=False):
    """
    稳健版梯度损失（B,C,H,W），使用差分（slice）计算一阶梯度。
    - mode: 'l2' or 'l1'
    - auto_align: 若两张图尺寸不一致，center-crop 到相同最小尺寸
    - debug: 打印中间 shape 以便排查
    返回标量损失
    """
    assert img1.dim() == 4 and img2.dim() == 4, "inputs must be B,C,H,W"
    if debug:
        print("input shapes:", img1.shape, img2.shape)

    if img1.shape != img2.shape:
        if auto_align:
            img1, img2 = _center_crop_to_min(img1, img2)
            if debug:
                print("after crop shapes:", img1.shape, img2.shape)
        else:
            raise RuntimeError(f"shape mismatch: {img1.shape} vs {img2.shape}")

    # compute gradients by differencing (no conv/padding issues)
    # dx: width-diff  (B,C,H,W-1)
    dx1 = img1[..., :, 1:] - img1[..., :, :-1]
    dx2 = img2[..., :, 1:] - img2[..., :, :-1]
    # dy: height-diff (B,C,H-1,W)
    dy1 = img1[..., 1:, :] - img1[..., :-1, :]
    dy2 = img2[..., 1:, :] - img2[..., :-1, :]

    if debug:
        print("dx shapes:", dx1.shape, dx2.shape, "dy shapes:", dy1.shape, dy2.shape)

    if mode == 'l1':
        loss = (dx1 - dx2).abs().mean() + (dy1 - dy2).abs().mean()
    else:
        loss = ((dx1 - dx2)**2).mean() + ((dy1 - dy2)**2).mean()

    return loss

def loss_rgb_lpips(lpips_net, rergb_psed, gt_rgb):

    y = gt_rgb * 2 - 1
    loss = lpips_net(rergb_psed, y).mean()

    return loss


def load_cave(data_path1):
    mat_files1 = [os.path.join(data_path1, f) 
                  for f in os.listdir(data_path1) if f.endswith('.mat')]

    mat_files1.sort()

    return mat_files1 

def load_kaist(data_path1):
    # 需要排除的编号
    exclude_ids = {3, 4, 5, 8, 11, 12, 14, 21, 23, 24}

    mat_files1 = []
    for f in os.listdir(data_path1):
        if f.endswith('.mat'):
            # 提取编号（假设文件名形如 "1.mat", "12.mat"）
            try:
                idx = int(os.path.splitext(f)[0])
            except ValueError:
                continue  # 文件名不是数字开头就跳过
            if idx not in exclude_ids:
                mat_files1.append(os.path.join(data_path1, f))

    mat_files1.sort(key=lambda x: int(os.path.splitext(os.path.basename(x))[0]))
    return mat_files1

# ===== 帮助函数 =====
def set_optimizer_groups_requires_grad(optimizer: torch.optim.Optimizer, group_indices, flag: bool):
    """按 param group 维度开关 requires_grad。group_indices 为需要修改的组索引（可迭代）。"""
    if isinstance(group_indices, int):
        group_indices = [group_indices]
    for gi in group_indices:
        for p in optimizer.param_groups[gi]['params']:
            p.requires_grad = flag

def set_optimizer_all_requires_grad(optimizer: torch.optim.Optimizer, flag: bool):
    """整组优化器的所有参数开关 requires_grad。"""
    for g in optimizer.param_groups:
        for p in g['params']:
            p.requires_grad = flag

def set_bn_eval(module: torch.nn.Module):
    """冻结主网阶段，防止 BN 的 running stats 被更新。"""
    for m in module.modules():
        if isinstance(m, (torch.nn.BatchNorm1d, torch.nn.BatchNorm2d, torch.nn.BatchNorm3d)):
            m.eval()


def train(model, optim_cassi, scheduler_CASSI, optim_diff, scheduler_Diff, loader_train, criterion, log_file, start_epoch=0, log_dir='./runs'):
    # TensorBoard
    writer = SummaryWriter(log_dir=log_dir)

    net_lpips = lpips.LPIPS(net='vgg').cuda()
    net_lpips.requires_grad_(False)
    
    for epoch in range(start_epoch, opt.epochs):
        if epoch < opt.warm_main_epochs:
            phase = "main_only"
        else:
            phase = "joint"

        # ===== 按阶段控制 requires_grad / 模式 / sd_mode =====
        if phase == "main_only":
            # 只训练主网
            set_optimizer_all_requires_grad(optim_cassi, True)
            set_optimizer_all_requires_grad(optim_diff,  False)
            model.train()
            sd_mode = "off"

        else:  # joint
            # 联合训练（主网 + SD）
            set_optimizer_all_requires_grad(optim_cassi, True)
            set_optimizer_all_requires_grad(optim_diff,  True)
            model.train()
            sd_mode = "on"

        # ===== 本 epoch 的累计量 =====
        epoch_loss_total = 0.0

        # 每一项 loss 的单独累计
        epoch_loss_final   = 0.0   # out[stage-1] 与 label 的 MSE
        epoch_loss_s2      = 0.0   # out[stage-2]
        epoch_loss_s3      = 0.0   # out[stage-3]
        epoch_loss_s4      = 0.0   # out[stage-3]
        epoch_loss_s5      = 0.0   # out[stage-3]
        epoch_loss_before = 0.0
        epoch_loss_after1 = 0.0
        epoch_loss_rgb1 = 0.0
        epoch_loss_lpips = 0.0
        epoch_loss_hf = 0.0
        epoch_loss_dpo = 0.0

        psnr_total_final = 0.0
        stage_psnr_totals = [0.0 for _ in range(opt.stage)]
        psnr_total_before = 0.0
        psnr_total_after = 0.0

        start_time = time.time()
        train_bar = tqdm(enumerate(loader_train), total=len(loader_train), desc=f'Epoch {epoch+1}/{opt.epochs}')
        for step, (g_c, g, label, Phi_batch, Phi_s_batch) in train_bar:
            # before_f 是stage 2的unfolding输出 out[-1]是最终输出
            out, before_f, transfer_hsi, f_refine_rgb_lpips, f_refine_rgb_list, GT_srgb, DPO_list = model(g, label, sd_mode, input_mask=(Phi_batch, Phi_s_batch))

            # ====== 计算 PSNR ======
            label_np = label.squeeze().detach().cpu().numpy()
            for i in range(opt.stage):
                out_i = out[i].clamp(0, 1)
                psnr_i = compare_psnr(label_np,
                                      out_i.squeeze().detach().cpu().numpy(),
                                      data_range=1.0)
                stage_psnr_totals[i] += psnr_i

            final_out = out[-1].clamp(0, 1)
            psnr_total_final += compare_psnr(label_np,
                                             final_out.squeeze().detach().cpu().numpy(),
                                             data_range=1.0)
            if before_f is not None:
                psnr_total_before += compare_psnr(label_np,
                                                  before_f.clamp(0, 1).squeeze().detach().cpu().numpy(),
                                                  data_range=1.0)
            if transfer_hsi and len(transfer_hsi) > 0 and transfer_hsi[0] is not None:
                psnr_total_after += compare_psnr(label_np,
                                                 transfer_hsi[0].clamp(0, 1).squeeze().detach().cpu().numpy(),
                                                 data_range=1.0)

            # ====== loss 计算 ======
            if phase in ("main_only"):
                l_final   = loss_f_l1(criterion, out[opt.stage-1], label)
                l_s2      = loss_f_l1(criterion, out[opt.stage-2], label)
                l_s3      = loss_f_l1(criterion, out[opt.stage-3], label)
                l_s4      = loss_f_l1(criterion, out[opt.stage-4], label)
                l_s5      = loss_f_l1(criterion, out[opt.stage-5], label)

                loss_up = (l_final
                        + 0.8 * l_s2
                        + 0.6 * l_s3
                        + 0.3 * l_s4
                        + 0.1 * l_s5)
                
            else:
                l_final   = loss_f_l1(criterion, out[opt.stage-1], label)
                l_s2      = loss_f_l1(criterion, out[opt.stage-2], label)
                l_s3      = loss_f_l1(criterion, out[opt.stage-3], label)
                l_s4      = loss_f_l1(criterion, out[opt.stage-4], label)
                l_s5      = loss_f_l1(criterion, out[opt.stage-5], label)
                l_before   = loss_f_l1(criterion, before_f, label)
                l_after1   = loss_f_l1(criterion, transfer_hsi[0], label)

                neg_weights = [1.0, 0.8, 0.3, 0.1]
                loss_dpo = loss_dpo_pairwise(
                                        y_score=DPO_list[-1],
                                        y_pos=GT_srgb,
                                        y_negs=DPO_list[:4],
                                        beta=1.5,
                                        weights=neg_weights,
                                        tau=1.0,
                                        y_score_ref=None
                                    )

                loss_up = (l_final
                        + 0.8 * l_s2
                        + 0.6 * l_s3
                        + 0.3 * l_s4
                        + 0.1 * l_s5
                        + 0.4 * l_before
                        + 0.5 * l_after1
                        + 0.01 * loss_dpo
                        )

                epoch_loss_dpo += float(loss_dpo.item())

            # SD loss（仅 sd_only / joint 需要；sd_mode="off" 时 f_refine_* 可能为 None）
            if phase in ("joint") and (f_refine_rgb_list and len(f_refine_rgb_list) > 0 and f_refine_rgb_list[0] is not None):
                l_rgb1 = loss_rgb_l1(f_refine_rgb_list[0], GT_srgb)
                l_rgb_lpips = loss_rgb_lpips(criterion, f_refine_rgb_lpips, GT_srgb)
                l_rgb_hf = gradient_loss(f_refine_rgb_list[0], GT_srgb, mode='l1')
                

                # 2) SD loss
                loss_sd = l_rgb1 + 0.5 * l_rgb_lpips + 0.1 * l_rgb_hf
                                       
                epoch_loss_rgb1  += float(l_rgb1.item())
                epoch_loss_lpips += float(l_rgb_lpips.item())
                epoch_loss_hf += float(l_rgb_hf.item())
            else:
                loss_sd = None

            # ====== 反向与优化 ======
            if phase == "main_only":
                optim_cassi.zero_grad(set_to_none=True)
                torch.autograd.backward(loss_up, inputs=list(cassinet_params))  # 只给主网
                optim_cassi.step()

            else:  # joint
                optim_cassi.zero_grad(set_to_none=True)
                optim_diff.zero_grad(set_to_none=True)

                # 1) 主网只吃 loss_up
                if loss_up is not None:
                    torch.autograd.backward(loss_up, retain_graph=True, inputs=list(cassinet_params))
                    optim_cassi.step()

                # 2) sd_aux+diff 只吃 loss_sd
                if loss_sd is not None:
                    torch.autograd.backward(loss_sd, inputs=list(diff_params))
                    optim_diff.step()

            # ====== 统计与进度条 ======
            cur_total = (float(loss_up.item()) if (loss_up is not None and hasattr(loss_up, "item")) else 0.0) + \
                        (float(loss_sd.item()) if (loss_sd is not None and hasattr(loss_sd, "item")) else 0.0)
            epoch_loss_total += cur_total

            postfix = {f"psnr{i}": stage_psnr_totals[i]/(step+1) for i in range(opt.stage)}
            postfix["psnr_b"] = psnr_total_before / (step + 1)
            postfix["psnr_a"] = psnr_total_after  / (step + 1)
            postfix["psnrF"]  = psnr_total_final  / (step + 1)
            postfix["loss"]   = epoch_loss_total  / ((step + 1) * opt.batch_size)
            postfix["loss_rgb"] = epoch_loss_rgb1 / ((step + 1) * opt.batch_size) if phase != "main_only" else 0.0
            train_bar.set_postfix(postfix)

        # ====== 调度器步进（按阶段）======
        if phase in ("main_only", "joint"):
            scheduler_CASSI.step()
        if phase in ("joint"):
            scheduler_Diff.step()
            
        n_steps = step + 1
        avg_psnr_final  = psnr_total_final  / n_steps
        avg_loss_per_step = epoch_loss_total / n_steps

        # ====== TensorBoard（按 epoch 写一次）======
        mean_psnrs = {f"psnr/stage{i}": stage_psnr_totals[i] / len(loader_train) for i in range(opt.stage)}
        writer.add_scalar("loss/epoch_total", epoch_loss_total / (len(loader_train) * opt.batch_size), epoch+1)
        writer.add_scalar("loss/rgb1",        epoch_loss_rgb1  / (len(loader_train) * opt.batch_size), epoch+1)
        writer.add_scalar("loss/lpips",       epoch_loss_lpips / (len(loader_train) * opt.batch_size), epoch+1)
        writer.add_scalar("loss/hf",       epoch_loss_hf / (len(loader_train) * opt.batch_size), epoch+1)
        writer.add_scalar("loss/dpo",       epoch_loss_dpo / (len(loader_train) * opt.batch_size), epoch+1)
        writer.add_scalar("psnr/final",       psnr_total_final / len(loader_train), epoch+1)
        writer.add_scalar("psnr/before_f",    psnr_total_before / len(loader_train), epoch+1)
        writer.add_scalar("psnr/after_hsi",   psnr_total_after / len(loader_train), epoch+1)
        for k, v in mean_psnrs.items():
            writer.add_scalar(k, v, epoch+1)

        # ====== 文本日志（可选）======
        if log_file is not None:
            log_file.write(
                f"[{datetime.datetime.now()}] epoch {epoch+1}/{opt.epochs} phase={phase}  "
                f"loss={epoch_loss_total / (len(loader_train) * opt.batch_size):.6f}  "
                f"loss_rgb1={epoch_loss_rgb1 / (len(loader_train) * opt.batch_size):.6f}  "
                f"loss_lpips={epoch_loss_lpips / (len(loader_train) * opt.batch_size):.6f}  "
                f"loss_hf={epoch_loss_hf / (len(loader_train) * opt.batch_size):.6f}  "
                f"loss_dpo={epoch_loss_dpo / (len(loader_train) * opt.batch_size):.6f}  "
                f"psnrF={psnr_total_final / len(loader_train):.4f}\n"
            )
            log_file.flush()

        state = {
            'model_dpu': {k: v for k, v in model.state_dict().items() if not k.startswith('diff_refiner.')},
            'diff_refiner': {
                "vae_lora_encoder_modules": model.diff_refiner.lora_vae_modules_encoder,
                "unet_lora_encoder_modules": model.diff_refiner.lora_unet_modules_encoder,
                "unet_lora_decoder_modules": model.diff_refiner.lora_unet_modules_decoder,
                "unet_lora_others_modules": model.diff_refiner.lora_unet_others,
                "rank_unet": model.diff_refiner.lora_rank_unet,
                "rank_vae": model.diff_refiner.lora_rank_vae,
                "state_dict_unet": {k: v for k, v in model.diff_refiner.unet.state_dict().items() if "lora" in k or "conv_in" in k},
                "state_dict_vae":  {k: v for k, v in model.diff_refiner.vae.state_dict().items()  if "lora" in k}
            },
            'epoch': start_epoch + epoch,
            'loss': avg_loss_per_step,
            'psnr': avg_psnr_final,
            'optimizer_cassi': optim_cassi.state_dict(),
            'optimizer_diff':  optim_diff.state_dict(),
            'scheduler_cassi': scheduler_CASSI.state_dict(),
            'scheduler_diff':  scheduler_Diff.state_dict(),
        }

        save_path = os.path.join(opt.save_dir, f'model_all_{start_epoch + epoch:03d}_{avg_psnr_final:.4f}.pkl')
        torch.save(state, save_path)
        print(f"完整模型保存到: {save_path}")
        
    writer.close()


if __name__ == "__main__":

    train_HSI_list = load_cave(opt.cave_data_path)
    train_HSI_list2 = load_kaist(opt.kaist_data_path)



    train_HSI = prepare_data2(train_HSI_list, opt.cave_scene_num)
    train_HSI2 = prepare_data3(train_HSI_list2, opt.kaist_scene_num)


    train_dataset = dataset(opt, opt.cave_data_path,'Train', train_HSI, opt.cave_scene_num, int(opt.trainset_num*0.5), scale=1.2)
    train_dataset2 = dataset(opt, opt.kaist_data_path,'Train', train_HSI2, opt.kaist_scene_num, int(opt.trainset_num*0.5), scale=1.2)


    Dataset = ConcatDataset([train_dataset, train_dataset2])

    # 一个 DataLoader，打乱即可
    loader_train = DataLoader(Dataset, batch_size=opt.batch_size, shuffle=True)

    model = SDCASSI(opt).cuda()

    model.diff_refiner.set_train()
    model.diff_refiner.vae.set_adapter(['default_encoder'])
    model.diff_refiner.unet.set_adapter(['default_encoder', 'default_decoder', 'default_others'])


    # 主网与扩散精修分支分别使用独立优化器
    cassinet_params = []
    diff_params = []
    for name, param in model.named_parameters():
        if "diff_refiner" not in name:
            cassinet_params.append(param)


    for n, _p in model.diff_refiner.unet.named_parameters():
        if "lora" in n:
            diff_params.append(_p)
    diff_params += list(model.diff_refiner.unet.conv_in.parameters())
    
    for n, _p in model.diff_refiner.vae.named_parameters():
        if "lora" in n:
            diff_params.append(_p)
    
    # 两个优化器
    optim_cassi = optim.Adam([{'params': cassinet_params, 'initial_lr': opt.lr}], lr=opt.lr, betas=(0.9, 0.999),
                           eps=1e-8) 

    optim_diff = optim.Adam([{'params': diff_params, 'initial_lr': opt.diff_lr}], lr=opt.diff_lr, betas=(0.9, 0.999),
                           eps=1e-8) 


    scheduler_CASSI = torch.optim.lr_scheduler.CosineAnnealingLR(optim_cassi, opt.epochs, eta_min=1e-6)
    scheduler_Diff = torch.optim.lr_scheduler.CosineAnnealingLR(optim_diff, opt.epochs, eta_min=1e-6)

    # ============ 目录与日志 ============
    os.makedirs(opt.save_dir, exist_ok=True)
    # 用实验名区分不同 run
    exp_name = getattr(opt, "exp_name", "default_exp")
    log_dir = os.path.join(opt.save_dir, "runs", exp_name)   # ← TensorBoard 日志目录
    os.makedirs(log_dir, exist_ok=True)

    # 保存每次运行的文件和对应的网络
    current_file = os.path.abspath(sys.argv[0])
    shutil.copy(current_file, os.path.join(opt.save_dir, os.path.basename(current_file)))
    shutil.copy(opt.model_pth, os.path.join(opt.save_dir, os.path.basename(opt.model_pth)))
    print(f"当前脚本已复制到 {opt.save_dir}")

    # 断点恢复（state 中的 key 需与保存时一致）
    if opt.resume_ckpt_path:
        checkpoint = torch.load(opt.resume_ckpt_path)
        model.load_state_dict(checkpoint['model_dpu'], strict=False)

        # 恢复优化器和调度器状态
        optim_cassi.load_state_dict(checkpoint['optimizer_cassi'])
        scheduler_CASSI.load_state_dict(checkpoint['scheduler_cassi'])
        start_epoch = checkpoint.get('epoch', 0) + 1
        print(f'加载模型权重及优化器状态: {opt.resume_ckpt_path} 从 epoch {start_epoch}')
    else:
        start_epoch = 0

    criterion = nn.L1Loss().cuda()

    filters = generate_cie_filters(num_channels=28).cuda()
    filters = filters.clone().detach()   # 确保是干净的常量
    # 文本日志文件
    log_file_path = os.path.join(opt.save_dir, 'train_log.txt')
    with open(log_file_path, 'a') as log_file:
        log_file.write(f'====== Training Started at {datetime.datetime.now()} ======\n')
        # 传入 log_dir 给 train，里面会创建 SummaryWriter 并写入 loss/psnr 曲线
        train(model, optim_cassi, scheduler_CASSI, optim_diff, scheduler_Diff, loader_train, criterion, log_file, start_epoch=start_epoch, log_dir=log_dir)