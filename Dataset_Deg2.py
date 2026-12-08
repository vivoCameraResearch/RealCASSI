import torch.utils.data as tud
import random
import os
import json
import glob
import torch
import numpy as np
import scipy.io as sio
from torchvision.transforms import Resize
from torchvision.transforms import RandomRotation
from Utils import *

import math
import random
import numpy as np
import scipy.io as sio

import torch
import torch.nn.functional as F
import torch.utils.data as tud
import numpy as np
from scipy.ndimage import gaussian_filter, affine_transform

def arguement_1(x):

    """
    对输入 x 做随机旋转和水平和竖直翻转
    :param x: (c, h, w) 格式的张量
    :return: 增强后的 (c, h, w)
    """

    rotTimes = random.randint(0, 3) # 随机旋转 0~3 次，相当于旋转 0~270°
    vFlip = random.randint(0, 1) # 是否垂直翻转（0 or 1）
    hFlip = random.randint(0, 1) # 是否水平翻转（0 or 1）

    # Random rotation
    for j in range(rotTimes):
        x = torch.rot90(x, dims=(1, 2))
    # Random vertical Flip
    for j in range(vFlip):
        x = torch.flip(x, dims=(2,))
    # Random horizontal Flip
    for j in range(hFlip):
        x = torch.flip(x, dims=(1,))

    return x


def arguement_2(generate_gt):
    """
    将四个小图合成为一个大图（四宫格拼接）
    :param generate_gt: shape 为 (4, c, 128, 128)
    :return: 拼接后的 (c, 256, 256)
    """
    c, h, w = generate_gt.shape[1],128,128
    divid_point_h = h//2
    divid_point_w = w//2
    output_img = torch.zeros(c,h,w).cuda()
    output_img[:, :divid_point_h, :divid_point_w] = generate_gt[0]
    output_img[:, :divid_point_h, divid_point_w:] = generate_gt[1]
    output_img[:, divid_point_h:, :divid_point_w] = generate_gt[2]
    output_img[:, divid_point_h:, divid_point_w:] = generate_gt[3]
    return output_img


def arguement_3(generate_gt, size):
    """
    将四个小图合成为一个大图（四宫格拼接）
    :param generate_gt: shape 为 (4, c, 128, 128)
    :return: 拼接后的 (c, 256, 256)
    """
    c, h, w = generate_gt.shape[1],size,size
    divid_point_h = h//2
    divid_point_w = w//2
    output_img = torch.zeros(c,h,w).cuda()
    output_img[:, :divid_point_h, :divid_point_w] = generate_gt[0]
    output_img[:, :divid_point_h, divid_point_w:] = generate_gt[1]
    output_img[:, divid_point_h:, :divid_point_w] = generate_gt[2]
    output_img[:, divid_point_h:, divid_point_w:] = generate_gt[3]
    return output_img


class dataset(tud.Dataset):
    def __init__(self, opt, path, flag, HSI, num, trainset_num, scale=1.2):
        super(dataset, self).__init__()
        self.size = opt.size # 图像大小（如 256）
        if flag == 'Train':
            self.isTrain = True
            self.path = path
            self.num = trainset_num
            self.scene_num = num
            self.scale = scale
        else:
            self.isTrain = False
            self.path = opt.test_data_path
            self.num = opt.test_scene_num
            self.scene_num = num

        self.len_shift = opt.len_shift
        self.nC = opt.bands

        self.HSI = HSI

        # load mask REAL中每次随机选取
        data = sio.loadmat(opt.mask_path)
        self.mask = data['mask']
        self.mask_3d = np.tile(self.mask[:, :, np.newaxis], (1, 1, self.nC))

        # ====== PSF 与高斯噪声配置（可从 opt 覆盖）======
        self.enable_psf = getattr(opt, 'enable_psf', True)
        self.psf_sigma_min = getattr(opt, 'psf_sigma_min', 0.2)
        self.psf_sigma_max = getattr(opt, 'psf_sigma_max', 1.0)

        # 叠加的读出高斯噪声强度范围（在 [0,1] 灰度域）
        self.gauss_noise_std_min = getattr(opt, 'gauss_noise_std_min', 0.0)
        self.gauss_noise_std_max = getattr(opt, 'gauss_noise_std_max', 0.01)
        # 测试阶段是否也加高斯噪声
        self.add_gauss_noise_in_test = getattr(opt, 'add_gauss_noise_in_test', True)

    # ====== 内部：按谱段高斯模糊（PSF 近似），保持 (C,H,W) 尺寸不变 ======
    @staticmethod
    def _gaussian_kernel1d(sigma, radius, device):
        x = torch.arange(-radius, radius + 1, dtype=torch.float32, device=device)
        g = torch.exp(-(x**2) / (2 * sigma**2 + 1e-8))
        g = g / g.sum()
        return g

    def _gaussian_blur2d_per_band(self, x, sigma_min=0.2, sigma_max=1.0):
        """
        x: (C,H,W) torch.float32
        为每个谱段随机采样一个 sigma 做可分离高斯模糊；不改变尺寸。
        """
        import torch.nn.functional as F  # 局部导入，避免外部依赖
        C, H, W = x.shape
        out = torch.empty_like(x)
        sigmas = sigma_min + (sigma_max - sigma_min) * torch.rand(C, device=x.device)
        for c in range(C):
            s = float(sigmas[c])
            if s <= 1e-6:
                out[c] = x[c]
                continue
            radius = max(1, int(3.0 * s))
            kx = self._gaussian_kernel1d(s, radius, x.device).view(1, 1, 1, -1)  # (1,1,1,2r+1)
            ky = self._gaussian_kernel1d(s, radius, x.device).view(1, 1, -1, 1)  # (1,1,2r+1,1)
            y = x[c:c+1].unsqueeze(0)  # (1,1,H,W)
            y = F.conv2d(y, kx, padding=(0, radius))
            y = F.conv2d(y, ky, padding=(radius, 0))
            out[c] = y.squeeze(0).squeeze(0)
        return out

    def __getitem__(self, index):

        if self.isTrain:
            arg1 = random.randint(1, 2)
            temp = torch.zeros((self.nC, self.size, self.size)).cuda()

            for i in range(arg1):
                arg2 = random.randint(1, 2)
                if arg2 == 1:  # 方式 1：从一个图中随机裁剪 + 旋转翻转
                    index1 = random.randint(0, self.scene_num - 1)
                    hsi = self.HSI[:, :, :, index1]
                    shape = np.shape(hsi)

                    px = random.randint(0, shape[0] - self.size)
                    py = random.randint(0, shape[1] - self.size)
                    label = hsi[px:px + self.size:1, py:py + self.size:1, :]

                    label = torch.from_numpy(np.transpose(label, (2, 0, 1))).cuda().float()
                    label = arguement_1(label)
                else:
                    # 方式 2：四张小图拼接为一个大图
                    processed_data = np.zeros((4, int(self.size/2), int(self.size/2), self.nC))
                    sample_list = np.random.randint(0, self.scene_num, 4)
                    h, w, _ = self.HSI[:, :, :, 0].shape
                    for i in range(4):
                        px = random.randint(0, h - self.size // 2)
                        py = random.randint(0, w - self.size // 2)
                        processed_data[i] = self.HSI[:, :, :, sample_list[i]][px:px + self.size // 2,
                                            py:py + self.size // 2, :]
                    label = torch.from_numpy(np.transpose(processed_data, (0, 3, 1, 2))).cuda()
                    label = arguement_3(label, self.size)
                # 合并多次采样结果
                if arg1 == 1:
                    temp = label
                else:
                    temp = temp + label / 2
            label = temp

            # ====== PSF 模糊（仅此项，不改变尺寸）======
            if self.enable_psf:
                label = self._gaussian_blur2d_per_band(label, self.psf_sigma_min, self.psf_sigma_max)
                label = label.clamp(0.0, 1.0)

            # 从660*660中随机选取size*size这么大的mask作为每次训练
            pxm = random.randint(0, 660 - self.size)
            pym = random.randint(0, 660 - self.size)
            mask_3d = self.mask_3d[pxm:pxm + self.size:1, pym:pym + self.size:1, :]
            mask = torch.from_numpy(np.transpose(mask_3d, (2, 0, 1))).cuda().float()

        else:
            index1 = index % (1 * 1)
            index2 = index // (1 * 1)
            hsi = self.HSI[:, :, :, index2]
            px = index1 // 1 * 256
            py = index1 % 1 * 256
            label = hsi[px:px + self.size:1, py:py + self.size:1, :]
            label = torch.from_numpy(np.transpose(label, (2, 0, 1))).cuda().float()

            # 测试也可选择性加入 PSF（一般保持与训练一致/或更弱）
            if self.enable_psf:
                label = self._gaussian_blur2d_per_band(label, self.psf_sigma_min, self.psf_sigma_max)
                label = label.clamp(0.0, 1.0)

            pxm = random.randint(0, 660 - self.size)
            pym = random.randint(0, 660 - self.size)
            mask_3d = self.mask_3d[pxm:pxm + self.size:1, pym:pym + self.size:1, :]
            mask = torch.from_numpy(np.transpose(mask_3d, (2, 0, 1))).cuda().float()

        Phi_batch = mask # (C,H,W)

        # === 编码：先 shift_3 展开，再沿通道求和，得到 (H, W+Δ) ===
        g = shift_3(mask * label, len_shift=self.len_shift)   # (C, H, W+Δ)
        g = torch.sum(g, 0)                                   # (H, W+Δ)

        # === 原始噪声链：强度缩放 + QE/binomial + 量化 ===
        g = g.cpu().numpy()
        g = g / self.nC * 2 * self.scale

        QE, bit = 0.4, 2048
        g = np.random.binomial((g * bit / QE).astype(int), QE)
        g = np.float32(g) / np.float32(bit)
        g = torch.from_numpy(g).to(label.device)

        # === 叠加不同强度的高斯读出噪声（范围可配），并裁剪到 [0,1] ===
        if self.isTrain or self.add_gauss_noise_in_test:
            sigma = random.uniform(self.gauss_noise_std_min, self.gauss_noise_std_max)
            if sigma > 0:
                g = g + torch.randn_like(g) * sigma

        g = g.clamp(0.0, 1.0)

        '''
        在重建过程中，可能会有 Y_hat = (Phi_batch * label).sum(dim=0) / Phi_s_batch 伪反演过程，
        归一化mask权重的平方和，对应解码公式： Σc Φ^2
        '''
        Phi_s_batch = torch.sum(shift_3(Phi_batch, 2) ** 2, 0)  # (H, W+Δ(=由2产生))
        Phi_s_batch[Phi_s_batch == 0] = 1   # 避免除以 0

        return g.unsqueeze(0), g.unsqueeze(0), label, Phi_batch, Phi_s_batch.unsqueeze(0)

    def __len__(self):
        return self.num


import torch
import torch.utils.data as tud
import numpy as np
import scipy.io as sio
import random

# shift_3 由 Utils 模块提供

class FixedDegTestDataset(tud.Dataset):
    def __init__(
        self,
        opt,
        HSI,
        scene_num,
    ):
        super(FixedDegTestDataset, self).__init__()
        self.isTrain = False
        self.size = getattr(opt, 'size', 256)
        self.path = getattr(opt, 'gt_path', None)
        self.len_shift = getattr(opt, 'len_shift', 2)
        self.nC = getattr(opt, 'bands', HSI.shape[2] if HSI.ndim == 4 else None)

        # HSI: (H, W, C, Nscene)
        self.HSI = HSI
        self.scene_num = getattr(opt, 'scene_num', scene_num)
        self.num = getattr(opt, 'scene_num', scene_num)

        # mask
        data = sio.loadmat(opt.mask_path)
        self.mask = data['mask']  # (Hmask, Wmask)
        self.mask_3d = np.tile(self.mask[:, :, np.newaxis], (1, 1, self.nC))

        # PSF 配置
        self.enable_psf = getattr(opt, 'enable_psf', True) 
        self.fixed_psf_sigma = getattr(opt, 'fixed_psf_sigma', True) 
        # 读出噪声配置
        self.fixed_noise_std = getattr(opt, 'fixed_noise_std', True) 

        # 测量缩放
        self.scale = getattr(opt, 'scale', 1.2)

    @staticmethod
    def _gaussian_kernel1d(sigma, radius, device):
        x = torch.arange(-radius, radius + 1, dtype=torch.float32, device=device)
        g = torch.exp(-(x**2) / (2 * sigma**2 + 1e-8))
        g = g / g.sum()
        return g

    def _gaussian_blur2d_per_band_with_sigmas(self, x, sigmas):
        import torch.nn.functional as F
        C, H, W = x.shape
        out = torch.empty_like(x)
        sigmas = torch.as_tensor(sigmas, dtype=torch.float32, device=x.device).view(-1)
        assert sigmas.numel() == C, "fixed_psf_sigmas 长度必须等于通道数 C"
        for c in range(C):
            s = float(sigmas[c])
            if s <= 1e-6:
                out[c] = x[c]
                continue
            radius = max(1, int(3.0 * s))
            kx = self._gaussian_kernel1d(s, radius, x.device).view(1, 1, 1, -1)
            ky = self._gaussian_kernel1d(s, radius, x.device).view(1, 1, -1, 1)
            y = x[c:c+1].unsqueeze(0)  # (1,1,H,W)
            y = F.conv2d(y, kx, padding=(0, radius))
            y = F.conv2d(y, ky, padding=(radius, 0))
            out[c] = y.squeeze(0).squeeze(0)
        return out

    def _gaussian_blur2d_per_band_random(self, x, sigma_min=0.2, sigma_max=1.0):
        import torch.nn.functional as F
        C, H, W = x.shape
        out = torch.empty_like(x)
        sigmas = sigma_min + (sigma_max - sigma_min) * torch.rand(C, device=x.device)
        for c in range(C):
            s = float(sigmas[c])
            if s <= 1e-6:
                out[c] = x[c]
                continue
            radius = max(1, int(3.0 * s))
            kx = self._gaussian_kernel1d(s, radius, x.device).view(1, 1, 1, -1)
            ky = self._gaussian_kernel1d(s, radius, x.device).view(1, 1, -1, 1)
            y = x[c:c+1].unsqueeze(0)
            y = F.conv2d(y, kx, padding=(0, radius))
            y = F.conv2d(y, ky, padding=(radius, 0))
            out[c] = y.squeeze(0).squeeze(0)
        return out

    def _apply_psf(self, label):
        if not self.enable_psf:
            return label
        
        if self.fixed_psf_sigma is not None:
            sigmas = np.full((label.shape[0],), float(self.fixed_psf_sigma), dtype=np.float32)
            return self._gaussian_blur2d_per_band_with_sigmas(label, sigmas).clamp(0.0, 1.0)
        else:
            raise ValueError("fixed_psf_sigma must be set when enable_psf=1")

    def _get_mask(self):
        Hm, Wm, _ = self.mask_3d.shape
        mask_3d = self.mask_3d
        mask = torch.from_numpy(np.transpose(mask_3d, (2, 0, 1))).cuda().float()
        return mask

    def __getitem__(self, index):
        hsi = self.HSI[:, :, :, index]  # (H, W, C)
        label = torch.from_numpy(np.transpose(hsi, (2, 0, 1))).cuda().float()  # (C,H,W)

        # PSF
        label = self._apply_psf(label)

        # mask
        mask = self._get_mask()
        Phi_batch = mask  # (C,H,W)

        # 编码：shift 并按通道求和
        g = shift_3(mask * label, len_shift=self.len_shift)  # (C,H,W+Δ)
        g = torch.sum(g, 0)  # (H, W+Δ)

        # 强度缩放 + QE/binomial + 量化
        g_np = g.detach().cpu().numpy()
        g_np = g_np / self.nC * 2 * self.scale
        QE, bit = 0.4, 2048
        g_np = np.random.binomial((g_np * bit / QE).astype(int), QE)
        g_np = np.float32(g_np) / np.float32(bit)
        g = torch.from_numpy(g_np).to(label.device)

        # 读出高斯噪声
        if self.fixed_noise_std > 0:
            g = g + torch.randn_like(g) * float(self.fixed_noise_std)

        g = g.clamp(0.0, 1.0)

        # ΣΦ^2
        Phi_s_batch = torch.sum(shift_3(Phi_batch, 2) ** 2, 0)  # (H, W+Δ)
        Phi_s_batch[Phi_s_batch == 0] = 1

        return g.unsqueeze(0), g.unsqueeze(0), label, Phi_batch, Phi_s_batch.unsqueeze(0)

    def __len__(self):
        return self.num

def build_masks_simple(
    mask2d,                 # (H,W) 从 .mat 读出，0/1 或灰度
    lambdas,                # (L,) 每段中心波长（任意单位）
    *,
    # ① 边缘软化（高斯，相当于线宽/厚度引起的边沿过渡）
    edge_soft_px=0.6,       # =0 关闭；常用 0.4~0.8 px
    # ② 几何错位（随波长的平移，多项式即可；模拟 smile/keystone 的一阶近似）
    ref_lambda=None,        # 参考波长；默认取 lambdas.mean()
    poly_tx=(0.0, 0.01, 0.0),  # Δx(λ) = c0 + c1*(λ-λref) + c2*(λ-λref)^2  （单位：像素）
    poly_ty=(0.0, 0.00, 0.0),  # Δy(λ) 同上；一般置 0 即可
    # ③ 透过率/漏光（开口/闭口；可随 λ 轻微变化）
    t_open_base=0.95,       # 开口平均透过率（0.88~0.98 常见）
    t_close_base=0.02,      # 闭口漏光（0.005~0.05 常见）
    t_open_slope=0.0,       # 随 λ 的线性倾斜（每单位 λ 的变化量）
    t_close_slope=0.0,      # 同上，通常 0
    clip01=True
):
    H, W = mask2d.shape
    L = len(lambdas)
    # 450 -650的均值
    lam_ref = float(np.mean(lambdas) if ref_lambda is None else ref_lambda)

    # ---- 边缘软化：把硬二值边缘变成灰度过渡（保持到 [0,1]）----
    m = mask2d.astype(np.float32)
    if (edge_soft_px and edge_soft_px > 0) and np.all((m == 0) | (m == 1)):
        # 仅对二值 mask 做软化
        m_blur = gaussian_filter(m, edge_soft_px, mode='nearest')
        m_gray = np.clip(m_blur, 0, 1)  # 不再重新归一化
    else:
        m_gray = np.clip(m, 0, 1)

    def poly_shift(lam, coeffs):
        # coeffs=(c0,c1,c2,...)，返回在 (lam-lam_ref) 上的多项式值（单位：像素）
        dl = lam - lam_ref

        val = 0.0
        p = 1.0
        for c in coeffs:
            val += c * p
            p *= dl
        return float(val)

    Meff_list = []
    for lam in lambdas:
        # ---- ② 几何错位：只做平移即可（最稳定/通用）----
        tx = poly_shift(float(lam), poly_tx)
        ty = poly_shift(float(lam), poly_ty)

        # scipy 的 affine_transform 是反向映射：输出坐标映射回输入
        # 这里只做平移，所以 A=I, offset = -[tx,ty]
        M_geom = affine_transform(
            m_gray, matrix=np.eye(2, dtype=np.float32),
            offset=(-tx, -ty), output_shape=(H, W),
            order=1, mode='constant', cval=0.0, prefilter=False
        )

        # ---- ③ 透过率/漏光：把二值/灰度 mask 映射到“物理透过率” ----
        # 灰度 m∈[0,1] 表示开口占比，最终透过率：
        #   T = t_open(λ) * m + t_close(λ) * (1-m)
        t_open = t_open_base + t_open_slope * (float(lam) - lam_ref)
        t_close = t_close_base + t_close_slope * (float(lam) - lam_ref)
        T = t_open * M_geom + t_close * (1.0 - M_geom)

        if clip01:
            T = np.clip(T, 0.0, 1.0)
        Meff_list.append(T.astype(np.float32))

    return np.stack(Meff_list, axis=-1)  # (H,W,L)

class FixedDegTestDataset2(tud.Dataset):
    def __init__(
        self,
        opt,
        HSI,
        scene_num,
    ):
        super(FixedDegTestDataset2, self).__init__()
        self.isTrain = False
        self.size = getattr(opt, 'size', 256)
        self.path = getattr(opt, 'gt_path', None)
        self.len_shift = getattr(opt, 'len_shift', 2)
        self.nC = getattr(opt, 'bands', HSI.shape[2] if HSI.ndim == 4 else None)

        # HSI: (H, W, C, Nscene)
        self.HSI = HSI
        self.scene_num = getattr(opt, 'scene_num', scene_num)
        self.num = getattr(opt, 'scene_num', scene_num)

        # mask
        data = sio.loadmat(opt.mask_path)
        mask = data['mask']  # (Hmask, Wmask)
        mask = mask.astype(np.float32)
        mask2d = data['mask'].astype(np.float32)         # (H,W)
        lambdas = np.linspace(450, 650, num= self.nC ).astype(np.float32)  # 450~650 均匀采样（按实际谱段设置）

        # 生成“有效掩膜” (只含三类退化：几何错位+边缘软化+透过/漏光)
        Meff_3d = build_masks_simple(
            mask2d, lambdas,
            edge_soft_px=0.2,                   # 线宽/厚度 → 边沿过渡
            poly_tx=(0.0, 0.005, 0.0),           # Δx(λ)=0.005*(λ-λref)px：模拟色散方向的轻微非线性
            poly_ty=(0.0, 0.00, 0.0),           # 通常 0
            t_open_base=0.98,                   # 开口透过
            t_close_base=0.01,                  # 闭口漏光
            t_open_slope=0.0                    # 若知道材料有谱倾斜，再加一点斜率
        )

        # 有效（退化后）编码掩膜：用于生成测量 g
        self.mask_3d_deg = Meff_3d

        mask = data['mask']
        self.mask_3d = np.tile(mask[:, :, np.newaxis], (1, 1, self.nC))

        # PSF 配置
        self.enable_psf = getattr(opt, 'enable_psf', True) 
        self.fixed_psf_sigma = getattr(opt, 'fixed_psf_sigma', True) 
        # 读出噪声配置
        self.fixed_noise_std = getattr(opt, 'fixed_noise_std', True) 

        # 测量缩放
        self.scale = getattr(opt, 'scale', 1.2)

    @staticmethod
    def _gaussian_kernel1d(sigma, radius, device):
        x = torch.arange(-radius, radius + 1, dtype=torch.float32, device=device)
        g = torch.exp(-(x**2) / (2 * sigma**2 + 1e-8))
        g = g / g.sum()
        return g

    def _gaussian_blur2d_per_band_with_sigmas(self, x, sigmas):
        import torch.nn.functional as F
        C, H, W = x.shape
        out = torch.empty_like(x)
        sigmas = torch.as_tensor(sigmas, dtype=torch.float32, device=x.device).view(-1)
        assert sigmas.numel() == C, "fixed_psf_sigmas 长度必须等于通道数 C"
        for c in range(C):
            s = float(sigmas[c])
            if s <= 1e-6:
                out[c] = x[c]
                continue
            radius = max(1, int(3.0 * s))
            kx = self._gaussian_kernel1d(s, radius, x.device).view(1, 1, 1, -1)
            ky = self._gaussian_kernel1d(s, radius, x.device).view(1, 1, -1, 1)
            y = x[c:c+1].unsqueeze(0)  # (1,1,H,W)
            y = F.conv2d(y, kx, padding=(0, radius))
            y = F.conv2d(y, ky, padding=(radius, 0))
            out[c] = y.squeeze(0).squeeze(0)
        return out

    def _gaussian_blur2d_per_band_random(self, x, sigma_min=0.2, sigma_max=1.0):
        import torch.nn.functional as F
        C, H, W = x.shape
        out = torch.empty_like(x)
        sigmas = sigma_min + (sigma_max - sigma_min) * torch.rand(C, device=x.device)
        for c in range(C):
            s = float(sigmas[c])
            if s <= 1e-6:
                out[c] = x[c]
                continue
            radius = max(1, int(3.0 * s))
            kx = self._gaussian_kernel1d(s, radius, x.device).view(1, 1, 1, -1)
            ky = self._gaussian_kernel1d(s, radius, x.device).view(1, 1, -1, 1)
            y = x[c:c+1].unsqueeze(0)
            y = F.conv2d(y, kx, padding=(0, radius))
            y = F.conv2d(y, ky, padding=(radius, 0))
            out[c] = y.squeeze(0).squeeze(0)
        return out

    def _apply_psf(self, label):
        if not self.enable_psf:
            return label
        
        if self.fixed_psf_sigma is not None:
            sigmas = np.full((label.shape[0],), float(self.fixed_psf_sigma), dtype=np.float32)
            return self._gaussian_blur2d_per_band_with_sigmas(label, sigmas).clamp(0.0, 1.0)
        else:
            raise ValueError("fixed_psf_sigma must be set when enable_psf=1")

    def _get_mask(self):
        Hm, Wm, _ = self.mask_3d.shape
        
        mask_3d_deg = self.mask_3d_deg
        mask_3d = self.mask_3d
        mask = torch.from_numpy(np.transpose(mask_3d, (2, 0, 1))).cuda().float()
        mask_3d_deg = torch.from_numpy(np.transpose(mask_3d_deg, (2, 0, 1))).cuda().float()
        return mask, mask_3d_deg

    def __getitem__(self, index):
        hsi = self.HSI[:, :, :, index]  # (H, W, C)
        label = torch.from_numpy(np.transpose(hsi, (2, 0, 1))).cuda().float()  # (C,H,W)

        # PSF
        label = self._apply_psf(label)

        # mask
        mask, mask_3d_deg = self._get_mask()
        Phi_batch = mask  # (C,H,W)

        # 编码：shift 并按通道求和
        # 注：只有原始（未退化）mask 可实际测量，实际成像的编码算子是退化后的有效掩膜 mask_3d_deg
        g = shift_3(mask_3d_deg * label, len_shift=self.len_shift)  # (C,H,W+Δ)
        g = torch.sum(g, 0)  # (H, W+Δ)

        # 强度缩放 + QE/binomial + 量化
        g_np = g.detach().cpu().numpy()
        g_np = g_np / self.nC * 2 * self.scale
        QE, bit = 0.4, 2048
        g_np = np.random.binomial((g_np * bit / QE).astype(int), QE)
        g_np = np.float32(g_np) / np.float32(bit)
        g = torch.from_numpy(g_np).to(label.device)

        # 读出高斯噪声
        if self.fixed_noise_std > 0:
            g = g + torch.randn_like(g) * float(self.fixed_noise_std)

        g = g.clamp(0.0, 1.0)

        # ΣΦ^2
        Phi_s_batch = torch.sum(shift_3(Phi_batch, 2) ** 2, 0)  # (H, W+Δ)
        Phi_s_batch[Phi_s_batch == 0] = 1

        return g.unsqueeze(0), g.unsqueeze(0), label, Phi_batch, Phi_s_batch.unsqueeze(0)

    def __len__(self):
        return self.num
    

class PrecomputedDegTestDataset(tud.Dataset):
    """Fixed RealCASSI-Benchmark inputs written by ``scripts/generate_benchmark.py``.

    Expected layout under ``benchmark_root``::

        benchmark_root/
        ├── meas/scene{id}.mat        # key='meas',  (H, W + (C-1)*len_shift)
        ├── label_deg/scene{id}.mat   # key='label', (H, W, C), PSF-blurred GT
        ├── benchmark.json            # optional, provides the scene id list
        └── mat/mask.mat              # or opt.mask_path

    It returns exactly the same tuple as ``FixedDegTestDataset2``:
    ``(g, g, label, Phi_batch, Phi_s_batch)``.
    """

    def __init__(self, opt, benchmark_root=None, scene_ids=None):
        super(PrecomputedDegTestDataset, self).__init__()
        self.isTrain = False
        self.size = getattr(opt, 'size', 512)
        self.len_shift = getattr(opt, 'len_shift', 2)
        self.nC = getattr(opt, 'bands', 28)
        self.benchmark_root = benchmark_root or getattr(opt, 'benchmark_root', None)
        if not self.benchmark_root:
            raise ValueError("PrecomputedDegTestDataset requires a benchmark_root")

        self.meas_dir = os.path.join(self.benchmark_root, 'meas')
        self.label_dir = os.path.join(self.benchmark_root, 'label_deg')
        if not os.path.isdir(self.meas_dir) or not os.path.isdir(self.label_dir):
            raise FileNotFoundError(
                "precomputed inputs not found: %s / %s" % (self.meas_dir, self.label_dir)
            )

        if scene_ids is None:
            meta_path = os.path.join(self.benchmark_root, 'benchmark.json')
            if os.path.isfile(meta_path):
                with open(meta_path, 'r', encoding='utf-8') as fp:
                    meta = json.load(fp)
                scene_ids = [int(s) for s in meta.get('scenes', [])]
            if not scene_ids:
                scene_ids = sorted(
                    int(os.path.splitext(os.path.basename(p))[0].replace('scene', ''))
                    for p in glob.glob(os.path.join(self.meas_dir, 'scene*.mat'))
                )
        self.scene_ids = list(scene_ids)
        if not self.scene_ids:
            raise FileNotFoundError("no scene*.mat found in %s" % self.meas_dir)
        self.num = len(self.scene_ids)

        # Raw coded mask (C,H,W), same as FixedDegTestDataset2.Phi_batch.
        mask_path = getattr(opt, 'mask_path',
                            os.path.join(self.benchmark_root, 'mat', 'mask.mat'))
        mask2d = sio.loadmat(mask_path)['mask'].astype(np.float32)
        mask_3d = np.tile(mask2d[:, :, np.newaxis], (1, 1, self.nC))
        self.Phi_batch = torch.from_numpy(np.transpose(mask_3d, (2, 0, 1))).cuda().float()
        self.Phi_s_batch = torch.sum(shift_3(self.Phi_batch, self.len_shift) ** 2, 0)
        self.Phi_s_batch[self.Phi_s_batch == 0] = 1

    def __len__(self):
        return self.num

    def __getitem__(self, index):
        sid = self.scene_ids[index]
        meas = np.asarray(
            sio.loadmat(os.path.join(self.meas_dir, 'scene%d.mat' % sid))['meas'],
            dtype=np.float32,
        )
        label = np.asarray(
            sio.loadmat(os.path.join(self.label_dir, 'scene%d.mat' % sid))['label'],
            dtype=np.float32,
        )
        if label.ndim == 2:
            label = label[:, :, None]

        g = torch.from_numpy(meas).cuda().float().unsqueeze(0)                 # (1,H,Wg)
        label_chw = torch.from_numpy(
            np.transpose(label, (2, 0, 1))
        ).cuda().float()                                                       # (C,H,W)
        return g, g, label_chw, self.Phi_batch, self.Phi_s_batch.unsqueeze(0)


class FixedDegTestDataset_Generate(tud.Dataset):
    def __init__(self, opt, path, HSI, scene_num, scale=1.2):
        super(FixedDegTestDataset_Generate, self).__init__()
        self.isTrain = False
        self.size = getattr(opt, 'size', 256)
        self.path = path
        self.len_shift = getattr(opt, 'len_shift', 2)
        self.nC = getattr(opt, 'bands', HSI.shape[2] if HSI.ndim == 4 else None)

        # HSI: (H, W, C, Nscene)
        self.HSI = HSI
        self.scene_num = getattr(opt, 'scene_num', scene_num)
        self.num = None  # 在 samples 构建后设定

        # mask
        data = sio.loadmat(opt.mask_path)
        mask2d = data['mask']                  # (mask_size, mask_size)
        assert mask2d.ndim == 2, "mask should be 2D"
        self.mask_size = mask2d.shape[0]
        assert self.mask_size == mask2d.shape[1], "mask must be square"
        self.mask_3d_full = np.tile(mask2d[:, :, None], (1, 1, self.nC))  # (mask, mask, C)

        # PSF / noise / scale 配置
        self.enable_psf = getattr(opt, 'enable_psf', True)
        self.fixed_psf_sigma = getattr(opt, 'fixed_psf_sigma', None)
        self.fixed_noise_std = getattr(opt, 'fixed_noise_std', 0.0)
        self.scale = getattr(opt, 'scale', scale)

        # 预构建 samples 列表（保持原训练数据集的大/小图分流逻辑）
        self.samples = []
        stride = self.mask_size // 2
        for s in range(self.scene_num):
            hsi = self.HSI[:, :, :, s]  # (H, W, C)
            H, W, C = hsi.shape
            assert C == self.nC, f"HSI bands({C}) != opt.bands({self.nC})"

            if H >= self.mask_size and W >= self.mask_size:
                xs = list(range(0, max(H - self.mask_size + 1, 1), stride))
                ys = list(range(0, max(W - self.mask_size + 1, 1), stride))
                if xs[-1] != H - self.mask_size:
                    xs.append(H - self.mask_size)
                if ys[-1] != W - self.mask_size:
                    ys.append(W - self.mask_size)
                for x in xs:
                    for y in ys:
                        # 大图 tile：用整块 mask（mask_size x mask_size）
                        self.samples.append((s, x, y, self.mask_size, self.mask_size, True))
            else:
                # 小图：整幅作为 label，mask 随机裁同尺寸
                self.samples.append((s, 0, 0, H, W, False))

        self.num = len(self.samples)

    @staticmethod
    def _gaussian_kernel1d(sigma, radius, device):
        x = torch.arange(-radius, radius + 1, dtype=torch.float32, device=device)
        g = torch.exp(-(x**2) / (2 * sigma**2 + 1e-8))
        g = g / g.sum()
        return g

    def _gaussian_blur2d_per_band_with_sigmas(self, x, sigmas):
        import torch.nn.functional as F
        C, H, W = x.shape
        out = torch.empty_like(x)
        sigmas = torch.as_tensor(sigmas, dtype=torch.float32, device=x.device).view(-1)
        assert sigmas.numel() == C, "fixed_psf_sigmas 长度必须等于通道数 C"
        for c in range(C):
            s = float(sigmas[c])
            if s <= 1e-6:
                out[c] = x[c]
                continue
            radius = max(1, int(3.0 * s))
            kx = self._gaussian_kernel1d(s, radius, x.device).view(1, 1, 1, -1)
            ky = self._gaussian_kernel1d(s, radius, x.device).view(1, 1, -1, 1)
            y = x[c:c+1].unsqueeze(0)  # (1,1,H,W)
            y = F.conv2d(y, kx, padding=(0, radius))
            y = F.conv2d(y, ky, padding=(radius, 0))
            out[c] = y.squeeze(0).squeeze(0)
        return out

    def _apply_psf(self, label):
        if not self.enable_psf:
            return label
        if self.fixed_psf_sigma is not None:
            try:
                sigma_val = float(self.fixed_psf_sigma)
            except Exception:
                sigma_val = 1.0
            sigmas = np.full((label.shape[0],), sigma_val, dtype=np.float32)
            return self._gaussian_blur2d_per_band_with_sigmas(label, sigmas).clamp(0.0, 1.0)
        return label

    def _get_mask_for_tile(self):
        # 返回 mask 大小为 (C, mask_size, mask_size)
        mask_np = self.mask_3d_full  # (mask_size, mask_size, C)
        mask = torch.from_numpy(np.transpose(mask_np, (2, 0, 1))).cuda().float()
        return mask

    def __len__(self):
        return self.num

    def __getitem__(self, index):
        s, x, y, h, w, is_tile = self.samples[index]
        hsi = self.HSI[:, :, :, s]  # (H, W, C)
        H, W, C = hsi.shape
        # label patch (C,Hp,Wp)
        label_np = np.transpose(hsi[x:x + h, y:y + w, :], (2, 0, 1)).astype(np.float32)
        label = torch.from_numpy(label_np).cuda().float()

        # PSF
        label = self._apply_psf(label)

        # 构建与 label 对齐的 mask（C,h,w）
        if is_tile:
            # 大图 tile：mask 直接用整块 mask_size x mask_size
            mask_np = self.mask_3d_full  # (mask_size, mask_size, C)
            mask_np = np.transpose(mask_np, (2, 0, 1))  # (C, mask_size, mask_size)
            Phi_batch = torch.from_numpy(mask_np.astype(np.float32)).cuda().float()
        else:
            # 小图：从 660x660 mask 中随机裁出 (h,w)
            max_x = self.mask_size - h
            max_y = self.mask_size - w
            mx = 0 if max_x <= 0 else random.randint(0, max_x)
            my = 0 if max_y <= 0 else random.randint(0, max_y)
            mask_crop = self.mask_3d_full[mx:mx + h, my:my + w, :]  # (h,w,C)
            mask_np = np.transpose(mask_crop, (2, 0, 1))            # (C,h,w)
            Phi_batch = torch.from_numpy(mask_np.astype(np.float32)).cuda().float()

        # 编码：生成单帧观测 g
        g = shift_3(Phi_batch * label, len_shift=self.len_shift)  # (C, Hp, Wp+Δ)
        g = torch.sum(g, dim=0)  # (Hp, Wp+Δ)

        # 退化：强度缩放 + QE/binomial + 量化
        g_np = g.detach().cpu().numpy()
        g_np = g_np / float(self.nC) * 2.0 * float(self.scale)
        QE, bit = 0.4, 2048
        # clip 避免负/越界，然后 binomial
        g_np_clip = np.clip(g_np * bit / QE, 0, bit - 1e-6)
        g_np_bin = np.random.binomial(g_np_clip.astype(np.int64), QE)
        g_np = np.float32(g_np_bin) / np.float32(bit)
        g_noisy = torch.from_numpy(g_np).to(label.device)

        # 读出高斯噪声（若配置 >0）
        if float(self.fixed_noise_std) > 0.0:
            g_noisy = g_noisy + torch.randn_like(g_noisy) * float(self.fixed_noise_std)
        g_noisy = g_noisy.clamp(0.0, 1.0)

        # Phi_s（Σ shift(Φ)^2），使用 self.len_shift 保持一致
        Phi_s_batch = torch.sum(shift_3(Phi_batch, self.len_shift) ** 2, dim=0)  # (Hp, Wp+Δ)
        Phi_s_batch[Phi_s_batch == 0] = 1.0

        # sample_id：记录 s/x/y/h/w 坐标与尺寸
        sample_id = f"s{s:04d}_x{x:04d}_y{y:04d}_h{h:04d}_w{w:04d}"

        # 返回：两份 g_noisy（兼容原接口）、label、Phi_batch、Phi_s_batch、sample_id
        return (
            g_noisy.unsqueeze(0),            # (1, Hp, Wp+Δ)
            g_noisy.unsqueeze(0),            # (1, Hp, Wp+Δ)
            label,                           # (C, Hp, Wp)
            Phi_batch,                       # (C, Hp, Wp)
            Phi_s_batch.unsqueeze(0),        # (1, Hp, Wp+Δ)
            sample_id
        )


class dataset_cave_kaist_train(tud.Dataset):
    def __init__(self, opt, path, HSI, scene_num, scale=1.2):
        super(dataset_cave_kaist_train, self).__init__()
        self.isTrain = False
        self.size = getattr(opt, 'size', 256)
        self.path = path
        self.len_shift = getattr(opt, 'len_shift', 2)
        self.nC = getattr(opt, 'bands', HSI.shape[2] if HSI.ndim == 4 else None)

        # HSI: (H, W, C, Nscene)
        self.HSI = HSI
        self.scene_num = getattr(opt, 'scene_num', scene_num)
        self.num = None  # 在 samples 构建后设定

        # mask
        data = sio.loadmat(opt.mask_path)
        mask2d = data['mask']                  # (mask_size, mask_size)
        assert mask2d.ndim == 2, "mask should be 2D"
        self.mask_size = mask2d.shape[0]
        assert self.mask_size == mask2d.shape[1], "mask must be square"
        self.mask_3d_full = np.tile(mask2d[:, :, None], (1, 1, self.nC))  # (mask, mask, C)


        # ====== PSF 与高斯噪声配置（可从 opt 覆盖）======
        self.enable_psf = getattr(opt, 'enable_psf', True)
        self.psf_sigma_min = getattr(opt, 'psf_sigma_min', 0.2)
        self.psf_sigma_max = getattr(opt, 'psf_sigma_max', 1.0)

        # 叠加的读出高斯噪声强度范围（在 [0,1] 灰度域）
        self.gauss_noise_std_min = getattr(opt, 'gauss_noise_std_min', 0.0)
        self.gauss_noise_std_max = getattr(opt, 'gauss_noise_std_max', 0.01)
        # 测试阶段是否也加高斯噪声
        self.add_gauss_noise_in_test = getattr(opt, 'add_gauss_noise_in_test', True)

        self.scale = getattr(opt, 'scale', scale)

        # 预构建 samples 列表（保持原训练数据集的大/小图分流逻辑）
        self.samples = []
        stride = self.mask_size // 2
        for s in range(self.scene_num):
            hsi = self.HSI[:, :, :, s]  # (H, W, C)
            H, W, C = hsi.shape
            assert C == self.nC, f"HSI bands({C}) != opt.bands({self.nC})"

            if H >= self.mask_size and W >= self.mask_size:
                xs = list(range(0, max(H - self.mask_size + 1, 1), stride))
                ys = list(range(0, max(W - self.mask_size + 1, 1), stride))
                if xs[-1] != H - self.mask_size:
                    xs.append(H - self.mask_size)
                if ys[-1] != W - self.mask_size:
                    ys.append(W - self.mask_size)
                for x in xs:
                    for y in ys:
                        # 大图 tile：用整块 mask（mask_size x mask_size）
                        self.samples.append((s, x, y, self.mask_size, self.mask_size, True))
            else:
                # 小图：整幅作为 label，mask 随机裁同尺寸
                self.samples.append((s, 0, 0, H, W, False))

        self.num = len(self.samples)

    # ====== 内部：按谱段高斯模糊（PSF 近似），保持 (C,H,W) 尺寸不变 ======
    @staticmethod
    def _gaussian_kernel1d(sigma, radius, device):
        x = torch.arange(-radius, radius + 1, dtype=torch.float32, device=device)
        g = torch.exp(-(x**2) / (2 * sigma**2 + 1e-8))
        g = g / g.sum()
        return g

    def _gaussian_blur2d_per_band(self, x, sigma_min=0.2, sigma_max=1.0):
        """
        x: (C,H,W) torch.float32
        为每个谱段随机采样一个 sigma 做可分离高斯模糊；不改变尺寸。
        """
        import torch.nn.functional as F  # 局部导入，避免外部依赖
        C, H, W = x.shape
        out = torch.empty_like(x)
        sigmas = sigma_min + (sigma_max - sigma_min) * torch.rand(C, device=x.device)
        for c in range(C):
            s = float(sigmas[c])
            if s <= 1e-6:
                out[c] = x[c]
                continue
            radius = max(1, int(3.0 * s))
            kx = self._gaussian_kernel1d(s, radius, x.device).view(1, 1, 1, -1)  # (1,1,1,2r+1)
            ky = self._gaussian_kernel1d(s, radius, x.device).view(1, 1, -1, 1)  # (1,1,2r+1,1)
            y = x[c:c+1].unsqueeze(0)  # (1,1,H,W)
            y = F.conv2d(y, kx, padding=(0, radius))
            y = F.conv2d(y, ky, padding=(radius, 0))
            out[c] = y.squeeze(0).squeeze(0)
        return out


    def _get_mask_for_tile(self):
        # 返回 mask 大小为 (C, mask_size, mask_size)
        mask_np = self.mask_3d_full  # (mask_size, mask_size, C)
        mask = torch.from_numpy(np.transpose(mask_np, (2, 0, 1))).cuda().float()
        return mask

    def __len__(self):
        return self.num

    def __getitem__(self, index):
        s, x, y, h, w, is_tile = self.samples[index]
        hsi = self.HSI[:, :, :, s]  # (H, W, C)
        H, W, C = hsi.shape
        # label patch (C,Hp,Wp)
        label_np = np.transpose(hsi[x:x + h, y:y + w, :], (2, 0, 1)).astype(np.float32)
        label = torch.from_numpy(label_np).cuda().float()

        # ====== PSF 模糊（仅此项，不改变尺寸）======
        if self.enable_psf:
            label = self._gaussian_blur2d_per_band(label, self.psf_sigma_min, self.psf_sigma_max)
            label = label.clamp(0.0, 1.0)

        # 构建与 label 对齐的 mask（C,h,w）
        if is_tile:
            # 大图 tile：mask 直接用整块 mask_size x mask_size
            mask_np = self.mask_3d_full  # (mask_size, mask_size, C)
            mask_np = np.transpose(mask_np, (2, 0, 1))  # (C, mask_size, mask_size)
            Phi_batch = torch.from_numpy(mask_np.astype(np.float32)).cuda().float()
        else:
            # 小图：从 660x660 mask 中随机裁出 (h,w)
            max_x = self.mask_size - h
            max_y = self.mask_size - w
            mx = 0 if max_x <= 0 else random.randint(0, max_x)
            my = 0 if max_y <= 0 else random.randint(0, max_y)
            mask_crop = self.mask_3d_full[mx:mx + h, my:my + w, :]  # (h,w,C)
            mask_np = np.transpose(mask_crop, (2, 0, 1))            # (C,h,w)
            Phi_batch = torch.from_numpy(mask_np.astype(np.float32)).cuda().float()

        # 编码：生成单帧观测 g
        g = shift_3(Phi_batch * label, len_shift=self.len_shift)  # (C, Hp, Wp+Δ)
        g = torch.sum(g, dim=0)  # (Hp, Wp+Δ)

        # 退化：强度缩放 + QE/binomial + 量化
        g_np = g.detach().cpu().numpy()
        g_np = g_np / float(self.nC) * 2.0 * float(self.scale)
        QE, bit = 0.4, 2048
        # clip 避免负/越界，然后 binomial
        g_np_clip = np.clip(g_np * bit / QE, 0, bit - 1e-6)
        g_np_bin = np.random.binomial(g_np_clip.astype(np.int64), QE)
        g_np = np.float32(g_np_bin) / np.float32(bit)
        g_noisy = torch.from_numpy(g_np).to(label.device)


         # === 叠加不同强度的高斯读出噪声（范围可配），并裁剪到 [0,1] ===
        if self.isTrain or self.add_gauss_noise_in_test:
            sigma = random.uniform(self.gauss_noise_std_min, self.gauss_noise_std_max)
            if sigma > 0:
                g_noisy = g_noisy + torch.randn_like(g_noisy) * sigma

        g_noisy = g_noisy.clamp(0.0, 1.0)

        # Phi_s（Σ shift(Φ)^2），使用 self.len_shift 保持一致
        Phi_s_batch = torch.sum(shift_3(Phi_batch, self.len_shift) ** 2, dim=0)  # (Hp, Wp+Δ)
        Phi_s_batch[Phi_s_batch == 0] = 1.0

        # sample_id：记录 s/x/y/h/w 坐标与尺寸
        sample_id = f"s{s:04d}_x{x:04d}_y{y:04d}_h{h:04d}_w{w:04d}"

        # 返回：两份 g_noisy（兼容原接口）、label、Phi_batch、Phi_s_batch、sample_id
        return (
            g_noisy.unsqueeze(0),            # (1, Hp, Wp+Δ)
            g_noisy.unsqueeze(0),            # (1, Hp, Wp+Δ)
            label,                           # (C, Hp, Wp)
            Phi_batch,                       # (C, Hp, Wp)
            Phi_s_batch.unsqueeze(0),        # (1, Hp, Wp+Δ)
            sample_id
        )
    

import random
import numpy as np
import torch
import torch.utils.data as tud
import scipy.io as sio

# shift_3 由 Utils 模块提供

class dataset_cave_kaist_train2(tud.Dataset):
    """
    改动点：
    1) 以传入的 opt.size 作为统一 patch 尺寸（self.size），对 HSI 与 mask 进行裁剪/填充。
    2) 大图：滑窗 tile 的大小固定为 (size, size)，步长为 size//2。
    3) 小图：取整幅（或末块）后，对 label 与 mask 做 reflect 填充到 (size, size)，保持尺寸一致。
    4) 其余流程（PSF/噪声/量化/shift_3 等）不改变数值逻辑，只保证尺寸与对齐。
    返回：
        - g_noisy.unsqueeze(0):       (1, size, size + Δ)
        - g_noisy.unsqueeze(0):       (1, size, size + Δ)
        - label:                      (C, size, size)
        - Phi_batch:                  (C, size, size)
        - Phi_s_batch.unsqueeze(0):   (1, size, size + Δ)
        - sample_id:                  str
    说明：
        Δ 取决于 shift_3 的实现；若每谱段沿宽方向右移 len_shift，则常见 Δ ≈ len_shift * (C - 1)。
    """

    def __init__(self, opt, path, HSI, scene_num, scale=1.2):
        super(dataset_cave_kaist_train2, self).__init__()
        self.isTrain = False
        self.size = int(getattr(opt, 'size', 256))   # 统一 patch 尺寸
        self.path = path
        self.len_shift = getattr(opt, 'len_shift', 2)
        self.nC = getattr(opt, 'bands', HSI.shape[2] if HSI.ndim == 4 else None)

        # HSI: (H, W, C, Nscene)
        self.HSI = HSI
        self.scene_num = getattr(opt, 'scene_num', scene_num)
        self.num = None  # 在 samples 构建后设定

        # mask
        data = sio.loadmat(opt.mask_path)
        mask2d = data['mask']                  # (mask_size, mask_size)
        assert mask2d.ndim == 2, "mask should be 2D"
        self.mask_size = int(mask2d.shape[0])
        assert self.mask_size == mask2d.shape[1], "mask must be square"

        # 常见设置为 size <= mask_size（例如 mask=660, size=256）
        assert self.size <= self.mask_size, \
            f"Expected size <= mask_size, but got size={self.size}, mask_size={self.mask_size}"

        # 预生成 3D mask（mask_size, mask_size, C）
        self.mask_3d_full = np.tile(mask2d[:, :, None], (1, 1, self.nC))  # (mask_size, mask_size, C)

        # ====== PSF 与高斯噪声配置 ======
        self.enable_psf = getattr(opt, 'enable_psf', True)
        self.psf_sigma_min = getattr(opt, 'psf_sigma_min', 0.2)
        self.psf_sigma_max = getattr(opt, 'psf_sigma_max', 1.0)

        # 叠加的读出高斯噪声强度范围（在 [0,1] 灰度域）
        self.gauss_noise_std_min = getattr(opt, 'gauss_noise_std_min', 0.0)
        self.gauss_noise_std_max = getattr(opt, 'gauss_noise_std_max', 0.01)
        # 测试阶段是否也加高斯噪声
        self.add_gauss_noise_in_test = getattr(opt, 'add_gauss_noise_in_test', True)

        self.scale = getattr(opt, 'scale', scale)

        # ====== 预构建 samples 列表（按 size 切块）======
        self.samples = []
        stride = max(1, self.size // 2)

        for s in range(self.scene_num):
            hsi = self.HSI[:, :, :, s]  # (H, W, C)
            H, W, C = hsi.shape
            assert C == self.nC, f"HSI bands({C}) != opt.bands({self.nC})"

            if H >= self.size and W >= self.size:
                # 大图：滑窗切 (size, size) 的 tile
                xs = list(range(0, max(H - self.size + 1, 1), stride))
                ys = list(range(0, max(W - self.size + 1, 1), stride))
                if xs[-1] != H - self.size:
                    xs.append(H - self.size)
                if ys[-1] != W - self.size:
                    ys.append(W - self.size)
                for x in xs:
                    for y in ys:
                        self.samples.append((s, x, y, self.size, self.size, True))
            else:
                # 小图：记录真实 H, W；在 __getitem__ 中再 pad 到 (size, size)
                h_small = min(H, self.size)
                w_small = min(W, self.size)
                self.samples.append((s, 0, 0, h_small, w_small, False))

        self.num = len(self.samples)

    # ====== 按谱段高斯模糊（PSF 近似），保持 (C,H,W) 尺寸不变 ======
    @staticmethod
    def _gaussian_kernel1d(sigma, radius, device):
        x = torch.arange(-radius, radius + 1, dtype=torch.float32, device=device)
        g = torch.exp(-(x**2) / (2 * sigma**2 + 1e-8))
        g = g / g.sum()
        return g

    def _gaussian_blur2d_per_band(self, x, sigma_min=0.2, sigma_max=1.0):
        """
        x: (C,H,W) torch.float32
        为每个谱段随机采样一个 sigma 做可分离高斯模糊；不改变尺寸。
        """
        import torch.nn.functional as F  # 局部导入，避免外部依赖
        C, H, W = x.shape
        out = torch.empty_like(x)
        sigmas = sigma_min + (sigma_max - sigma_min) * torch.rand(C, device=x.device)
        for c in range(C):
            s = float(sigmas[c])
            if s <= 1e-6:
                out[c] = x[c]
                continue
            radius = max(1, int(3.0 * s))
            kx = self._gaussian_kernel1d(s, radius, x.device).view(1, 1, 1, -1)  # (1,1,1,2r+1)
            ky = self._gaussian_kernel1d(s, radius, x.device).view(1, 1, -1, 1)  # (1,1,2r+1,1)
            y = x[c:c+1].unsqueeze(0)  # (1,1,H,W)
            y = F.conv2d(y, kx, padding=(0, radius))
            y = F.conv2d(y, ky, padding=(radius, 0))
            out[c] = y.squeeze(0).squeeze(0)
        return out

    @staticmethod
    def _reflect_pad_to_size(t, target_h, target_w):
        """
        t: (C, H, W) torch.tensor
        以 reflect 方式填充到 (C, target_h, target_w)。
        """
        import torch.nn.functional as F
        _, H, W = t.shape
        pad_h = max(0, target_h - H)
        pad_w = max(0, target_w - W)
        # 右下填充（只在右侧与下侧补齐）
        pad = (0, pad_w, 0, pad_h)  # (left, right, top, bottom) for 2D uses reversed order
        if pad_h > 0 or pad_w > 0:
            # F.pad expects (pad_left, pad_right, pad_top, pad_bottom)
            t = F.pad(t, pad=pad, mode='reflect')
        return t

    def _get_mask_crop(self, h, w, random_crop=True):
        """
        从 3D mask 中裁出 (h, w) 大小的区域，返回 (C,h,w) 的 torch.float32 CUDA tensor。
        约束：h,w <= mask_size；上层已保证 self.size <= mask_size。
        """
        assert h <= self.mask_size and w <= self.mask_size, \
            f"mask crop exceeds mask size: request {(h, w)} vs mask_size {self.mask_size}"

        if random_crop:
            max_x = self.mask_size - h
            max_y = self.mask_size - w
            mx = 0 if max_x <= 0 else random.randint(0, max_x)
            my = 0 if max_y <= 0 else random.randint(0, max_y)
        else:
            # 固定左上角裁剪，避免引入随机性
            mx, my = 0, 0

        mask_crop = self.mask_3d_full[mx:mx + h, my:my + w, :]  # (h,w,C)
        mask_np = np.transpose(mask_crop, (2, 0, 1))            # (C,h,w)
        Phi = torch.from_numpy(mask_np.astype(np.float32)).cuda().float()
        return Phi

    def __len__(self):
        return self.num

    def __getitem__(self, index):
        import torch.nn.functional as F

        s, x, y, h, w, is_tile = self.samples[index]
        hsi = self.HSI[:, :, :, s]  # (H, W, C)
        H, W, C = hsi.shape

        # ====== 1) 取 label patch 并转 (C,h,w) ======
        label_np = np.transpose(hsi[x:x + h, y:y + w, :], (2, 0, 1)).astype(np.float32)  # (C,h,w)
        label = torch.from_numpy(label_np).cuda().float()

        # ====== 2) PSF 模糊（不改变尺寸）======
        if self.enable_psf:
            label = self._gaussian_blur2d_per_band(label, self.psf_sigma_min, self.psf_sigma_max)
            label = label.clamp(0.0, 1.0)

        # ====== 3) 构建与 label 对齐的 mask (C,h,w) 并做必要填充到 (C,size,size) ======
        # 大图 tile: 用固定左上角的 mask crop（也可设 random_crop=False/True 控制）
        if is_tile:
            Phi_batch = self._get_mask_crop(h=self.size, w=self.size, random_crop=False)  # (C,size,size)
            # 若 h==w==size，label 也需要对齐到 (size,size)
            if (label.shape[1] != self.size) or (label.shape[2] != self.size):
                label = self._reflect_pad_to_size(label, self.size, self.size)
        else:
            # 小图：取 (h,w) 的 mask，然后 pad 到 (size,size)
            Phi_batch = self._get_mask_crop(h=h, w=w, random_crop=True)  # (C,h,w)
            # 统一 pad 到 (C,size,size)
            if (h != self.size) or (w != self.size):
                Phi_batch = self._reflect_pad_to_size(Phi_batch, self.size, self.size)
                label = self._reflect_pad_to_size(label, self.size, self.size)

        # 到这里，label 与 Phi_batch 都是 (C,size,size)
        C_, Hp, Wp = label.shape
        assert Hp == self.size and Wp == self.size, "label must be (C,size,size)"
        assert Phi_batch.shape == label.shape, "Phi and label shape must match"

        # ====== 4) 编码：生成单帧观测 g → (Hp, Wp+Δ) ======
        g = shift_3(Phi_batch * label, len_shift=self.len_shift)  # (C, size, size+Δ)
        g = torch.sum(g, dim=0)  # (size, size+Δ)

        # ====== 5) 退化：强度缩放 + QE/binomial + 量化（不改变空间尺寸）======
        g_np = g.detach().float().cpu().numpy()
        g_np = g_np / float(self.nC) * 2.0 * float(self.scale)
        QE, bit = 0.4, 2048
        g_np_clip = np.clip(g_np * bit / QE, 0, bit - 1e-6)
        g_np_bin = np.random.binomial(g_np_clip.astype(np.int64), QE)
        g_np = np.float32(g_np_bin) / np.float32(bit)
        g_noisy = torch.from_numpy(g_np).to(label.device)

        # ====== 6) 叠加不同强度的高斯读出噪声（范围可配），并裁剪到 [0,1] ======
        if self.isTrain or self.add_gauss_noise_in_test:
            sigma = random.uniform(self.gauss_noise_std_min, self.gauss_noise_std_max)
            if sigma > 0:
                g_noisy = g_noisy + torch.randn_like(g_noisy) * sigma
        g_noisy = g_noisy.clamp(0.0, 1.0)

        # ====== 7) Phi_s（Σ shift(Φ)^2），与 len_shift 保持一致 ======
        Phi_s_batch = torch.sum(shift_3(Phi_batch, self.len_shift) ** 2, dim=0)  # (size, size+Δ)
        Phi_s_batch[Phi_s_batch == 0] = 1.0

        # ====== 8) sample_id（记录 size）======
        sample_id = f"s{s:04d}_x{x:04d}_y{y:04d}_h{self.size:04d}_w{self.size:04d}"

        # ====== 9) 返回（统一尺寸）======
        # g_noisy: (size, size+Δ) → unsqueeze(0): (1, size, size+Δ)
        return (
            g_noisy.unsqueeze(0),
            g_noisy.unsqueeze(0),
            label,                        # (C, size, size)
            Phi_batch,                    # (C, size, size)
            Phi_s_batch.unsqueeze(0),     # (1, size, size+Δ)
            sample_id
        )
