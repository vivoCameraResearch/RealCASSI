import torch
import torch.nn as nn
from torch.nn import init
import torch.nn.functional as F
from einops import rearrange
import math
import warnings
from torch import einsum
import time
from torch.nn.parameter import Parameter
from .osediff import OSEDiff_refine, OSEDiff_test
from scipy.io import loadmat
import numpy as np


import scipy.io as sio
import colour
from colour.colorimetry import SpectralShape


class Resblock(nn.Module):
    def __init__(self, dim):
        super(Resblock, self).__init__()
        self.block1 = nn.Sequential(
                            nn.Conv2d(28, 28, 1, 1, bias=False),
                            GELU(),
                            nn.Conv2d(28, 28, 3, 1, 1, bias=False, groups=28),
                            GELU(),
                            nn.Conv2d(28, 28, 3, 1, 1, bias=False, groups=28),
                            GELU(),
                            nn.Conv2d(28, 28, 1, 1, bias=False)
                        )
        self.block2 = nn.Sequential(
                            nn.Conv2d(28, 28, 1, 1, bias=False),
                            GELU(),
                            nn.Conv2d(28, 28, 3, 1, 1, bias=False, groups=28),
                            GELU(),
                            nn.Conv2d(28, 28, 3, 1, 1, bias=False, groups=28),
                            GELU(),
                            nn.Conv2d(28, 28, 1, 1, bias=False)
                        )

    def forward(self, x):
        tem = x
        r1 = self.block1(x)
        out = r1 + tem
        r2 = self.block2(out)
        out = r2 + out
        return out

# 截断正态初始化函数定义（用于卷积权重初始化）
def _no_grad_trunc_normal_(tensor, mean, std, a, b):
    def norm_cdf(x):
        return (1. + math.erf(x / math.sqrt(2.))) / 2.

    if (mean < a - 2 * std) or (mean > b + 2 * std):
        warnings.warn("mean is more than 2 std from [a, b] in nn.init.trunc_normal_. "
                      "The distribution of values may be incorrect.",
                      stacklevel=2)
    with torch.no_grad():
        l = norm_cdf((a - mean) / std)
        u = norm_cdf((b - mean) / std)
        tensor.uniform_(2 * l - 1, 2 * u - 1)
        tensor.erfinv_()
        tensor.mul_(std * math.sqrt(2.))
        tensor.add_(mean)
        tensor.clamp_(min=a, max=b)
        return tensor


def trunc_normal_(tensor, mean=0., std=1., a=-2., b=2.):
    # type: (Tensor, float, float, float, float) -> Tensor
    return _no_grad_trunc_normal_(tensor, mean, std, a, b)


class GELU(nn.Module):
    def forward(self, x):
        return F.gelu(x)


# PreNorm：标准化 + 残差结构中间封装（支持 LayerNorm 和 GroupNorm）
class PreNorm(nn.Module):
    def __init__(self, dim, fn, norm_type='ln'):
        super().__init__()
        self.fn = fn
        self.norm_type = norm_type
        if norm_type == 'ln':
            self.norm = nn.LayerNorm(dim)
        else:
            self.norm = nn.GroupNorm(dim, dim)
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def forward(self, x, *args, **kwargs):
        if self.norm_type == 'ln':
            # 对输入进行维度调换以匹配 LayerNorm 的要求
            x = self.norm(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        else:
            x = self.norm(x)
        return self.fn(x, *args, **kwargs)


class PreNorm2(nn.Module):
    """
    对 (x_meas, x_gen) 两路输入分别做 Norm 再送入 fn(x_meas_norm, x_gen_norm)。
    默认不共享参数；如需共享，可把 share=True。
    """
    def __init__(self, dim, fn, norm_type='ln', share=False):
        super().__init__()
        self.fn = fn
        self.norm_type = norm_type

        def make_norm():
            if norm_type == 'ln':
                return nn.LayerNorm(dim)
            else:
                # 与现有风格保持一致: GroupNorm(num_groups=dim, num_channels=dim)
                return nn.GroupNorm(dim, dim)

        if share:
            self.norm1 = self.norm2 = make_norm()
        else:
            self.norm1 = make_norm()
            self.norm2 = make_norm()

        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def _apply_norm(self, x, norm):
        if self.norm_type == 'ln':
            # (b, c, h, w) -> LN over channel -> (b, c, h, w)
            return norm(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        else:
            return norm(x)

    def forward(self, x_meas, x_gen, *args, **kwargs):
        x_meas_n = self._apply_norm(x_meas, self.norm1)
        x_gen_n  = self._apply_norm(x_gen,  self.norm2)
        return self.fn(x_meas_n, x_gen_n, *args, **kwargs)
    
class Para_Estimator(nn.Module):
    def __init__(self, in_nc=28, out_nc=1, channel=32):
        super(Para_Estimator, self).__init__()

        self.fusion = nn.Conv2d(in_nc, channel, 1, 1, 0, bias=True)
        self.bias = nn.Parameter(torch.FloatTensor([1.]))
        self.avpool = nn.AdaptiveAvgPool2d(1)

        self.mlp = nn.Sequential(
                nn.Conv2d(channel, channel, 1, padding=0, bias=True),
                nn.ReLU(inplace=True),
                nn.Conv2d(channel, channel, 1, padding=0, bias=True),
                nn.ReLU(inplace=True),
                nn.Conv2d(channel, out_nc, 1, padding=0, bias=False),
                )
        
        self.relu = nn.ReLU(inplace=True)
        self.out_nc = out_nc

    def forward(self, x):

        x = self.relu(self.fusion(x))
        x = self.avpool(x)
        x = self.mlp(x) + self.bias

        return x


class WSSA(nn.Module):
    def __init__(self, dim, window_size=(8, 8), dim_head=28, heads=1, shift=False):
        super().__init__()

        self.dim = dim
        self.heads = heads
        self.scale = dim_head ** -0.5
        self.window_size = window_size
        self.shift = shift

        self.to_qkv = nn.Conv2d(dim, dim * 3, 1, bias=False)
        self.to_out = nn.Conv2d(dim, dim, 1)
        self.apply(self.init_weight)

    def init_weight(self, m):
        if isinstance(m, nn.Conv2d):
            trunc_normal_(m.weight, std=.02)
            if isinstance(m, nn.Conv2d) and m.bias is not None:
                nn.init.constant_(m.bias, 0)

    def cal_attention(self, x):
        b, c, h, w = x.shape
        q, k, v = self.to_qkv(x).chunk(3, dim=1)
        h1, h2 = h // self.window_size[0], w // self.window_size[1]
        # 分块重排以实现窗口注意力
        q, k, v = map(lambda t: rearrange(t, 'b c (h1 h) (h2 w) ->b (h1 h2) c (h w)', h1=h1, h2=h2), (q, k, v))
        q *= self.scale
        sim = einsum('b h i d, b h j d -> b h i j', q, k)
        attn = sim.softmax(dim=-1)
        out = einsum('b h i j, b h j d -> b h i d', attn, v)
        out = rearrange(out, 'b (h1 h2) c (h w) -> b c (h1 h) (h2 w)', h1=h1, h=h // h1)
        out = self.to_out(out)
        return out

    def forward(self, x):

        w_size = self.window_size
        if self.shift:
            x = x.roll(shifts=w_size[0]//2, dims=2).roll(shifts=w_size[1]//2, dims=3)
        out = self.cal_attention(x)
        if self.shift:
            out = out.roll(shifts=-1*w_size[1]//2, dims=3).roll(shifts=-1*w_size[0]//2, dims=2)
        return out

class WSSA_XCA(nn.Module):
    """
    Windowed cross-attention:
      - Q, K 从 x_gen 提取
      - V   从 x_meas 提取
    其余与原 WSSA 基本一致（窗口划分、可选 shift、to_out 投影）。
    """
    def __init__(self, dim, window_size=(8, 8), dim_head=28, heads=1, shift=False):
        super().__init__()

        self.dim = dim
        self.heads = heads
        self.scale = dim_head ** -0.5
        self.window_size = window_size
        self.shift = shift

        # 与原先 to_qkv 改为分离：QK 来自 x_gen，V 来自 x_meas
        self.to_qk  = nn.Conv2d(dim, dim * 2, 1, bias=False)
        self.to_v   = nn.Conv2d(dim, dim,     1, bias=False)

        self.to_out = nn.Conv2d(dim, dim, 1)
        self.apply(self.init_weight)

    def init_weight(self, m):
        if isinstance(m, nn.Conv2d):
            trunc_normal_(m.weight, std=.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)

    def cal_attention(self, x_meas, x_gen):
        """
        交叉注意力计算：
          q, k <- x_gen
          v     <- x_meas
        """
        bm, cm, hm, wm = x_meas.shape
        bg, cg, hg, wg = x_gen.shape
        assert (bm, hm, wm) == (bg, hg, wg), "x_meas 与 x_gen 的 (b,h,w) 需一致"
        # 通道维通常也相同；若不同，这里也做个断言
        assert cm == cg, "x_meas 与 x_gen 的通道数 dim 不一致"

        # 取 QK（来自 x_gen），V（来自 x_meas）
        qk = self.to_qk(x_gen)          # (b, 2c, h, w)
        v  = self.to_v(x_meas)          # (b, c,  h, w)
        q, k = qk.chunk(2, dim=1)       # (b, c, h, w), (b, c, h, w)

        h_win, w_win = self.window_size
        assert hm % h_win == 0 and wm % w_win == 0, "特征尺寸需能被 window_size 整除"

        h1, h2 = hm // h_win, wm // w_win
        # 分块到窗口维度：(b, c, h, w) -> (b, #windows, c, window_area)
        q, k, v = map(
            lambda t: rearrange(t, 'b c (h1 h) (w1 w) -> b (h1 w1) (h w) c',
                                h1=h1, w1=h2, h=h_win, w=w_win),
            (q, k, v)
        )

        q = q * self.scale
        # (b, n, i, j)
        sim  = q @ k.transpose(-1, -2)
        attn = sim.softmax(dim=-1)
        # (b, n, i, d)
        out  = attn @ v

        # 还原到整图
        out = rearrange(out, 'b (h1 w1) (h w) c -> b c (h1 h) (w1 w)',
                        h1=h1, w1=h2, h=h_win, w=w_win)
        out = self.to_out(out)
        return out

    def forward(self, x_meas, x_gen):
        """
        x_meas: (b, c, h, w) -> 提供 V
        x_gen : (b, c, h, w) -> 提供 Q, K
        """
        w_size = self.window_size
        if self.shift:
            dh = w_size[0] // 2
            dw = w_size[1] // 2
            # 两路输入都做相同的 shift
            x_meas = x_meas.roll(shifts=dh, dims=2).roll(shifts=dw, dims=3)
            x_gen  = x_gen.roll(shifts=dh, dims=2).roll(shifts=dw, dims=3)

        out = self.cal_attention(x_meas, x_gen)

        if self.shift:
            dh = -(w_size[0] // 2)
            dw = -(w_size[1] // 2)
            out = out.roll(shifts=dw, dims=3).roll(shifts=dh, dims=2)
        return out
    
class FFN(nn.Module):
    def __init__(self, dim, mult=4):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(dim, dim * mult, 1, 1, bias=False),
            GELU(),
            nn.Conv2d(dim * mult, dim * mult, 3, 1, 1, bias=False, groups=dim * mult),
            GELU(),
            nn.Conv2d(dim * mult, dim, 1, 1, bias=False),
        )

    def forward(self, x):

        out = self.net(x)
        return out


class ERB(nn.Module):
    def __init__(self, dim, window_size=(8, 8), dim_head=28, heads=1):
        super().__init__()
        self.WSSA = PreNorm(dim, WSSA(dim=dim, window_size=window_size, dim_head=dim_head, heads=heads,
                                      shift=False))
        self.FFN = PreNorm(dim, FFN(dim=dim), norm_type='gn')

    def forward(self, x):

        x = self.WSSA(x) + x
        x = self.FFN(x) + x
        return x


class Meas_Gen_Fus(nn.Module):
    def __init__(self, dim, window_size=(8, 8), dim_head=28, heads=1):
        super().__init__()
        # qk meas v gen 光谱矫正
        # qk gen v meas 空间矫正
        self.SpeCar = PreNorm2(dim, SpectralCalibration(dim=dim, num_heads=heads))
        self.SpaCar = PreNorm2(dim, WSSA_XCA(dim=dim, window_size=window_size, dim_head=dim_head, heads=heads,
                                      shift=False))
        self.WSSA = PreNorm(dim, WSSA(dim=dim, window_size=window_size, dim_head=dim_head, heads=heads,
                                      shift=False))
        self.FFN1 = PreNorm(dim, FFN(dim=dim), norm_type='gn')
        self.FFN2 = PreNorm(dim, FFN(dim=dim), norm_type='gn')
        self.FFN3 = PreNorm(dim, FFN(dim=dim), norm_type='gn')

    def forward(self, x_meas, x_gen, mask):
        
        b, c, h_inp, w_inp = x_meas.shape
        hb, wb = 16, 16
        pad_h = (hb - h_inp % hb) % hb
        pad_w = (wb - w_inp % wb) % wb
        x_meas = F.pad(x_meas, [0, pad_w, 0, pad_h], mode='reflect')
        x_gen = F.pad(x_gen, [0, pad_w, 0, pad_h], mode='reflect')

        x_specar = self.SpeCar(x_meas, x_gen)
        x_specar = self.FFN1(x_specar) + x_specar

        x_spacar = self.SpaCar(x_meas, x_gen)
        x_spacar = self.FFN2(x_spacar) + x_spacar

        x_physical = mask * x_spacar[:, :, :h_inp, :w_inp] + (1-mask) * x_specar[:, :, :h_inp, :w_inp]
        x_physical = F.pad(x_physical, [0, pad_w, 0, pad_h], mode='reflect')

        x_physical = self.WSSA(x_physical) + x_physical
        x_physical = self.FFN3(x_physical) + x_physical

        out = x_specar + x_spacar + x_physical

        return out[:, :, :h_inp, :w_inp]
    


class ARB(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.CMB = PreNorm(dim, CMB(dim=dim))
        self.SAB = PreNorm(dim, SAB(dim=dim), norm_type='gn')

    def forward(self, x):

        x = self.CMB(x) + x
        x = self.SAB(x) + x
        return x

class SSRB(nn.Module):
    def __init__(self, dim, window_size=(8, 8), dim_head=28, heads=1):
        super().__init__()

        self.pos = nn.Conv2d(dim, dim, 5, 1, 2, groups=dim)
        self.SARB = ERB(dim, window_size, dim_head, heads)
        self.SRB = ARB(dim)

    def forward(self, x):

        x = self.pos(x) + x
        x = self.SARB(x)
        x = self.SRB(x)

        return x


class SpectralCalibration(nn.Module):
    def __init__(self, 
                 dim, 
                 num_heads, 
                 bias=False
    ):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads

        # QK 从 x_meas 提取，V 从 x_gen 提取
        self.qk = nn.Conv2d(dim, dim * 2, kernel_size=1, bias=bias)
        self.qk_dwconv = nn.Conv2d(dim * 2, dim * 2, kernel_size=3, stride=1, padding=1,
                                   groups=dim * 2, bias=bias)

        self.v = nn.Conv2d(dim, dim, kernel_size=1, bias=bias)
        self.v_dwconv = nn.Conv2d(dim, dim, kernel_size=3, stride=1, padding=1,
                                  groups=dim, bias=bias)

        self.project_out = nn.Conv2d(dim, dim, kernel_size=1, bias=bias)

    def forward(self, x_meas: torch.Tensor, x_gen: torch.Tensor):
        """
        x_meas: (b, c, h, w) -> 提供 Q, K
        x_gen : (b, c, h, w) -> 提供 V
        """
        assert x_meas.shape == x_gen.shape, "x_meas 与 x_gen 形状需一致"
        b, c, h, w = x_meas.shape
        assert c % self.num_heads == 0, "通道数必须可被 num_heads 整除"

        # 生成 Q, K（来自 x_meas）
        qk = self.qk_dwconv(self.qk(x_meas))
        q, k = qk.chunk(2, dim=1)

        # 生成 V（来自 x_gen）
        v = self.v_dwconv(self.v(x_gen))

        # (b, c, h, w) -> (b, head, c_head, h*w)
        q = rearrange(q, 'b (head c) h w -> b head c (h w)', head=self.num_heads)
        k = rearrange(k, 'b (head c) h w -> b head c (h w)', head=self.num_heads)
        v = rearrange(v, 'b (head c) h w -> b head c (h w)', head=self.num_heads)

        # 归一化 Q/K（cosine 相似度风格）
        q = torch.nn.functional.normalize(q, dim=-1)
        k = torch.nn.functional.normalize(k, dim=-1)

        # 注意力 & 加权求和
        attn = q @ k.transpose(-2, -1)                      # (b, head, hw, hw)
        attn = attn.softmax(dim=-1)
        out = attn @ v                                      # (b, head, c_head, hw)

        # 回到 (b, c, h, w)
        out = rearrange(out, 'b head c (h w) -> b (head c) h w',
                head=self.num_heads, h=h, w=w)

        out = self.project_out(out)
        return out


class CMB(nn.Module):
    def __init__(self, dim):
        super().__init__()

        self.to_a = nn.Sequential(
            nn.Conv2d(dim, dim, 1, 1, 0, bias=False),
            nn.Conv2d(dim, dim, 11, 1, 5, groups=dim, bias=False),
        )
        self.to_v = nn.Conv2d(dim, dim, 1, 1, 0, bias=False)
        self.to_out = nn.Conv2d(dim, dim, 1, 1, 0)
        self.apply(self.init_weights)

    def init_weights(self, m):
        if isinstance(m, nn.Conv2d):
            trunc_normal_(m.weight, std=.02)
            if isinstance(m, nn.Conv2d) and m.bias is not None:
                nn.init.constant_(m.bias, 0)

    def cal_attention(self, x):
        a, v = self.to_a(x), self.to_v(x)
        out = self.to_out(a*v)
        return out

    def forward(self, x):
        out = self.cal_attention(x)
        return out


class SAB(nn.Module):
    def __init__(self, dim):
        super().__init__()

        self.dim = dim
        self.conv = nn.Conv2d(dim, dim, 1, 1, 0, bias=False)
        self.Estimator = nn.Sequential(
            nn.Conv2d(dim, 1, 3, 1, 1, bias=False),
            GELU(),
        )
        self.SW = nn.Sequential(
            nn.Conv2d(dim, dim, 3, 1, 1, groups=dim, bias=False),
            nn.Sigmoid(),
        )
        self.out = nn.Conv2d(dim, dim, 1, 1, 0)
        self.apply(self.init_weights)

    def init_weights(self, m):
        if isinstance(m, nn.Conv2d):
            trunc_normal_(m.weight.data, mean=0.0, std=.02)

    def forward(self, f):
        f = self.conv(f)
        out = self.SW(f) * self.Estimator(f).repeat(1, self.dim, 1, 1)
        out = self.out(out)
        return out


class SSRU(nn.Module):
    def __init__(self, in_dim=56, out_dim=28):
        super(SSRU, self).__init__()

        self.down1 = SSRB(dim=28, dim_head=28, heads=1)
        self.downsample1 = nn.Conv2d(28, 56, 4, 2, 1, bias=False)
        self.down2 = SSRB(dim=56, dim_head=28, heads=2)
        self.downsample2 = nn.Conv2d(56, 112, 4, 2, 1, bias=False)
        self.bottleneck = SSRB(dim=112, dim_head=28, heads=4)
        self.upsample2 = nn.ConvTranspose2d(112, 56, 2, 2)
        self.fusion2 = nn.Conv2d(112, 56, 1, 1, 0, bias=False)
        self.up2 = SSRB(dim=56, dim_head=28, heads=2)
        self.upsample1 = nn.ConvTranspose2d(56, 28, 2, 2)
        self.fusion1 = nn.Conv2d(56, 28, 1, 1, 0, bias=False)
        self.up1 = SSRB(dim=28, dim_head=28, heads=1)
        self.out = nn.Conv2d(28, out_dim, 3, 1, 1, bias=False)

    def forward(self, x):

        b, c, h_inp, w_inp = x.shape
        hb, wb = 16, 16
        pad_h = (hb - h_inp % hb) % hb
        pad_w = (wb - w_inp % wb) % wb
        x_in = F.pad(x, [0, pad_w, 0, pad_h], mode='reflect')

        x = x_in
        x1 = self.down1(x)
        x = self.downsample1(x1)
        x2 = self.down2(x)
        x = self.downsample2(x2)
        x = self.bottleneck(x)
        x = self.upsample2(x)
        x = self.fusion2(torch.cat([x, x2], dim=1))
        x = self.up2(x)
        x = self.upsample1(x)
        x = self.fusion1(torch.cat([x, x1], dim=1))
        x = self.up1(x)
        out = self.out(x) + x_in

        return out[:, :, :h_inp, :w_inp]


class SpectralToSRGB:
    def __init__(self, num_channels=28, start_nm=450, end_nm=650, illuminant_name="D65", device='cpu', include_normalization=True):
        """
        初始化 SpectralToSRGB 类，生成滤波器矩阵。
        """
        # 生成滤波器 S_lambda
        self.S_28x3 = self.generate_srgb_filters(num_channels, start_nm, end_nm, illuminant_name, include_normalization)
        self.device = device
        self.S_28x3 = self.S_28x3.to(device=device, dtype=torch.float32)

    def generate_srgb_filters(self, num_channels=28, start_nm=450, end_nm=650, illuminant_name="D65", include_normalization=True):
        """
        生成 [num_channels, 3] 的“等效线性 sRGB”滤波矩阵 S。
        """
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
    def hsi_to_linear_srgb(self, hsi_bchw: torch.Tensor) -> torch.Tensor:
        """
        HSI [B,28,H,W]  ->  线性 sRGB [B,3,H,W]（非负）
        """
        B, C, H, W = hsi_bchw.shape
        assert C == self.S_28x3.shape[0], "HSI 通道数与滤波器不匹配"
        x_flat = hsi_bchw.permute(0, 2, 3, 1).contiguous().view(B, H * W, C)  # [B,HW,28]
        rgb_lin = torch.matmul(x_flat, self.S_28x3)                                 # [B,HW,3]
        rgb_lin = rgb_lin.view(B, H, W, 3).permute(0, 3, 1, 2)                # [B,3,H,W]
        return rgb_lin.clamp_min_(0.0)

    def auto_expose_linear(self, rgb_lin: torch.Tensor, p=99.5, eps=1e-6, use_luma=False):
        """
        rgb_lin: [B,3,H,W] 线性 sRGB
        返回：rgb_lin_exposed, gain  （gain 形状 [B,1,1,1]）
        """
        if use_luma:
            # Rec.709 luma：更稳定，不易偏色
            luma = 0.2126*rgb_lin[:,0:1] + 0.7152*rgb_lin[:,1:2] + 0.0722*rgb_lin[:,2:3]  # [B,1,H,W]
            x = luma
        else:
            # percentile taken over all pixels/channels jointly
            x = rgb_lin

        B = rgb_lin.shape[0]
        q = torch.quantile(x.detach().reshape(B, -1), q=p/100.0, dim=1)  # [B]
        gain = (1.0 / (q + eps)).view(B,1,1,1)
        rgb_lin_exposed = torch.clamp(rgb_lin * gain, max=10.0)
        return rgb_lin_exposed, gain

    def linear_to_srgb(self, rgb_lin: torch.Tensor):
        """
        从线性 RGB 转换到标准 sRGB（带 gamma）
        """
        a, thr = 0.055, 0.0031308
        y = torch.where(rgb_lin <= thr, 12.92*rgb_lin, (1+a)*torch.pow(rgb_lin, 1/2.4) - a)
        return y.clamp_(0.0, 1.0)

    def forward(self, hsi_bchw: torch.Tensor, p=99.5, use_luma=True):
        """
        处理输入的 HSI 图像（[B,28,H,W]），返回标准化的 RGB 图像。
        """
        # HSI -> 线性 sRGB
        rgb_lin = self.hsi_to_linear_srgb(hsi_bchw)

        # 自适应曝光
        rgb_lin_exposed, _ = self.auto_expose_linear(rgb_lin, p=p, use_luma=use_luma)

        # 线性 RGB -> sRGB
        rgb = self.linear_to_srgb(rgb_lin_exposed)

        return rgb

    # 添加 __call__ 方法，使得该类的实例可以像函数一样调用
    def __call__(self, hsi_bchw: torch.Tensor, p=99.5, use_luma=True):
        """
        使得 SpectralToSRGB 类的实例可以像函数一样调用，处理输入的 HSI 图像。
        """
        return self.forward(hsi_bchw, p, use_luma)

class SDCASSI(nn.Module):
    def __init__(self, opt):
        super(SDCASSI, self).__init__()
        self.Ch = opt.bands
        self.s  = opt.stage
        self.size = opt.size

        
        ## The modules for learning the measurement matrix A and A^T
        self.AT = Resblock(28)
        self.A  = Resblock(28)
        self.Phi_update  = Resblock(28)
        netlayer = []
        for i in range(opt.stage):
            netlayer.append(SSRU(in_dim=56))

        self.net_stage = nn.ModuleList(netlayer)

        para_estimator = []
        for i in range(opt.stage):
            para_estimator.append(Para_Estimator())
        self.rhos = nn.ModuleList(para_estimator)

        self.conv  = nn.Conv2d(self.Ch, self.Ch, kernel_size=3, stride=1, padding=1)

        self.delta_0 = Parameter(torch.ones(1), requires_grad=True)
        self.delta_1 = Parameter(torch.ones(1), requires_grad=True)
        self.delta_2 = Parameter(torch.ones(1), requires_grad=True)
        self.delta_3 = Parameter(torch.ones(1), requires_grad=True)
        self.delta_4 = Parameter(torch.ones(1), requires_grad=True)

        self._initialize_weights()
        torch.nn.init.normal_(self.delta_0, mean=0.1, std=0.01)
        torch.nn.init.normal_(self.delta_1, mean=0.1, std=0.01)
        torch.nn.init.normal_(self.delta_2, mean=0.1, std=0.01)
        torch.nn.init.normal_(self.delta_3, mean=0.1, std=0.01)
        torch.nn.init.normal_(self.delta_4, mean=0.1, std=0.01)


        self.diff_refiner = OSEDiff_test(opt)

        self.s2srgb = SpectralToSRGB(num_channels=28, start_nm=450, end_nm=650, device=torch.device("cuda"))

        # self.hsi2rgb = nn.Conv2d(28, 3, 3, 1, 1, bias=False)
        self.rgb2hsi = nn.Sequential(
            nn.Conv2d(3, 28, 1, 1, bias=False),
            GELU(),
            nn.Conv2d(28, 28, 3, 1, 1, bias=False, groups=28),
            GELU(),
            nn.Conv2d(28, 28, 3, 1, 1, bias=False, groups=28),
            GELU(),
            nn.Conv2d(28, 28, 1, 1, bias=False)
        )

        self.prompt = "Reconstruct a clear and sharp RGB image from a degraded spectral measurement with spatial shift and blur, correcting misalignment and restoring fine details."
        self.hsi_refine = Meas_Gen_Fus(self.Ch, window_size=(8, 8), dim_head=28, heads=1)

        self.conv_rgb = nn.Conv2d(6, 3, 3, 1, 1, bias=False)
        self.transform = nn.Conv2d(28*2, 28, 3, 1, 1, bias=False)
                            

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.xavier_normal_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm):
                if m.weight is not None:
                    nn.init.ones_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def recon(self, res1, Xt, i):
        if i == 0 :
            delta = self.delta_0
        elif i == 1:
            delta = self.delta_1
        elif i == 2:
            delta = self.delta_2
        elif i == 3:
            delta = self.delta_3
        elif i == 4:
            delta = self.delta_4
        # elif i == 5:
        #     delta = self.delta_5

        Xt     =   Xt - delta * (res1)
        return Xt

    def y2x(self, y):
        ##  Spilt operator
        sz = y.size()
        if len(sz) == 3:
            y = y.unsqueeze(0)
            bs = 1
        else:
            bs = sz[0]
        sz = y.size()
        x = torch.zeros([bs, 28, sz[2], sz[2]]).cuda()
        for t in range(28):
            temp = y[:, :, :, 0 + 2 * t : sz[2] + 2 * t]
            x[:, t, :, :] = temp.squeeze(1)
        return x

    def x2y(self, x):
        ##  Shift and Sum operator
        sz = x.size()
        if len(sz) == 3:
            x = x.unsqueeze(0).unsqueeze(0)
            bs = 1
        else:
            bs = sz[0]
        sz = x.size()
        y = torch.zeros([bs, 1, sz[2], sz[2]+2*27]).cuda()
        for t in range(28):
            y[:, :, :, 0 + 2 * t : sz[2] + 2 * t] = x[:, t, :, :].unsqueeze(1) + y[:, :, :, 0 + 2 * t : sz[2] + 2 * t]
        return y

    def _compute_pad(self, h, w, multiple=16):
        pad_h = (-h) % multiple
        pad_w = (-w) % multiple
        # F.pad 需要 (left, right, top, bottom)
        pads = (0, pad_w, 0, pad_h)
        return pads, h, w

    def _pad(self, x, pads, mode="reflect"):
        # reflect 模式要求 pad 小于输入边长；若 H/W 很小可改用 "replicate"
        return F.pad(x, pads, mode=mode)

    def _unpad(self, x, H, W):
        return x[..., :H, :W]
    
    def forward(self, y, input_mask, return_diagnostics=False):
        """
        Original return interface unchanged when return_diagnostics=False.
        When True, append one diagnostics dict as the 9th output.
        """
        B, _, _, _ = y.shape
        Phi, PhiPhiT = input_mask
        Xt = self.y2x(y)
        hsi_initial = Xt

        out = []
        f_refine_rgb_list = []
        transfer_hsi = []
        before_f = None
        f_rgb = None
        Res1 = None
        diagnostics = {}

        for i in range(0, self.s):
            AXt = self.x2y(self.A(Xt))
            Res1 = self.AT(self.y2x(AXt - y))
            Zt = self.recon(Res1, Xt, i)
            Zt = self.net_stage[i](Zt)

            if i != 2:
                Xt = Zt
            else:
                # 1. Original HSI reconstruction before RGB/SD/PGSF.
                before_f = Zt
                if return_diagnostics:
                    diagnostics["hsi_pre_sd"] = Zt.detach().clone()
                    diagnostics["hsi_masked_pre_sd"] = (Zt * Phi).detach().clone()

                f = Zt * Phi
                pads, H0, W0 = self._compute_pad(
                    f.shape[-2], f.shape[-1], multiple=16
                )
                f_pad = self._pad(f, pads, mode="reflect")

                # 2. RGB input to diffusion.
                f_rgb_pad = self.s2srgb(f_pad).clamp(0.0, 1.0)
                f_rgb = self._unpad(f_rgb_pad, H0, W0)
                if return_diagnostics:
                    diagnostics["rgb_pre_sd"] = f_rgb.detach().clone()
                    # Uses the *same* rgb2hsi parameters as after SD.
                    diagnostics["hsi_rgb_roundtrip"] = (
                        self.rgb2hsi(f_rgb).detach().clone()
                    )

                lq = f_rgb_pad * 2 - 1
                out_img = self.diff_refiner(
                    lq.detach(), prompt=[self.prompt] * B
                )
                f_refine_rgb_lpips = out_img.clamp(-1, 1)
                f_refine_rgb_pad = f_refine_rgb_lpips * 0.5 + 0.5
                f_refine_rgb = self._unpad(f_refine_rgb_pad, H0, W0)
                f_refine_rgb_lpips = self._unpad(
                    f_refine_rgb_lpips, H0, W0
                )

                # 3. RGB -> HSI after diffusion, then PGSF fusion.
                f_r = self.rgb2hsi(f_refine_rgb)
                if return_diagnostics:
                    diagnostics["rgb_post_sd"] = f_refine_rgb.detach().clone()
                    diagnostics["hsi_post_sd"] = f_r.detach().clone()

                f = self.hsi_refine(Zt, f_r, Phi)
                if return_diagnostics:
                    diagnostics["hsi_post_pgsf"] = f.detach().clone()
                    # Full-HSI-derived RGB for PGSF output, NOT the masked RGB domain.
                    diagnostics["rgb_post_pgsf"] = self.s2srgb(f).detach().clone()
                f_refine_rgb_list.append(f_refine_rgb)
                transfer_hsi.append(f_r)
                Zt = f
                Xt = Zt

            out.append(Xt)

        original_outputs = (
            out, hsi_initial, Res1, Res1, before_f,
            transfer_hsi, f_rgb, f_refine_rgb_list,
        )
        if not return_diagnostics:
            return original_outputs

        diagnostics["hsi_final"] = Xt.detach().clone()
        diagnostics["rgb_final"] = self.s2srgb(Xt).detach().clone()
        diagnostics["stage_outputs"] = [t.detach().clone() for t in out]
        diagnostics["mask"] = Phi.detach().clone()
        return (*original_outputs, diagnostics)


if __name__ == "__main__":
    import os
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from thop import profile  # pip install thop

    # CUDA 设置
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = "2"

    # 模拟超参数类 opt
    class DummyOpt:
        def __init__(self):
            self.stage = 5         # 网络迭代次数
            self.bands = 28        # 波段数
            self.size = 256        # 输入图像宽度/高度

    opt = DummyOpt()
    model = SDCASSI(opt).cuda()
    model.eval()

    # 构造输入数据
    B, C, H, W = 1, 1, opt.size, opt.size

    # 模拟观测图像 g ∈ [B, 1, H, W']
    g = torch.rand(B, 1, H, 310).cuda()

    # 模拟 mask: Phi ∈ [B, bands, H, W]，PhiPhiT ∈ [B, 1, H, W']
    # W' = W + (c-1)*pad 256+(28-1)*2 = 310
    Phi = torch.rand(B, opt.bands, H, W).cuda()
    GT = torch.rand(B, opt.bands, H, W).cuda()
    PhiPhiT = torch.rand(B, 1, H, 310).cuda()
    input_mask = (Phi, PhiPhiT)

    with torch.no_grad():
        out_list = model(g, GT, "on", input_mask)

    # 输出每一阶段的结果 shape
    # for i, f in enumerate(out_list):
    #     print(f"Stage {i+1} output shape:", f.shape)

    # 估计计算量与参数量（只统计 forward）
    macs, params = profile(model, inputs=(g, GT, "on", input_mask))
    print(f"\nTotal MACs: {macs / 1e9:.2f} G, Params: {params / 1e6:.2f} M")

    # Total MACs: 53.52 G, Params: 3.01 M