import os
import argparse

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
from torch.autograd import Variable
from PIL import Image

from architecture.SDCASSI_vis import SDCASSI

# 仓库根目录：所有默认路径都相对于本文件
REPO_ROOT = os.path.dirname(os.path.abspath(__file__))

# HSI -> sRGB 相关常量
START_NM = 450
END_NM = 650
ILLUMINANT = "D65"


# ------------------------------
# 参数：只保留推理真正用到的项
# ------------------------------
def build_parser():
    parser = argparse.ArgumentParser(description="Real CASSI inference (mat + RGB only)")

    # 数据 / 掩膜
    parser.add_argument('--data_path', default=os.path.join(REPO_ROOT, 'data/TSA_real/Measurements/'), type=str)
    parser.add_argument('--mask_path', default=os.path.join(REPO_ROOT, 'data/TSA_real/mask_3d_shift.mat'), type=str)
    parser.add_argument("--size", default=660, type=int)
    parser.add_argument("--stage", default=5, type=int)
    parser.add_argument("--bands", default=28, type=int)
    parser.add_argument("--scene_num", default=5, type=int, help="真实场景数量（scene1..scene5）")
    parser.add_argument("--seed", default=42, type=int)
    parser.add_argument("--save_dir", default=os.path.join(REPO_ROOT, 'results/real2'), type=str, help="结果保存目录")

    # SD / OSEDiff 推理所需参数（OSEDiff_test 会读取这些字段）
    parser.add_argument("--pretrained_model_name_or_path", type=str,
                        default='/home/data/lyh/vivo_code/code_waifa/sd2.1/')
    parser.add_argument("--mixed_precision", type=str, choices=['fp16', 'fp32'], default="fp32")
    parser.add_argument("--vae_decoder_tiled_size", type=int, default=384)
    parser.add_argument("--vae_encoder_tiled_size", type=int, default=768)
    parser.add_argument("--latent_tiled_size", type=int, default=64)
    parser.add_argument("--latent_tiled_overlap", type=int, default=16)

    # 模型权重（单个 checkpoint 推理）
    parser.add_argument("--osediff_path", type=str,
                        default=os.path.join(REPO_ROOT, 'checkpoints/realcassi.pkl'))
    parser.add_argument("--gpu", type=str, default="0", help="CUDA_VISIBLE_DEVICES 设置，如 '0' 或 '0,1'")

    return parser


# ------------------------------
# HSI -> sRGB 工具（与原脚本一致）
# ------------------------------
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
        luma = 0.2126 * rgb_lin[:, 0:1] + 0.7152 * rgb_lin[:, 1:2] + 0.0722 * rgb_lin[:, 2:3]
        x = luma
    else:
        x = rgb_lin
    B = rgb_lin.shape[0]
    q = torch.quantile(x.detach().reshape(B, -1), q=p / 100.0, dim=1)
    gain = (1.0 / (q + eps)).view(B, 1, 1, 1)
    rgb_lin_exposed = torch.clamp(rgb_lin * gain, max=10.0)
    return rgb_lin_exposed, gain


def linear_to_srgb(rgb_lin: torch.Tensor):
    a, thr = 0.055, 0.0031308
    y = torch.where(rgb_lin <= thr, 12.92 * rgb_lin,
                    (1 + a) * torch.pow(rgb_lin, 1 / 2.4) - a)
    return y.clamp_(0.0, 1.0)


@torch.no_grad()
def save_rgb_image(rgb_bchw: torch.Tensor, save_path: str):
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    rgb_np = rgb_bchw[0].detach().cpu().numpy()
    img = np.moveaxis(rgb_np, 0, -1)
    img = np.rot90(img, 2)  # 与原脚本一致：旋转 180° 输出
    img_u8 = (img * 255.0 + 0.5).clip(0, 255).astype(np.uint8)
    Image.fromarray(img_u8).save(save_path)


# ------------------------------
# 数据与掩膜
# ------------------------------
def prepare_data(path, file_num, height=660):
    HR_HSI = np.zeros(((height, 714, file_num)))
    for idx in range(file_num):
        path1 = os.path.join(path) + 'scene' + str(idx + 1) + '.mat'
        data = sio.loadmat(path1)
        HR_HSI[:, :, idx] = data['meas_real'][:height, :]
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
    mask_3d_shift = mask_3d_shift[:, :, :660]
    mask_3d_shift_s = torch.FloatTensor(mask_3d_shift_s.copy())
    mask_3d_shift_s = mask_3d_shift_s.unsqueeze(0)
    return mask_3d_shift.unsqueeze(0), mask_3d_shift_s.unsqueeze(0)


# ------------------------------
# 主流程
# ------------------------------
def main():
    parser = build_parser()
    opt = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 随机种子（与原脚本一致；VAE latent 是采样的，设种子可复现）
    print("Random Seed: ", opt.seed)
    torch.manual_seed(opt.seed)
    torch.cuda.manual_seed(opt.seed)
    np.random.seed(opt.seed)
    print(opt)

    # ===== 数据与掩膜 =====
    HR_HSI = prepare_data(opt.data_path, opt.scene_num, height=opt.size)
    mask_3d_shift, mask_3d_shift_s = load_mask(opt.mask_path)
    mask_a = mask_3d_shift.to(device)
    mask_b = mask_3d_shift_s.to(device)

    # sRGB 滤波器（放到 GPU）
    S_filters = generate_srgb_filters(
        num_channels=opt.bands,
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

    model = SDCASSI(opt).cuda()
    ckpt = torch.load(ckpt_path, map_location='cuda')
    model.load_state_dict(ckpt['model_dpu'], strict=False)
    model.eval()

    # 只保留两个输出目录：Real（.mat）/ Final（RGB）
    save_root = opt.save_dir
    real_path = os.path.join(save_root, 'Real')
    rgb_path = os.path.join(save_root, 'Final')
    os.makedirs(real_path, exist_ok=True)
    os.makedirs(rgb_path, exist_ok=True)

    res_list = []

    with torch.no_grad():
        for j in range(opt.scene_num):
            meas = HR_HSI[:, :, j]
            exposure = 0.4 if j in (1, 3) else 0.6
            meas = meas / meas.max() * exposure

            print(f"[scene {j}] exposure={exposure:.1f} "
                  f"max={np.max(meas):.6f} min={np.min(meas):.6f} mean={np.mean(meas):.6f}")

            inp = torch.FloatTensor(meas).unsqueeze(0).unsqueeze(0)  # [1,1,H,W]
            inp = Variable(inp).to(device)

            # 模型返回 8 项，这里只用最终 stage 的 HSI（out）
            out, *_ = model(inp, input_mask=(mask_a, mask_b))

            # 最终 stage 的重建 HSI
            hsi_final = out[opt.stage - 1].clamp(min=0.0)   # 用于生成 RGB
            result = hsi_final.clamp(0.0, 1.0)              # 用于保存 .mat（与原脚本一致）

            # HSI -> sRGB，并保存对应的 RGB 图
            rgb_lin = hsi_to_linear_srgb(hsi_final, S_filters)
            rgb_lin, _ = auto_expose_linear(rgb_lin, p=99.5, use_luma=False)
            save_rgb_image(linear_to_srgb(rgb_lin), os.path.join(rgb_path, f'{j}.png'))

            # 收集数组（B,H,W,28）
            res_list.append(result.detach().cpu().permute(0, 2, 3, 1).numpy())

    # 保存 .mat（重建 HSI）
    if res_list:
        res_np = np.concatenate(res_list, axis=0)
        mat_path = os.path.join(real_path, 'output.mat')
        sio.savemat(mat_path, {'res': res_np}, do_compression=True)
        print(f"[Saved] {mat_path}  shape={res_np.shape}")

    print(f"\n[Done] Outputs: {save_root}")


if __name__ == "__main__":
    main()
