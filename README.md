# RealCASSI (AAAI27 Oral)

**RealCASSI: Bridging the Simulation-to-Real Gap in Spectral Snapshot Compressive Imaging with Physics-Guided One-Step Diffusion**

[![arXiv](https://img.shields.io/badge/arXiv-2612.06717-B31B1B)](https://arxiv.org/abs/2612.06717)
[![AAAI](https://img.shields.io/badge/AAAI-2027-6A5ACD)](#-news)
[![Project Page](https://img.shields.io/badge/Project-Page-blue)](https://superiorleo.github.io/RealCASSI/)
[![License](https://img.shields.io/badge/License-Apache%202.0-blue)](LICENCE)

Yihong Leng<sup>1,2</sup>, Siming Zheng<sup>2</sup>, Jinwei Chen<sup>2</sup>, Bo Li<sup>2</sup>,
Jiaojiao Li<sup>1</sup>, Peng-Tao Jiang<sup>2</sup>

<sup>1</sup> Xidian University, Xi'an, China &nbsp;&nbsp;
<sup>2</sup> vivo BlueImage Lab, vivo Mobile Communication Co., Ltd.

> Official code and benchmark for **RealCASSI** (AAAI 2027) — a physics-guided one-step
> diffusion framework for real-world spectral snapshot compressive imaging (CASSI).

<div align="center">
  <a href="https://superiorleo.github.io/RealCASSI/#comparisons">
    <img src="assets/real_comparison.webp" alt="Real-world comparison: baseline (left) vs. RealCASSI (right) on five real scenes, animated slider" width="100%">
  </a>
  <p align="left"><em><b>Real-world comparisons</b> — the five scenes sit side by side, their handles sweeping together between the baseline (left) and <b>RealCASSI</b> (right). Scenes 1–5 are paired with TSA-Net, SSR, DAUHST, PADUT and PSR-SCI, respectively. All reconstructed HSIs are reprojected to sRGB with a unified pipeline; no full-scene ground-truth HSI exists for real captures, so the comparison is perceptual. RealCASSI produces markedly cleaner structures, more faithful colors and far fewer color-cast artifacts. <b>Click the animation</b> (or visit the <a href="https://superiorleo.github.io/RealCASSI/#comparisons">project page</a>) for the interactive, draggable version.</em></p>
</div>

---

## 📢 News

- **2027.01** — Cloud-disk links are released. 
- **2026.12** — 🎉 **RealCASSI is accepted to AAAI 2027(Oral).**
- **2026.12** — The paper is on arXiv: [arXiv:2612.06717](https://arxiv.org/abs/2612.06717);
  project page: <https://superiorleo.github.io/RealCASSI/>.
- **2026.12** — Release of the training/testing code, the released checkpoint
  `checkpoints/realcassi.pkl`, the 10-scene **RealCASSI-Benchmark** test set, and the
  simulated / real reconstruction results. Cloud-disk links are being finalised.

---

## 📖 Abstract

Enhancing reconstruction performance on real data is essential for driving the practical
deployment of CASSI in real-world scenes. Existing methods are mainly developed and
evaluated under compression-only simulation protocols with limited noise modeling,
leaving key imaging-induced degradations in real systems insufficiently considered, which
results in a substantial simulation-to-real performance gap. To narrow this gap, we first
develop a real-world degradation pipeline that jointly models both compression- and
imaging-induced degradations. Building upon this, we introduce **RealCASSI**, a
physics-guided generative unfolding framework that formulates measurement prior and
physics structural prior within a learnable optimization. In detail, the physics structural
prior is derived from a one-step Stable Diffusion model to endow RealCASSI with delicate
and realistic structures. Furthermore, we design a **Physics-Guided Structural Fusion
(PGSF)** module that leverages the physical coded mask to adaptively fuse diffusion-based
structural details and spectral correlations. In addition, an **Unfolding-aware Perceptual
Optimization (UPO)** strategy is introduced to progressively enhance each unfolding stage.
Finally, we construct **RealCASSI-Benchmark** based on this pipeline to enable controlled
evaluation under realistic CASSI degradations. Extensive indoor and outdoor experiments in
both the spatial and spectral domains demonstrate that RealCASSI achieves high-fidelity
reconstruction on real measurements, while RealCASSI-Benchmark provides a reliable
evaluation protocol and reproducible baselines for future real-world CASSI research.

---

## 🗂 Repository Structure

```
RealCASSI/
├── train.py                        # training
├── Test_Benchmark.py               # RealCASSI-Benchmark evaluation (paper metrics)
├── Test_KAIST_metric.py            # quick KAIST degraded test
├── Test_Real.py                    # real-captured data inference
├── Dataset_Deg.py / Dataset_Deg2.py # degradation pipeline + datasets
├── Utils.py                        # shift / IO / metric helpers
├── architecture/
│   ├── SDCASSI.py                  # RealCASSI unfolding network (training)
│   ├── SDCASSI_vis.py              # + intermediate visualisation
│   ├── SDCASSI_vis_SD_pro_diagnostics.py
│   └── osediff.py                  # one-step diffusion prior
├── models/                         # modified diffusers VAE / UNet
├── my_utils/                       # tiled VAE inference hooks
├── data/                           # benchmark + real data (cloud disk)
├── checkpoints/                    # released weights (cloud disk)
├── results/                        # paper metrics, RGB figures, HSIs
├── assets/                         # real-world comparison animation (WebP)
├── docs/                           # installation / data / usage / results
├── scripts/                        # train / test / release helpers
├── requirements.txt
├── CITATION.cff
├── .gitignore / .gitattributes
├── LICENCE
└── README.md
```

---

## ⚡ Quick Start

```bash
# 1) environment
conda create -n realcassi python=3.10 -y && conda activate realcassi
pip install -r requirements.txt

# 2) Stable Diffusion 2.1-base (required by both training and inference)
huggingface-cli download stabilityai/stable-diffusion-2-1-base \
    --local-dir pretrained/stable-diffusion-2-1-base --local-dir-use-symlinks False

# 3) put the released weights / benchmark / data into place (see Downloads below)

# 4) evaluate on RealCASSI-Benchmark
CUDA_VISIBLE_DEVICES=0 python Test_Benchmark.py --gpu 0 \
    --pretrained_model_name_or_path ./pretrained/stable-diffusion-2-1-base/ \
    --osediff_path ./checkpoints/realcassi.pkl \
    --result_name paper_degraded
```

Details: [Installation](docs/INSTALL.md) · [Data](docs/DATA.md) · [Training & Evaluation](docs/USAGE.md)

---

## 📦 Downloads

Large files are distributed through the cloud disk. Place them at the paths shown so the
scripts work out of the box.

| Resource | Content | Size | Link |
|---|---|---|---|
| **RealCASSI-Benchmark** | Fixed 10-scene benchmark: GT + mask + `meas/` + `label_deg/` + `benchmark.json` | ~530 MB | [RealCASSI](https://pan.baidu.com/s/18GyLqAWKTxOW7DcA5OrN5g) 提取码: 0108 |
| **RealCASSI weights** | `realcassi.pkl` (final model, epoch 202) | ~90 MB | [pkl](https://pan.baidu.com/s/1ukQ84YX6-IycUlk0Jijdww) 提取码: 0108|
| **Results** | Simulated reconstruction HSIs (`.mat`, key `res`) and comparison figures of ours  | ~6.6 GB | [RealCASSI](https://pan.baidu.com/s/17tCxry7K_x5VftOgsZ1AfQ) 提取码: 0108|
| **Results** | Real reconstruction HSIs (`.mat`, key `res`) and comparison figures of ours  | ~6.6 GB | [REAL](https://pan.baidu.com/s/1D-IVTszzlmDp-NAUKDiV8g) 提取码: 0108|


**Only our own weights are released.** External dependencies (not included):

| Name | Purpose | How to get |
|---|---|---|
| Stable Diffusion 2.1-base | SD prior / VAE / UNet (required) | [stabilityai/stable-diffusion-2-1-base](https://huggingface.co/stabilityai/stable-diffusion-2-1-base) |
| TSA-Net | baseline | [mengziyi64/TSA-Net](https://github.com/mengziyi64/TSA-Net) |
| MST / CST / DAUHST / MST++ / HDNet | baselines | [caiyuanhao1998/MST](https://github.com/caiyuanhao1998/MST) |
| PADUT / RDLUF / DPU / SSR / DGSMP / GAP-Net / LADE-DUN / PSR-SCI | baselines | official repos, see [docs/RESULTS.md](docs/RESULTS.md) |

---

## 📊 RealCASSI-Benchmark

Average results on the 10 testing scenes (PSNR / SSIM: higher is better, SAM: lower is
better). Method names link to the official code repositories.

| Method | Venue | Category | PSNR↑ | SSIM↑ | SAM↓ | Sim. Mat | Sim. RGB | Real Mat | Real RGB |
|---|---|---|---|---|---|---|---|---|---|
| [TSA-Net](https://github.com/mengziyi64/TSA-Net) | ECCV 2020 | End-to-End | 26.971 | 0.791 | 12.580 | `Coming soon` | `Coming soon` | `Coming soon` | `Coming soon` |
| [CST](https://github.com/caiyuanhao1998/MST) | ECCV 2022 | End-to-End | 30.640 | 0.881 | 11.899 | `Coming soon` | `Coming soon` | `Coming soon` | `Coming soon` |
| [DAUHST](https://github.com/caiyuanhao1998/MST) | NeurIPS 2022 | Deep Unfolding | 30.682 | 0.886 | 8.906 | `Coming soon` | `Coming soon` | `Coming soon` | `Coming soon` |
| [PADUT](https://github.com/MyuLi/PADUT) | ICCV 2023 | Deep Unfolding | 30.525 | 0.881 | 9.115 | `Coming soon` | `Coming soon` | `Coming soon` | `Coming soon` |
| [RDLUF](https://github.com/ShawnDong98/RDLUF_MixS2) | CVPR 2023 | Deep Unfolding | 30.498 | 0.884 | 9.312 | `Coming soon` | `Coming soon` | `Coming soon` | `Coming soon` |
| [DPU](https://github.com/ZhangJC-2k/DPU) | CVPR 2024 | Deep Unfolding | 30.335 | 0.880 | 8.448 | `Coming soon` | `Coming soon` | `Coming soon` | `Coming soon` |
| [SSR](https://github.com/ZhangJC-2k/SSR) | CVPR 2024 | Deep Unfolding | 30.743 | 0.887 | 9.030 | `Coming soon` | `Coming soon` | `Coming soon` | `Coming soon` |
| [LADE-DUN](https://github.com/Zongliang-Wu/LADE-DUN) | ECCV 2024 | Diffusion | 30.659 | 0.884 | 9.073 | `Coming soon` | `Coming soon` | `Coming soon` | `Coming soon` |
| [PSR-SCI](https://github.com/SMARK2022/PSR-SCI) | ICLR 2025 | Diffusion | 30.868 | 0.871 | 14.444 | `Coming soon` | `Coming soon` | `Coming soon` | `Coming soon` |
| **RealCASSI (Ours)** | **—** | **Diffusion** | **31.371** | **0.897** | **7.835** | `Coming soon` | [figures](results/paper_degraded/Final) | `Coming soon` | [figures](results/real/Final) |

- **Sim.** = RealCASSI-Benchmark (simulated, imaging-degraded measurements);
  **Real** = real-captured scenes (5 scenes, see [docs/DATA.md](docs/DATA.md)).
- **Mat** = reconstructed HSI cube (`.mat`), **RGB** = rendered figures.
- Baselines' simulated and real-scene results are being uploaded to the cloud disk; the
  links replace the `Coming soon` placeholders once the upload is ready.

---

## 📚 Documentation

| Document | Content |
|---|---|
| [docs/INSTALL.md](docs/INSTALL.md) | environment, Stable Diffusion weights, directory layout, GPU selection |
| [docs/DATA.md](docs/DATA.md) | data layout, RealCASSI-Benchmark definition, degradation parameters, training data |
| [docs/USAGE.md](docs/USAGE.md) | training, the three evaluation modes, outputs, metric definition, self-check |
| [docs/RESULTS.md](docs/RESULTS.md) | released artifacts, evaluation protocol, baselines (papers + repos), reproduction |

---

## 📝 Citation

If you find this work useful, please cite:

```bibtex
@misc{leng2026realcassibridgingsimulationtorealgap,
      title={RealCASSI: Bridging the Simulation-to-Real Gap in Spectral Snapshot Compressive Imaging with Physics-Guided One-Step Diffusion},
      author={Yihong Leng and Siming Zheng and Jinwei Chen and Bo Li and Jiaojiao Li and Peng-Tao Jiang},
      year={2026},
      eprint={2612.06717},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2612.06717},
}
```

> The paper is accepted to **AAAI 2027**; the proceedings citation will be added here once
> it is available.

---

## 🙏 Acknowledgements

This project builds on the following excellent open-source works. We sincerely thank the
authors for releasing their code, models and data.

- **OSEDiff** — *One-Step Effective Diffusion Network for Real-World Image
  Super-Resolution* (NeurIPS 2024). Our one-step diffusion prior and the tiled
  VAE/UNet inference are adapted from [cswry/OSEDiff](https://github.com/cswry/OSEDiff).
- **MST** — *Mask-guided Spectral-wise Transformer for Efficient Hyperspectral Image
  Reconstruction* (CVPR 2022). Our CASSI data pipeline follows the
  [MST toolbox](https://github.com/caiyuanhao1998/MST), which also hosts the code of MST,
  CST, DAUHST, MST++ and HDNet.
- **TSA-Net** — *End-to-End Low Cost Compressive Spectral Imaging with Spatial-Spectral
  Self-Attention* (ECCV 2020): [mengziyi64/TSA-Net](https://github.com/mengziyi64/TSA-Net).
- Other compared baselines — [PADUT](https://github.com/MyuLi/PADUT),
  [RDLUF](https://github.com/ShawnDong98/RDLUF_MixS2),
  [DPU](https://github.com/ZhangJC-2k/DPU), [SSR](https://github.com/ZhangJC-2k/SSR),
  [DGSMP](https://github.com/TaoHuang95/DGSMP),
  [GAP-Net](https://github.com/mengziyi64/GAP-net),
  [LADE-DUN](https://github.com/Zongliang-Wu/LADE-DUN),
  [PSR-SCI](https://github.com/SMARK2022/PSR-SCI).
- **Stable Diffusion 2.1-base** — [stabilityai/stable-diffusion-2-1-base](https://huggingface.co/stabilityai/stable-diffusion-2-1-base);
  implemented with [huggingface/diffusers](https://github.com/huggingface/diffusers).
- **Tiled VAE inference** — [Kahsolt/stable-diffusion-webui-vae-tile-infer](https://github.com/Kahsolt/stable-diffusion-webui-vae-tile-infer).
- **Datasets** — [CAVE](https://cave.cs.columbia.edu/) and
  [KAIST](https://github.com/KAIST-VICLAB/TSA-Net).

---

## 📄 License

This project is released under the **Apache 2.0** license. See [LICENCE](LICENCE) for details.
