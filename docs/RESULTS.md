# Results

## 1. Released artifacts

| Artifact | Where | Notes |
|---|---|---|
| `checkpoints/realcassi.pkl` | cloud disk | final model (epoch 202), ~90 MB |
| `data/KAIST_512_Test/` | cloud disk | RealCASSI-Benchmark (10 scenes), ~530 MB |
| `results/paper_degraded/` | repo + cloud disk | metrics and RGB figures in the repo, `Real/output.mat` (10,512,512,28) on the cloud disk |
| `results/real/` | repo + cloud disk | `Final/*.png` in the repo, `Real/output.mat` (5,660,660,28) on the cloud disk |
| Baseline simulated / real-scene results | cloud disk | `baseline_results/{benchmark,real}/<method>/{<method>.mat, rgb/*.png}` |

## 2. RealCASSI-Benchmark (10 scenes)

Evaluate the released checkpoint on the fixed benchmark inputs:

```bash
bash scripts/run_paper_eval.sh
```

`Test_Benchmark.py` writes `metrics_all_pkl.txt`, `metrics_per_scene.txt` and the RGB
figures to `results/paper_degraded/`. Metrics are computed against `label_deg` (the
PSF-blurred GT), consistent with the training target. The numbers reported in the paper
are summarised in the main README table.

## 3. Real-captured scenes

Five real measurements (`data/TSA_real/`, 660x660, 28 bands). Exposure is `0.4` for
`scene 1` and `scene 3`, and `0.6` for the others. The reconstructed HSIs
(`results/real/Real/output.mat`) are released through the cloud disk; the RGB
visualisations are in [`results/real/Final`](../results/real/Final).

![Real-world comparisons: baseline (left) vs. RealCASSI (right)](../assets/real_comparison.png)

*Left of the handle: compared baseline, right: RealCASSI — scenes 1–5 are paired with
TSA-Net, SSR, DAUHST, PADUT and PSR-SCI, respectively. The animated slider version is in
the main README; the interactive, draggable sliders are on the
[project page](https://superiorleo.github.io/RealCASSI/#comparisons).*

## 4. Baselines

All numbers in the main table are re-evaluated on the same fixed RealCASSI-Benchmark
inputs. Method names link to the official code repositories.

| Method | Paper | Repo | Venue |
|---|---|---|---|
| TSA-Net | [Springer](https://link.springer.com/chapter/10.1007/978-3-030-58592-1_12) | [mengziyi64/TSA-Net](https://github.com/mengziyi64/TSA-Net) | ECCV 2020 |
| MST | [arXiv 2111.07910](https://arxiv.org/abs/2111.07910) | [caiyuanhao1998/MST](https://github.com/caiyuanhao1998/MST) | CVPR 2022 |
| CST | [arXiv 2203.04845](https://arxiv.org/abs/2203.04845) | [caiyuanhao1998/MST](https://github.com/caiyuanhao1998/MST) | ECCV 2022 |
| DAUHST | [arXiv 2205.10102](https://arxiv.org/abs/2205.10102) | [caiyuanhao1998/MST](https://github.com/caiyuanhao1998/MST) | NeurIPS 2022 |
| HDNet | [arXiv 2203.02149](https://arxiv.org/abs/2203.02149) | [caiyuanhao1998/MST](https://github.com/caiyuanhao1998/MST) | CVPR 2022 |
| MST++ | [arXiv 2204.07908](https://arxiv.org/abs/2204.07908) | [caiyuanhao1998/MST](https://github.com/caiyuanhao1998/MST) | CVPRW 2022 |
| PADUT | [arXiv 2308.10820](https://arxiv.org/abs/2308.10820) | [MyuLi/PADUT](https://github.com/MyuLi/PADUT) | ICCV 2023 |
| RDLUF | [arXiv 2211.06891](https://arxiv.org/abs/2211.06891) | [ShawnDong98/RDLUF_MixS2](https://github.com/ShawnDong98/RDLUF_MixS2) | CVPR 2023 |
| DPU | CVPR 2024 | [ZhangJC-2k/DPU](https://github.com/ZhangJC-2k/DPU) | CVPR 2024 |
| SSR | CVPR 2024 | [ZhangJC-2k/SSR](https://github.com/ZhangJC-2k/SSR) | CVPR 2024 |
| DGSMP | [arXiv 2103.07152](https://arxiv.org/abs/2103.07152) | [TaoHuang95/DGSMP](https://github.com/TaoHuang95/DGSMP) | CVPR 2021 |
| GAP-Net | [arXiv 2012.08364](https://arxiv.org/abs/2012.08364) | [mengziyi64/GAP-net](https://github.com/mengziyi64/GAP-net) | arXiv 2020 / IJCV 2023 |
| LADE-DUN | [arXiv 2311.14280](https://arxiv.org/abs/2311.14280) | [Zongliang-Wu/LADE-DUN](https://github.com/Zongliang-Wu/LADE-DUN) | ECCV 2024 |
| PSR-SCI | [OpenReview](https://openreview.net/pdf?id=Q150eWkQ4I) | [SMARK2022/PSR-SCI](https://github.com/SMARK2022/PSR-SCI) | ICLR 2025 |

## 5. Reproducing

```bash
# RealCASSI-Benchmark (fixed inputs, paper protocol)
bash scripts/run_paper_eval.sh

# quick KAIST degraded test
bash scripts/run_test_kaist.sh

# real-captured data
bash scripts/run_test_real.sh

# rebuild a fixed benchmark set from scratch (alternative seeds)
python scripts/generate_benchmark.py --gpu 0
```

See [USAGE.md](USAGE.md) for all flags and output files.
