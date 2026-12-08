# results/

Paper results of the released checkpoint `realcassi.pkl` (epoch 202).

Metrics follow the protocol used in this repository: PSNR = full-cube MSE,
SSIM = mean of per-band 2D SSIM, SAM = pixel-wise spectral angle.

## paper_degraded/ (KAIST, degraded)

Produced by `Test_Benchmark.py` on the **fixed precomputed inputs**
(`data/KAIST_512_Test/meas/` + `label_deg/`, PSF sigma = 1.0 + noise 0.03):

| Setting | PSNR (dB) | SSIM | SAM (deg) |
|---|---|---|---|
| RealCASSI-Benchmark (fixed inputs) | 31.3864 | 0.8983 | 7.4582 |

Metrics are computed against `label_deg` (the PSF-blurred GT). 

Contents:

```
paper_degraded/
├── metrics_all_pkl.txt            # per-checkpoint summary (paper protocol)
├── metrics_per_scene.txt          # per-scene PSNR/SSIM/SAM
├── failed_checkpoints.txt
├── Final/{0..9}.png               # final RGB of the 10 scenes
├── Real/output.mat                # (10,512,512,28), key='res'
```

`Real/output.mat` is distributed through the cloud disk; the compact metric files and
the RGB figures are kept in the repository.

## real/ (real-captured data, 5 scenes)

```
real/
├── Final/{0..4}.png               # final RGB
└── Real/output.mat                # (5,660,660,28), key='res'
```

## Regenerating

```bash
# paper degraded results (metrics + figures + mat)
bash scripts/run_paper_eval.sh

# real-captured results
bash scripts/run_test_real.sh
```
