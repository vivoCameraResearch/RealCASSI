# Training and Evaluation

All commands are run from the repository root and assume
`pretrained/stable-diffusion-2-1-base/` and `checkpoints/realcassi.pkl` are in place
(see [INSTALL](INSTALL.md) and [DATA](DATA.md)).

## 1. Training

```bash
CUDA_VISIBLE_DEVICES=0 python train.py \
    --cave_data_path ./data/CAVE_512_28/ \
    --kaist_data_path ./data/KAIST_CVPR2021/ \
    --mask_path ./data/mask.mat \
    --pretrained_model_name_or_path ./pretrained/stable-diffusion-2-1-base/ \
    --save_dir ./Results/Conventional_ours/ours/ \
    --epochs 300 --batch_size 2 --lr 4e-4 --diff_lr 5e-5
```

or simply `bash scripts/run_train.sh`.

Each epoch writes `model_all_{epoch:03d}_{trainPSNR:.4f}.pkl` and `train_log.txt` into
`--save_dir`; TensorBoard scalars go to `<save_dir>/runs/`.

### Key options

| Flag | Default | Meaning |
|---|---|---|
| `--stage` | `5` | number of unfolding stages |
| `--size` | `256` | training patch size |
| `--bands` | `28` | spectral bands |
| `--len_shift` | `2` | inter-band shift (px) |
| `--lr` | `4e-4` | learning rate of the unfolding network |
| `--diff_lr` | `5e-5` | learning rate of the diffusion prior |
| `--enable_psf` | `1` | enable per-band Gaussian PSF blur |
| `--psf_sigma_min` / `--psf_sigma_max` | `0.2` / `1.5` | PSF sigma sampling range |
| `--gauss_noise_std_min` / `--gauss_noise_std_max` | `0.0` / `0.05` | read-noise range |
| `--warmup_epochs` | `0` | clean-data warm-up epochs before degradation starts |
| `--resume_ckpt_path` | `""` | resume from a checkpoint, e.g. `checkpoints/realcassi.pkl` |

## 2. Evaluation

All evaluation scripts use `checkpoints/realcassi.pkl` by default.

### 2.1 RealCASSI-Benchmark (recommended)

```bash
CUDA_VISIBLE_DEVICES=0 python Test_Benchmark.py --gpu 0 \
    --pretrained_model_name_or_path ./pretrained/stable-diffusion-2-1-base/ \
    --osediff_path ./checkpoints/realcassi.pkl \
    --result_name paper_degraded
```

or `bash scripts/run_paper_eval.sh`. By default it loads the **fixed precomputed
inputs** (`meas/` + `label_deg/`); add `--force_online` to regenerate measurements with
the online random pipeline.

Outputs to `results/paper_degraded/`:

- `metrics_all_pkl.txt` — per-checkpoint summary
- `metrics_per_scene.txt` — per-scene PSNR / SSIM / SAM
- `diagnostics/<ckpt>/*.csv` — diagnostic statistics
- `Final/{0..9}.png` — RGB visualisations
- `Real/output.mat` — `(10,512,512,28)`, key `res`

### 2.2 Quick KAIST degraded test (optional)

```bash
CUDA_VISIBLE_DEVICES=0 python Test_KAIST_metric.py --gpu 0 \
    --pretrained_model_name_or_path ./pretrained/stable-diffusion-2-1-base/ \
    --save_dir ./results/kaist_deg_quick
```

Outputs `metrics.txt`, `metrics_per_scene.txt`, `epoch_202/Final/*.png` and
`epoch_202/Real/output.mat`.

### 2.3 Real-captured data

```bash
CUDA_VISIBLE_DEVICES=0 python Test_Real.py --gpu 0 \
    --pretrained_model_name_or_path ./pretrained/stable-diffusion-2-1-base/ \
    --save_dir ./results/real
```

Exposure: `scene 1` and `scene 3` use `0.4`, the others use `0.6`. Outputs
`results/real/Final/{0..4}.png` and `results/real/Real/output.mat`.

### Useful flags

| Flag | Applies to | Meaning |
|---|---|---|
| `--force_online` | `Test_Benchmark.py` | regenerate measurements instead of loading the fixed inputs |
| `--dump_inputs` / `--dump_inputs_dir` | `Test_Benchmark.py` | freeze the generated measurements to disk |
| `--result_name` | `Test_Benchmark.py` | output folder name under `results/` |
| `--save_diagnostics_mat` | `Test_Benchmark.py` | also dump diagnostic tensors |
| `--max_checkpoints` | `Test_Benchmark.py` | cap the number of scanned checkpoints |
| `--save_mat` | `Test_Real.py` | write the reconstructed HSI `.mat` |
| `--enable_psf` / `--fixed_psf_sigma` / `--fixed_noise_std` | test scripts | degradation used by the online pipeline |

## 3. Metric definition

| Metric | Protocol used in this repo | Legacy protocol (removed) |
|---|---|---|
| SAM | **pixel-wise** spectral angle along the 28 bands, then averaged | band-wise spatial angle, then averaged |
| SSIM | **mean band-wise** 2D SSIM | SSIM over the `(28,H,W)` volume |
| PSNR | full-cube MSE | same |

The degraded metrics are computed against the **blurred GT** produced by
`Dataset_Deg2.FixedDegTestDataset2`, consistent with the training target.

## 4. Self-check

```bash
python -m py_compile train.py Test_Benchmark.py Test_KAIST_metric.py Test_Real.py
python Test_Benchmark.py --help
python Test_KAIST_metric.py --help
python Test_Real.py --help
```
