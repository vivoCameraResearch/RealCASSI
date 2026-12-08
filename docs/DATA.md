# Data

## 1. Layout

```
data/
├── KAIST_512_Test/                 # RealCASSI-Benchmark (10 scenes)
│   ├── {3,4,5,8,11,12,14,21,23,24}.mat   # clean GT
│   ├── mat/mask.mat                # raw coded mask
│   ├── meas/scene{id}.mat          # fixed degraded measurement (input)
│   ├── label_deg/scene{id}.mat     # PSF-blurred GT (evaluation reference)
│   ├── mask_deg.mat                # effective degraded mask
│   └── benchmark.json              # scene ids + exact degradation parameters
├── TSA_real/                       # real-captured data (5 scenes)
│   ├── Measurements/scene1..5.mat
│   └── mask_3d_shift.mat
└── mask.mat                        # training mask
```

| Path | Content | Shape / key |
|---|---|---|
| `data/KAIST_512_Test/*.mat` | clean GT (10 scenes) | `(512,512,28)` / `HSI` |
| `data/KAIST_512_Test/mat/mask.mat` | raw coded mask | `(512,512)` / `mask` |
| `data/KAIST_512_Test/meas/*.mat` | fixed degraded measurements (input) | `(512,566)` / `meas` |
| `data/KAIST_512_Test/label_deg/*.mat` | PSF-blurred GT (reference) | `(512,512,28)` / `label` |
| `data/KAIST_512_Test/mask_deg.mat` | effective degraded mask | `(512,512,28)` / `mask_deg` |
| `data/KAIST_512_Test/benchmark.json` | benchmark metadata | JSON |
| `data/TSA_real/Measurements/scene1..5.mat` | real measurements | `(660,714)` / `meas_real` |
| `data/TSA_real/mask_3d_shift.mat` | real mask | `(660,714,28)` / `mask_3d_shift` |
| `data/mask.mat` | training mask | `(660,660)` / `mask` |

The benchmark scenes are `3, 4, 5, 8, 11, 12, 14, 21, 23, 24`.

`data/KAIST_512_Test/*.mat` are stored as float32 + compressed. `prepare_data6()` casts
the data to float32 on load, so no extra precision loss is introduced (< 0.002
difference from the paper values).

## 2. RealCASSI-Benchmark

RealCASSI-Benchmark is a **fixed** benchmark, not an on-the-fly simulation. For each of
the 10 scenes we ship:

- `meas/scene{id}.mat` — the degraded 2D snapshot measurement used as **input** by every method;
- `label_deg/scene{id}.mat` — the PSF-blurred GT used as the **evaluation reference**;
- `mat/mask.mat` and `mask_deg.mat` — the raw and effective coded masks;
- `benchmark.json` — scene ids, exact degradation parameters and metric definitions.

The released measurements are **frozen from the original online evaluation run**
(`Test_Benchmark.py --force_online --dump_inputs`, global seed 42), so the reported
number is consistent with the original evaluation. `Test_Benchmark.py` loads these fixed
inputs automatically; pass `--force_online` to run the online random pipeline instead.

### Degradation parameters

| Parameter | Value |
|---|---|
| PSF blur, per-band Gaussian | `sigma = 1.0` |
| Read-noise std (in `[0,1]` domain) | `0.03` |
| Quantum efficiency | `0.4` |
| Quantization | 2048 bins |
| Measurement scale | `1.2` |
| Mask edge softening | `0.2 px` |
| Mask geometric shift `poly_tx` | `(0.0, 0.005, 0.0)` |
| Mask geometric shift `poly_ty` | `(0.0, 0.0, 0.0)` |
| Mask open / closed transmittance | `0.98` / `0.01` |
| Wavelength range | `450–650 nm` |
| Bands / shift | `28` / `2` |

The mask-imperfection settings are implemented in `Dataset_Deg2.py`.

`scripts/generate_benchmark.py` can generate an alternative fixed set with per-scene
seeds (the metrics may differ slightly from the released ones).

## 3. Training data (not bundled)

```
data/CAVE_512_28/        # CAVE training set, *.mat, key='data_slice' (0-65535)
data/KAIST_CVPR2021/     # KAIST training set, *.mat, key='img_expand' (0-1)
```

Sources: [CAVE](https://cave.cs.columbia.edu/),
[KAIST](https://github.com/KAIST-VICLAB/TSA-Net).

Both paths can be overridden with `--cave_data_path` / `--kaist_data_path`.
