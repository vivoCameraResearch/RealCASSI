# data/

Scene files required to reproduce the reported evaluations.

> `KAIST_512_Test/` (clean GT + `mat/mask.mat` + the fixed `meas/` and `label_deg/`
> inputs) **is** the **RealCASSI-Benchmark** test set (10 scenes) used in the paper.

## Included (test scenes)

| Path | Content | Shape / key |
|---|---|---|
| `KAIST_512_Test/{3,4,5,8,11,12,14,21,23,24}.mat` | clean GT | `(512,512,28)` / `HSI` |
| `KAIST_512_Test/mat/mask.mat` | raw coded mask | `(512,512)` / `mask` |
| `KAIST_512_Test/meas/scene{id}.mat` | fixed degraded measurement (input) | `(512,566)` / `meas` |
| `KAIST_512_Test/label_deg/scene{id}.mat` | PSF-blurred GT (evaluation reference) | `(512,512,28)` / `label` |
| `KAIST_512_Test/mask_deg.mat` | effective degraded mask | `(512,512,28)` / `mask_deg` |
| `KAIST_512_Test/benchmark.json` | benchmark metadata / parameters | JSON |
| `TSA_real/Measurements/scene1..5.mat` | real measurements | `(660,714)` / `meas_real` |
| `TSA_real/mask_3d_shift.mat` | real mask | `(660,714,28)` / `mask_3d_shift` |
| `mask.mat` | training mask | `(660,660)` / `mask` |

The `.mat` files are distributed through the cloud disk (see the main README, section
*Downloads*) because of their size (`meas/`, `label_deg/` and `mask_deg.mat` alone are
about 280 MB). Unpack them into this directory and `Test_Benchmark.py` will pick them up
automatically.

Notes:

- `KAIST_512_Test/*.mat` are stored as **float32 + compressed**. `prepare_data6()`
  already casts to float32 on load, so no extra precision loss is introduced
  (measured difference from the original records: 0.0007 dB, identical SSIM).
- The 10 degraded test scenes are `3, 4, 5, 8, 11, 12, 14, 21, 23, 24`.

## Not included (training data, too large)

Training expects the following directories (defaults, override with CLI flags):

```
data/CAVE_512_28/        # CAVE training set, *.mat, key='data_slice' (0-65535)
data/KAIST_CVPR2021/     # KAIST training set, *.mat, key='img_expand' (0-1)
```

Sources:

- CAVE: <https://cave.cs.columbia.edu/>
- KAIST: <https://github.com/KAIST-VICLAB/TSA-Net>
