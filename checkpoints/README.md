# checkpoints/

Put the released model weights here:

```
checkpoints/realcassi.pkl     # final model (epoch 202) used in the paper
```

The weights (~90 MB) are distributed through the cloud disk; see the *Downloads*
section of the main README.

The file is a plain `torch.save` checkpoint; it contains no epoch metadata, so the
evaluation scripts label its results as `final`. To evaluate your own training runs,
point `--osediff_path` to `model_all_{epoch:03d}_{psnr:.4f}.pkl` instead, or drop such
files into this folder — `Test_Benchmark.py` scans `--osediff_dir` for `*.pkl`.
