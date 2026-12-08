# Installation

## 1. Environment

- Python 3.10
- An NVIDIA GPU + CUDA (training and inference)

```bash
conda create -n realcassi python=3.10 -y
conda activate realcassi
pip install -r requirements.txt
```

Verified configuration: Python 3.10, PyTorch 2.0.1+cu117, diffusers 0.25.0,
transformers 4.37.2, peft 0.9.0, colour-science 0.4.6, on a single NVIDIA L40S GPU.

## 2. Stable Diffusion 2.1-base

Both training and inference require the SD-2.1-base weights:

```bash
huggingface-cli download stabilityai/stable-diffusion-2-1-base \
    --local-dir pretrained/stable-diffusion-2-1-base \
    --local-dir-use-symlinks False
```

The directory must contain `vae/`, `unet/`, `text_encoder/`, `tokenizer/`,
`scheduler/`, `feature_extractor/` and `model_index.json` (≈ 6.6 GB). If the weights
are stored elsewhere, pass `--pretrained_model_name_or_path /your/path/` to every
script.

## 3. Expected directory layout

```
RealCASSI/
├── pretrained/stable-diffusion-2-1-base/   # SD-2.1-base (download above)
├── checkpoints/realcassi.pkl               # released weights (cloud disk, see README)
├── data/                                   # benchmark / real data (cloud disk, see README)
└── ...
```

## 4. GPU selection

Every entry point parses `--gpu` **before** importing `torch`, so
`CUDA_VISIBLE_DEVICES` is set early enough to bind the process to the requested
device:

```bash
CUDA_VISIBLE_DEVICES=0 python Test_Benchmark.py --gpu 0 ...
```

`--gpu` accepts a comma-separated list (e.g. `--gpu 0,1`). Setting
`CUDA_VISIBLE_DEVICES` in the environment is also respected, so the two mechanisms
can be used interchangeably.
