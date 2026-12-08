# pretrained/

Put the Stable Diffusion 2.1-base weights here (the directory name is fixed to
`stable-diffusion-2-1-base`):

```bash
huggingface-cli download stabilityai/stable-diffusion-2-1-base \
    --local-dir pretrained/stable-diffusion-2-1-base \
    --local-dir-use-symlinks False
```

Required sub-directories: `vae/`, `unet/`, `text_encoder/`, `tokenizer/`, `scheduler/`,
`feature_extractor/` and `model_index.json` (~6.6 GB, not bundled with this repository).

If the weights live elsewhere, pass the path at runtime:

```bash
--pretrained_model_name_or_path /path/to/stable-diffusion-2-1-base/
```
