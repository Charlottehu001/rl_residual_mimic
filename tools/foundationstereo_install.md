# FoundationStereo install — 2026-12-09

- Source: `tools/FoundationStereo`, https://github.com/NVlabs/FoundationStereo, commit `6e8806816b533e4d13ddbb95ffa907b797060a62`. No upstream file edited.
- Env: `tools/foundationstereo_env` (conda prefix, python 3.11 from conda-forge with `--override-channels`; the default channels asked for a terms-of-service acceptance, which was not given).
- pip: torch 2.4.1, torchvision 0.19.1, xformers 0.0.28.post1, scikit-image, omegaconf, opencv-contrib-python, timm, scipy, pyyaml, imageio, einops, gdown, huggingface-hub, trimesh, open3d, ruamel.yaml, joblib, scikit-learn, albumentations, imgaug, transformations, pandas. flash-attn not installed (not needed for inference here).
- Weights: `gdown --folder https://drive.google.com/drive/folders/1VhPebc_mMxWKccrv7pdQLTvXYVcLYpsf` -> `tools/FoundationStereo/pretrained_models/pretrained_models/{23-51-11,11-33-40,onnx}`. Used: 23-51-11 (ViT-L).
- Run: `tools/foundationstereo_env/bin/python perception/mv/stereo_learned.py artifacts/mv/<case>/stereo` (about 2.8 s per 800×800 pair including the left-right check; GPU shared with a training).
- Nothing outside these two directories was modified.
