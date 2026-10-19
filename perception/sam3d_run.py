"""Run SAM 3D Objects (low-VRAM placement) on one RGB image + predicted mask.

usage (cwd tools/sam-3d-objects, tools/sam3d_env python):
    python ../../perception/sam3d_run.py SEED IMAGE MASK OUT_DIR [IMAGE MASK OUT_DIR ...]
    python ../../perception/sam3d_run.py SEED --fov IMAGE MASK OUT_DIR FOV_X_DEG [...]
Weights load once; cases run serially.
--fov passes a known horizontal field of view (from camera intrinsics only) to the
internal MoGe depth model instead of letting it guess the focal length.
Inputs must be RGB-arm products (image + predicted mask); no GT is read here.
"""
import json
import os
import sys
import time

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sam3d_lowvram import load_lowvram_inference  # noqa: E402


def main(seed, *cases):
    t = time.time()
    inf = load_lowvram_inference("checkpoints/hf/pipeline.yaml")
    load_s = time.time() - t
    n = 3
    if cases and cases[0] == "--fov":
        cases, n = cases[1:], 4
    for i in range(0, len(cases), n):
        run_one(inf, load_s, *cases[i:i + n][:3], seed, *cases[i:i + n][3:])


def run_one(inf, load_s, image_path, mask_path, out, seed, fov_x=None):
    os.makedirs(out, exist_ok=True)
    moge = inf._pipeline.depth_model.model
    moge.infer = moge.__class__.infer.__get__(moge)  # reset any previous case's fov
    if fov_x is not None:
        orig = moge.infer
        moge.infer = lambda image, **kw: orig(image, fov_x=float(fov_x), **kw)
    image = np.array(Image.open(image_path).convert("RGB")).astype(np.uint8)
    mask = np.array(Image.open(mask_path).convert("L")) > 127
    torch.cuda.reset_peak_memory_stats()
    t = time.time()
    o = inf(image, mask, seed=int(seed))
    infer_s = time.time() - t
    o["gs"].save_ply(f"{out}/splat.ply")
    torch.save({k: v for k, v in o.items() if torch.is_tensor(v)}, f"{out}/tensors.pt")
    if o.get("glb") is not None:
        o["glb"].export(f"{out}/mesh.glb")
    pose = {k: o[k].detach().cpu().float().numpy().reshape(-1).tolist()
            for k in ("rotation", "translation", "scale") if torch.is_tensor(o.get(k))}
    json.dump({"image": image_path, "mask": mask_path, "seed": int(seed), "load_s": load_s,
               "infer_s": infer_s, "peak_gpu_GB": torch.cuda.max_memory_allocated() / 1e9,
               "mask_pixels": int(mask.sum()),
               "fov_x_deg_given": None if fov_x is None else float(fov_x), "pose_camera_frame": pose, "gt_used": False},
              open(f"{out}/report.json", "w"), indent=1)
    print("DONE", out, infer_s, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
