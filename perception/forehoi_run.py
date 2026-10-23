"""Run ForeHOI (CVPR 2026) object reconstruction on our own frames + masks, no Gradio.

Mirrors `reconstruct()` in tools/ForeHOI/app_forehoi_sam3d.py exactly (same calls,
same defaults SS_STEPS=25, SS_CFG=7.0, SLAT_STEPS=12), but takes masks from disk
instead of SAM2 clicks, and skips the DepthAnything3 + FoundationPose pose stage
(so no SAM2 / DA3 / FoundationPose weights are loaded).

usage (tools/forehoi_env python; any cwd):
    tools/forehoi_env/bin/python perception/forehoi_run.py \
        --frames-dir DIR --obj-mask-dir DIR --hand-mask-dir DIR \
        --frames 0,20,40,60,80,100,120,149 --out-dir OUT [--seed 42]

  * --frames: frame indices; the FIRST one is the reference view (stage-2 SLAT/texture
    is conditioned on it alone, so put the frame with the most visible object first).
    The paper trains with 2-6 views; their HOT3D/HO3D eval uses 8; the app allows 2-24.
  * Index -> file: by default the integer in the file stem (000123.jpg -> 123);
    --index-by position uses the position in the sorted listing instead.
  * Masks: single-channel/any PNG, binarized > 127, same HxW as the frame. A missing
    hand-mask file becomes an all-zero mask (as in their HOT3D eval) and is reported.
  * Output: OUT/mesh.glb (vertex colour, SAM3D canonical unit cube, y-up, NOT metric,
    not in camera frame), OUT/report.json, OUT/stage1_voxels.ply, OUT/amodal_masks.png.

Inputs must be RGB-arm products (frames + predicted masks). No GT is read here.
GPU: full pipeline keeps ~3B fp32 params resident (+ MoGe, DINOv2); expect it to need
most of a 16 GB card. --min-free-gb refuses to start if the GPU is busy.
"""
import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FOREHOI = os.path.join(ROOT, "tools", "ForeHOI")
CKPT = os.path.join(FOREHOI, "checkpoints", "forehoi.ckpt")
HF_REVISION = "89d7061b3977a1d540211ab0de4eb2af3dc94f5c"  # YuantaoChen/ForeHOI model repo
IMG_EXT = (".jpg", ".jpeg", ".png")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def index_files(d, by):
    files = sorted(f for f in os.listdir(d) if f.lower().endswith(IMG_EXT))
    if by == "position":
        return {i: os.path.join(d, f) for i, f in enumerate(files)}
    out = {}
    for f in files:
        m = re.search(r"(\d+)$", os.path.splitext(f)[0])
        if m:
            out.setdefault(int(m.group(1)), os.path.join(d, f))
    return out


def load_inputs(args, idxs):
    import numpy as np
    from PIL import Image
    frames = index_files(args.frames_dir, args.index_by)
    objs = index_files(args.obj_mask_dir, args.index_by)
    hands = index_files(args.hand_mask_dir, args.index_by)
    rgb, om, hm, rec = [], [], [], []
    for i in idxs:
        if i not in frames or i not in objs:
            sys.exit(f"frame {i}: missing frame or object mask")
        im = np.array(Image.open(frames[i]).convert("RGB"), dtype=np.uint8)
        o = np.array(Image.open(objs[i]).convert("L")) > 127
        hp = hands.get(i)
        h = (np.array(Image.open(hp).convert("L")) > 127) if hp else np.zeros_like(o)
        if o.shape != im.shape[:2] or h.shape != im.shape[:2]:
            sys.exit(f"frame {i}: mask shape {o.shape}/{h.shape} != frame {im.shape[:2]}")
        if rgb and im.shape != rgb[0].shape:
            sys.exit(f"frame {i}: all frames must share one resolution")
        rgb.append(im); om.append(o); hm.append(h)
        rec.append({"index": i, "frame": frames[i], "frame_sha256": sha256(frames[i]),
                    "obj_mask": objs[i], "obj_mask_sha256": sha256(objs[i]),
                    "obj_pixels": int(o.sum()),
                    "hand_mask": hp, "hand_mask_sha256": sha256(hp) if hp else None,
                    "hand_pixels": int(h.sum()), "hand_mask_missing_zeroed": hp is None})
    if rec[0]["obj_pixels"] < 16:
        sys.exit("reference (first) frame has an empty object mask")
    return rgb, om, hm, rec


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--frames-dir", required=True)
    ap.add_argument("--obj-mask-dir", required=True)
    ap.add_argument("--hand-mask-dir", required=True)
    ap.add_argument("--frames", required=True, help="comma-separated indices; first = reference")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--index-by", choices=["stem", "position"], default="stem")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--ss-steps", type=int, default=25)
    ap.add_argument("--ss-cfg", type=float, default=7.0)
    ap.add_argument("--slat-steps", type=int, default=12)
    ap.add_argument("--lowvram", action="store_true",
                    help="stage-wise CPU<->GPU offload (perception/forehoi_lowvram.py); weights/math unchanged")
    ap.add_argument("--min-free-gb", type=float, default=None,
                    help="refuse to start unless this much GPU memory is free")
    args = ap.parse_args()
    if args.min_free_gb is None:
        args.min_free_gb = 8.0 if args.lowvram else 14.0
    idxs = [int(x) for x in args.frames.split(",") if x.strip()]
    if len(idxs) < 2:
        sys.exit("need >= 2 frames (paper trains on 2-6 views)")
    os.makedirs(args.out_dir, exist_ok=True)

    # environment expected by ForeHOI's core/inference.py; weights resolved offline
    os.environ.setdefault("CONDA_PREFIX", sys.prefix)
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ["LIDRA_SKIP_INIT"] = "true"
    sys.path.insert(0, FOREHOI)
    sys.path.append(ROOT)
    sys.path.append(os.path.join(FOREHOI, "core"))
    os.chdir(FOREHOI)

    import numpy as np
    import torch
    import trimesh
    from PIL import Image

    rgb_images, object_masks, hand_masks, rec = load_inputs(args, idxs)

    if not torch.cuda.is_available():
        sys.exit("CUDA not available")
    free, total = torch.cuda.mem_get_info()
    if free / 1e9 < args.min_free_gb:
        sys.exit(f"only {free / 1e9:.1f} GB of {total / 1e9:.1f} GB GPU free (< {args.min_free_gb}); "
                 "other jobs are running, not starting")
    if torch.cuda.get_device_properties(0).major >= 8:  # same as the app
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    import tools.mask_eval_common as C
    from tools.pipeline import build_full_pipeline, save_mask_png

    dev = "cuda"
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    if args.lowvram:
        import perception.forehoi_lowvram as LV
        LV.patch_loader()
        pipeline, _ = build_full_pipeline(CKPT, "cpu")
        LV.all_to_cpu(pipeline)
        LV.per_view_moge(C)
        LV.per_view_embedders(pipeline)
        gpu = lambda st: LV.on_gpu(pipeline, LV.STAGE[st])
    else:
        import contextlib
        pipeline, _ = build_full_pipeline(CKPT, dev)
        gpu = lambda st: contextlib.nullcontext()
    load_s = time.time() - t0
    peak_load = torch.cuda.max_memory_allocated() / 1e9

    # ---- identical to app_forehoi_sam3d.reconstruct() ----
    t1 = time.time()
    image = torch.stack([torch.from_numpy(r).permute(2, 0, 1).float() / 255.0 for r in rgb_images])
    obj = torch.stack([torch.from_numpy(m.astype(np.float32))[None] for m in object_masks])
    hand = torch.stack([torch.from_numpy(m.astype(np.float32))[None] for m in hand_masks])
    n = image.shape[0]
    with gpu("cond"):
        cond, raw_ctx = C.build_cond(pipeline, image, obj, hand, dev)
    with gpu("sample"):
        z_shape, z_mask = C.joint_sample(pipeline, cond, raw_ctx, n, steps=args.ss_steps,
                                         cfg=args.ss_cfg, device=dev, seed=args.seed)
    with gpu("decode"):
        coords = C.decode_shape(pipeline, z_shape)
    stage1_s = time.time() - t1
    save_mask_png(os.path.join(args.out_dir, "amodal_masks.png"), z_mask)
    C.export_voxels(os.path.join(args.out_dir, "stage1_voxels.ply"), coords)

    report = {
        "method": "ForeHOI (app_forehoi_sam3d.reconstruct path, pose stage skipped)",
        "forehoi_commit": subprocess.run(["git", "-C", FOREHOI, "rev-parse", "HEAD"],
                                         capture_output=True, text=True).stdout.strip(),
        "hf_model_revision": HF_REVISION, "checkpoint": CKPT,
        "seed": args.seed, "ss_steps": args.ss_steps, "ss_cfg": args.ss_cfg,
        "slat_steps": args.slat_steps, "n_views": n, "reference_frame": idxs[0],
        "inputs": rec, "stage1_voxels": int(len(coords)),
        "load_s": round(load_s, 2), "stage1_s": round(stage1_s, 2),
        "peak_gpu_GB_after_load": round(peak_load, 3),
        "camera_intrinsics_used": False, "lowvram_offload": bool(args.lowvram),
        "gt_used": False, "network_training": False,
        "scale": "normalized SAM3D canonical cube (~[-0.5,0.5]), y-up; not metric, not camera frame",
    }
    obj_mesh = None
    if len(coords):
        t2 = time.time()
        ref_rgb = (image[0].permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
        ref_alpha = (obj[0, 0].cpu().numpy() > 0.5).astype(np.uint8) * 255
        rgba = np.concatenate([ref_rgb, ref_alpha[..., None]], axis=-1)
        slat_input = pipeline.preprocess_image(rgba, pipeline.slat_preprocessor)
        coords_cpu = torch.from_numpy(coords).int()
        coords4 = torch.cat([torch.zeros(len(coords), 1, dtype=torch.int32), coords_cpu], dim=1).to(dev)
        with torch.no_grad():
            with gpu("slat"):
                slat = pipeline.sample_slat(slat_input, coords4, inference_steps=args.slat_steps)
            with gpu("decode_slat"):
                outputs = pipeline.decode_slat(slat, ["gaussian", "mesh"])
            outputs = pipeline.postprocess_slat_output(outputs, with_mesh_postprocess=False,
                                                       with_texture_baking=False, use_vertex_color=True)
        obj_mesh = outputs.get("glb")
        mesh_extract = outputs["mesh"][0] if outputs.get("mesh") else None
        if obj_mesh is None and mesh_extract is not None:
            v = mesh_extract.vertices.float().cpu().numpy(); f = mesh_extract.faces.cpu().numpy()
            vc = (np.clip(mesh_extract.vertex_attrs[:, :3].cpu().numpy(), 0, 1) * 255).astype(np.uint8)
            vc = np.concatenate([vc, np.full((vc.shape[0], 1), 255, np.uint8)], axis=1)
            obj_mesh = trimesh.Trimesh(v, f, vertex_colors=vc, process=False)
            report["mesh_source"] = "raw mesh_extract (to_glb returned None)"
        if outputs.get("gaussian"):
            outputs["gaussian"][0].save_ply(os.path.join(args.out_dir, "splat.ply"))
        report["stage2_s"] = round(time.time() - t2, 2)
    if obj_mesh is not None:
        path = os.path.join(args.out_dir, "mesh.glb")
        obj_mesh.export(path)
        m = obj_mesh if isinstance(obj_mesh, trimesh.Trimesh) else trimesh.load(path, force="mesh")
        report.update({"mesh": path, "mesh_sha256": sha256(path),
                       "vertices": int(len(m.vertices)), "faces": int(len(m.faces)),
                       "watertight": bool(m.is_watertight),
                       "bbox_extent": [float(x) for x in m.extents]})
    else:
        report["mesh"] = None
        report["failure"] = "stage 1 produced no voxels"
    report["peak_gpu_GB"] = round(torch.cuda.max_memory_allocated() / 1e9, 3)
    json.dump(report, open(os.path.join(args.out_dir, "report.json"), "w"), indent=1)
    print("DONE", args.out_dir, report.get("mesh"), flush=True)


if __name__ == "__main__":
    main()
