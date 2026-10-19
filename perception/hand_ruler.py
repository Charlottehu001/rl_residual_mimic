"""Hand-as-ruler metric depth for a hand-held object (RGB + camera intrinsics only).

Pre-registered rule (2026-10-20, fixed before any result was seen):
  1. 16 undistorted pinhole frames ending at the SAM 3D input frame (same intrinsics).
  2. WiLoR detector boxes; the active hand is the box in the last frame nearest the
     predicted object mask; earlier frames take the highest-score box of that side.
     The run is cut at the first missing frame going backwards.
  3. HaWoR video hand module with the true pinhole focal / principal point -> MANO
     vertices in camera frame (metres, predicted).
  4. Z_hand = median depth of the 50 hand vertices whose projections are nearest the mask.
  5. k = Z_hand / Z_obj, Z_obj = median SAM 3D point-map depth over the mask (same run as the mesh).
     metric size = SAM 3D size * k.
Frozen 2026-10-20: rule v2 below (scale_factor_k_handpix_v2) is the scale rule for
held-out objects; it is not changed after this date.
No GT is read here. HaWoR's training config lists HOT3D (overlap disclosed, not an unseen claim).

usage (repo root, tools/hand_mesh_env python):
    python perception/hand_ruler.py FRAMES_DIR MASK SAM3D_RUN_DIR OUT_DIR
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

from perception.mesh_benchmark import ROOT  # noqa: F401  (compatibility setup, reads no data)
from perception.hand_locator_v2 import make_detector

N_NEAR = 50


def box_mask_distance(box, mask):
    ys, xs = np.nonzero(mask)
    cx = np.clip(xs, box[0], box[2]); cy = np.clip(ys, box[1], box[3])
    return float(np.min(np.hypot(xs - cx, ys - cy)))


def detect(frames):
    det = make_detector(); out = []
    for p in frames:
        bgr = np.asarray(Image.open(p).convert("RGB"))[:, :, ::-1].copy()
        r = det(bgr, conf=.3, iou=.5, agnostic_nms=True, imgsz=640, verbose=False, device=0)[0]
        out.append([dict(box=[x1, y1, x2, y2], side="Right" if int(c) == 1 else "Left", score=s)
                    for x1, y1, x2, y2, s, c in r.boxes.data.cpu().tolist() if min(x2 - x1, y2 - y1) >= 4])
    del det; torch.cuda.empty_cache()
    return out


def hawor(paths, boxes, focal, center, side):
    repo = Path("tools/HaWoR"); sys.path.insert(0, str(repo))
    from hawor.configs import get_config
    from lib.models.hawor import HAWOR
    cfg = get_config(str(repo / "weights/hawor/model_config.yaml")); cfg.defrost()
    cfg.MANO.MODEL_PATH = "tools/mano"; cfg.MANO.MEAN_PARAMS = str(repo / "_DATA/data/mano_mean_params.npz")
    cfg.MODEL.BACKBONE.PRETRAINED_WEIGHTS = None; cfg.freeze()
    model = HAWOR(cfg)
    state = torch.load(repo / "weights/hawor/checkpoints/hawor.ckpt", map_location="cpu", weights_only=False, mmap=True)["state_dict"]
    res = model.load_state_dict(state, strict=False)
    assert not set(dict(model.named_parameters())).intersection(res.missing_keys)
    model = model.eval().cuda()
    with torch.inference_mode():
        o = model.inference([str(p) for p in paths], np.array(boxes), focal, center, do_flip=side == "Left")
        v = model.mano.query({"pred_rotmat": o["pred_rotmat"].cuda(), "pred_shape": o["pred_shape"].cuda()}).vertices.cpu().numpy()
    v = v[-1].copy(); v[:, 0] *= 1 if side == "Right" else -1
    return v + o["pred_trans"][-1, 0].numpy()


def main(frames_dir, mask_path, run_dir, out):
    frames_dir, run_dir, out = Path(frames_dir), Path(run_dir), Path(out); out.mkdir(parents=True, exist_ok=True)
    und = json.load(open(frames_dir / "undistort_report.json"))
    focal = und["pinhole_focal_px"]; center = np.array(und["pinhole_principal_point"])
    paths = [frames_dir / f"{f:06d}.png" for f in und["frames"]]
    mask = np.array(Image.open(mask_path).convert("L")) > 127
    dets = detect(paths)
    if not dets[-1]:
        raise SystemExit("no hand in the input frame")
    act = min(dets[-1], key=lambda d: box_mask_distance(d["box"], mask))
    side, boxes = act["side"], [act["box"]]
    for d in reversed(dets[:-1]):
        same = [x for x in d if x["side"] == side]
        if not same:
            break
        boxes.insert(0, max(same, key=lambda x: x["score"])["box"])
    run = paths[-len(boxes):]
    P = hawor(run, boxes, focal, center, side)
    uv = P[:, :2] / P[:, 2:] * focal + center
    ys, xs = np.nonzero(mask)
    inside = mask[np.clip(uv[:, 1].astype(int), 0, mask.shape[0] - 1), np.clip(uv[:, 0].astype(int), 0, mask.shape[1] - 1)]
    sub = np.stack([xs, ys], 1)[::max(1, len(xs) // 4000)]
    dist = np.where(inside, 0, np.min(np.linalg.norm(uv[:, None] - sub[None], axis=2), axis=1))
    near = np.argsort(dist)[:N_NEAR]
    z_hand = float(np.median(P[near, 2]))
    t = torch.load(run_dir / "tensors.pt", map_location="cpu", weights_only=False)
    pm = t["pointmap"].float().numpy(); H, W, _ = pm.shape
    m_small = np.array(Image.fromarray(mask).resize((W, H), Image.NEAREST))
    z = np.abs(pm[..., 2]); ok = np.isfinite(z) & (z > 1e-3) & m_small
    z_obj = float(np.median(z[ok]))
    k = z_hand / z_obj
    # v2 (added 2026-10-20 AFTER seeing v1 dev results; disclosed): compare the same physical
    # points -- every hand vertex's HaWoR depth vs the SAM 3D point-map depth at its pixel.
    ui = np.clip((uv * W / mask.shape[1]).astype(int), 0, W - 1)
    zm = z[ui[:, 1], ui[:, 0]]; okh = np.isfinite(zm) & (zm > 1e-3)
    k_handpix = float(np.median(P[okh, 2] / zm[okh]))
    # visual check: all projected hand vertices (blue), the 50 used (red), object mask (green)
    im = Image.open(paths[-1]).convert("RGB"); a = np.array(im)
    a[mask] = (.55 * a[mask] + .45 * np.array([0, 255, 120])).astype(np.uint8)
    im = Image.fromarray(a); d = ImageDraw.Draw(im)
    for i, (x, y) in enumerate(uv):
        r, c = (4, (255, 40, 40)) if i in set(near.tolist()) else (2, (60, 160, 255))
        d.ellipse([x - r, y - r, x + r, y + r], fill=c)
    d.rectangle(act["box"], outline=(255, 255, 0), width=3)
    x0, y0 = np.r_[xs.min(), ys.min()]; x1, y1 = np.r_[xs.max(), ys.max()]
    pad = max(x1 - x0, y1 - y0) * 1.3; cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    im.crop((int(cx - pad), int(cy - pad), int(cx + pad), int(cy + pad))).resize((600, 600)).save(out / "hand_ruler_crop.jpg", quality=90)
    im.save(out / "hand_ruler_full.jpg", quality=85)
    rep = dict(frames=[p.name for p in run], active_side=side, active_box=act["box"], hawor_frames=len(run),
               focal_px=focal, center=center.tolist(), n_near=N_NEAR, hand_vertices_inside_mask=int(inside.sum()),
               z_hand_m=z_hand, z_obj_pointmap=z_obj, scale_factor_k=k, scale_factor_k_handpix_v2=k_handpix, hand_pixels_with_depth=int(okh.sum()), sam3d_run=str(run_dir),
               gt_used=False, note="HaWoR training config includes HOT3D; predicted hand scale/depth unverified here")
    json.dump(rep, open(out / "hand_ruler.json", "w"), indent=1)
    np.savez_compressed(out / "hand_vertices_camera.npz", vertices=P, near=near, side=side)
    print(out.name, "side", side, "frames", len(run), "inside", int(inside.sum()), "z_hand", round(z_hand, 3), "z_obj", round(z_obj, 3), "k", round(k, 3), "k_v2", round(k_handpix, 3))


if __name__ == "__main__":
    main(*sys.argv[1:])
