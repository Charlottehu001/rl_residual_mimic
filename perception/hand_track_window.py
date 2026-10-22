"""Per-frame hand mesh over a whole window for the M3 RGB nominal (hand line, HaWoR primary).

Rule (written before running, 2026-10-23):
  1. WiLoR detector boxes on every undistorted pinhole frame (same detector settings as perception/hand_ruler.py).
  2. Active side = the box nearest the predicted object mask in the input frame (hand_ruler rule).
     Each frame takes the highest-score box of that side; frames without one get no hand (no infill).
  3. HaWoR video hand module with the true pinhole focal/principal point, run separately on every contiguous
     run of frames that have a box -> MANO vertices in the camera frame (metres, predicted).
  4. Landmarks: thumb tip = MANO vertex 745, index tip = vertex 317, wrist = mean of the 4 wrist-ring vertices
     = MANO joint 0 (root joint from the MANO layer); same tip ids as the earlier cylinder baseline.
No GT is read. HaWoR's training config lists HOT3D (overlap disclosed).

usage (repo root, tools/hand_mesh_env python, YOLO_AUTOINSTALL=false):
    python -m perception.hand_track_window FRAMES_DIR INPUT_FRAME MASK OUT_DIR
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from perception.hand_ruler import box_mask_distance, detect

THUMB_V, INDEX_V = 745, 317


def hawor_seq(paths, boxes, focal, center, side):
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
        mo = model.mano.query({"pred_rotmat": o["pred_rotmat"].cuda(), "pred_shape": o["pred_shape"].cuda()})
    v = np.concatenate([mo.vertices.cpu().numpy(), mo.joints[:, :1].cpu().numpy()], 1)   # vertex 778 = wrist joint
    if side == "Left":
        v[..., 0] *= -1
    del model; torch.cuda.empty_cache()
    return v + o["pred_trans"][:, 0].numpy()[:, None]   # (T, 779, 3), same convention as hand_ruler.hawor


def main(frames_dir, input_frame, mask_path, out):
    frames_dir, out = Path(frames_dir), Path(out); out.mkdir(parents=True, exist_ok=True)
    und = json.load(open(frames_dir / "undistort_report.json"))
    focal = und["pinhole_focal_px"]; center = np.array(und["pinhole_principal_point"])
    paths = sorted(frames_dir.glob("[0-9]*.png"))
    idx = [int(p.stem) for p in paths]
    i0 = idx.index(int(input_frame))
    mask = np.array(Image.open(mask_path).convert("L")) > 127
    dets = detect(paths)
    if not dets[i0]:
        raise SystemExit("no hand in the input frame")
    side = min(dets[i0], key=lambda d: box_mask_distance(d["box"], mask))["side"]
    boxes = [max((x for x in d if x["side"] == side), key=lambda x: x["score"], default=None) for d in dets]
    runs, cur = [], []
    for k, b in enumerate(boxes):
        if b is None:
            if cur: runs.append(cur); cur = []
        else:
            cur.append(k)
    if cur: runs.append(cur)
    verts = {}
    for r in runs:
        if len(r) < 2:
            continue
        V = hawor_seq([paths[k] for k in r], [boxes[k]["box"] for k in r], focal, center, side)
        for k, v in zip(r, V):
            verts[k] = v.astype(np.float32)
    ks = sorted(verts)
    V = np.stack([verts[k] for k in ks])
    lm = np.stack([V[:, THUMB_V], V[:, INDEX_V], V[:, 778]], 1)
    V = V[:, :778]
    np.savez_compressed(out / "hands.npz", frames=np.array([idx[k] for k in ks]), vertices=V, landmarks_thumb_index_wrist=lm,
                        side=side)
    rep = dict(rule="hand_track_window v1", frames_dir=str(frames_dir), input_frame=int(input_frame), side=side,
               frames_total=len(paths), frames_with_hand=len(ks), runs=[[idx[r[0]], idx[r[-1]]] for r in runs],
               focal_px=focal, center=center.tolist(), tip_vertices=dict(thumb=THUMB_V, index=INDEX_V, wrist='MANO joint 0'),
               gt_used=False, note="HaWoR training config includes HOT3D; predicted hand scale/depth unverified")
    json.dump(rep, open(out / "report.json", "w"), indent=1)
    print("side", side, "frames with hand", len(ks), "/", len(paths), "runs", rep["runs"])


if __name__ == "__main__":
    main(*sys.argv[1:])
