"""ISOLATED GT EVALUATION of perception/track_object_6d.py output. Reads HOT3D GT camera
extrinsics and object poses plus the CAD model; nothing here feeds back into the tracker.

Metrics per frame with a predicted pose:
  - centre_err_mm: predicted mesh box centre vs GT CAD box centre (absolute, camera frame).
  - add_rel_mm / adds_rel_mm: ADD and symmetric ADD-S of the predicted mesh after anchoring at the
    start frame (GT motion applied to the start prediction), i.e. tracking drift only.
  - rot_rel_deg: angle between predicted and GT rotation change since the start frame.
  - static_*: the same numbers for "pose never updated" (reference: no tracking).

usage (repo root, tools/hand_mesh_env python):
    python scripts/eval_track_6d.py TRACK_DIR TAR OBJ_ID GT_GLB
"""
import json
import sys
import tarfile
from pathlib import Path

import cv2
import numpy as np
import trimesh
from scipy.spatial import cKDTree

from scripts.eval_hand_ruler import T

# upright image = raw image rotated -90 deg (clockwise): x' = -y, y' = x
UPRIGHT_FROM_RAW = np.diag([1.0, 1.0, 1.0, 1.0]); UPRIGHT_FROM_RAW[:2, :2] = [[0, -1], [1, 0]]


def gt_cam_from_obj(tar, frame, oid):
    cam = T(json.load(tar.extractfile(f"{frame:06d}.cameras.json"))["214-1"]["T_world_from_camera"])
    o = json.load(tar.extractfile(f"{frame:06d}.objects.json"))[oid]; o = o[0] if isinstance(o, list) else o
    return UPRIGHT_FROM_RAW @ np.linalg.inv(cam) @ T(o["T_world_from_object"])


def main(track_dir, tar_path, oid, gt_glb):
    track_dir = Path(track_dir)
    rep = json.load(open(track_dir / "track.json")); start = rep["start_frame"]; K = np.array(rep["intrinsics"])
    pred = np.load(track_dir / "object_mesh_metric.npz")
    pv = trimesh.Trimesh(pred["vertices"], pred["faces"], process=False)
    pts = trimesh.sample.sample_surface(pv, 3000, seed=0)[0]
    p_centre = (pv.bounds[0] + pv.bounds[1]) / 2
    gm = trimesh.load(gt_glb, force="mesh"); g_centre = (gm.bounds[0] + gm.bounds[1]) / 2
    tar = tarfile.open(tar_path)
    poses = {p["frame"]: p for p in rep["poses"] if "R_cam_from_obj" in p}
    Tp = lambda p: np.block([[np.array(p["R_cam_from_obj"]), np.array(p["t_cam_from_obj_m"])[:, None]], [np.zeros((1, 3)), 1]])
    Tg0 = gt_cam_from_obj(tar, start, oid); Tp0 = Tp(poses[start])
    # sanity check of the GT camera convention: GT CAD centre must project inside the GT amodal box
    c = (Tg0 @ np.r_[g_centre, 1])[:3]; uv = (K @ c)[:2] / c[2]
    gt_mask = np.zeros((1408, 1408), np.uint8)
    gp, _ = cv2.projectPoints(gm.vertices, cv2.Rodrigues(Tg0[:3, :3])[0], Tg0[:3, 3], K, None)
    cv2.fillConvexPoly(gt_mask, cv2.convexHull(gp.reshape(-1, 2).astype(np.int32)), 1)
    im = cv2.imread(str(Path(rep.get("frames_dir", track_dir / "frames")) / f"{start:06d}.png"))
    cs, _ = cv2.findContours(gt_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(im, cs, -1, (40, 40, 230), 2); cv2.circle(im, tuple(uv.astype(int)), 5, (40, 40, 230), -1)
    cv2.putText(im, "HOT3D GT CAD hull (eval only)", (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (40, 40, 230), 3)
    cv2.imwrite(str(track_dir / "gt_convention_check.jpg"), im)
    align = np.linalg.inv(Tg0) @ Tp0                              # pred object frame -> GT object frame
    ang = lambda R: float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))))
    rows = []
    for f, p in sorted(poses.items()):
        Tg = gt_cam_from_obj(tar, f, oid); Tpf = Tp(p)
        gc = (Tg @ np.r_[g_centre, 1])[:3]
        target = (Tg @ align @ np.c_[pts, np.ones(len(pts))].T).T[:, :3]
        r = dict(frame=f, status=p["status"], gt_centre_cam_m=gc.tolist())
        for name, Tq in (("", Tpf), ("static_", Tp0)):
            est = (Tq @ np.c_[pts, np.ones(len(pts))].T).T[:, :3]
            r[name + "centre_err_mm"] = float(np.linalg.norm((Tq @ np.r_[p_centre, 1])[:3] - gc) * 1000)
            r[name + "add_rel_mm"] = float(np.linalg.norm(est - target, axis=1).mean() * 1000)
            r[name + "adds_rel_mm"] = float(cKDTree(target).query(est)[0].mean() * 1000)
            r[name + "rot_rel_deg"] = ang((Tq[:3, :3] @ Tp0[:3, :3].T).T @ (Tg[:3, :3] @ Tg0[:3, :3].T))
        rows.append(r)
    gt_motion = [float(np.linalg.norm(np.array(r["gt_centre_cam_m"]) - np.array(rows[0]["gt_centre_cam_m"])) * 1000) for r in rows]
    m = lambda k: float(np.mean([r[k] for r in rows]))
    summ = {k: m(k) for k in rows[0] if k.endswith(("_mm", "_deg"))}
    summ.update(frames_with_pose=len(rows), frames_total=rep["frames"], start_frame=start,
                start_gt_centre_uv=uv.tolist(), start_gt_hull_px=int(gt_mask.sum()),
                gt_centre_motion_range_mm=[min(gt_motion), max(gt_motion)])
    json.dump(dict(rows=rows, summary=summ, isolated_gt_evaluation=True), open(track_dir / "gt_eval_track.json", "w"), indent=1)
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:])
