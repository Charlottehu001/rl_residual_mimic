"""ISOLATED GT evaluation: predicted mesh shape vs HOT3D CAD (charter sec.5 (a)).

Runs only after predictions are saved; nothing here feeds back into the RGB arm.
Shape error = symmetric Chamfer (mean / 90th pct, mm) after the best similarity
alignment (rotation + translation + uniform scale), so it ignores pose and size.
Size error is reported separately: predicted extents (unit mesh x SAM 3D scale)
vs CAD extents, both axis-aligned boxes, sorted.

usage: python eval_mesh_vs_gt.py OUT_JSON PRED_GLB SAM3D_REPORT GT_GLB [...]
"""
import json
import sys

import numpy as np
import trimesh
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

N = 20000


def sample(m, n=N, seed=0):
    return trimesh.sample.sample_surface(m, n, seed=seed)[0]


def chamfer(a, b):
    da, _ = cKDTree(b).query(a)
    db, _ = cKDTree(a).query(b)
    d = np.r_[da, db]
    return float(d.mean()), float(np.percentile(d, 90))


def align(p, g):
    """Similarity-ICP from 24 axis-aligned + PCA starts; returns aligned p."""
    p = p - p.mean(0); g0 = g - g.mean(0)
    s0 = np.sqrt((g0 ** 2).sum(1).mean() / (p ** 2).sum(1).mean())
    best = None
    for R0 in Rotation.create_group("O").as_matrix():
        q = s0 * p @ R0.T
        for _ in range(40):
            _, idx = cKDTree(q).query(g0)
            src, dst = q[idx], g0
            mu_s, mu_d = src.mean(0), dst.mean(0)
            U, S, Vt = np.linalg.svd((dst - mu_d).T @ (src - mu_s))
            D = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))])
            R = U @ D @ Vt
            s = (S * np.diag(D)).sum() / ((src - mu_s) ** 2).sum()
            q = s * (q - mu_s) @ R.T + mu_d
        c = chamfer(q, g0)
        if best is None or c[0] < best[0][0]:
            best = (c, q)
    return best


def main(out, *args):
    res = {}
    for i in range(0, len(args), 3):
        pred, rep, gt = args[i:i + 3]
        pm = trimesh.load(pred, force="mesh"); gm = trimesh.load(gt, force="mesh")
        scale = json.load(open(rep))["pose_camera_frame"]["scale"][0]
        (cm, c90), _ = align(sample(pm), sample(gm))
        # axis-aligned boxes: SAM 3D output and HOT3D CAD are both in canonical upright
        # frames (checked visually); oriented boxes mis-measure cylinders by ~25%.
        pe = np.sort(pm.extents * scale) * 1000; ge = np.sort(gm.extents) * 1000
        res[pred] = {"gt": gt, "chamfer_mean_mm": cm * 1000, "chamfer_p90_mm": c90 * 1000,
                     "gt_diag_mm": float(np.linalg.norm(ge)),
                     "pred_extents_mm_sorted": pe.round(1).tolist(), "gt_extents_mm_sorted": ge.round(1).tolist(),
                     "extent_ratio_pred_over_gt": (pe / ge).round(2).tolist(),
                     "pred_aspect": (pe / pe[-1]).round(2).tolist(), "gt_aspect": (ge / ge[-1]).round(2).tolist()}
        print(pred.split("/")[-2], {k: (round(v, 2) if isinstance(v, float) else v) for k, v in res[pred].items() if k != "gt"}, flush=True)
    json.dump(res, open(out, "w"), indent=1)


if __name__ == "__main__":
    main(*sys.argv[1:])
