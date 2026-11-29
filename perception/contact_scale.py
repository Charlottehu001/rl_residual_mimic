"""contact-scale v1 (module D, variant V1 of docs/knowledge/D_hand_object_registration.md sec.4.2) -- RGB-only, no GT.

Problem: the tracker places the object from its silhouette, so the one degree of freedom the image cannot see -- a common
scale lambda of object size and object depth about the camera centre -- is left to the mesh-size estimate.  A wrong lambda
leaves the image unchanged but moves the object along the viewing ray, away from the fingertips.

Rule (fixed before the first run; sources: HOMan interaction terms [Hasson et al. 3DV 2021], contact/penetration losses of
EasyHOI [Liu et al. 2025] and ContactOpt [Grady et al. CVPR 2021], "scale from contact" in HOLD [Fan et al. CVPR 2024]):
  * lambda scales mesh vertices and every camera-frame translation: V' = lambda V, t' = lambda t (projection unchanged).
  * candidate holding frames: the RGB carry window (rl/m3/rgb_nominal.carry_window, same window the nominal uses) where the
    projections of both HaWoR fingertips (thumb, index) lie inside or within 10 px of the convex hull of the object mask.
  * loss(lambda) = mean over those frames of [ mean over the two tips of rho(d_tip) + pen ], with d_tip the unsigned
    tip-to-surface distance, rho a Huber function (delta 10 mm) truncated at 100 mm, and pen the mean over the 778 hand
    vertices of max(0, depth_inside - 5 mm).
  * lambda on a log grid of 61 values in [0.5, 2]; take the minimum.
  * compute budget (set before any result was seen: the first run produced no output in 10 min): at most 40 candidate
    frames, evenly spaced, and every 4th hand vertex (195 of 778) in the penetration term.
  * reject (keep lambda = 1, status 'registration_failed') if fewer than 5 candidate frames, or if at the best lambda the
    median over frames of the larger tip distance is still > 50 mm.
Output: artifacts/m3_rgb/<base>__cs1 (links of <base>__fh, own track_v2d with scaled mesh + poses, contact_scale.json).
The frozen hand ruler v2, tracker v2d, camera v1.2 and nominal v1.4 are not modified.

usage (isaaclab env): PYTHONPATH=tools/hand_tracking_toolkit:. python -m perception.contact_scale [cases...]
"""
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import trimesh

import rl.m1.gt_nominal as G
import rl.m3.rgb_nominal as R

ROOT = Path('artifacts/m3_rgb')
GRID = np.exp(np.linspace(np.log(0.5), np.log(2.0), 61))
HULL_PX, HUBER, TRUNC, PEN_EPS, MIN_FRAMES, FAIL_MM = 10.0, 0.010, 0.100, 0.005, 5, 0.050
SRC, TAG = '__fh', '__cs1'


def rho(d):
    d = np.minimum(d, TRUNC)
    return np.where(d < HUBER, 0.5 * d ** 2 / HUBER, d - 0.5 * HUBER)


def solve(base):
    name = base + SRC
    d = ROOT / name
    gmeta = json.loads((R.GT_NOM / base / 'meta.json').read_text())            # clip choice only (charter sec.6c)
    mesh, frames, tr, side = R.load_world(name)
    fs, a, b, _ = R.carry_window(frames, gmeta['move_start'])
    off = json.load(open(d / 'local/offset.json'))['run_offset'] if (d / 'local/offset.json').exists() else 0
    K = np.array(tr['intrinsics'])
    hands = np.load(d / 'hands/hands.npz')
    HV = {int(f): v for f, v in zip(hands['frames'], hands['vertices'])}
    HT = {int(f): v[:2] for f, v in zip(hands['frames'], hands['landmarks_thumb_index_wrist'])}
    cand = []
    for f in fs:
        if not (a <= f <= b) or f not in HT:
            continue
        m = cv2.imread(str(d / 'local/masks' / f'{f - off:06d}.png'), cv2.IMREAD_GRAYSCALE)
        if m is None or m.max() == 0:
            continue
        hull = cv2.convexHull(cv2.findNonZero(m))
        uv = HT[f][:, :2] / HT[f][:, 2:3] @ K[:2, :2].T + K[:2, 2]
        if all(cv2.pointPolygonTest(hull, (float(u), float(v)), True) >= -HULL_PX for u, v in uv):
            cand.append(f)
    rep = dict(case=base + TAG, source=name, rule='contact-scale v1', carry_window=[int(a), int(b)], n_candidate_frames=len(cand),
               gt_used=False)
    n_all = len(cand)
    if len(cand) > 40:
        cand = [cand[i] for i in np.unique(np.linspace(0, len(cand) - 1, 40).round().astype(int))]
    rep.update(n_candidate_frames=n_all, n_used_frames=len(cand))
    if len(cand) < MIN_FRAMES:
        return dict(rep, status='registration_failed', reason='fewer than 5 candidate holding frames', scale=1.0), mesh
    q = trimesh.proximity.ProximityQuery(mesh)
    loss, med = [], []
    for lam in GRID:
        per, tipmax = [], []
        for f in cand:
            T = frames[f]['T_cam_obj']
            to_o = lambda x: ((x - lam * T[:3, 3]) @ T[:3, :3]) / lam           # camera -> unscaled mesh frame
            dt = lam * np.abs(q.signed_distance(to_o(HT[f])))
            pen = np.clip(lam * q.signed_distance(to_o(HV[f][::4])) - PEN_EPS, 0, None).mean()   # trimesh: positive inside
            per.append(rho(dt).mean() + pen); tipmax.append(dt.max())
        loss.append(float(np.mean(per))); med.append(float(np.median(tipmax)))
    i = int(np.argmin(loss))
    rep.update(loss_grid=np.round(loss, 5).tolist(), tip_median_grid_mm=np.round(np.array(med) * 1000, 1).tolist(),
               lambda_grid=np.round(GRID, 4).tolist(), tip_median_before_mm=round(med[30] * 1000, 1),
               tip_median_after_mm=round(med[i] * 1000, 1), candidate_frames=[int(f) for f in cand])
    if med[i] > FAIL_MM:
        return dict(rep, status='registration_failed', reason='median tip distance > 50 mm at the best scale', scale=1.0,
                    best_lambda_rejected=float(GRID[i])), mesh
    return dict(rep, status='ok', scale=float(GRID[i])), mesh


def write(base, rep):
    src, dst = ROOT / (base + SRC), ROOT / (base + TAG)
    dst.mkdir(exist_ok=True)
    for p in src.iterdir():
        if p.name != 'track_v2d' and not (dst / p.name).exists():
            os.symlink(os.readlink(p) if p.is_symlink() else os.path.relpath(p, dst), dst / p.name)
    lam = rep['scale']
    t = dst / 'track_v2d'; t.mkdir(exist_ok=True)
    tr = json.load(open(src / 'track_v2d/track.json'))
    for p in tr['poses']:
        if 't_cam_from_obj_m' in p:
            p['t_cam_from_obj_m'] = (lam * np.array(p['t_cam_from_obj_m'])).tolist()
    tr['contact_scale'] = dict(rule=rep['rule'], scale=lam, status=rep['status'])
    (t / 'track.json').write_text(json.dumps(tr))
    npz = np.load(src / 'track_v2d/object_mesh_metric.npz')
    np.savez_compressed(t / 'object_mesh_metric.npz', **{k: (npz[k] * lam if k == 'vertices' else npz[k]) for k in npz.files})
    (dst / 'contact_scale.json').write_text(json.dumps(rep, indent=1))


def main():
    bases = sys.argv[1:] or sorted(p.name[:-len(SRC)] for p in ROOT.glob('*' + SRC) if (R.GT_NOM / p.name[:-len(SRC)] / 'meta.json').exists())
    for b in bases:
        try:
            rep, _ = solve(b)
        except Exception as e:                                                  # keep every failure visible
            rep = dict(case=b + TAG, rule='contact-scale v1', status='registration_failed', reason=f'{type(e).__name__}: {e}', scale=1.0)
        write(b, rep)
        print(f"{b:20s} {rep['status']:20s} lambda {rep['scale']:.3f} frames {rep.get('n_candidate_frames', 0):3d} "
              f"tip {rep.get('tip_median_before_mm', float('nan')):6.1f} -> {rep.get('tip_median_after_mm', float('nan')):6.1f} mm "
              f"{rep.get('reason', '')} {('rejected lambda %.3f' % rep['best_lambda_rejected']) if 'best_lambda_rejected' in rep else ''}", flush=True)


if __name__ == '__main__':
    main()
