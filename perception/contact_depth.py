"""contact-depth v1 (module D, variant V2 of docs/knowledge/D_hand_object_registration.md sec.4.2) -- RGB-only, no GT.

Finding behind this variant (artifacts/module_d/cs1, docs/paper_log.md 2026-11-30): the object depth error is not a constant
size/depth scale.  It appears while the hand carries the object: the hand hides part of the object, the tracker re-seeds on
a smaller mask and its depth drifts (orange-juice carton: tracker depth 0.51 m before the carry, 0.20 m during it), while
the mesh size estimated before the grasp is unchanged.  A global scale (contact-scale v1) repaired the carry depth but
inflated the mesh.  Here the mesh keeps its size and only the per-frame depth of the carried object is corrected, using the
hand as the depth reference (object rigid in the hand while held: HOMan interaction terms [Hasson et al. 3DV 2021]; contact
and penetration terms as in contact-scale v1).

Rule (fixed before the first run):
  * frames: RGB carry window, both HaWoR fingertips projected inside or within 10 px of the object-mask convex hull
    (same candidate rule as contact-scale v1); at most 40 evenly spaced frames are solved.
  * per frame f: mu_f scales the camera-frame translation only, t' = mu_f t (object slides along its viewing ray, size and
    rotation unchanged); loss = mean over the two tips of rho(d_tip) + mean over every 4th hand vertex of
    max(0, depth_inside - 5 mm); rho = Huber (10 mm) truncated at 100 mm; mu on a log grid of 61 values in [0.5, 2].
  * a solved frame is kept if its larger tip distance at the best mu is <= 50 mm.
  * mu over time: median filter (5 solved frames) over kept frames, linear interpolation to all carry-window frames,
    constant outside the kept range inside the window; frames outside the carry window keep mu = 1.
  * reject (no change, status 'registration_failed') if fewer than 5 kept frames.
Output: artifacts/m3_rgb/<base>__cs2 (links of <base>__fh, own track_v2d with corrected poses, contact_depth.json).

usage (isaaclab env): PYTHONPATH=tools/hand_tracking_toolkit:. python -m perception.contact_depth [cases...]
"""
import json
import os
import sys

import cv2
import numpy as np
import trimesh

import rl.m3.rgb_nominal as R
from perception.contact_scale import FAIL_MM, GRID, HULL_PX, MIN_FRAMES, PEN_EPS, ROOT, SRC, rho

TAG = '__cs2'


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
    rep = dict(case=base + TAG, source=name, rule='contact-depth v1', carry_window=[int(a), int(b)], n_candidate_frames=len(cand),
               gt_used=False, run_offset=off)
    if len(cand) > 40:
        cand = [cand[i] for i in np.unique(np.linspace(0, len(cand) - 1, 40).round().astype(int))]
    q = trimesh.proximity.ProximityQuery(mesh)
    kept, mus, before, after = [], [], [], []
    for f in cand:
        T = frames[f]['T_cam_obj']
        best = None
        for mu in GRID:
            to_o = lambda x: (x - mu * T[:3, 3]) @ T[:3, :3]
            dt = np.abs(q.signed_distance(to_o(HT[f])))
            pen = np.clip(q.signed_distance(to_o(HV[f][::4])) - PEN_EPS, 0, None).mean()
            L = rho(dt).mean() + pen
            if abs(mu - 1) < 1e-9:
                d0 = dt.max()
            if best is None or L < best[0]:
                best = (L, mu, dt.max())
        if best[2] <= FAIL_MM:
            kept.append(int(f)); mus.append(float(best[1])); before.append(float(d0)); after.append(float(best[2]))
    rep.update(n_solved_frames=len(cand), n_kept_frames=len(kept))
    if len(kept) < MIN_FRAMES:
        return dict(rep, status='registration_failed', reason='fewer than 5 frames with tips within 50 mm at the best depth', mu={})
    mus = np.array(mus)
    med = np.array([np.median(mus[max(0, i - 2):i + 3]) for i in range(len(mus))])
    win = [f for f in fs if a <= f <= b]
    mu_f = np.interp(win, kept, med)
    rep.update(status='ok', kept_frames=kept, mu_kept=np.round(med, 4).tolist(), mu_median=float(np.median(med)),
               mu_min=float(med.min()), mu_max=float(med.max()), tip_median_before_mm=round(float(np.median(before)) * 1000, 1),
               tip_median_after_mm=round(float(np.median(after)) * 1000, 1), mu={int(f): float(m) for f, m in zip(win, mu_f)})
    return rep


def write(base, rep):
    src, dst = ROOT / (base + SRC), ROOT / (base + TAG)
    dst.mkdir(exist_ok=True)
    for p in src.iterdir():
        if p.name != 'track_v2d' and not (dst / p.name).exists():
            os.symlink(os.readlink(p) if p.is_symlink() else os.path.relpath(p, dst), dst / p.name)
    t = dst / 'track_v2d'; t.mkdir(exist_ok=True)
    tr = json.load(open(src / 'track_v2d/track.json'))
    off = rep.get('run_offset', 0)
    for p in tr['poses']:
        mu = rep['mu'].get(p['frame'] + off)
        if mu is not None and 't_cam_from_obj_m' in p:
            p['t_cam_from_obj_m'] = (mu * np.array(p['t_cam_from_obj_m'])).tolist()
    tr['contact_depth'] = dict(rule=rep['rule'], status=rep['status'], mu_median=rep.get('mu_median', 1.0))
    (t / 'track.json').write_text(json.dumps(tr))
    if not (t / 'object_mesh_metric.npz').exists():
        os.symlink(os.path.relpath((src / 'track_v2d/object_mesh_metric.npz').resolve(), t), t / 'object_mesh_metric.npz')
    (dst / 'contact_depth.json').write_text(json.dumps(rep, indent=1))


def main():
    bases = sys.argv[1:] or sorted(p.name[:-len(SRC)] for p in ROOT.glob('*' + SRC) if (R.GT_NOM / p.name[:-len(SRC)] / 'meta.json').exists())
    for b in bases:
        try:
            rep = solve(b)
        except Exception as e:                                                  # keep every failure visible
            rep = dict(case=b + TAG, rule='contact-depth v1', status='registration_failed', reason=f'{type(e).__name__}: {e}', mu={})
        write(b, rep)
        print(f"{b:20s} {rep['status']:20s} mu med {rep.get('mu_median', 1):.3f} [{rep.get('mu_min', 1):.2f},{rep.get('mu_max', 1):.2f}] "
              f"frames {rep.get('n_kept_frames', 0):3d}/{rep.get('n_solved_frames', 0):3d} "
              f"tip {rep.get('tip_median_before_mm', float('nan')):6.1f} -> {rep.get('tip_median_after_mm', float('nan')):6.1f} mm {rep.get('reason', '')}", flush=True)


if __name__ == '__main__':
    main()
