"""Score a tracked object trajectory against the dataset ground truth (scoring only).
ADD = mean distance between model points under the estimated and the true pose; ADD-S = same with closest points (symmetry-tolerant).
usage: PYTHONPATH=tools/hand_tracking_toolkit:. python perception/mv/score_track.py CASE [--tag track_fp]
"""
import argparse, json, tarfile
import numpy as np, trimesh
from scipy.spatial import cKDTree
from rl.m1.gt_nominal import T_of, TAR, MODELS
ap = argparse.ArgumentParser(); ap.add_argument('case'); ap.add_argument('--tag', default='track_fp'); a = ap.parse_args()
meta = json.load(open(f'artifacts/req_wp4/nominal_req_v5/{a.case}/meta.json')); oid = int(meta['clip_key'].split(':')[0])
z = np.load(f'artifacts/mv/{a.case}/{a.tag}/poses.npz'); names = [str(n) for n in z['names']]; T = z['T_world_from_obj']
V = np.asarray(trimesh.load(MODELS / f'obj_{oid:06d}.glb', force='mesh').vertices); V = V[np.random.default_rng(0).choice(len(V), min(3000, len(V)), replace=False)]
gt = {}
for clip in meta['run']:
    with tarfile.open(TAR / f'clip-{clip:06d}.tar') as tar:
        for n in names:
            if n.startswith(f'{clip:06d}_'):
                o = json.load(tar.extractfile(n.split('_')[1] + '.objects.json'))
                if str(oid) in o: gt[n] = T_of(o[str(oid)][0]['T_world_from_object'])
rows = []
for i, n in enumerate(names):
    if n not in gt: rows.append(None); continue
    G = gt[n]; pe = V @ T[i][:3, :3].T + T[i][:3, 3]; pg = V @ G[:3, :3].T + G[:3, 3]
    add = np.linalg.norm(pe - pg, axis=1).mean(); adds = cKDTree(pg).query(pe)[0].mean()
    ce = np.linalg.norm(pe.mean(0) - pg.mean(0)); R = T[i][:3, :3].T @ G[:3, :3]; rot = np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1)))
    rows.append(dict(frame=n, add_mm=add * 1000, adds_mm=adds * 1000, centre_mm=ce * 1000, rot_deg=rot))
json.dump(rows, open(f'artifacts/mv/{a.case}/{a.tag}/score.json', 'w'), indent=1)
A, B = meta['move_start'], meta['move_end']; reg = int(z['reg'])
print(f'{a.case} [{a.tag}] frames {len(names)}, registered at {reg}, carry = frames {A}..{B}')
def line(lo, hi, name):
    r = [x for x in rows[lo:hi] if x]
    if not r: return
    g = lambda k: np.array([x[k] for x in r])
    print(f'  {name:22s} n={len(r):3d}  centre median {np.median(g("centre_mm")):6.1f} mm (p90 {np.percentile(g("centre_mm"), 90):6.1f})  ADD {np.median(g("add_mm")):6.1f} mm  ADD-S {np.median(g("adds_mm")):5.1f} mm  rotation {np.median(g("rot_deg")):5.1f} deg (p90 {np.percentile(g("rot_deg"), 90):5.1f})  ADD<20mm: {100 * (g("add_mm") < 20).mean():3.0f} %  ADD-S<20mm: {100 * (g("adds_mm") < 20).mean():3.0f} %')
line(0, A, 'before carry'); line(A, B + 1, 'carry'); line(B + 1, len(rows), 'after carry'); line(max(0, A - 15), min(len(rows), B + 16), 'carry +-15 frames'); line(0, len(rows), 'all')
