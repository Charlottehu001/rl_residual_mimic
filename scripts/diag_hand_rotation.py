"""Module C diagnostic (dev pool, post-hoc, GT for scoring only): during the carry, is the HAND's rotation a better estimate of the
object's rotation change than the object tracker's? (rigid-grasp assumption; ZeroMimic arXiv 2503.23877 uses the wrist trajectory
after the grasp.) Hand rotation = rigid (Kabsch) fit of the HaWoR MANO vertices between the carry start and each carry frame,
camera frame. Error = angle between predicted and GT rotation change since the carry start; median over carry frames.
usage (isaaclab env): PYTHONPATH=tools/hand_tracking_toolkit:. python scripts/diag_hand_rotation.py [tags...]
"""
import json, sys
from pathlib import Path
import numpy as np
import rl.m1.gt_nominal as G
import rl.m3.rgb_nominal as R

ROOT, GT_NOM = Path('artifacts/m3_rgb'), R.GT_NOM
ang = lambda M: float(np.degrees(np.arccos(np.clip((np.trace(M) - 1) / 2, -1, 1))))


def kabsch(A, B):
    a, b = A - A.mean(0), B - B.mean(0)
    U, _, Vt = np.linalg.svd(b.T @ a); D = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))])
    return U @ D @ Vt


def main(tags):
    out = {}
    for gp in sorted(GT_NOM.iterdir()):
        base = gp.name; d = ROOT / (base + '__fh')
        if not (gp / 'meta.json').exists() or not (d / 'hands/hands.npz').exists():
            continue
        gm = json.load(open(gp / 'meta.json')); oid = int(gm['clip_key'].split(':')[0]); run, a0, b0 = gm['run'], gm['move_start'], gm['move_end']
        h = np.load(d / 'hands/hands.npz'); HV = {int(f): v for f, v in zip(h['frames'], h['vertices'])}
        off = json.load(open(d / 'local/offset.json'))['run_offset'] if (d / 'local/offset.json').exists() else 0
        gt = {}
        for f in range(a0, b0 + 1):
            try:
                gt[f] = R.gt_cam_from_obj(run, f, oid)[:3, :3]
            except Exception:
                pass
        row = {}
        fs = [f for f in sorted(gt) if f in HV]
        if len(fs) > 5:
            r = fs[0]; row['hand'] = np.median([ang(kabsch(HV[r], HV[f]).T @ (gt[f] @ gt[r].T)) for f in fs[1:]]); row['n'] = len(fs)
            row['gt_change'] = np.median([ang(gt[f] @ gt[r].T) for f in fs[1:]])
        for tag in tags:
            p = ROOT / (base + tag) / 'track_v2d/track.json'
            if not p.exists():
                continue
            P = {q['frame'] + off: np.array(q['R_cam_from_obj']) for q in json.load(open(p))['poses'] if 'R_cam_from_obj' in q}
            ft = [f for f in sorted(gt) if f in P]
            if len(ft) > 5:
                r = ft[0]; row[tag] = np.median([ang((P[f] @ P[r].T).T @ (gt[f] @ gt[r].T)) for f in ft[1:]])
        out[base] = row
        print(f"{base:20s} n={row.get('n', 0):3d} gt_change {row.get('gt_change', float('nan')):5.1f} | hand {row.get('hand', float('nan')):5.1f} | " +
              ' '.join(f"{t} {row.get(t, float('nan')):5.1f}" for t in tags))
    Path('artifacts/module_c/hand_rotation.json').write_text(json.dumps(out, indent=1))
    for k in ['hand'] + tags:
        v = [r[k] for r in out.values() if k in r]
        print(f'median over {len(v)} objects: {k} {np.median(v):.1f} deg')


if __name__ == '__main__':
    main(sys.argv[1:] or ['__fh', '__rtt'])
