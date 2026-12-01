"""Module C (object 6D tracking) baseline on the HOT3D development pool -- GT used ONLY for scoring.

Reads the frozen-chain tracker output artifacts/m3_rgb/<case><tag>/track_v2d/track.json and, behind --gt, the HOT3D GT
object pose in the same undistorted upright pinhole camera (rl/m3/rgb_nominal.gt_cam_from_obj). Nothing is fed back.

Phases, from the GT nominal of the case (clip choice only): 'pre' = frames before move_start (object resting, hand
approaching), 'carry' = [move_start, move_end] (object in the hand), 'post' = after move_end.
Per phase, median over frames with a pose:
  MC1 e_z    depth error of the object bbox centre, pred - GT (signed, m)             |e_z| also reported
  MC2 px     image-plane distance of the projected object centre, pred vs GT (px)
  MC3 e_rot  error of the rotation CHANGE since the first tracked frame (deg): angle(dR_pred^T dR_gt), with
             dR = R_t R_0^T in the camera frame; the predicted mesh frame is arbitrary, so absolute rotation is undefined
  MC4 e_pos  3D distance of the bbox centre, pred vs GT (m)
Across phases: drift_z = median e_z(carry) - median e_z(pre): what the carry (hand occlusion) adds to the depth error.
Coverage: fraction of frames in the phase that have a pose.

usage (isaaclab env): PYTHONPATH=tools/hand_tracking_toolkit:. python scripts/eval_tracking_c.py --gt [--tag __fh] [--out DIR]
"""
import argparse
import json
from pathlib import Path

import numpy as np
import trimesh

import rl.m1.gt_nominal as G
import rl.m3.rgb_nominal as R

ROOT = Path('artifacts/m3_rgb')
GT_NOM = Path('artifacts/m1_b0/nominal_gt_v14')


def ang(Rm):
    return float(np.degrees(np.arccos(np.clip((np.trace(Rm) - 1) / 2, -1, 1))))


def evaluate(base, tag):
    case = base + tag
    d = ROOT / case
    gm = json.load(open(GT_NOM / base / 'meta.json'))
    oid = int(gm['clip_key'].split(':')[0])
    run, a0, b0 = gm['run'], gm['move_start'], gm['move_end']
    out = dict(case=case, oid=oid, move=[a0, b0])
    tr = json.load(open(d / 'track_v2d/track.json'))
    npz = np.load(d / 'track_v2d/object_mesh_metric.npz')
    V = npz['vertices']
    p_c = 0.5 * (V.min(0) + V.max(0))
    cad = trimesh.load(G.MODELS / f'obj_{oid:06d}.glb', force='mesh')
    cad_c = 0.5 * (cad.vertices.min(0) + cad.vertices.max(0))
    off = json.load(open(d / 'local/offset.json'))['run_offset'] if (d / 'local/offset.json').exists() else 0
    K = np.array(tr['intrinsics'])
    pr = lambda p: K[:2, :2] @ (p[:2] / p[2]) + K[:2, 2]
    rows, ref, n_all = [], None, dict(pre=0, carry=0, post=0)
    for p in tr['poses']:
        f = p['frame'] + off
        ph = 'pre' if f < a0 else ('carry' if f <= b0 else 'post')
        n_all[ph] += 1
        if 'R_cam_from_obj' not in p:
            continue
        try:
            Tg = R.gt_cam_from_obj(run, f, oid)
        except Exception:
            continue
        Rp, tp = np.array(p['R_cam_from_obj']), np.array(p['t_cam_from_obj_m'])
        cp, cg = Rp @ p_c + tp, Tg[:3, :3] @ cad_c + Tg[:3, 3]
        if ref is None:
            ref = (Rp, Tg[:3, :3])
        dRp, dRg = Rp @ ref[0].T, Tg[:3, :3] @ ref[1].T
        rows.append(dict(frame=f, phase=ph, e_z=cp[2] - cg[2], px=float(np.linalg.norm(pr(cp) - pr(cg))), e_rot=ang(dRp.T @ dRg),
                         e_pos=float(np.linalg.norm(cp - cg)), z_gt=cg[2], status=p.get('status', '')))
    for ph in ('pre', 'carry', 'post'):
        r = [x for x in rows if x['phase'] == ph]
        out[ph] = dict(n=len(r), coverage=len(r) / max(n_all[ph], 1))
        if r:
            out[ph].update({k: float(np.median([x[k] for x in r])) for k in ('e_z', 'px', 'e_rot', 'e_pos', 'z_gt')},
                           abs_e_z=float(np.median([abs(x['e_z']) for x in r])))
    if out['pre'].get('n') and out['carry'].get('n'):
        out['drift_z'] = out['carry']['e_z'] - out['pre']['e_z']
    out['rows'] = rows
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--gt', action='store_true')
    ap.add_argument('--tag', default='__fh')
    ap.add_argument('--out', type=Path, default=Path('artifacts/module_c/baseline'))
    ap.add_argument('--cases', default=None)
    a = ap.parse_args()
    if not a.gt:
        raise SystemExit('GT evaluation is off by default; pass --gt (scoring only)')
    bases = a.cases.split(',') if a.cases else sorted(p.name for p in GT_NOM.iterdir() if (p / 'meta.json').exists())
    res = []
    for b in bases:
        try:
            r = evaluate(b, a.tag)
        except Exception as e:
            r = dict(case=b + a.tag, error=f'{type(e).__name__}: {e}')
        res.append(r)
        s = lambda ph, k, m=1000: f"{r[ph][k] * m:6.0f}" if ph in r and k in r[ph] else '     -'
        print(f"{r['case']:24s} pre n={r.get('pre', {}).get('n', 0):3d} ez{s('pre', 'e_z')} px{s('pre', 'px', 1)} | carry n={r.get('carry', {}).get('n', 0):3d} "
              f"cov {r.get('carry', {}).get('coverage', 0):.2f} ez{s('carry', 'e_z')} px{s('carry', 'px', 1)} rot{s('carry', 'e_rot', 1)} pos{s('carry', 'e_pos')} "
              f"| drift {r.get('drift_z', float('nan')) * 1000:6.0f} {r.get('error', '')}", flush=True)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / 'tracking_c.json').write_text(json.dumps(dict(results=res, note='GT for scoring only; dev-pool (post-hoc)'), indent=1, default=float))


if __name__ == '__main__':
    main()
