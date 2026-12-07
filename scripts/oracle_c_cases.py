"""Module C ceiling diagnostic (dev pool, POST-HOC, GT used on purpose and labelled): how much end-to-end gain is available if
the object tracker were perfect?  Writes labelled oracle variants of the frozen-chain cases; nothing here is an RGB-arm result.

  __oz  oracle depth:  every tracked pose slides along its viewing ray so that the bbox-centre depth equals GT (image position
        and rotation as predicted).
  __om  oracle motion: T(f) = T_gt(f) T_gt(ref)^-1 T_oz(ref), ref = the tracker's start frame (where the mesh was fitted): the GT rigid motion applied to the
        predicted mesh as placed (with oracle depth) in the reference frame.  Remaining error = mesh shape/size, reference-frame
        image position and rotation.
Output: artifacts/m3_rgb/<base>__oz, __om (links of <base>__fh, own track_v2d, oracle_c.json with gt_used=True).

usage (isaaclab env): PYTHONPATH=tools/hand_tracking_toolkit:. python scripts/oracle_c_cases.py [bases...]
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import trimesh

import rl.m1.gt_nominal as G
import rl.m3.rgb_nominal as R

ROOT, GT_NOM, SRC = Path('artifacts/m3_rgb'), Path('artifacts/m1_b0/nominal_gt_v14'), '__fh'


def T4(Rm, t):
    T = np.eye(4); T[:3, :3] = Rm; T[:3, 3] = t
    return T


def make(base):
    src = ROOT / (base + SRC)
    gm = json.load(open(GT_NOM / base / 'meta.json'))
    oid, run = int(gm['clip_key'].split(':')[0]), gm['run']
    tr = json.load(open(src / 'track_v2d/track.json'))
    V = np.load(src / 'track_v2d/object_mesh_metric.npz')['vertices']
    p_c = 0.5 * (V.min(0) + V.max(0))
    cad = trimesh.load(G.MODELS / f'obj_{oid:06d}.glb', force='mesh')
    cad_c = 0.5 * (cad.vertices.min(0) + cad.vertices.max(0))
    off = json.load(open(src / 'local/offset.json'))['run_offset'] if (src / 'local/offset.json').exists() else 0
    oz, om, ref, n = [], [], None, 0
    order = sorted(tr['poses'], key=lambda p: p['frame'] != tr['start_frame'])       # start frame first: it defines ref
    done = {}
    for p in order:
        q1, q2 = dict(p), dict(p)
        if 'R_cam_from_obj' in p:
            try:
                Tg = R.gt_cam_from_obj(run, p['frame'] + off, oid)
            except Exception:
                Tg = None
            if Tg is not None:
                Rp, tp = np.array(p['R_cam_from_obj']), np.array(p['t_cam_from_obj_m'])
                cp, zg = Rp @ p_c + tp, (Tg[:3, :3] @ cad_c + Tg[:3, 3])[2]
                t1 = cp * (zg / cp[2]) - Rp @ p_c                     # centre slides along its ray to the GT depth
                q1['t_cam_from_obj_m'] = t1.tolist()
                if ref is None:
                    ref = np.linalg.inv(Tg) @ T4(Rp, t1)
                Tm = Tg @ ref
                q2['R_cam_from_obj'], q2['t_cam_from_obj_m'] = Tm[:3, :3].tolist(), Tm[:3, 3].tolist()
                n += 1
        done[p['frame']] = (q1, q2)
    oz = [done[p['frame']][0] for p in tr['poses']]; om = [done[p['frame']][1] for p in tr['poses']]
    for tag, poses in (('__oz', oz), ('__om', om)):
        dst = ROOT / (base + tag); dst.mkdir(exist_ok=True)
        for p in src.iterdir():
            if p.name != 'track_v2d' and not (dst / p.name).exists():
                os.symlink(os.readlink(p) if p.is_symlink() else os.path.relpath(p, dst), dst / p.name)
        t = dst / 'track_v2d'; t.mkdir(exist_ok=True)
        (t / 'track.json').write_text(json.dumps(dict(tr, poses=poses, gt_used=True, oracle_c=tag)))
        if not (t / 'object_mesh_metric.npz').exists():
            os.symlink(os.path.relpath((src / 'track_v2d/object_mesh_metric.npz').resolve(), t), t / 'object_mesh_metric.npz')
        (dst / 'oracle_c.json').write_text(json.dumps(dict(case=base + tag, source=base + SRC, gt_used=True, frames_changed=n,
                                                           note='module C ceiling diagnostic, dev pool, post-hoc; not an RGB-arm result')))
    print(base, 'frames changed', n, flush=True)


if __name__ == '__main__':
    sys.setrecursionlimit(10000)
    bases = sys.argv[1:] or sorted(p.name for p in GT_NOM.iterdir() if (p / 'meta.json').exists() and (ROOT / (p.name + SRC) / 'track_v2d/track.json').exists())
    for b in bases:
        try:
            make(b)
        except Exception as e:
            print(b, 'ERROR', type(e).__name__, e, flush=True)
