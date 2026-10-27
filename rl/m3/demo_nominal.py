"""Many-demonstration training nominals (M5 data scale-up): every screened single-hand pick-move-place of a NON-held-out
HOT3D object -> one training case per (demo, variant), built by the frozen rules (rl/m1/gt_nominal.build, retreat withdraw).

Why (literature, docs/literature_2026-10.md, 2026-10-27): residual policies that transfer to unseen objects were trained
on orders of magnitude more diversity than ours (ResDex: 3,200 objects; contact-anchored retargeting + residual:
25k trajectories); SAC-7..11 used 3 demo motions only.
Per demo, variants (the simulator always gets the TRUE mesh, the nominal is planned on a PLANNING mesh):
  v0      the real HOT3D object, planning mesh = CAD x per-axis U(PLAN_ERR)  (simulated perception error on a real shape)
  v1..vK  procedural objects around the CAD's oriented box (rl/m3/proc_nominal.primitive), same planning-error model
Held-out objects (M4: 11, 12, 15, 18, 29, 31) are excluded. Dev-data GT is used only to build training nominals (charter GT rule).

usage (isaaclab env): PYTHONPATH=tools/hand_tracking_toolkit:. python -m rl.m3.demo_nominal SCREEN_JSON[,..] K_PROC [SEED]
  env DEMO_OUT (default artifacts/m2/demo_nominal), PROC_PLAN_ERR (default 0.8,1.25)
"""
import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import trimesh
from scipy.spatial.transform import Rotation

os.environ['NOMINAL_WITHDRAW'] = 'retreat'
import rl.m1.gt_nominal as G  # noqa: E402
import rl.m3.proc_nominal as P  # noqa: E402

OUT = Path(os.environ.get('DEMO_OUT', 'artifacts/m2/demo_nominal'))
HELD_OUT = {11, 12, 15, 18, 29, 31}
_ORIG_HAND = P._ORIG_HAND


def variant(cad, k, rng):
    """(kind, true mesh, planning mesh, error); k = 0 is the real object."""
    to_origin, ext = trimesh.bounds.oriented_bounds(cad)
    if k == 0:
        kind, m = 'real', cad.copy()
    else:
        long_ax = int(np.argmax(ext)); others = [i for i in range(3) if i != long_ax]
        kind = P.KINDS[(k - 1) % len(P.KINDS)]
        w = np.clip(ext[others] * rng.uniform(0.6, 1.3, 2), 0.03, 0.075)
        h = float(np.clip(ext[long_ax] * rng.uniform(0.6, 1.3), 0.06, 0.22))
        m = P.primitive(kind, (w[0], w[1], h), rng)
        T = np.zeros((4, 4)); T[3, 3] = 1
        T[others[0], 0] = 1; T[others[1], 1] = 1; T[long_ax, 2] = 1
        if np.linalg.det(T[:3, :3]) < 0:
            T[others[0], 0] = -1
        m.apply_transform(np.linalg.inv(to_origin) @ T)
    err = rng.uniform(*P.PLAN_ERR, 3)
    c = m.bounds.mean(0)
    plan = m.copy(); plan.apply_translation(-c)
    R_obb = np.linalg.inv(to_origin)[:3, :3]
    plan.vertices = (plan.vertices @ R_obb) * err @ R_obb.T + c
    return kind, m, plan, err


def build_one(key, scr, k, rng):
    oid = int(key.split(':')[0])
    name = f'o{oid:02d}_c{key.split(":")[1]}__v{k:02d}'
    out = OUT / name
    if (out / 'meta.json').exists():
        return 'exists'
    cad = trimesh.load(P.CAD_DIR / f'obj_{oid:06d}.glb', force='mesh')
    kind, true, plan, err = variant(cad, k, rng)
    with tempfile.TemporaryDirectory() as td:
        G.MODELS = Path(td)
        plan.export(Path(td) / f'obj_{oid:06d}.glb')
        G.IDS[name] = oid
        G.OUT = OUT
        G.figures = lambda *a, **kw: None
        G.candidates = lambda _oid: [(key, scr)]          # this demo only (not the shortest-path one)
        G.plan_grasp = lambda mesh, frames, a, b: P.plan_grasp_on(cad, mesh, frames, a, b)
        G.other_hand_contact = lambda mesh, *x: _ORIG_HAND(cad, *x)
        G.build(name)
    G.write_usda(out / 'object.usda', true)
    plan.export(out / 'plan_mesh.glb')
    meta = json.loads((out / 'meta.json').read_text())
    p = meta['object']['initial_pose_world']
    R0 = Rotation.from_quat([*p[4:], p[3]]).as_matrix()
    p[2] = G.rest_center_z(true, R0)
    meta['object'].update(initial_pose_world=p, cad_extents_m=true.extents.tolist())
    meta.update(case_id=name, nominal_source='dev demo (GT motion) + simulated perception error', oracle_perception_arm=False,
                procedural=dict(kind=kind, demo=key, true_extents_m=true.extents.tolist(), plan_error_scale=err.tolist(),
                                rule=__doc__.split('usage')[0].strip()))
    (out / 'meta.json').write_text(json.dumps(meta, indent=2))
    return f'{kind} ext_mm={np.round(true.extents * 1000).tolist()} err={np.round(err, 2).tolist()}'


def main(screens, k_proc, seed=0):
    scr = {}
    for f in screens.split(','):
        scr.update(json.loads(Path(f).read_text()))
    ok = sorted((k, v) for k, v in scr.items() if v.get('ok') and int(k.split(':')[0]) not in HELD_OUT)
    print(len(ok), 'screened demos', flush=True)
    n = 0
    for i, (key, v) in enumerate(ok):
        rng = np.random.default_rng([int(seed), i])
        for k in range(1 + int(k_proc)):
            try:
                print(key, k, build_one(key, v, k, rng), flush=True); n += 1
            except Exception as e:
                print(key, k, 'FAIL', str(e)[:120], flush=True)
    print('DEMO_DONE', n)


if __name__ == '__main__':
    sys.setrecursionlimit(10000)
    main(*sys.argv[1:])
