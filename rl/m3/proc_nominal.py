"""Procedural training objects with simulated perception error, for residual training across many shapes (SAC-7).

Recipe (literature, not ad hoc):
  * object variety from random primitive compositions (Tobin et al. 2017, "Domain Randomization and Generative Models for
    Robotic Grasping": training on many unrealistic procedural objects generalises to unseen real objects);
  * many training objects for a residual grasp policy (ResDex, ICLR 2025: residual policies trained over thousands of
    objects show no gap on unseen ones).
Per case: a dev demo (HOT3D GT hand + object motion of can_soup / bottle_bbq / carton_milk; dev data only) re-used with a
procedural TRUE object (box / cylinder / bottle / capsule / stacked boxes, sizes drawn around the dev object's oriented
bounding box, placed in its frame). The nominal is planned by the frozen rules (rl/m1/gt_nominal.build, retreat withdraw)
on a PLANNING mesh = true mesh x per-axis scale U(0.8, 1.25) -- the error family the RGB chain produced (can mesh too tall,
mouse too thin) -- while the simulator gets the true mesh. Held-out objects are never used here.

usage (isaaclab env): PYTHONPATH=tools/hand_tracking_toolkit:. python -m rl.m3.proc_nominal N_PER_DEMO [SEED]
  -> artifacts/m2/proc_nominal/<demo>__p<k>/{nominal.npz, meta.json, plan.json, object.usda (true), plan_mesh.glb}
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

OUT = Path(os.environ.get('PROC_OUT', 'artifacts/m2/proc_nominal'))
CAD_DIR = G.MODELS
_ORIG_PLAN, _ORIG_HAND = G.plan_grasp, G.other_hand_contact
DEMOS = {'can_soup': 10, 'bottle_bbq': 14, 'carton_milk': 17}
KINDS = ['box', 'cylinder', 'bottle', 'capsule', 'stack']
PLAN_ERR = tuple(float(x) for x in os.environ.get('PROC_PLAN_ERR', '0.8,1.25').split(','))
# SAC-9 uses 0.92,1.08: the error must stay within what a bounded residual can correct (Policy Decorator, ICLR 2025:
# the residual only refines the base; SAC-7/8 with 0.8-1.25 showed a flat training success, i.e. no learnable signal)
G.MIN_SPAN_PROC = 0.02   # a closing line must cut >= 2 cm of the object (as rl/m3/rgb_nominal MIN_SPAN)


def primitive(kind, d, rng):
    """Mesh in a canonical frame: long axis z, sizes d = (dx, dy, dz), centred at the origin."""
    dx, dy, dz = d
    if kind == 'box':
        m = trimesh.creation.box((dx, dy, dz))
    elif kind == 'cylinder':
        m = trimesh.creation.cylinder(radius=0.5, height=dz, sections=32); m.apply_scale((dx, dy, 1))
    elif kind == 'capsule':
        r = 0.5 * min(dx, dy)
        m = trimesh.creation.capsule(height=max(dz - 2 * r, 1e-3), radius=r, count=[16, 16])
        m.apply_scale((dx / (2 * r), dy / (2 * r), 1))
    elif kind == 'bottle':
        hb = dz * rng.uniform(0.55, 0.75); hn = dz - hb; k = rng.uniform(0.35, 0.6)
        body = trimesh.creation.cylinder(radius=0.5, height=hb, sections=32); body.apply_scale((dx, dy, 1))
        body.apply_translation((0, 0, -dz / 2 + hb / 2))
        neck = trimesh.creation.cylinder(radius=0.5, height=hn, sections=32); neck.apply_scale((dx * k, dy * k, 1))
        neck.apply_translation((0, 0, dz / 2 - hn / 2))
        m = trimesh.util.concatenate([body, neck])
    else:   # stack: a lower box and a smaller, shifted upper box
        hl = dz * rng.uniform(0.4, 0.7)
        low = trimesh.creation.box((dx, dy, hl)); low.apply_translation((0, 0, -dz / 2 + hl / 2))
        s = rng.uniform(0.5, 0.9, 2)
        up = trimesh.creation.box((dx * s[0], dy * s[1], dz - hl))
        up.apply_translation((rng.uniform(-1, 1) * dx * (1 - s[0]) / 2, rng.uniform(-1, 1) * dy * (1 - s[1]) / 2, dz / 2 - (dz - hl) / 2))
        m = trimesh.util.concatenate([low, up])
    return m


def make_case(demo, k, rng):
    oid = DEMOS[demo]
    cad = trimesh.load(CAD_DIR / f'obj_{oid:06d}.glb', force='mesh')
    to_origin, ext = trimesh.bounds.oriented_bounds(cad)
    long_ax = int(np.argmax(ext)); others = [i for i in range(3) if i != long_ax]
    kind = KINDS[k % len(KINDS)]
    w = np.clip(ext[others] * rng.uniform(0.6, 1.3, 2), 0.03, 0.075)        # cross-section that the 85 mm gripper can close on
    h = float(np.clip(ext[long_ax] * rng.uniform(0.6, 1.3), 0.06, 0.22))
    m = primitive(kind, (w[0], w[1], h), rng)
    # canonical (x, y, z) -> OBB axes (others[0], others[1], long_ax), then into the CAD frame
    P = np.zeros((4, 4)); P[3, 3] = 1
    P[others[0], 0] = 1; P[others[1], 1] = 1; P[long_ax, 2] = 1
    if np.linalg.det(P[:3, :3]) < 0:
        P[others[0], 0] = -1
    m.apply_transform(np.linalg.inv(to_origin) @ P)
    err = rng.uniform(*PLAN_ERR, 3)
    c = m.bounds.mean(0)
    plan = m.copy(); plan.apply_translation(-c)
    # per-axis error along the object's own (OBB) axes, about the bounding-box centre
    R_obb = np.linalg.inv(to_origin)[:3, :3]
    plan.vertices = (plan.vertices @ R_obb) * err @ R_obb.T + c
    return kind, m, plan, err


def plan_grasp_on(cad, mesh, frames, a, b):
    """The human held the real (CAD) object: held frames, pinch centre and closing/approach directions come from the demo
    with the CAD (unchanged gt_nominal.plan_grasp); the closing line is then cut through the planning mesh (same ROT_GRID rule)."""
    g = _ORIG_PLAN(cad, frames, a, b)
    c, u0, app = np.asarray(g['tip_midpoint_obj']), np.asarray(g['closing_axis_human_obj']), np.asarray(g['approach_obj'])
    widths = {}
    for deg in G.ROT_GRID:
        u = Rotation.from_rotvec(np.deg2rad(deg) * app).apply(u0)
        widths[deg], centre = G.surface_span(mesh, c, u)
        if G.MIN_SPAN_PROC <= widths[deg] <= G.FIT_WIDTH:
            break
    else:
        raise ValueError(f'no closing axis fits the procedural mesh: {widths}')
    g.update(center_obj=centre, R_obj_tcp=np.stack([np.cross(u, app), u, app], 1), rot_deg=deg, width_m=widths[deg], widths=widths)
    return g


def build_one(demo, k, rng):
    name = f'{demo}__p{k:02d}'
    out = OUT / name
    if (out / 'meta.json').exists():
        return 'exists'
    kind, true, plan, err = make_case(demo, k, rng)
    with tempfile.TemporaryDirectory() as td:
        G.MODELS = Path(td)
        plan.export(Path(td) / f'obj_{DEMOS[demo]:06d}.glb')
        G.IDS[name] = DEMOS[demo]
        G.OUT = OUT
        G.figures = lambda *a, **kw: None
        cad = trimesh.load(CAD_DIR / f'obj_{DEMOS[demo]:06d}.glb', force='mesh')
        G.plan_grasp = lambda mesh, frames, a, b: plan_grasp_on(cad, mesh, frames, a, b)
        G.other_hand_contact = lambda mesh, *x: _ORIG_HAND(cad, *x)   # hand-over check is about the demo's real object
        G.build(name)
    G.write_usda(out / 'object.usda', true)
    plan.export(out / 'plan_mesh.glb')
    meta = json.loads((out / 'meta.json').read_text())
    p = meta['object']['initial_pose_world']
    R0 = Rotation.from_quat([*p[4:], p[3]]).as_matrix()
    p[2] = G.rest_center_z(true, R0)
    meta['object'].update(initial_pose_world=p, cad_extents_m=true.extents.tolist())
    meta.update(case_id=name, nominal_source='procedural (dev demo motion, simulated perception error)', oracle_perception_arm=False,
                procedural=dict(kind=kind, demo=demo, true_extents_m=true.extents.tolist(), plan_error_scale=err.tolist(),
                                rule=__doc__.split('usage')[0].strip()))
    (out / 'meta.json').write_text(json.dumps(meta, indent=2))
    return f'{kind} ext_mm={np.round(true.extents * 1000).tolist()} err={np.round(err, 2).tolist()}'


def main(n_per_demo, seed=0):
    rng = np.random.default_rng(int(seed))
    ok = 0
    for demo in DEMOS:
        for k in range(int(n_per_demo)):
            try:
                print(demo, k, build_one(demo, k, rng), flush=True); ok += 1
            except Exception as e:
                print(demo, k, 'FAIL', str(e)[:120], flush=True)
    print('PROC_DONE', ok)


if __name__ == '__main__':
    sys.setrecursionlimit(10000)
    main(*sys.argv[1:])
