"""M1 / GT nominal ("oracle perception" arm): HOT3D GT object motion + GT hand -> robot TCP commands.

Charter v1.3 sec.5: GT only for evaluation and the labelled oracle-perception arm. Output is tagged
nominal_source='gt' and is never mixed into RGB-arm results. Rules fixed in docs/m1_plan.md
(user-approved 2026-10-21):

  clip       per object, the screened pick-move-place run with the shortest object path; runs where the
             other hand's thumb/index tip touches the object during the carry (hand-over) are skipped
  grasp      frames in the carry interval where both GT thumb and index tips are within TIP_NEAR of
             the GT mesh surface; thumb->index = closing axis, pads centred on the object span along
             that axis through the median tip midpoint,
             wrist->centre (orthogonalised) = approach axis. If the object is wider than the
             gripper along that axis, rotate the closing axis about the approach axis by the
             smallest angle in a fixed grid that fits. Generic rules, no per-object constants.
             The closing axis is then made horizontal (world) and the approach is tilted about it (pads stay put) until it is within
             MAX_TILT_DEG of straight down, and the commanded TCP is shifted along the approach by
             TCP_OFFSET_Z - PAD_CENTER_Z so the open pad centre, not the TCP point, lands on the grasp.
  workspace  rotate about world-up so the camera->object view direction maps to robot +x; path
             midpoint at (0.55, 0), object resting on the table; horizontal displacement scaled uniformly
             so the max radius about the midpoint is <= 0.15 m; vertical: the demo's height profile minus the endpoint ramp,
             same scale, on top of a fixed 0.10 m carry height; final height = PLACE_HOVER above resting on the
             table in the demo's final orientation (endpoint shelf-height change is dropped).
  timing     fixed robot phases as the accepted RGB baseline; transport duration = max(demo, 3 s).

Output: artifacts/m1_b0/nominal_gt/<name>/{nominal.npz, meta.json, object.usda, plan.json, *.png}
in the format rl/m1/b0_eval.py replays (open loop, identical commands for all envs).

usage (isaaclab env):
  PYTHONPATH=tools/hand_tracking_toolkit python -m rl.m1.gt_nominal can_soup carton_milk bottle_mustard food_vegetables
"""
import hashlib
import json
import os
import sys
import tarfile
from pathlib import Path

import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
import trimesh
from scipy.spatial.transform import Rotation, Slerp

from hand_tracking_toolkit.camera import from_json as camera_from_json
from hand_tracking_toolkit.hand_models.umetrack_hand_model import UmeTrackHandPose, forward_kinematics, from_json

TAR = Path('tools/hot3d_data')
MODELS = Path('artifacts/object_selection_v1/hot3d_models/object_models')
SCREENS = [Path('artifacts/object_selection_v1/clip_scan/dev_pickplace_screen.json'),
           Path('artifacts/m1_b0/replacement_screen/screen.json'),    # same screening rule, local clips of replacement objects
           Path('artifacts/object_selection_v1/clip_scan/test_screen.json')]   # M4 held-out objects (scripts/select_test_clips.py)
OUT = Path('artifacts/m1_b0/nominal_gt')
# Withdraw rule. 'up' (v1.3): open, then straight up 12 cm, as the accepted top-down baseline.
# 'retreat' (v1.4, 2026-10-23): back off 10 cm along the gripper approach axis, then up 8 cm -- the usual
# retreat-the-way-you-came rule; with side grasps (approach ~90 deg from vertical) 'up' slides the open fingers along
# the object and every remaining B1 failure on can_soup was withdraw contact. Selected by env NOMINAL_WITHDRAW;
# 'retreat' writes to <OUT>_v14 so v1.3 nominals in use stay untouched.
WITHDRAW = os.environ.get('NOMINAL_WITHDRAW', 'up')
if WITHDRAW == 'retreat':
    OUT = Path(str(OUT) + '_v14')
DEV = {'can_soup': 10, 'carton_milk': 17, 'bottle_mustard': 13, 'food_vegetables': 21, 'bottle_bbq': 14}
# M4 held-out objects (test_set_v2.json minus 11, which has no single-hand demo); same build rule, evaluation arm only
TEST = {'can_tomato_sauce': 12, 'bottle_ranch': 15, 'carton_oj': 18, 'whiteboard_eraser': 29, 'mouse': 31}
EXTRA = {'can_parmesan': 11, 'puzzle_toy': 30}   # protocol 2026-12-10 (symmetry rule dropped by the user): own-perception chain only
IDS = {**DEV, **TEST, **EXTRA}

FPS = 30.0
DT = 0.0025
TIP_NEAR = 0.015          # m, both tips this close to the surface = holding frame
MAX_OPEN = 0.085
FIT_WIDTH = 0.080         # 5 mm margin
ROT_GRID = [0, 15, -15, 30, -30, 45, -45, 60, -60, 75, -75, 90]
TABLE_CLEAR = 0.008       # m, lowest finger point above the table at grasp
WORK_R = 0.15              # path centred on CENTER_XY, max radius
CENTER_XY = (0.55, 0.0)
CARRY_H = 0.10
GRIPPER_GEOM = Path('artifacts/m1_b0/robot_open_geometry.npz')   # open Robotiq collision parts + pads, panda_hand frame
TILT_GRID_DEG = [90, 75, 60, 45, 30, 15, 0]   # approach angle from straight down, tried in order of closeness to the human's
RAISE_GRID_M = np.arange(0, 0.121, 0.005)     # pad line moved along object-up
OBJ_CLEAR = 0.005          # non-pad gripper parts must stay this far from the object at the grasp and along the approach
PAD_CLEAR = 0.001
HAND_MIN_Z = 0.07          # panda_hand origin height proxy for wrist-link/table clearance
SWEEP = [0.0, 0.03, 0.06, 0.10]   # pre-grasp offsets along -approach checked for object clearance
TCP_OFFSET_Z = 0.165       # b0_eval command point in panda_hand frame
PAD_CENTER_Z = 0.12784     # open-gripper pad centre in panda_hand frame (accepted run target.json)
REST_EPS = 0.002
PLACE_HOVER = 0.010       # release this far above the resting height; the object drops the last 10 mm
HOME_TCP = [0.507, 0.0, 0.342, 0.0, 1.0, 0.0, 0.0]   # top-down, as the accepted runs start
MASS_KG = 0.2
PHASES = ['settle', 'approach_above', 'descend', 'close', 'lift', 'hold', 'transport',
          'lower_place', 'release', 'after_release', 'withdraw', 'observe_clear']
DUR = dict(settle=1.5, approach_above=3.0, descend=3.0, close=2.0, lift=3.0, hold=2.0,
           lower_place=3.0, release=1.5, after_release=2.0, withdraw=3.0, observe_clear=2.0)
# Canonical UmeTrack landmarks: 0 thumb tip, 1 index tip, 5 wrist.
THUMB, INDEX, WRIST = 0, 1, 5


def T_of(pose):
    m = np.eye(4)
    q = pose['quaternion_wxyz']
    m[:3, :3] = Rotation.from_quat([*q[1:], q[0]]).as_matrix()
    m[:3, 3] = pose['translation_xyz']
    return m


def wxyz(R):
    x, y, z, w = Rotation.from_matrix(R).as_quat()
    return [w, x, y, z]


def candidates(oid):
    """Screened runs of this object, shortest object path first."""
    screen = {}
    for f in SCREENS:
        if f.exists():
            screen.update(json.loads(f.read_text()))
    ok = {k: v for k, v in screen.items() if v.get('ok') and k.split(':')[0] == str(oid)}
    return sorted(ok.items(), key=lambda kv: kv[1]['path_m'])


def other_hand_contact(mesh, run, oid, side, a, b):
    """Frames in the carry where the non-active hand has thumb or index tip within TIP_NEAR (hand-over check)."""
    other = 'left' if side == 'right' else 'right'
    frames = load_run(run, oid, other)
    q = trimesh.proximity.ProximityQuery(mesh)
    hit = []
    for i in range(a, b + 1):
        f = frames[i]
        if 'landmarks' in f:
            lo = (f['landmarks'][[THUMB, INDEX]] - f['T_obj'][:3, 3]) @ f['T_obj'][:3, :3]
            if q.on_surface(lo)[1].min() < TIP_NEAR:
                hit.append(i)
    return hit


def load_run(run, oid, side):
    """Per-frame GT object pose, GT hand landmarks of the active hand, RGB camera, over a concatenated run."""
    frames = []
    for c in run:
        with tarfile.open(TAR / f'clip-{c:06d}.tar') as tar:
            read = lambda n: json.load(tar.extractfile(n))
            shape = from_json(read('__hand_shapes.json__')['umetrack'])
            for n in sorted(x for x in tar.getnames() if x.endswith('.objects.json')):
                key = n.split('.')[0]
                f = dict(clip=c, key=key, T_obj=T_of(read(n)[str(oid)][0]['T_world_from_object']))
                h = read(key + '.hands.json').get(side)
                if h and 'umetrack_pose' in h:
                    hp = h['umetrack_pose']
                    pose = UmeTrackHandPose(torch.tensor(int(side == 'right')), torch.tensor(hp['joint_angles']),
                                            torch.tensor(T_of(hp['T_world_from_wrist']), dtype=torch.float32))
                    f['landmarks'] = forward_kinematics(pose, shape)[0].numpy().astype(float)
                f['cam'] = read(key + '.cameras.json')['214-1']
                frames.append(f)
    return frames


def surface_span(mesh, c, u):
    """Object extent along the line c + t*u: (width, centre of the span). inf if the line misses."""
    loc, _, _ = mesh.ray.intersects_location([c - 0.3 * u], [u])
    if len(loc) < 2:
        return np.inf, c
    t = (loc - c) @ u
    return float(t.max() - t.min()), c + 0.5 * (t.max() + t.min()) * u


def plan_grasp(mesh, frames, a, b):
    q = trimesh.proximity.ProximityQuery(mesh)
    held = []
    for i in range(a, b + 1):
        f = frames[i]
        if 'landmarks' not in f:
            continue
        T = f['T_obj']
        lo = (f['landmarks'] - T[:3, 3]) @ T[:3, :3]
        d = np.abs(q.signed_distance(lo[[THUMB, INDEX]]))
        if (d < TIP_NEAR).all():
            held.append((i, lo[THUMB], lo[INDEX], lo[WRIST]))
    if len(held) < 5:
        raise ValueError(f'only {len(held)} frames with both tips near the surface')
    th, ix, wr = (np.median(np.array([h[k] for h in held]), axis=0) for k in (1, 2, 3))
    c = (th + ix) / 2
    u0 = (ix - th) / np.linalg.norm(ix - th)
    a0 = c - wr
    app = a0 - (a0 @ u0) * u0
    app /= np.linalg.norm(app)
    widths = {}
    for deg in ROT_GRID:
        u = Rotation.from_rotvec(np.deg2rad(deg) * app).apply(u0)
        widths[deg], centre = surface_span(mesh, c, u)
        if widths[deg] <= FIT_WIDTH:
            break
    else:
        raise ValueError(f'no closing axis fits: {widths}')
    R_obj_tcp = np.stack([np.cross(u, app), u, app], 1)   # columns: hand x, y = closing, z = approach
    return dict(center_obj=centre, tip_midpoint_obj=c, R_obj_tcp=R_obj_tcp, rot_deg=deg, width_m=widths[deg], widths=widths,
                held_frames=[h[0] for h in held], human_tip_gap_m=float(np.linalg.norm(ix - th)),
                closing_axis_human_obj=u0.tolist(), approach_obj=app.tolist())


class GripperClearance:
    """Open-gripper collision parts (panda_hand frame) placed at a candidate pad-centre pose, against the resting object."""

    def __init__(self, mesh, T_obj):
        geo = np.load(GRIPPER_GEOM)
        self.parts = {k: geo[k][::max(1, len(geo[k]) // 300)] for k in geo.files}
        pad_arrays = [geo[k] for k in geo.files if 'pad' in k]
        # pad collision meshes duplicate the pad vertex sets; they straddle the object by design
        self.pads = [k for k in geo.files if any(geo[k].shape == a.shape and np.allclose(geo[k], a) for a in pad_arrays)]
        self.mesh = mesh.copy(); self.mesh.apply_transform(T_obj)
        self.q = trimesh.proximity.ProximityQuery(self.mesh)
        self.hull = self.mesh.convex_hull

    def span(self, c, u):
        return surface_span(self.mesh, c, u)

    def dist(self, pts):
        d = self.q.on_surface(pts)[1]
        return np.where(self.hull.contains(pts), -d, d)

    def check(self, T_pad):
        """T_pad: pad-centre frame (x, closing, approach). Hand origin = pad centre - PAD_CENTER_Z * approach."""
        H = T_pad.copy(); H[:3, 3] -= PAD_CENTER_Z * T_pad[:3, 2]
        if H[2, 3] < HAND_MIN_Z:
            return False, 'hand z %.3f' % H[2, 3]
        for off in SWEEP:
            Hs = H.copy(); Hs[:3, 3] -= off * T_pad[:3, 2]
            for k, v in self.parts.items():
                w = v @ Hs[:3, :3].T + Hs[:3, 3]
                if w[:, 2].min() < TABLE_CLEAR:
                    return False, f'table {k} @{off}'
                d = self.dist(w).min()
                if d < (PAD_CLEAR if k in self.pads else OBJ_CLEAR):
                    return False, f'{k} {d * 1000:.1f}mm @{off}'
        return True, 'ok'


def finger_points(T_tcp):
    """Coarse open-finger envelope: pad centres +-42.5 mm, +-12 mm wide, 20 mm deep / 15 mm beyond."""
    R, p = T_tcp[:3, :3], T_tcp[:3, 3]
    pts = [p + R @ np.array([x, y, z]) for x in (-.012, .012) for y in (-.0425, .0425) for z in (-.02, .015)]
    return np.array(pts)


def smooth(s):
    return s * s * s * (10 - 15 * s + 6 * s * s)   # min-jerk position profile


def withdraw_poses(T_place):
    """(intermediate, final) TCP poses of the withdraw phase; pads stay open."""
    if WITHDRAW == 'up':
        T_out = T_place.copy(); T_out[2, 3] += 0.12
        return None, T_out
    T_back = T_place.copy(); T_back[:3, 3] -= 0.10 * T_place[:3, 2]
    T_out = T_back.copy(); T_out[2, 3] += 0.08
    return T_back, T_out


def withdraw_segment(T_place, T_back, T_out):
    """Same total duration (DUR['withdraw']) for both rules, so phase lengths do not change."""
    if T_back is None:
        return segment(T_place, T_out, DUR['withdraw'])
    n = int(round(DUR['withdraw'] / DT)); h = n // 2
    return np.concatenate([segment(T_place, T_back, h * DT), segment(T_back, T_out, (n - h) * DT)])


def segment(T0, T1, dur):
    n = int(round(dur / DT))
    s = smooth(np.arange(1, n + 1) / n)
    sl = Slerp([0, 1], Rotation.from_matrix([T0[:3, :3], T1[:3, :3]]))
    out = np.zeros((n, 4, 4))
    out[:, 3, 3] = 1
    out[:, :3, :3] = sl(s).as_matrix()
    out[:, :3, 3] = T0[:3, 3] + s[:, None] * (T1[:3, 3] - T0[:3, 3])
    return out


def Tm(R, p):
    m = np.eye(4)
    m[:3, :3], m[:3, 3] = R, p
    return m


def rest_center_z(mesh, R):
    return -float((mesh.vertices @ R.T)[:, 2].min()) + REST_EPS


def build(name):
    oid = IDS[name]
    mesh = trimesh.load(MODELS / f'obj_{oid:06d}.glb', force='mesh')
    rejected = {}
    for key, scr in candidates(oid):   # shortest path first; skip hand-overs (charter: no bimanual)
        hit = other_hand_contact(mesh, scr['run'], oid, scr['active_hand'], scr['move_start'], scr['move_end'])
        if not hit:
            break
        rejected[key] = f'other hand touches object in {len(hit)} carry frames ({hit[0]}-{hit[-1]})'
    else:
        raise ValueError(f'no single-hand run: {rejected}')
    a, b = scr['move_start'], scr['move_end']
    frames = load_run(scr['run'], oid, scr['active_hand'])
    g = plan_grasp(mesh, frames, a, b)

    # ---- workspace mapping: yaw about world-up (HOT3D world is z-up; checked on resting objects) ----
    p0 = frames[a]['T_obj'][:3, 3]
    cam0 = T_of(frames[a]['cam']['T_world_from_camera'])[:3, 3]
    v = (p0 - cam0)[:2]
    yaw = -np.arctan2(v[1], v[0])
    Rz = Rotation.from_euler('z', yaw).as_matrix()
    traj = [Rz @ f['T_obj'][:3, :3] for f in frames[a:b + 1]]
    d = np.array([Rz @ (f['T_obj'][:3, 3] - p0) for f in frames[a:b + 1]])
    mid = 0.5 * (d[0, :2] + d[-1, :2])
    scale = min(1.0, WORK_R / np.linalg.norm(d[:, :2] - mid, axis=1).max())
    R0, R1 = traj[0], traj[-1]
    z0, z1 = rest_center_z(mesh, R0), rest_center_z(mesh, R1)
    start = np.array([CENTER_XY[0] - scale * mid[0], CENTER_XY[1] - scale * mid[1], z0])
    tn = np.linspace(0, 1, len(d))
    hump = scale * (d[:, 2] - tn * d[-1, 2])
    obj_carry = np.stack([start[0] + scale * d[:, 0], start[1] + scale * d[:, 1],
                          z0 + CARRY_H + tn * (z1 - z0) + hump], 1)
    place = np.array([obj_carry[-1, 0], obj_carry[-1, 1], z1 + PLACE_HOVER])

    # ---- grasp on the resting start object; raise along object-up until the fingers clear the table ----
    G = Tm(g['R_obj_tcp'], g['center_obj'])
    Tw = Tm(R0, start) @ G
    # closing axis made horizontal (table placement with a parallel gripper); approach re-orthogonalised
    u = Tw[:3, 1].copy(); u[2] = 0; u /= np.linalg.norm(u)
    app = Tw[:3, 2] - (Tw[:3, 2] @ u) * u; app /= np.linalg.norm(app)
    human_theta = np.degrees(np.arccos(np.clip(-app[2], -1, 1)))
    side = app.copy(); side[2] = 0
    side = side / np.linalg.norm(side) if np.linalg.norm(side) > 1e-6 else np.cross(u, [0, 0, 1.])
    T_obj = Tm(R0, start)
    centre_w0 = Tw[:3, 3]
    # move the pad line along object-up to the centroid height first (parallel gripper: gravity torque)
    com_w = T_obj[:3, :3] @ (mesh.centroid if mesh.is_volume else mesh.vertices.mean(0)) + T_obj[:3, 3]
    g['com_shift_m'] = float(com_w[2] - centre_w0[2])
    centre_w0 = centre_w0 + np.array([0, 0, g['com_shift_m']])
    feas = GripperClearance(mesh, T_obj)
    tried = []
    chosen = None
    for theta in sorted(TILT_GRID_DEG, key=lambda t: abs(t - human_theta)):
        th = np.radians(theta)
        app_t = -np.array([0, 0, 1.]) * np.cos(th) + side * np.sin(th)
        Rg = np.stack([np.cross(u, app_t), u, app_t], 1)
        for raise_m in RAISE_GRID_M:
            c = centre_w0 + np.array([0, 0, raise_m])
            w, c_line = feas.span(c, u)
            if not np.isfinite(w) or w > FIT_WIDTH:
                tried.append((theta, float(raise_m), 'width %.3f' % w)); continue
            ok, why = feas.check(Tm(Rg, c_line))
            tried.append((theta, float(raise_m), why))
            if ok:
                chosen = (theta, float(raise_m), w, Tm(Rg, c_line)); break
        if chosen:
            break
    if not chosen:
        raise ValueError('no feasible tilt/raise: ' + '; '.join(f'{t}/{r:.3f}:{w}' for t, r, w in tried[-12:]))
    theta, raise_m, w, Tw = chosen
    g.update(width_m=w, tilt_from_down_deg=float(theta), human_approach_from_down_deg=float(human_theta),
             raised_m=raise_m, feasibility_tried=len(tried), feasibility_log=tried)
    G = np.linalg.inv(T_obj) @ Tw
    G[:3, 3] += (TCP_OFFSET_Z - PAD_CENTER_Z) * G[:3, 2]   # command point = TCP, contact point = pad centre

    # ---- TCP key poses (robot base frame) ----
    T_grasp = Tm(R0, start) @ G
    app_w = T_grasp[:3, 2]
    T_pre = T_grasp.copy()
    T_pre[:3, 3] -= 0.10 * app_w
    T_pre[2, 3] = max(T_pre[2, 3], T_grasp[2, 3] + 0.03)
    T_lift = T_grasp.copy()
    T_lift[2, 3] += CARRY_H
    T_home = Tm(Rotation.from_quat([*HOME_TCP[4:], HOME_TCP[3]]).as_matrix(), HOME_TCP[:3])
    T_place = Tm(R1, place) @ G
    T_back, T_out = withdraw_poses(T_place)

    # transport: demo timing resampled to DT, duration max(demo, 3 s)
    demo_dur = (b - a) / FPS
    tr_dur = max(demo_dur, 3.0)
    n_tr = int(round(tr_dur / DT))
    s = np.arange(1, n_tr + 1) / n_tr
    sl = Slerp(tn, Rotation.from_matrix(traj))
    pos = np.stack([np.interp(s, tn, obj_carry[:, k]) for k in range(3)], 1)
    carry = np.array([Tm(R, p) @ G for R, p in zip(sl(s).as_matrix(), pos)])

    segs = dict(
        settle=np.repeat(T_home[None], int(round(DUR['settle'] / DT)), 0),
        approach_above=segment(T_home, T_pre, DUR['approach_above']),
        descend=segment(T_pre, T_grasp, DUR['descend']),
        close=np.repeat(T_grasp[None], int(round(DUR['close'] / DT)), 0),
        lift=segment(T_grasp, T_lift, DUR['lift']),
        hold=np.repeat(T_lift[None], int(round(DUR['hold'] / DT)), 0),
        transport=carry,
        lower_place=segment(carry[-1], T_place, DUR['lower_place']),
        release=np.repeat(T_place[None], int(round(DUR['release'] / DT)), 0),
        after_release=np.repeat(T_place[None], int(round(DUR['after_release'] / DT)), 0),
        withdraw=withdraw_segment(T_place, T_back, T_out),
        observe_clear=np.repeat(T_out[None], int(round(DUR['observe_clear'] / DT)), 0),
    )
    Ts, phase, width = [], [], []
    for i, ph in enumerate(PHASES):
        m = len(segs[ph])
        Ts.append(segs[ph])
        phase += [i] * m
        if ph in ('settle', 'approach_above', 'descend', 'after_release', 'withdraw', 'observe_clear'):
            width += [MAX_OPEN] * m
        elif ph == 'close':
            width += list(MAX_OPEN * (1 - np.clip(np.arange(1, m + 1) / (m * 0.75), 0, 1)))
        elif ph == 'release':
            width += list(MAX_OPEN * np.clip(np.arange(1, m + 1) / (m * 0.75), 0, 1))
        else:
            width += [0.0] * m
    Ts = np.concatenate(Ts)
    tcp = np.concatenate([Ts[:, :3, 3], [wxyz(R) for R in Ts[:, :3, :3]]], 1)

    out = OUT / name
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / 'nominal.npz', time_s=np.arange(len(tcp)) * DT, phase_id=np.array(phase, np.int16),
                        tcp_command_base=tcp.astype(np.float32), gripper_width_m=np.array(width, np.float32))
    write_usda(out / 'object.usda', mesh)
    init_pose = [*start.tolist(), *wxyz(R0)]
    meta = dict(
        case_id=name, nominal_source='gt', oracle_perception_arm=True,
        gt_used=['HOT3D object CAD mesh', 'HOT3D object 6D trajectory', 'HOT3D UmeTrack hand pose', 'Aria RGB camera pose (view yaw)'],
        clip_key=key, rejected_clips=rejected, run=scr['run'], move_start=a, move_end=b, active_hand=scr['active_hand'],
        phases=PHASES, physics_dt=DT, steps=len(tcp), withdraw_rule=WITHDRAW,
        gripper=dict(stiffness=17.0, damping=1.0, effort_limit=6.0), solver_iterations=64,
        robot_filtered_pairs=json.loads(Path('artifacts/m1_b0/nominal/D01/meta.json').read_text())['robot_filtered_pairs'],
        object=dict(usda='object.usda', initial_pose_world=init_pose, mass_kg=MASS_KG, static_friction=0.9,
                    dynamic_friction=0.7, collision='convexDecomposition', cad_extents_m=mesh.extents.tolist(),
                    size_randomization=True),
        place_displacement_world_m=(place - start).tolist(),
        body_width_at_grasp_m=g['width_m'],
        acceptance=dict(hold_min_object_bottom_m=0.04, hold_max_relative_drift_m=0.015, after_release_max_bottom_m=0.015,
                        release_min_drop_m=0.04, release_min_pad_gap_extra_m=0.005),
        source_result=None, object_feedback_in_nominal=False,
        carry_phases=['hold', 'transport'], two_finger_check=True,
        mesh_sha256=hashlib.sha256((MODELS / f'obj_{oid:06d}.glb').read_bytes()).hexdigest(),
    )
    (out / 'meta.json').write_text(json.dumps(meta, indent=2))
    plan = dict(grasp={k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in g.items()},
                view_yaw_deg=float(np.rad2deg(yaw)), workspace_scale=float(scale),
                demo_displacement_m=d[-1].tolist(), demo_max_radius_m=float(np.linalg.norm(d[:, :2], axis=1).max()),
                demo_duration_s=demo_dur, transport_duration_s=tr_dur, approach_world=app_w.tolist(),
                approach_angle_from_down_deg=float(np.rad2deg(np.arccos(np.clip(-app_w[2], -1, 1)))),
                grasp_tcp=T_grasp.tolist(), place_tcp=T_place.tolist(), place_object_center=place.tolist(),
                dropped_endpoint_height_change_m=float(d[-1, 2]))
    (out / 'plan.json').write_text(json.dumps(plan, indent=1))
    figures(out, name, key, mesh, frames, g, scr, T_grasp, R0, start, carry, Tm(R1, place), tcp, phase)
    print(name, key, f'steps={len(tcp)}', f'scale={scale:.3f}', f'rot={g["rot_deg"]}', f'width={g["width_m"] * 1000:.1f}mm',
          f'raised={raise_m * 1000:.0f}mm tilt={theta:.0f}deg', f'approach_from_down={plan["approach_angle_from_down_deg"]:.0f}deg',
          f'held_frames={len(g["held_frames"])}', flush=True)


def write_usda(path, mesh):
    pts = ', '.join(f'({x:.6f}, {y:.6f}, {z:.6f})' for x, y, z in mesh.vertices)
    idx = ', '.join(str(i) for i in mesh.faces.reshape(-1))
    cnt = ', '.join(['3'] * len(mesh.faces))
    path.write_text(f'''#usda 1.0
(
    defaultPrim = "Object"
    metersPerUnit = 1
    upAxis = "Z"
)

def Xform "Object" (
    prepend apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsMassAPI"]
)
{{
    bool physics:kinematicEnabled = 0
    float physics:mass = {MASS_KG}

    def Mesh "Mesh" (
        prepend apiSchemas = ["PhysicsCollisionAPI", "PhysicsMeshCollisionAPI", "PhysxCollisionAPI", "MaterialBindingAPI"]
    )
    {{
        int[] faceVertexCounts = [{cnt}]
        int[] faceVertexIndices = [{idx}]
        point3f[] points = [{pts}]
        rel material:binding:physics = </Object/PhysicsMaterial>
        uniform token physics:approximation = "convexDecomposition"
        float physxCollision:contactOffset = 0.001
        float physxCollision:restOffset = 0
        color3f[] primvars:displayColor = [(0.85, 0.55, 0.15)]
        uniform token subdivisionScheme = "none"
    }}

    def Material "PhysicsMaterial" (
        prepend apiSchemas = ["PhysicsMaterialAPI"]
    )
    {{
        float physics:dynamicFriction = 0.7
        float physics:restitution = 0
        float physics:staticFriction = 0.9
    }}
}}
''')


def figures(out, name, key, mesh, frames, g, scr, T_grasp, R0, start, carry, T_end, tcp, phase):
    # 1) RGB at the median held frame: GT mesh (cyan), GT thumb/index tips (red/blue), robot pad centre + closing axis.
    i = g['held_frames'][len(g['held_frames']) // 2]
    f = frames[i]
    with tarfile.open(TAR / f'clip-{f["clip"]:06d}.tar') as tar:
        im = cv2.imdecode(np.frombuffer(tar.extractfile(f['key'] + '.image_214-1.jpg').read(), np.uint8), cv2.IMREAD_COLOR)
    cam = camera_from_json(f['cam'])

    def proj(world):
        world = np.atleast_2d(world)
        ok = cam.world_to_eye(world)[:, 2] > 0
        uv = np.full((len(world), 2), np.nan)
        uv[ok] = cam.world_to_window(world[ok])
        return uv

    T = f['T_obj']
    for x, y in proj(mesh.vertices[::max(1, len(mesh.vertices) // 3000)] @ T[:3, :3].T + T[:3, 3]):
        if np.isfinite(x):
            cv2.circle(im, (int(x), int(y)), 1, (255, 255, 0), -1)
    lm = f['landmarks']
    for k, col in ((THUMB, (0, 0, 255)), (INDEX, (255, 0, 0)), (WRIST, (0, 255, 0))):
        x, y = proj(lm[k])[0]
        cv2.circle(im, (int(x), int(y)), 7, col, -1)
    c = T[:3, :3] @ g['center_obj'] + T[:3, 3]
    u = T[:3, :3] @ g['R_obj_tcp'][:, 1]
    p1, p2 = proj(np.array([c - u * g['width_m'] / 2, c + u * g['width_m'] / 2]))
    cv2.line(im, tuple(int(v) for v in p1), tuple(int(v) for v in p2), (0, 255, 255), 3)
    im = cv2.rotate(im, cv2.ROTATE_90_CLOCKWISE)
    for j, txt in enumerate([f'{name}  clip {key}  frame {i}  (GT, oracle arm)',
                             'cyan: GT mesh  red: thumb tip  blue: index tip  green: wrist',
                             f'yellow: robot closing axis (rot {g["rot_deg"]} deg, width {g["width_m"] * 1000:.0f} mm)']):
        cv2.putText(im, txt, (10, 28 + 26 * j), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    cv2.imwrite(str(out / 'grasp_on_rgb.jpg'), im)

    # 2) robot-frame plan: object at start/end, TCP path coloured by phase, gripper frames at grasp/place.
    fig = plt.figure(figsize=(12, 5.5))
    for sp, (el, az) in enumerate([(25, -60), (90, -90)]):
        ax = fig.add_subplot(1, 2, sp + 1, projection='3d')
        for Tobj, col in ((Tm(R0, start), 'tab:blue'), (T_end, 'tab:green')):
            v = mesh.vertices[::max(1, len(mesh.vertices) // 1500)] @ Tobj[:3, :3].T + Tobj[:3, 3]
            ax.scatter(*v.T, s=1, c=col, alpha=0.3)
        ph = np.array(phase)
        for k, colr in zip(range(len(PHASES)), plt.cm.tab20(np.linspace(0, 1, len(PHASES)))):
            sel = tcp[ph == k][::20]
            ax.plot(*sel[:, :3].T, color=colr, lw=2, label=PHASES[k] if sp == 0 else None)
        for Tt in (T_grasp, T_end @ np.linalg.inv(Tm(R0, start)) @ T_grasp):
            for axis, col in zip(range(3), 'rgb'):
                ax.quiver(*Tt[:3, 3], *(Tt[:3, axis] * 0.05), color=col)
        xx, yy = np.meshgrid([0.2, 0.8], [-0.35, 0.35])
        ax.plot_surface(xx, yy, 0 * xx, alpha=0.08, color='gray')
        ax.set_xlim(0.2, 0.8); ax.set_ylim(-0.3, 0.3); ax.set_zlim(0, 0.4)
        ax.set_box_aspect((0.6, 0.6, 0.4)); ax.view_init(el, az)
        ax.set_xlabel('x (m)'); ax.set_ylabel('y (m)')
    fig.legend(loc='center right', fontsize=8)
    fig.suptitle(f'{name}: GT nominal in robot base frame (blue start, green place; TCP axes r/g/b = x/closing/approach)')
    fig.savefig(out / 'plan_3d.png', dpi=110)
    plt.close(fig)


if __name__ == '__main__':
    sys.setrecursionlimit(10000)
    torch.set_num_threads(4)
    for n in sys.argv[1:]:
        build(n)
