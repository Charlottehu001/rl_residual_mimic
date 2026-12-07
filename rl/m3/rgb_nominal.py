"""M3 / RGB nominal: hand line (HaWoR) + object line (SAM 3D + hand-ruler scale v2 + tracker v2d) + camera ego-motion
-> robot TCP commands in the same format as rl/m1/gt_nominal.py, so rl/m1/b0_eval.py replays it unchanged.

Rules (written before running, 2026-10-23). Everything not listed is identical to rl/m1/gt_nominal.py (imported, not copied):
  frame      common world = perception/camera_motion.py world (reference camera, z = predicted table normal);
             object T_world_obj(t) = T_world_cam(t) T_cam_obj(t); hand landmarks likewise. Frames missing any of the three
             are skipped (no infill).
  clip       the same run and input frame as the GT arm (input frame = GT-screened move start: GT motion used for
             clip selection only, charter v2.0 sec.6). Carry window from RGB: first/last frame after the input frame whose
             smoothed object speed > MOVE_SPEED; window ends no later than the last frame with an object pose.
  grasp      as gt_nominal.plan_grasp but on the RGB mesh, with TIP_NEAR_RGB = 30 mm (RGB hand/object errors);
             if fewer than 5 such frames, the 10 carry frames with the smallest max tip distance.
  view yaw   camera position at the carry start in the RGB world.
  geometry   the RGB mesh (0.3-0.7 M faces from SAM 3D) is vertex-clustered on a CLUSTER_M grid for planning only
             (proximity/ray queries on the full mesh took >36 GB RAM); added 2026-10-23 after the first run, no results seen.
  revision 1 (2026-10-23, after seeing the first RGB nominals of the 3 dev objects; disclosed):
    smoothing  RGB object world poses: positions 7-frame running median then 9-frame mean, rotations 9-frame chordal
               mean (single-frame tracker depth jumps of 0.2-1.0 m were turned into TCP jumps).
    min span   the closing line must cross >= MIN_SPAN of the RGB mesh, in the axis grid and in the feasibility search
               (carton_milk got a 1.4 mm span: the line grazed a corner).
  sim world  the simulated object is the HOT3D CAD (the "real" object). Its start pose = the planned RGB-mesh start pose
             composed with the RGB-mesh->CAD relative rotation at the reference frame (GT, used only to build the
             evaluation world), translated so the CAD box centre sits where the RGB mesh box centre is (the robot
             observes the object position itself, as in the GT arm), resting on the table. The place goal is the CAD
             origin carried rigidly with the planned RGB place pose. nominal_source='rgb'.

  oracle     diagnostic arm (--oracle): identical, but the tracker ran with the GT-size scale (geometric-mean CAD extent,
             artifacts/m3_rgb/<case>/oracle_scale.json); nominal_source='rgb_oracle_size', never mixed with the RGB arm.

usage (isaaclab env, repo root):
  PYTHONPATH=tools/hand_tracking_toolkit python -m rl.m3.rgb_nominal [--oracle] can_soup carton_milk bottle_bbq
"""
import hashlib
import json
import os
import shutil
import sys
import tarfile
from pathlib import Path

import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import trimesh
from scipy.ndimage import uniform_filter1d
from scipy.spatial.transform import Rotation, Slerp

import rl.m1.gt_nominal as G

ROOT = Path('artifacts/m3_rgb')
GT_NOM = G.OUT   # nominal_gt, or nominal_gt_v14 under NOMINAL_WITHDRAW=retreat (same move window / object USD)
OUT = Path('artifacts/m3_rgb/nominal_rgb' + ('_v14' if G.WITHDRAW == 'retreat' else ''))
TRACK_RGB = {'can_soup': ROOT / 'can_soup/track_v2d', 'bottle_bbq': ROOT / 'bottle_bbq/track_v2d',
         'carton_milk': Path('artifacts/sam3d_v1/track_v2d/carton_milk_2075_016')}
TIP_NEAR_RGB = 0.030
MOVE_SPEED = 0.05     # m/s, smoothed over 5 frames
CLUSTER_M = 0.003
MIN_SPAN = 0.020
MED_W, MEAN_W = 7, 9
UPRIGHT_FROM_RAW = np.diag([1.0, 1.0, 1.0, 1.0]); UPRIGHT_FROM_RAW[:2, :2] = [[0, -1], [1, 0]]


def cluster_simplify(mesh, cell):
    q = np.round(mesh.vertices / cell).astype(np.int64)
    _, inv = np.unique(q, axis=0, return_inverse=True); inv = inv.reshape(-1)
    V = np.zeros((inv.max() + 1, 3)); np.add.at(V, inv, mesh.vertices); V /= np.bincount(inv)[:, None]
    F = inv[mesh.faces]
    F = F[(F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 0] != F[:, 2])]
    F = F[np.unique(np.sort(F, axis=1), axis=0, return_index=True)[1]]
    return trimesh.Trimesh(V, F, process=False)


VARIANT = ''   # '' (RGB arm) or '_oracle' (GT-size diagnostic)


def load_world(name):
    d = ROOT / name
    TRACK = {k: Path(str(v) + VARIANT) if VARIANT else v for k, v in TRACK_RGB.items()}
    TRACK.setdefault(name, d / f'track_v2d{VARIANT}')   # other cases, e.g. dev explorations named <object>__<tag>
    if VARIANT and name == 'carton_milk':
        TRACK['carton_milk'] = ROOT / 'carton_milk/track_v2d_oracle'
    tr = json.load(open(TRACK[name] / 'track.json'))
    npz = np.load(TRACK[name] / 'object_mesh_metric.npz')
    mesh = cluster_simplify(trimesh.Trimesh(npz['vertices'], npz['faces'], process=False), CLUSTER_M)
    cam = np.load(d / f'camera{VARIANT}/camera_motion.npz'); Tw = {int(f): T for f, T in zip(cam['frames'], cam['T_world_from_cam'])}
    hands = np.load(d / 'hands/hands.npz'); H = {int(f): v for f, v in zip(hands['frames'], hands['landmarks_thumb_index_wrist'])}
    HV = {int(f): v for f, v in zip(hands['frames'], hands['vertices'])} if 'vertices' in hands.files else {}
    off = json.load(open(d / 'local/offset.json'))['run_offset'] if (d / 'local/offset.json').exists() else 0
    tr['start_frame'] += off
    tr['_track_dir'] = str(TRACK[name])
    frames = {}
    for p in tr['poses']:
        f = p['frame'] + off
        if 'R_cam_from_obj' not in p or f not in Tw:
            continue
        T_co = G.Tm(np.array(p['R_cam_from_obj']), np.array(p['t_cam_from_obj_m']))
        e = dict(frame=f, T_obj=Tw[f] @ T_co, T_cam_obj=T_co, cam_pos=Tw[f][:3, 3])
        if f in H:
            lm = np.zeros((6, 3)); lw = H[f] @ Tw[f][:3, :3].T + Tw[f][:3, 3]
            lm[G.THUMB], lm[G.INDEX], lm[G.WRIST] = lw
            e['landmarks'] = lm
        if f in HV:
            e['hand_verts'] = HV[f] @ Tw[f][:3, :3].T + Tw[f][:3, 3]
        frames[f] = e
    smooth_world(frames)
    return mesh, frames, tr, str(hands['side'])


def smooth_world(frames):
    fs = sorted(frames)
    P = np.array([frames[f]['T_obj'][:3, 3] for f in fs]); Rs = np.array([frames[f]['T_obj'][:3, :3] for f in fs])
    n = len(fs); h1, h2 = MED_W // 2, MEAN_W // 2
    Pm = np.array([np.median(P[max(0, i - h1):i + h1 + 1], 0) for i in range(n)])
    Ps = np.array([Pm[max(0, i - h2):i + h2 + 1].mean(0) for i in range(n)])
    for i, f in enumerate(fs):
        M = Rs[max(0, i - h2):i + h2 + 1].mean(0)
        U, _, Vt = np.linalg.svd(M); R = U @ Vt
        if np.linalg.det(R) < 0:
            U[:, -1] *= -1; R = U @ Vt
        T = G.Tm(R, Ps[i]); e = frames[f]
        e['T_obj_raw'] = e['T_obj']; e['T_obj'] = T


def carry_window(frames, start):
    fs = sorted(f for f in frames if f >= start)
    fs = [f for i, f in enumerate(fs) if i == 0 or f - fs[i - 1] <= 4]          # contiguous (gaps <= 3 frames) from start
    P = np.array([frames[f]['T_obj'][:3, 3] for f in fs])
    t = np.array(fs) / G.FPS
    Ps = uniform_filter1d(P, 5, axis=0)
    v = np.linalg.norm(np.gradient(Ps, t, axis=0), axis=1)
    moving = np.nonzero(v > MOVE_SPEED)[0]
    if len(moving) < 3:
        raise ValueError('object never moves in the RGB trajectory')
    return fs, fs[moving[0]], fs[moving[-1]], v


def rgb_plan_grasp(mesh, frames, fs):
    q = trimesh.proximity.ProximityQuery(mesh)
    rows = []
    for f in fs:
        e = frames[f]
        if 'landmarks' not in e:
            continue
        T = e['T_obj']; lo = (e['landmarks'] - T[:3, 3]) @ T[:3, :3]
        d = np.abs(q.signed_distance(lo[[G.THUMB, G.INDEX]]))
        rows.append((float(d.max()), f, lo[G.THUMB], lo[G.INDEX], lo[G.WRIST]))
    held = [r for r in rows if r[0] < TIP_NEAR_RGB]
    rule = 'tips within %.0f mm' % (TIP_NEAR_RGB * 1000)
    if len(held) < 5:
        held = sorted(rows)[:10]; rule = '10 frames with smallest max tip distance'
    th, ix, wr = (np.median(np.array([h[k] for h in held]), axis=0) for k in (2, 3, 4))
    c = (th + ix) / 2
    u0 = (ix - th) / np.linalg.norm(ix - th)
    a0 = c - wr
    app = a0 - (a0 @ u0) * u0; app /= np.linalg.norm(app)
    widths = {}
    for deg in G.ROT_GRID:
        u = Rotation.from_rotvec(np.deg2rad(deg) * app).apply(u0)
        widths[deg], centre = G.surface_span(mesh, c, u)
        if MIN_SPAN <= widths[deg] <= G.FIT_WIDTH:
            break
    else:
        if os.environ.get('U_PLACEHOLDER_GRASP') != '1':
            raise ValueError(f'no closing axis fits: {widths}')
        # U-pipeline v1.1 (post-hoc, 2026-11-04): the human closing line misses the RGB mesh; keep the demo's object motion
        # with a PLACEHOLDER grasp at the mesh box centre (the U-pipeline replaces the grasp; this one is never executed
        # unless it wins the proxy rehearsal as candidate 'kh').
        deg, centre = 0, (mesh.bounds[0] + mesh.bounds[1]) / 2; u = u0; widths['placeholder'] = True
    return dict(center_obj=centre, tip_midpoint_obj=c, R_obj_tcp=np.stack([np.cross(u, app), u, app], 1), rot_deg=deg,
                width_m=widths[deg], widths=widths, held_frames=[h[1] for h in held], held_rule=rule,
                held_tip_dist_mm=[round(h[0] * 1000, 1) for h in held], human_tip_gap_m=float(np.linalg.norm(ix - th)),
                closing_axis_human_obj=u0.tolist(), approach_obj=app.tolist())


def gt_cam_from_obj(run, run_frame, oid):
    """GT pose of the object in the upright pinhole camera at one frame (evaluation-world construction only)."""
    clip, f = run[run_frame // 150], run_frame % 150
    with tarfile.open(G.TAR / f'clip-{clip:06d}.tar') as tar:
        cj = json.load(tar.extractfile(f'{f:06d}.cameras.json'))['214-1']['T_world_from_camera']
        oj = json.load(tar.extractfile(f'{f:06d}.objects.json'))[str(oid)]
        oj = oj[0] if isinstance(oj, list) else oj
    return UPRIGHT_FROM_RAW @ np.linalg.inv(G.T_of(cj)) @ G.T_of(oj['T_world_from_object'])


def build(name):
    base = name.split('__')[0]
    gmeta = json.loads((GT_NOM / base / 'meta.json').read_text())
    oid = G.IDS[base]
    mesh, frames, tr, side = load_world(name)
    track_dir = tr['_track_dir']
    start_frame = gmeta['move_start']
    fs, a, b, speed = carry_window(frames, start_frame)
    win = [f for f in fs if a <= f <= b]
    g = rgb_plan_grasp(mesh, frames, win)

    # ---- workspace mapping (as gt_nominal) ----
    p0 = frames[a]['T_obj'][:3, 3]
    v = (p0 - frames[a]['cam_pos'])[:2]
    yaw = -np.arctan2(v[1], v[0])
    Rz = Rotation.from_euler('z', yaw).as_matrix()
    traj = [Rz @ frames[f]['T_obj'][:3, :3] for f in win]
    d = np.array([Rz @ (frames[f]['T_obj'][:3, 3] - p0) for f in win])
    mid = 0.5 * (d[0, :2] + d[-1, :2])
    scale = min(1.0, G.WORK_R / np.linalg.norm(d[:, :2] - mid, axis=1).max())
    # Hand-carried rotation (HAND_ROT=1, module C 2026-12-07): while the object is in the hand it is mostly hidden, so its rotation
    # change over the carry is taken from the hand (rigid-grasp assumption; ZeroMimic, arXiv 2503.23877): rigid Kabsch fit of the
    # HaWoR hand vertices between the carry start and each frame, applied to the object's rotation at the carry start.
    hand_rot_frames = None
    if os.environ.get('HAND_ROT') == '1':
        ref = next((f for f in win if 'hand_verts' in frames[f]), None)
        if ref is not None:
            A = frames[ref]['hand_verts']; a_c = A - A.mean(0); last = np.eye(3); new = []; hand_rot_frames = 0
            R_ref = Rz @ frames[ref]['T_obj'][:3, :3]
            for f, R_old in zip(win, traj):
                if f < ref:
                    new.append(R_ref); continue
                if 'hand_verts' in frames[f]:
                    B = frames[f]['hand_verts']; U, _, Vt = np.linalg.svd((B - B.mean(0)).T @ a_c)
                    last = U @ np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))]) @ Vt; hand_rot_frames += 1
                new.append(Rz @ last @ Rz.T @ R_ref)
            Rs_ = np.array(new); h2_ = 3                           # light temporal smoothing (chordal mean, window 7)
            traj = []
            for i in range(len(Rs_)):
                U, _, Vt = np.linalg.svd(Rs_[max(0, i - h2_):i + h2_ + 1].mean(0)); traj.append(U @ np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))]) @ Vt)
    # Upright-placement prior (PLACE_UPRIGHT=1, module C/E 2026-12-07): the object rests on the table at the start and must rest again
    # after release, so the face that was down is put down again. The tracked rotation keeps its yaw; its tilt at the place pose
    # (tracking error while the hand occludes the object) is removed by the smallest rotation Q, blended in linearly over the carry.
    place_tilt_deg = None
    if os.environ.get('PLACE_UPRIGHT') == '1':
        up = traj[-1] @ traj[0].T @ np.array([0, 0, 1.0])
        place_tilt_deg = float(np.degrees(np.arccos(np.clip(up[2], -1, 1))))
        if 1e-3 < place_tilt_deg <= 60:
            ax = np.cross(up, [0, 0, 1.0]); ax /= np.linalg.norm(ax)
            tn_ = (np.array(win) - win[0]) / (win[-1] - win[0])
            traj = [Rotation.from_rotvec(ax * np.radians(place_tilt_deg) * t).as_matrix() @ R for t, R in zip(tn_, traj)]
    R0, R1 = traj[0], traj[-1]
    z0, z1 = G.rest_center_z(mesh, R0), G.rest_center_z(mesh, R1)
    start = np.array([G.CENTER_XY[0] - scale * mid[0], G.CENTER_XY[1] - scale * mid[1], z0])
    tn = (np.array(win) - win[0]) / (win[-1] - win[0])
    hump = scale * (d[:, 2] - tn * d[-1, 2])
    obj_carry = np.stack([start[0] + scale * d[:, 0], start[1] + scale * d[:, 1], z0 + G.CARRY_H + tn * (z1 - z0) + hump], 1)
    place = np.array([obj_carry[-1, 0], obj_carry[-1, 1], z1 + G.PLACE_HOVER])

    # ---- grasp feasibility on the RGB mesh (as gt_nominal) ----
    Gm = G.Tm(g['R_obj_tcp'], g['center_obj'])
    T_obj = G.Tm(R0, start)
    Tw = T_obj @ Gm
    u = Tw[:3, 1].copy(); u[2] = 0; u /= np.linalg.norm(u)
    app = Tw[:3, 2] - (Tw[:3, 2] @ u) * u; app /= np.linalg.norm(app)
    human_theta = np.degrees(np.arccos(np.clip(-app[2], -1, 1)))
    side_v = app.copy(); side_v[2] = 0
    side_v = side_v / np.linalg.norm(side_v) if np.linalg.norm(side_v) > 1e-6 else np.cross(u, [0, 0, 1.])
    centre_w0 = Tw[:3, 3]
    com_w = T_obj[:3, :3] @ (mesh.centroid if mesh.is_volume else mesh.vertices.mean(0)) + T_obj[:3, 3]
    g['com_shift_m'] = float(com_w[2] - centre_w0[2])
    centre_w0 = centre_w0 + np.array([0, 0, g['com_shift_m']])
    feas = G.GripperClearance(mesh, T_obj)
    tried, chosen = [], None
    for theta in sorted(G.TILT_GRID_DEG, key=lambda t: abs(t - human_theta)):
        th = np.radians(theta)
        app_t = -np.array([0, 0, 1.]) * np.cos(th) + side_v * np.sin(th)
        Rg = np.stack([np.cross(u, app_t), u, app_t], 1)
        for raise_m in G.RAISE_GRID_M:
            c = centre_w0 + np.array([0, 0, raise_m])
            w, c_line = feas.span(c, u)
            if not np.isfinite(w) or w > G.FIT_WIDTH or w < MIN_SPAN:
                tried.append((theta, float(raise_m), 'width %.3f' % w)); continue
            ok, why = feas.check(G.Tm(Rg, c_line))
            tried.append((theta, float(raise_m), why))
            if ok:
                chosen = (theta, float(raise_m), w, G.Tm(Rg, c_line)); break
        if chosen:
            break
    if not chosen and os.environ.get('U_PLACEHOLDER_GRASP') == '1':   # U-pipeline v1.1 placeholder (see rgb_plan_grasp)
        th = np.radians(human_theta); app_t = -np.array([0, 0, 1.]) * np.cos(th) + side_v * np.sin(th)
        chosen = (float(human_theta), 0.0, 0.05, G.Tm(np.stack([np.cross(u, app_t), u, app_t], 1), centre_w0))
        g['placeholder_grasp'] = True
    if not chosen:
        raise ValueError('no feasible tilt/raise: ' + '; '.join(f'{t}/{r:.3f}:{w}' for t, r, w in tried[-12:]))
    theta, raise_m, w, Tw = chosen
    g.update(width_m=w, tilt_from_down_deg=float(theta), human_approach_from_down_deg=float(human_theta), raised_m=raise_m,
             feasibility_tried=len(tried))
    Gm = np.linalg.inv(T_obj) @ Tw
    Gm[:3, 3] += (G.TCP_OFFSET_Z - G.PAD_CENTER_Z) * Gm[:3, 2]

    # ---- TCP key poses and phases (as gt_nominal) ----
    T_grasp = T_obj @ Gm
    T_pre = T_grasp.copy(); T_pre[:3, 3] -= 0.10 * T_grasp[:3, 2]; T_pre[2, 3] = max(T_pre[2, 3], T_grasp[2, 3] + 0.03)
    T_lift = T_grasp.copy(); T_lift[2, 3] += G.CARRY_H
    T_home = G.Tm(Rotation.from_quat([*G.HOME_TCP[4:], G.HOME_TCP[3]]).as_matrix(), G.HOME_TCP[:3])
    T_place = G.Tm(R1, place) @ Gm
    T_back, T_out = G.withdraw_poses(T_place)
    demo_dur = (win[-1] - win[0]) / G.FPS
    tr_dur = max(demo_dur, 3.0)
    n_tr = int(round(tr_dur / G.DT))
    s = np.arange(1, n_tr + 1) / n_tr
    sl = Slerp(tn, Rotation.from_matrix(traj))
    pos = np.stack([np.interp(s, tn, obj_carry[:, k]) for k in range(3)], 1)
    carry = np.array([G.Tm(R, p) @ Gm for R, p in zip(sl(s).as_matrix(), pos)])
    DUR = G.DUR
    segs = dict(
        settle=np.repeat(T_home[None], int(round(DUR['settle'] / G.DT)), 0),
        approach_above=G.segment(T_home, T_pre, DUR['approach_above']), descend=G.segment(T_pre, T_grasp, DUR['descend']),
        close=np.repeat(T_grasp[None], int(round(DUR['close'] / G.DT)), 0), lift=G.segment(T_grasp, T_lift, DUR['lift']),
        hold=np.repeat(T_lift[None], int(round(DUR['hold'] / G.DT)), 0), transport=carry,
        lower_place=G.segment(carry[-1], T_place, DUR['lower_place']),
        release=np.repeat(T_place[None], int(round(DUR['release'] / G.DT)), 0),
        after_release=np.repeat(T_place[None], int(round(DUR['after_release'] / G.DT)), 0),
        withdraw=G.withdraw_segment(T_place, T_back, T_out),
        observe_clear=np.repeat(T_out[None], int(round(DUR['observe_clear'] / G.DT)), 0))
    Ts, phase, width = [], [], []
    for i, ph in enumerate(G.PHASES):
        m = len(segs[ph]); Ts.append(segs[ph]); phase += [i] * m
        if ph in ('settle', 'approach_above', 'descend', 'after_release', 'withdraw', 'observe_clear'):
            width += [G.MAX_OPEN] * m
        elif ph == 'close':
            width += list(G.MAX_OPEN * (1 - np.clip(np.arange(1, m + 1) / (m * 0.75), 0, 1)))
        elif ph == 'release':
            width += list(G.MAX_OPEN * np.clip(np.arange(1, m + 1) / (m * 0.75), 0, 1))
        else:
            width += [0.0] * m
    Ts = np.concatenate(Ts)
    tcp = np.concatenate([Ts[:, :3, 3], [G.wxyz(R) for R in Ts[:, :3, :3]]], 1)

    # ---- evaluation world: the HOT3D CAD at the planned pose (GT relative rotation at the reference frame only) ----
    cad = trimesh.load(G.MODELS / f'obj_{oid:06d}.glb', force='mesh')
    ref = tr['start_frame']
    T_rc = np.linalg.inv(frames[ref]['T_cam_obj']) @ gt_cam_from_obj(gmeta['run'], ref, oid)   # RGB-mesh frame -> CAD frame
    c_rgb = (mesh.bounds[0] + mesh.bounds[1]) / 2; c_cad = (cad.bounds[0] + cad.bounds[1]) / 2
    T_rc[:3, 3] = c_rgb - T_rc[:3, :3] @ c_cad                 # box centres coincide
    T_true0 = T_obj @ T_rc
    zc = -float((cad.vertices @ T_true0[:3, :3].T + T_true0[:3, 3])[:, 2].min()) + G.REST_EPS
    T_true0[2, 3] += zc
    T_true_place = G.Tm(R1, place) @ T_rc
    init_pose = [*T_true0[:3, 3].tolist(), *G.wxyz(T_true0[:3, :3])]

    out = Path(str(OUT) + VARIANT) / name
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / 'nominal.npz', time_s=np.arange(len(tcp)) * G.DT, phase_id=np.array(phase, np.int16),
                        tcp_command_base=tcp.astype(np.float32), gripper_width_m=np.array(width, np.float32))
    shutil.copy(GT_NOM / base / 'object.usda', out / 'object.usda')
    meta = dict(gmeta)
    meta.update(
        case_id=name, nominal_source='rgb' + ('_oracle_size' if VARIANT else ''), oracle_perception_arm=False, withdraw_rule=G.WITHDRAW,
        gt_used=['GT object motion: clip selection and input frame (charter v2.0 sec.6c)',
                 'HOT3D CAD + GT object pose at the reference frame: simulated "real" object and its rotation relative to the '
                 'RGB mesh (evaluation world only, not used by the plan)'] + (['GT CAD size for the tracked mesh scale (diagnostic arm)'] if VARIANT else []),
        perception=dict(hand='HaWoR (perception/hand_track_window.py)', hand_side=side,
                        object='SAM 3D + hand-ruler v2 + tracker v2d', track_dir=track_dir,
                        camera='perception/camera_motion.py', reference_frame=ref),
        move_start=a, move_end=b, move_window_rule=f'smoothed RGB object speed > {MOVE_SPEED} m/s',
        place_displacement_world_m=(T_true_place[:3, 3] - T_true0[:3, 3]).tolist(),
        body_width_at_grasp_m=g['width_m'],
        rgb_mesh_extents_m=mesh.extents.tolist(),
    )
    meta['object'] = dict(gmeta['object'], initial_pose_world=init_pose)
    (out / 'meta.json').write_text(json.dumps(meta, indent=2))
    plan = dict(grasp={k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in g.items()},
                view_yaw_deg=float(np.rad2deg(yaw)), workspace_scale=float(scale), demo_displacement_m=d[-1].tolist(),
                place_tilt_removed_deg=place_tilt_deg, demo_duration_s=demo_dur, transport_duration_s=tr_dur, grasp_tcp=T_grasp.tolist(), place_tcp=T_place.tolist(),
                rgb_mesh_start=T_obj.tolist(), cad_start=T_true0.tolist(), rgb_to_cad=T_rc.tolist(),
                carry_frames=win, speed_mps=dict(zip([int(f) for f in fs], np.round(speed, 3).tolist())))
    (out / 'plan.json').write_text(json.dumps(plan, indent=1))
    np.savez_compressed(out / 'rgb_world.npz', obj_frames=np.array(fs), obj_pos_world=np.array([frames[f]['T_obj'][:3, 3] for f in fs]),
                        cam_pos_world=np.array([frames[f]['cam_pos'] for f in fs]))
    print(name, f'window {a}-{b}', f'steps={len(tcp)}', f'scale={scale:.3f}', f'rot={g["rot_deg"]}',
          f'width={g["width_m"] * 1000:.1f}mm', f'tilt={theta:.0f}', f'held={len(g["held_frames"])} ({g["held_rule"]})', flush=True)
    return out


if __name__ == '__main__':
    sys.setrecursionlimit(10000)
    names = sys.argv[1:]
    if names and names[0] == '--oracle':
        VARIANT = '_oracle'; names = names[1:]
    for n in names:
        build(n)
