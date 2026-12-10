"""Requirement doc WP4: hand skeleton -> parallel gripper, written as the document specifies ("我们的版本").

  TCP position   thumb-tip / index-tip midpoint, then the contact-driven correction: aligned to the midpoint of the two
                 contact regions on the object surface (thumb side / index side)
  closing axis   thumb tip -> index tip
  approach axis  palm normal (wrist, index root, pinky root), made orthogonal to the closing axis
  gripper width  fingertip distance minus a finger-thickness compensation, limited to 0-85 mm
  contact        hand-mesh vertices within CONTACT_THR of the object mesh, grouped per finger (distal phalanx); smoothed in time;
                 contact start / end events
  timing         slow (min-jerk) segments before and after contact; resampled to the control rate
  feasibility    static filter here (gripper/table/object clearance, width that fits); IK / joint-limit / velocity checks are
                 measured in the replay (rl.m2.eval --feas) and written back by rl/m1/req_feasibility.py
  output         <out>/<name>/reference.npz (per control step: TCP pose, gripper width, reference object pose, phase label;
                 per demo frame: contact points per finger, object pose) + nominal.npz / meta.json for the replay tools

Everything not named in the document (workspace placement, phase durations, carry path = demonstrated object path) is kept
identical to rl/m1/gt_nominal.py so the two mappings can be compared with one variable changed.
Uses dataset GT (object mesh + pose, hand pose): requirement doc WP3 allows GT first; outputs are labelled nominal_source='gt'.

usage (isaaclab env):
  NOMINAL_WITHDRAW=retreat PYTHONPATH=tools/hand_tracking_toolkit python -m rl.m1.req_nominal carton_milk bottle_bbq carton_oj
"""
import hashlib
import json
import os
import sys
import tarfile
from pathlib import Path

import cv2
import numpy as np
import torch
import trimesh
from scipy.ndimage import median_filter
from scipy.spatial.transform import Rotation, Slerp

from hand_tracking_toolkit.camera import from_json as camera_from_json
from hand_tracking_toolkit.hand_models.umetrack_hand_model import UmeTrackHandPose, forward_kinematics, from_json

from rl.m1 import gt_nominal as G
from rl.m1 import req_kin as K

OUT = Path(os.environ.get('REQ_OUT', 'artifacts/req_wp4/nominal_req_v3'))
CONTACT_THR = 0.005        # m, requirement doc WP3: hand-mesh vertices closer than this to the object mesh are contact
SQUEEZE = 0.010            # m, commanded closed width = object width at the contact line minus this (position drive -> grip force)
OPEN_MARGIN = 0.006        # m, minimum pad clearance per side when the fingers pass the object
ALIGN_MAX_DEG = 30.0       # the antipodal alignment may turn the closing axis by at most this much
TILT_STEP_DEG = 5.0
FLIP = os.environ.get('REQ_FLIP') == '1'   # the same grasp with the gripper turned 180 deg about its approach axis (symmetric fingers)
PRE_WINDOW = 30            # demo frames (1 s) before the first contact used for the pre-grasp opening
FINGERS = ['thumb', 'index', 'middle', 'ring', 'pinky']
WRIST, INDEX_ROOT, PINKY_ROOT = 5, 8, 17      # canonical UmeTrack landmarks (hand_tracking_toolkit/metrics.py)


def load_run(run, oid, side):
    """gt_nominal.load_run plus the skinned hand mesh and the vertex -> fingertip-bone labels."""
    frames, tipbone, vbone = [], None, None
    for c in run:
        with tarfile.open(G.TAR / f'clip-{c:06d}.tar') as tar:
            read = lambda n: json.load(tar.extractfile(n))  # noqa: E731
            shape = from_json(read('__hand_shapes.json__')['umetrack'])
            if tipbone is None:
                w, idx = shape.landmark_rest_bone_weights, shape.landmark_rest_bone_indices
                tipbone = [int(idx[f][int(w[f].argmax())]) for f in range(5)]          # bone that carries each fingertip landmark
                vbone = shape.dense_bone_weights.argmax(-1).numpy()                     # dominant bone of every mesh vertex
            for n in sorted(x for x in tar.getnames() if x.endswith('.objects.json')):
                key = n.split('.')[0]
                f = dict(clip=c, key=key, T_obj=G.T_of(read(n)[str(oid)][0]['T_world_from_object']))
                h = read(key + '.hands.json').get(side)
                if h and 'umetrack_pose' in h:
                    hp = h['umetrack_pose']
                    pose = UmeTrackHandPose(torch.tensor(int(side == 'right')), torch.tensor(hp['joint_angles']),
                                            torch.tensor(G.T_of(hp['T_world_from_wrist']), dtype=torch.float32))
                    lm, verts, _ = forward_kinematics(pose, shape)
                    f['landmarks'] = lm[0].numpy().astype(float) if lm.ndim == 3 else lm.numpy().astype(float)
                    f['verts'] = verts[0].numpy().astype(float) if verts.ndim == 3 else verts.numpy().astype(float)
                f['cam'] = read(key + '.cameras.json')['214-1']
                frames.append(f)
    return frames, tipbone, vbone


def contacts(mesh, frames, tipbone, vbone, lo_f, hi_f):
    """Per demo frame and finger: object-frame contact points (hand-mesh vertices of the distal phalanx within CONTACT_THR)."""
    q = trimesh.proximity.ProximityQuery(mesh)
    per = {}
    for i in range(max(0, lo_f), min(len(frames), hi_f + 1)):
        f = frames[i]
        if 'verts' not in f:
            continue
        T = f['T_obj']
        vo = (f['verts'] - T[:3, 3]) @ T[:3, :3]
        near = np.linalg.norm(vo - vo.mean(0), axis=1) < 1e9
        d = np.full(len(vo), np.inf)
        cand = np.isin(vbone, tipbone)
        d[cand] = np.abs(q.signed_distance(vo[cand]))
        per[i] = {FINGERS[k]: vo[(vbone == tipbone[k]) & (d < CONTACT_THR) & near] for k in range(5)}
    return per


def events(per, a, b):
    """Smoothed thumb+index contact flag -> (frames in contact, contact start, contact end)."""
    idx = sorted(per)
    raw = np.array([len(per[i]['thumb']) > 0 and len(per[i]['index']) > 0 for i in idx], float)
    sm = median_filter(raw, size=5, mode='nearest') > 0.5
    held = [i for i, s in zip(idx, sm) if s and a <= i <= b and len(per[i]['thumb']) and len(per[i]['index'])]
    on = [i for i, s in zip(idx, sm) if s]
    return held, (on[0] if on else None), (on[-1] if on else None), dict(zip(idx, sm.tolist()))


def plan_grasp(mesh, frames, per, held, start_f):
    q = trimesh.proximity.ProximityQuery(mesh)

    def obj(i, k):
        T = frames[i]['T_obj']
        return (frames[i]['landmarks'][k] - T[:3, 3]) @ T[:3, :3]

    th = np.median([obj(i, G.THUMB) for i in held], 0)
    ix = np.median([obj(i, G.INDEX) for i in held], 0)
    wr, ir, pr = (np.median([obj(i, k) for i in held], 0) for k in (WRIST, INDEX_ROOT, PINKY_ROOT))
    tip_gap = float(np.median([np.linalg.norm(obj(i, G.INDEX) - obj(i, G.THUMB)) for i in held]))
    c_tip = (th + ix) / 2                                    # WP4: TCP = thumb / index tip midpoint
    u = (ix - th) / np.linalg.norm(ix - th)                  # WP4: closing axis = thumb -> index
    n = np.cross(ir - wr, pr - wr); n /= np.linalg.norm(n)   # WP4: palm normal from wrist, index root, pinky root
    if n @ (c_tip - (wr + ir + pr) / 3) < 0:                 # sign: out of the palm, towards the held object
        n = -n
    app = n - (n @ u) * u; app /= np.linalg.norm(app)
    wrist_dir = (c_tip - wr) - ((c_tip - wr) @ u) * u; wrist_dir /= np.linalg.norm(wrist_dir)   # the older rule, for the record
    # WP4 contact-driven correction: TCP onto the midpoint of the two contact regions on the surface
    ct = q.on_surface([np.concatenate([per[i]['thumb'] for i in held]).mean(0)])[0][0]
    ci = q.on_surface([np.concatenate([per[i]['index'] for i in held]).mean(0)])[0][0]
    c_con = (ct + ci) / 2
    width, c_line = G.surface_span(mesh, c_con, u)           # a parallel gripper closes symmetrically: centre on the object span
    rot = 0
    widths = {0: width}
    if not np.isfinite(width) or width > G.FIT_WIDTH:        # feasibility: the human closing line does not fit an 85 mm gripper
        for rot in G.ROT_GRID[1:]:
            u2 = Rotation.from_rotvec(np.deg2rad(rot) * app).apply(u)
            widths[rot], c2 = G.surface_span(mesh, c_con, u2)
            if widths[rot] <= G.FIT_WIDTH:
                u, width, c_line = u2, widths[rot], c2
                break
        else:
            raise ValueError(f'no closing axis fits: {widths}')
    comp = max(0.0, tip_gap - width)                         # finger-thickness compensation measured on the demonstration itself
    pre = [np.linalg.norm(frames[i]['landmarks'][G.INDEX] - frames[i]['landmarks'][G.THUMB])
           for i in range(max(0, start_f - PRE_WINDOW), start_f) if 'landmarks' in frames[i]]
    open_human = float(max(pre)) - comp if pre else np.nan
    open_cmd = float(np.clip(open_human if np.isfinite(open_human) else G.MAX_OPEN, 0, G.MAX_OPEN))
    widened = open_cmd < width + 2 * OPEN_MARGIN             # feasibility: the pads must pass the object
    if widened:
        open_cmd = float(min(G.MAX_OPEN, width + 2 * OPEN_MARGIN))
    close_cmd = float(np.clip(width - SQUEEZE, 0, G.MAX_OPEN))
    R = np.stack([np.cross(u, app), u, app], 1)
    return dict(center_obj=c_line, R_obj_tcp=R, width_m=float(width), rot_deg=rot, widths=widths,
                tip_midpoint_obj=c_tip, contact_midpoint_obj=c_con, thumb_contact_obj=ct, index_contact_obj=ci,
                tip_to_contact_shift_m=float(np.linalg.norm(c_con - c_tip)), contact_to_line_centre_shift_m=float(np.linalg.norm(c_line - c_con)),
                human_tip_gap_m=tip_gap, thickness_comp_m=float(comp), open_human_m=open_human, open_cmd_m=open_cmd,
                open_widened_by_filter=bool(widened), close_cmd_m=close_cmd,
                palm_normal_obj=n, approach_obj=app, closing_axis_obj=u,
                palm_vs_wrist_rule_deg=float(np.degrees(np.arccos(np.clip(app @ wrist_dir, -1, 1)))),
                held_frames=held)


PALM_PART, PALM_CLEAR, PALM_BACK_MAX = 'collision_0', 0.015, 0.012   # gripper base to object >= 15 mm; pads stay on the contact line
                                                                      # (back-off at most 12 mm, pad half-length is 19 mm)
STABLE_PLACE = os.environ.get('REQ_STABLE_PLACE', '1') == '1'
YAW_ROBUST = os.environ.get('REQ_YAW_ROBUST', '0') == '1'   # v5: heading search also scores the +-30 deg start-yaw perturbations


def stable_rest(mesh, R, max_deg=15.0):
    """Placed orientation -> nearest orientation in which the object rests on a flat support face (feasibility of the placed
    pose: an object released on an edge tips over and pushes the still-open fingers). Support face = the largest convex-hull
    facet whose outward normal is within max_deg of straight down; the rotation is the smallest one that levels it."""
    hull = mesh.convex_hull
    nrm = hull.facets_normal @ R.T
    ang = np.degrees(np.arccos(np.clip(-nrm[:, 2], -1, 1)))
    ok = np.nonzero(ang < max_deg)[0]
    if not len(ok):
        return R
    n = nrm[ok[np.argmax(hull.facets_area[ok])]]
    ax = np.cross(n, [0, 0, -1.0]); sn = np.linalg.norm(ax)
    if sn < 1e-6:
        return R
    return Rotation.from_rotvec(ax / sn * np.arcsin(min(sn, 1.0))).as_matrix() @ R


def feasible_pose(mesh, T_obj, g):
    """Static feasibility filter (gripper parts vs object / table, width that fits). The mapped pose is tried first; if it
    fails, the smallest correction that passes is taken, searched so that the contact position is kept as long as possible
    (requirement doc WP4: the grasp point stays on the real contact position):
      raise (outer loop, 0 first)  x  closing axis as mapped, then aligned with the surface normals at the two contact
      regions (antipodal alignment for flat rigid pads, at most ALIGN_MAX_DEG)  x  approach rotated about the closing axis
      towards straight down in TILT_STEP_DEG steps (pads stay on the contact line).
    Returns (pad-centre pose in world, record)."""
    feas = G.GripperClearance(mesh, T_obj)
    R0w = T_obj[:3, :3]
    c_w = R0w @ g['contact_midpoint_obj'] + T_obj[:3, 3]
    u0, app0 = R0w @ g['closing_axis_obj'], R0w @ g['approach_obj']
    nt = mesh.face_normals[trimesh.proximity.closest_point(mesh, [g['thumb_contact_obj']])[2][0]]
    ni = mesh.face_normals[trimesh.proximity.closest_point(mesh, [g['index_contact_obj']])[2][0]]
    ua = R0w @ (ni - nt); ua /= np.linalg.norm(ua)
    if os.environ.get('REQ_PERCEPTION') and os.environ.get('REQ_ANTIPODAL', '1') == '1':   # REQ_ANTIPODAL=0 + REQ_HAND_CONTACT=0 = the uncorrected mapping (nominal_own_v1)
        # own perception: each contact is one snapped point, so one of the two normals can sit on an edge bevel (milk carton: index contact
        # 2 mm from a vertical edge -> diagonal normal). Antipodal test over the three candidates {ni - nt, -nt, ni}: the axis whose two
        # surface crossings through the contact midpoint have normals most parallel to it (flat pads need opposing faces).
        def anti(uw):
            uo = R0w.T @ uw; w_, cl = G.surface_span(mesh, g['contact_midpoint_obj'], uo)
            if not np.isfinite(w_):
                return -1.0
            ends = np.stack([cl - uo * w_ / 2, cl + uo * w_ / 2]); nn = mesh.face_normals[trimesh.proximity.closest_point(mesh, ends)[2]]
            return float(min(abs(nn[0] @ uo), abs(nn[1] @ uo)))
        cands = [ua, R0w @ -nt, R0w @ ni]; cands = [c_ if c_ @ u0 > 0 else -c_ for c_ in cands]
        ua = max(cands, key=anti)
    align_deg = float(np.degrees(np.arccos(np.clip(u0 @ ua, -1, 1))))
    tried = []
    for raise_m in G.RAISE_GRID_M:
        for aligned in (False, True):
            if aligned and align_deg > ALIGN_MAX_DEG:
                continue
            u = ua if aligned else u0
            app = app0 - (app0 @ u) * u; app /= np.linalg.norm(app)
            sgn = 1.0 if Rotation.from_rotvec(np.radians(1.0) * u).apply(app)[2] < app[2] else -1.0
            best_z = None
            for tilt in np.arange(0, 181, TILT_STEP_DEG):
                app_t = Rotation.from_rotvec(sgn * np.radians(tilt) * u).apply(app)
                if best_z is not None and app_t[2] > best_z + 1e-9:
                    break                                    # past straight down
                best_z = app_t[2]
                c = c_w + np.array([0, 0, raise_m])
                w, c_line = feas.span(c, u)
                if not np.isfinite(w) or w > G.FIT_WIDTH:
                    tried.append((float(raise_m), aligned, float(tilt), 'width %.3f' % w)); break
                T = G.Tm(np.stack([np.cross(u, app_t), u, app_t], 1), c_line)
                ok, why = feas.check(T)
                tried.append((float(raise_m), aligned, float(tilt), why))
                if ok:
                    back = 0.0                               # palm (gripper base) clearance: back off along the approach axis
                    while back < PALM_BACK_MAX:
                        Hh = T[:3, 3] - (G.PAD_CENTER_Z + back) * T[:3, 2]
                        if feas.dist(feas.parts[PALM_PART] @ T[:3, :3].T + Hh).min() >= PALM_CLEAR:
                            break
                        back += 0.001
                    T[:3, 3] -= back * T[:3, 2]
                    tried.append(('palm_back_m', back))
                    return T, dict(palm_back_m=float(back), level=int(raise_m > 0) + int(aligned) + int(tilt > 0), raised_m=float(raise_m), aligned=aligned,
                                   align_deg=align_deg if aligned else 0.0, tilt_deg=float(tilt), width_m=float(w), tried=tried)
    raise ValueError('no feasible grasp pose: ' + '; '.join(str(t) for t in tried[-8:]))


PERC = os.environ.get('REQ_PERCEPTION')   # e.g. 'track_fp_mlh': inputs from own perception (artifacts/mv/<case>/<tag>, hands/) instead of GT


def own_perception(name, mesh, frames):
    """Replace the GT inputs of every frame by own perception (no GT left in the mapping):
      object pose   artifacts/mv/<case>/<PERC>/poses.npz (FoundationPose + stereo depth + hand roll), dataset object model
      hand          artifacts/mv/<case>/hands/hands.npz (HaWoR, MANO vertices); landmarks = MANO vertices / regressed joints
      camera        device calibration + headset pose (T_world_from_cam of the rectified left view), only for the view yaw
      timing        held interval = frames in which the tracked object moves (roll_from_hand report), as in Human2Sim2Robot (object speed)
      contact       hand accuracy (2-4 cm) does not support a 5 mm contact test: the thumb / index contact points are the nearest object
                    surface points of the thumb / index tips over the held frames; closing direction = thumb tip -> index tip.
    The demonstration (which recording, which segment) is still the selected clip = pipeline input."""
    D = Path(f'artifacts/mv/{name}'); P = np.load(D / PERC / 'poses.npz', allow_pickle=True); H = np.load(D / 'hands/hands.npz', allow_pickle=True)
    rep = json.loads((D / PERC / 'report.json').read_text()); a, b = rep['held']
    S = np.load('perception/mv/mano_static.npz'); J = S['J_regressor']
    assert len(P['names']) == len(frames)
    hf = {int(k): j for j, k in enumerate(H['frames'])}; Twc = P['T_world_from_cam']
    q = trimesh.proximity.ProximityQuery(mesh); per = {}
    for i, f in enumerate(frames):
        f.pop('landmarks', None); f.pop('verts', None)
        f['T_obj'] = P['T_world_from_obj'][i].astype(float)
        f['cam'] = dict(T_world_from_camera=None, own=Twc[i])
        if i in hf:
            v = H['vertices_cam_raw'][hf[i]].astype(float) @ Twc[i][:3, :3].T + Twc[i][:3, 3]; jn = J @ v
            lm = np.full((21, 3), np.nan); lm[G.THUMB], lm[G.INDEX], lm[WRIST], lm[INDEX_ROOT], lm[PINKY_ROOT] = v[745], v[317], jn[0], jn[1], jn[7]
            f['landmarks'], f['verts'] = lm, v
    for i in range(max(0, a - 60), min(len(frames), b + 31)):
        f = frames[i]; per[i] = {k: np.zeros((0, 3)) for k in FINGERS}
        if a <= i <= b and 'landmarks' in f:
            T = f['T_obj']
            if os.environ.get('REQ_HAND_CONTACT', '1') == '1':
                # contact prior for the monocular depth/size ambiguity of the hand: while the object is held the thumb and index tips are
                # on its surface, and the object pose is known to < 1 cm. The hand is scaled about the camera centre (image projection
                # unchanged) by the factor in [0.85, 1.25] that brings both tips closest to the object surface.
                c = Twc[i][:3, 3]; ss = np.linspace(0.85, 1.25, 41)
                cand = np.stack([c + s_ * (f['landmarks'][[G.THUMB, G.INDEX]] - c) for s_ in ss])            # (41, 2, 3) world
                dist = q.on_surface(((cand.reshape(-1, 3) - T[:3, 3]) @ T[:3, :3]))[1].reshape(len(ss), 2).sum(1)
                sb = float(ss[int(dist.argmin())]); f['hand_scale'] = sb
                f['landmarks'] = c + sb * (f['landmarks'] - c); f['verts'] = c + sb * (f['verts'] - c)
            tips = (f['landmarks'][[G.THUMB, G.INDEX]] - T[:3, 3]) @ T[:3, :3]; sp = q.on_surface(tips)[0]
            per[i]['thumb'], per[i]['index'] = sp[:1], sp[1:2]
    held = [i for i in range(a, b + 1) if len(per[i]['thumb'])]
    sc = [frames[i]['hand_scale'] for i in held if 'hand_scale' in frames[i]]
    if sc:
        print(name, 'hand scale from the contact prior: median %.3f (p10 %.3f, p90 %.3f)' % (np.median(sc), np.percentile(sc, 10), np.percentile(sc, 90)), flush=True)
    return a, b, per, held, a, b, {i: bool(a <= i <= b) for i in per}


def build(name):
    oid = G.IDS[name]
    mesh = trimesh.load(G.MODELS / f'obj_{oid:06d}.glb', force='mesh')
    rejected = {}
    skip = int(os.environ.get('REQ_CLIP', '0'))  # 0 = gt_nominal's rule (shortest path, no hand-over); k = the k-th further eligible demonstration
    sel = Path(f'artifacts/req_wp4/nominal_req_v5/{name}/meta.json')
    sel = json.loads(sel.read_text()) if sel.exists() else {}
    if PERC and sel.get('selection') == 'object_motion':
        # frozen protocol 2026-12-10: demonstration chosen from the GT object motion only (scripts/select_clip_objmotion.py);
        # no hand annotation is read (side 'none' loads no GT hand; the hand comes from own perception)
        key, scr = sel['clip_key'], dict(run=sel['run'], move_start=sel['move_start'], move_end=sel['move_end'], active_hand='none')
    else:
        for key, scr in G.candidates(oid):
            hit = G.other_hand_contact(mesh, scr['run'], oid, scr['active_hand'], scr['move_start'], scr['move_end'])
            if not hit and skip == 0:
                break
            if not hit:
                skip -= 1; rejected[key] = 'eligible, not selected (REQ_CLIP)'; continue
            rejected[key] = f'other hand touches object in {len(hit)} carry frames'
        else:
            raise ValueError(f'no single-hand run: {rejected}')
    a, b = scr['move_start'], scr['move_end']
    frames, tipbone, vbone = load_run(scr['run'], oid, scr['active_hand'])
    if PERC:
        a, b, per, held, c_start, c_end, flag = own_perception(name, mesh, frames)
    else:
        per = contacts(mesh, frames, tipbone, vbone, a - 60, b + 30)
        held, c_start, c_end, flag = events(per, a, b)
    if len(held) < 5:
        raise ValueError(f'only {len(held)} frames with thumb and index contact at {CONTACT_THR * 1000:.0f} mm')
    g = plan_grasp(mesh, frames, per, held, c_start)

    # ---- workspace mapping, carry path, phases: identical to gt_nominal.build, except the scene heading (see below) ----
    p0 = frames[a]['T_obj'][:3, 3]
    cam0 = frames[a]['cam']['own'][:3, 3] if PERC else G.T_of(frames[a]['cam']['T_world_from_camera'])[:3, 3]
    v = (p0 - cam0)[:2]
    yaw0 = -np.arctan2(v[1], v[0])
    DUR, DT = G.DUR, G.DT
    Gpad, fz = None, None

    def make(psi_deg, flip):
        nonlocal Gpad, fz
        yaw = yaw0 + np.radians(psi_deg)
        Rz = Rotation.from_euler('z', yaw).as_matrix()
        traj = [Rz @ f['T_obj'][:3, :3] for f in frames[a:b + 1]]
        d = np.array([Rz @ (f['T_obj'][:3, 3] - p0) for f in frames[a:b + 1]])
        mid = 0.5 * (d[0, :2] + d[-1, :2])
        scale = min(1.0, G.WORK_R / np.linalg.norm(d[:, :2] - mid, axis=1).max())
        R0, R1 = traj[0], traj[-1]
        if STABLE_PLACE:
            R1 = stable_rest(mesh, R1)
        z0, z1 = G.rest_center_z(mesh, R0), G.rest_center_z(mesh, R1)
        start = np.array([G.CENTER_XY[0] - scale * mid[0], G.CENTER_XY[1] - scale * mid[1], z0])
        tn = np.linspace(0, 1, len(d))
        hump = scale * (d[:, 2] - tn * d[-1, 2])
        obj_carry = np.stack([start[0] + scale * d[:, 0], start[1] + scale * d[:, 1], z0 + G.CARRY_H + tn * (z1 - z0) + hump], 1)
        place = np.array([obj_carry[-1, 0], obj_carry[-1, 1], z1 + G.PLACE_HOVER])
        T_obj = G.Tm(R0, start)
        if Gpad is None:                                     # the static filter does not depend on the heading: computed once
            T_pad, fz = feasible_pose(mesh, T_obj, g)
            mapped = T_obj @ G.Tm(g['R_obj_tcp'], g['center_obj'])
            fz['approach_change_deg'] = float(np.degrees(np.arccos(np.clip(T_pad[:3, 2] @ mapped[:3, 2], -1, 1))))
            fz['closing_change_deg'] = float(np.degrees(np.arccos(np.clip(abs(T_pad[:3, 1] @ mapped[:3, 1]), -1, 1))))
            fz['position_change_m'] = float(np.linalg.norm(T_pad[:3, 3] - mapped[:3, 3]))
            if abs(fz['width_m'] - g['width_m']) > 1e-4:     # the filter moved the contact line: widths follow the new line
                g['open_cmd_m'] = float(min(G.MAX_OPEN, max(g['open_cmd_m'], fz['width_m'] + 2 * OPEN_MARGIN)))
                g['close_cmd_m'] = float(np.clip(fz['width_m'] - SQUEEZE, 0, G.MAX_OPEN))
            Gpad = np.linalg.inv(T_obj) @ T_pad
        Gm = Gpad @ np.diag([-1., -1., 1., 1.]) if flip else Gpad.copy()
        Gm[:3, 3] += (G.TCP_OFFSET_Z - G.PAD_CENTER_Z) * Gm[:3, 2]     # command point = TCP, contact point = pad centre
        T_grasp = T_obj @ Gm
        app_w = T_grasp[:3, 2]
        T_pre = T_grasp.copy(); T_pre[:3, 3] -= 0.10 * app_w
        T_pre[2, 3] = max(T_pre[2, 3], T_grasp[2, 3] + 0.03)
        T_lift = T_grasp.copy(); T_lift[2, 3] += G.CARRY_H
        T_home = G.Tm(Rotation.from_quat([*G.HOME_TCP[4:], G.HOME_TCP[3]]).as_matrix(), G.HOME_TCP[:3])
        T_place = G.Tm(R1, place) @ Gm
        T_back, T_out = G.withdraw_poses(T_place)
        demo_dur = (b - a) / G.FPS
        tr_dur = max(demo_dur, 3.0)
        n_tr = int(round(tr_dur / DT))
        s_ = np.arange(1, n_tr + 1) / n_tr
        sl = Slerp(tn, Rotation.from_matrix(traj))
        pos = np.stack([np.interp(s_, tn, obj_carry[:, k]) for k in range(3)], 1)
        carry = np.array([G.Tm(R, p_) for R, p_ in zip(sl(s_).as_matrix(), pos)]) @ Gm
        rep = lambda T, ph: np.repeat(T[None], int(round(DUR[ph] / DT)), 0)  # noqa: E731
        segs = dict(settle=rep(T_home, 'settle'), approach_above=G.segment(T_home, T_pre, DUR['approach_above']),
                    descend=G.segment(T_pre, T_grasp, DUR['descend']), close=rep(T_grasp, 'close'),
                    lift=G.segment(T_grasp, T_lift, DUR['lift']), hold=rep(T_lift, 'hold'), transport=carry,
                    lower_place=G.segment(carry[-1], T_place, DUR['lower_place']), release=rep(T_place, 'release'),
                    after_release=rep(T_place, 'after_release'), withdraw=G.withdraw_segment(T_place, T_back, T_out),
                    observe_clear=rep(T_out, 'observe_clear'))
        Gi = np.linalg.inv(Gm)
        T_rest = G.Tm(R1, np.array([place[0], place[1], z1]))
        Ts, phase, width, ref = [], [], [], []
        wo, wc = g['open_cmd_m'], g['close_cmd_m']
        for i, ph in enumerate(G.PHASES):
            m = len(segs[ph])
            Ts.append(segs[ph]); phase += [i] * m
            if ph in ('settle', 'approach_above', 'descend'):
                width += [wo] * m; ref.append(np.repeat(T_obj[None], m, 0))
            elif ph == 'close':
                width += list(wo + (wc - wo) * np.clip(np.arange(1, m + 1) / (m * 0.75), 0, 1)); ref.append(np.repeat(T_obj[None], m, 0))
            elif ph == 'release':
                width += list(wc + (G.MAX_OPEN - wc) * np.clip(np.arange(1, m + 1) / (m * 0.75), 0, 1)); ref.append(np.repeat(T_rest[None], m, 0))
            elif ph in ('after_release', 'withdraw', 'observe_clear'):
                width += [G.MAX_OPEN] * m; ref.append(np.repeat(T_rest[None], m, 0))
            else:
                width += [wc] * m; ref.append(segs[ph] @ Gi)  # object rigidly in the gripper = the demonstrated object path
        Ts, ref = np.concatenate(Ts), np.concatenate(ref)
        tcp = pose7(Ts)
        return dict(tcp=tcp, ref=ref, phase=phase, width=width, yaw=yaw, scale=scale, start=start, R0=R0, place=place,
                    T_grasp=T_grasp, T_place=T_place, app_w=app_w, demo_dur=demo_dur, tr_dur=tr_dur)

    pose7 = lambda M: np.concatenate([M[:, :3, 3], [G.wxyz(R) for R in M[:, :3, :3]]], 1).astype(np.float32)  # noqa: E731
    # ---- kinematic feasibility (IK reachable, joint limits, joint speed) over the free scene parameters ----
    # The heading of the demonstration relative to the robot base and the 180-degree turn of the symmetric gripper about its
    # approach axis are not fixed by the demonstration. Candidate (heading offset, flip) pairs are rolled out kinematically
    # (rl/m1/req_kin.py); the one with the fewest unreachable steps is kept, ties to the smaller heading offset.
    search = []
    for psi in ([0] if os.environ.get('REQ_NO_SEARCH') == '1' else sorted(range(-180, 180, 15), key=abs)):
        for flip in (False, True):
            c = make(psi, flip)
            r = K.rollout(c['tcp'][::10].astype(float), 10 * DT)
            ph10 = np.array(c['phase'])[::10]
            bad = r['clamp'] | (r['speed_ratio'] > 1.0) & (ph10 > 0)
            pert = {}
            if YAW_ROBUST:   # v5: also count unreachable steps with the whole path turned about the object start by the
                # start-yaw perturbation limits of the evaluation protocol (WP5: +-30 deg), so the chosen heading keeps margin
                for th in (-30, 30):
                    Rz = Rotation.from_euler('z', th, degrees=True)
                    t = c['tcp'][::10].astype(float).copy()
                    t[:, :3] = c['start'] + Rz.apply(t[:, :3] - c['start'])
                    t[:, 3:] = (Rz * Rotation.from_quat(t[:, 3:])).as_quat()
                    rr = K.rollout(t, 10 * DT)
                    pert[th] = int((rr['clamp'] | (rr['speed_ratio'] > 1.0) & (ph10 > 0)).sum())
            search.append(dict(psi_deg=psi, flip=flip, unreachable_steps=int(bad.sum()), unreachable_yaw_pert=pert, cost=int(bad.sum()) + sum(pert.values()), clamp_steps=int(r['clamp'].sum()),
                               pos_err_max_mm=float(1000 * r['pos_err'][ph10 > 0].max()), speed_ratio_max=float(r['speed_ratio'][ph10 > 0].max())))
    best = min(search, key=lambda e: (e['cost'], abs(e['psi_deg']), e['flip']))
    c = make(best['psi_deg'], best['flip'])
    tcp, ref, phase, width, yaw, scale, start, R0, place = (c[k] for k in ('tcp', 'ref', 'phase', 'width', 'yaw', 'scale', 'start', 'R0', 'place'))
    T_grasp, T_place, app_w, demo_dur, tr_dur = (c[k] for k in ('T_grasp', 'T_place', 'app_w', 'demo_dur', 'tr_dur'))

    out = OUT / name
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / 'nominal.npz', time_s=np.arange(len(tcp)) * DT, phase_id=np.array(phase, np.int16),
                        tcp_command_base=tcp, gripper_width_m=np.array(width, np.float32))
    fr = sorted(per)
    maxc = max(1, max(len(per[i][f]) for i in fr for f in FINGERS))
    cp = np.full((len(fr), 5, maxc, 3), np.nan, np.float32)
    for r, i in enumerate(fr):
        for k, f in enumerate(FINGERS):
            cp[r, k, :len(per[i][f])] = per[i][f]
    np.savez_compressed(
        out / 'reference.npz', time_s=np.arange(len(tcp)) * DT, phase_id=np.array(phase, np.int16), phase_names=np.array(G.PHASES),
        tcp_pose_base=tcp, gripper_width_m=np.array(width, np.float32), object_pose_base=pose7(ref),
        demo_frame=np.array(fr), demo_contact_points_obj=cp, demo_contact_count=np.array([[len(per[i][f]) for f in FINGERS] for i in fr]),
        demo_contact_flag=np.array([flag[i] for i in fr]), demo_object_pose_world=np.array([frames[i]['T_obj'] for i in fr], np.float32),
        fingers=np.array(FINGERS), contact_start_frame=c_start, contact_end_frame=c_end, move_start=a, move_end=b,
        unreachable=np.zeros(len(tcp), bool))               # filled by rl/m1/req_feasibility.py from the replay
    G.write_usda(out / 'object.usda', mesh)
    meta = dict(
        case_id=name, nominal_source=('own_perception:' + PERC if PERC else 'gt'), oracle_perception_arm=not PERC, mapping='requirement doc WP4 (rl/m1/req_nominal.py)',
        gt_used=(['HOT3D object CAD mesh (known-model setting)', 'clip selection'] if PERC else ['HOT3D object CAD mesh', 'HOT3D object 6D trajectory', 'HOT3D UmeTrack hand pose + hand mesh', 'Aria RGB camera pose (view yaw)']),
        clip_key=key, rejected_clips=rejected, run=scr['run'], move_start=a, move_end=b, active_hand=scr['active_hand'],
        phases=G.PHASES, physics_dt=DT, steps=len(tcp), withdraw_rule=G.WITHDRAW,
        gripper=dict(stiffness=17.0, damping=1.0, effort_limit=6.0), solver_iterations=64,
        robot_filtered_pairs=json.loads(Path('artifacts/m1_b0/nominal/D01/meta.json').read_text())['robot_filtered_pairs'],
        object=dict(usda='object.usda', initial_pose_world=[*start.tolist(), *G.wxyz(R0)], mass_kg=G.MASS_KG, static_friction=0.9,
                    dynamic_friction=0.7, collision='convexDecomposition', cad_extents_m=mesh.extents.tolist(), size_randomization=True),
        place_displacement_world_m=(place - start).tolist(), body_width_at_grasp_m=fz['width_m'],
        acceptance=dict(hold_min_object_bottom_m=0.04, hold_max_relative_drift_m=0.015, after_release_max_bottom_m=0.015,
                        release_min_drop_m=0.04, release_min_pad_gap_extra_m=0.005),
        source_result=None, object_feedback_in_nominal=False, carry_phases=['hold', 'transport'], two_finger_check=True,
        mesh_sha256=hashlib.sha256((G.MODELS / f'obj_{oid:06d}.glb').read_bytes()).hexdigest())
    (out / 'meta.json').write_text(json.dumps(meta, indent=2))
    js = lambda o: {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in o.items()}  # noqa: E731
    plan = dict(grasp=js(g), feasibility=js({k: v for k, v in fz.items() if k != 'tried'}), feasibility_tried=fz['tried'][-30:],
                contact=dict(threshold_m=CONTACT_THR, start_frame=c_start, end_frame=c_end, held_frames_in_carry=len(held),
                             mean_points_per_finger={f: float(np.mean([len(per[i][f]) for i in held])) for f in FINGERS}),
                kinematic_search=dict(chosen=best, zero_offset=[e for e in search if e['psi_deg'] == 0], candidates=len(search),
                                      feasible_candidates=sum(e['unreachable_steps'] == 0 for e in search)),
                view_yaw_deg=float(np.rad2deg(yaw)), workspace_scale=float(scale), demo_duration_s=demo_dur, transport_duration_s=tr_dur,
                approach_angle_from_down_deg=float(np.rad2deg(np.arccos(np.clip(-app_w[2], -1, 1)))),
                grasp_tcp=T_grasp.tolist(), place_tcp=T_place.tolist())
    (out / 'plan.json').write_text(json.dumps(plan, indent=1))
    if not PERC:
        figure(out, name, key, mesh, frames, per, g, held)
    print(name, key, f'held={len(held)} contact {c_start}-{c_end}', f'tipgap={g["human_tip_gap_m"] * 1000:.0f} width={g["width_m"] * 1000:.0f}->{fz["width_m"] * 1000:.0f}mm',
          f'comp={g["thickness_comp_m"] * 1000:.0f} open={g["open_cmd_m"] * 1000:.0f}(human {g["open_human_m"] * 1000:.0f}) close={g["close_cmd_m"] * 1000:.0f}',
          f'palm-vs-wrist={g["palm_vs_wrist_rule_deg"]:.0f}deg', f'feas level={fz["level"]} raise={fz["raised_m"] * 1000:.0f}mm align={fz["align_deg"]:.0f}deg tilt={fz["tilt_deg"]:.0f}deg',
          f'dApp={fz["approach_change_deg"]:.0f} dClose={fz["closing_change_deg"]:.0f}deg', f'approach_from_down={plan["approach_angle_from_down_deg"]:.0f}deg',
          f'heading offset={best["psi_deg"]}deg flip={best["flip"]} unreachable={best["unreachable_steps"]} (at 0deg: {[e["unreachable_steps"] for e in search if e["psi_deg"] == 0]}; {plan["kinematic_search"]["feasible_candidates"]}/{len(search)} candidates fully reachable)', flush=True)


def figure(out, name, key, mesh, frames, per, g, held):
    """RGB at the median contact frame: object mesh, per-finger contact points, tips, palm normal, mapped gripper axes."""
    i = held[len(held) // 2]
    f = frames[i]
    with tarfile.open(G.TAR / f'clip-{f["clip"]:06d}.tar') as tar:
        im = cv2.imdecode(np.frombuffer(tar.extractfile(f['key'] + '.image_214-1.jpg').read(), np.uint8), cv2.IMREAD_COLOR)
    cam = camera_from_json(f['cam'])
    T = f['T_obj']
    w = lambda p: np.atleast_2d(p) @ T[:3, :3].T + T[:3, 3]  # noqa: E731

    def proj(world):
        world = np.atleast_2d(world)
        ok = cam.world_to_eye(world)[:, 2] > 0
        uv = np.full((len(world), 2), np.nan)
        uv[ok] = cam.world_to_window(world[ok])
        return uv

    def dot(p, col, r):
        for x, y in proj(p):
            if np.isfinite(x):
                cv2.circle(im, (int(x), int(y)), r, col, -1)

    def arrow(p0, v, col, L=0.08):
        a, b_ = proj(np.array([p0, p0 + L * v]))
        if np.isfinite(a).all() and np.isfinite(b_).all():
            cv2.arrowedLine(im, tuple(int(t) for t in a), tuple(int(t) for t in b_), col, 3, tipLength=0.25)

    dot(w(mesh.vertices[::max(1, len(mesh.vertices) // 3000)]), (255, 255, 0), 1)
    dot(f['verts'][::4], (200, 200, 200), 1)
    cols = [(0, 0, 255), (255, 0, 0), (0, 200, 0), (0, 165, 255), (255, 0, 255)]
    for k, fn in enumerate(FINGERS):
        if len(per[i][fn]):
            dot(w(per[i][fn]), cols[k], 3)
    c = w(g['center_obj'])[0]
    R = T[:3, :3]
    u = R @ g['closing_axis_obj']
    p1, p2 = proj(np.array([c - u * g['width_m'] / 2, c + u * g['width_m'] / 2]))
    cv2.line(im, tuple(int(t) for t in p1), tuple(int(t) for t in p2), (0, 255, 255), 3)
    arrow(c, -(R @ g['approach_obj']), (255, 255, 255))       # drawn from the grasp back towards the gripper body
    arrow(w(g['tip_midpoint_obj'])[0], -(R @ g['palm_normal_obj']), (0, 128, 255))
    dot(w(g['tip_midpoint_obj']), (0, 0, 0), 6)
    dot(w(g['contact_midpoint_obj']), (255, 255, 255), 6)
    im = cv2.rotate(im, cv2.ROTATE_90_CLOCKWISE)
    for j, txt in enumerate([f'{name}  clip {key}  frame {i}  (dataset GT hand + object; requirement doc WP4 mapping)',
                             'cyan: object mesh   grey: hand mesh   contact points: red thumb / blue index / green middle / orange ring / pink pinky',
                             f'yellow: gripper closing line ({g["width_m"] * 1000:.0f} mm)   white arrow: gripper approach (points back to the gripper)',
                             'orange arrow: palm normal (reversed)   black dot: tip midpoint   white dot: contact midpoint']):
        cv2.putText(im, txt, (10, 26 + 24 * j), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 4)
        cv2.putText(im, txt, (10, 26 + 24 * j), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    cv2.imwrite(str(out / 'mapping_on_rgb.jpg'), im)


if __name__ == '__main__':
    sys.setrecursionlimit(10000)
    torch.set_num_threads(4)
    for nm in sys.argv[1:]:
        try:
            build(nm)
        except Exception as e:   # noqa: BLE001
            print(nm, 'FAILED', repr(e), flush=True)
