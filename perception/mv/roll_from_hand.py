"""Take the rotation about the object's long axis from the hand while the object is held and the tracker cannot observe it.
Problem: a thin, nearly symmetric object held in the hand shows too little texture; FoundationPose keeps position and long-axis
direction but drifts in the rotation about the long axis (BBQ bottle, 2026-12-09). While the object is held it moves rigidly with the
hand, so its rotation change equals the hand's rotation change.
No ground truth. Inputs: own object track (poses.npz), own hand meshes (hands/hands.npz), object model (for the long axis only).

Rule (written before running):
  1. Held interval [m0, m1] = longest run of frames inside the demonstration window in which the tracked object centre moves
     (> 3 mm/frame over +-2 frames, gaps <= 3 frames bridged).  Anchor t0 = last frame < m0 with no tracker recovery in [t0-3, t0].
  2. Hand rotation dR(t) = rigid (Kabsch) fit of the hand mesh at t onto the hand mesh at t0 (world frame; grip posture is constant
     while holding). Hand-propagated object rotation Rh(t) = dR(t) R_obj(t0).
  3. Combined rotation Rc(t) = Rmin(t) Rh(t), with Rmin the smallest rotation that turns the long axis of Rh(t) onto the tracker's
     long axis: position and long-axis direction from the tracker, rotation about the axis from the hand.
  4. Trust test: delta(t) = angle between Rc(t) and the tracker rotation (a pure rotation about the long axis). If max delta over the
     held interval > 30 deg the tracker's roll is declared lost: Rc replaces it on (t0, m1], and the offset at m1 is kept for t > m1
     (after release the tracker follows frame-to-frame changes correctly but stays in the wrong roll). Otherwise the track is unchanged.
usage: python perception/mv/roll_from_hand.py CASE [--src track_fp_ml] [--tag track_fp_mlh]
"""
import argparse, json
from pathlib import Path
import numpy as np, trimesh
ap = argparse.ArgumentParser(); ap.add_argument('case'); ap.add_argument('--src', default='track_fp_ml'); ap.add_argument('--tag', default='track_fp_mlh')
ap.add_argument('--thr', type=float, default=30.0); a = ap.parse_args()
D = Path(f'artifacts/mv/{a.case}'); z = dict(np.load(D / a.src / 'poses.npz', allow_pickle=True)); H = np.load(D / 'hands/hands.npz', allow_pickle=True)
meta = json.load(open(f'artifacts/req_wp4/nominal_req_v5/{a.case}/meta.json')); oid = int(meta['clip_key'].split(':')[0])
N = len(z['names']); W0, W1 = max(0, meta['move_start'] - 30), min(N - 1, meta['move_end'] + 30)     # demonstration window (pipeline input)
Vm = np.asarray(trimesh.load(f'artifacts/object_selection_v1/hot3d_models/object_models/obj_{oid:06d}.glb', force='mesh').vertices)
Cm = Vm - Vm.mean(0); AX = np.linalg.eigh(Cm.T @ Cm)[1][:, -1]
Two = z['T_world_from_obj'].copy(); cw = (Vm.mean(0) @ Two[:, :3, :3].transpose(0, 2, 1)) + Two[:, :3, 3]
spd = np.array([np.linalg.norm(cw[min(N - 1, i + 2)] - cw[max(0, i - 2)]) / (min(N - 1, i + 2) - max(0, i - 2)) for i in range(N)])
mov = (spd > 0.003) & (np.arange(N) >= W0) & (np.arange(N) <= W1)
idx = np.nonzero(mov)[0]; runs = [[idx[0], idx[0]]]
for i in idx[1:]:
    if i - runs[-1][1] <= 4: runs[-1][1] = i
    else: runs.append([i, i])
# A pause while the object is held in the air splits the motion into two runs (orange juice carton: 10 still frames mid-carry).
# Two runs are one carry unless the object has been set down in between = it stays within 2 cm for the next 0.5 s (15 frames).
mer = [list(runs[0])]
for r in runs[1:]:
    g = mer[-1][1] + 1
    if np.linalg.norm(cw[min(N - 1, g + 15)] - cw[g]) > 0.02: mer[-1][1] = r[1]
    else: mer.append(list(r))
runs = mer
m0, m1 = max(runs, key=lambda r: r[1] - r[0])
rr = set(int(x) for x in z['rereg']); t0 = m0 - 1
while t0 > 0 and any(k in rr for k in range(t0 - 3, t0 + 1)): t0 -= 1
hf = {int(k): j for j, k in enumerate(H['frames'])}; Twc = z['T_world_from_cam']
def hand_w(t):
    while t not in hf: t -= 1
    v = H['vertices_cam_raw'][hf[t]].astype(np.float64); return v @ Twc[t][:3, :3].T + Twc[t][:3, 3]
def kabsch(P, Q):       # rotation R with Q - mean ~ R (P - mean)
    Pc, Qc = P - P.mean(0), Q - Q.mean(0); U, _, Vt = np.linalg.svd(Pc.T @ Qc); d = np.sign(np.linalg.det(Vt.T @ U.T))
    return Vt.T @ np.diag([1, 1, d]) @ U.T
def rmin(u, v):
    w = np.cross(u, v); s, c = np.linalg.norm(w), float(u @ v)
    if s < 1e-9: return np.eye(3)
    k = w / s; Kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]]); return np.eye(3) + s * Kx + (1 - c) * Kx @ Kx
ang = lambda R: np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1)))
h0 = hand_w(t0); R0 = Two[t0, :3, :3]; Rc = {}; delta = {}; hand_turn = {}
for t in range(t0 + 1, m1 + 1):
    dR = kabsch(h0, hand_w(t)); Rh = dR @ R0; Rc[t] = rmin(Rh @ AX, Two[t, :3, :3] @ AX) @ Rh
    delta[t] = ang(Rc[t].T @ Two[t, :3, :3]); hand_turn[t] = ang(dR)
dmax = max(delta.values()); lost = dmax > a.thr
if lost:
    off = Two[m1, :3, :3].T @ Rc[m1]                 # rotation about the model long axis, in the model frame
    for t in range(t0 + 1, m1 + 1): Two[t, :3, :3] = Rc[t]
    for t in range(m1 + 1, N): Two[t, :3, :3] = Two[t, :3, :3] @ off
    for t in range(t0 + 1, N): Two[t, :3, 3] = cw[t] - Two[t, :3, :3] @ Vm.mean(0)      # rotate about the model centre: the tracked centre stays
Tco = np.stack([np.linalg.inv(Twc[i]) @ Two[i] for i in range(N)])
out = D / a.tag; out.mkdir(exist_ok=True); z['T_world_from_obj'] = Two; z['T_cam_from_obj'] = Tco
np.savez(out / 'poses.npz', **z)
rep = dict(rule='roll_from_hand v1', src=a.src, demo_window=[int(W0), int(W1)], held=[int(m0), int(m1)], anchor=int(t0), threshold_deg=a.thr,
           max_roll_disagreement_deg=float(dmax), median_roll_disagreement_deg=float(np.median(list(delta.values()))), tracker_roll_replaced=bool(lost),
           hand_turn_deg_at_end=float(hand_turn[m1]), delta_by_frame={int(k): float(v) for k, v in delta.items()}, hand_turn_by_frame={int(k): float(v) for k, v in hand_turn.items()}, gt_used=False)
json.dump(rep, open(out / 'report.json', 'w'), indent=1); print({k: v for k, v in rep.items() if not k.endswith('_by_frame')})
