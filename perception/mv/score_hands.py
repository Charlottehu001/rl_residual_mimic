"""Score the extracted hand (perception/mv/hands_mv.py) against the dataset hand annotation (scoring only, never used in inference).
Errors of thumb tip, index tip and wrist in the world frame, before and after the stereo depth fix, by phase.
usage: PYTHONPATH=tools/hand_tracking_toolkit:. ~/miniconda3/envs/isaaclab/bin/python perception/mv/score_hands.py CASE
"""
import json, sys
import numpy as np
from rl.m1.gt_nominal import load_run, THUMB, INDEX
WRIST = 5
case = sys.argv[1]; meta = json.load(open(f'artifacts/req_wp4/nominal_req_v5/{case}/meta.json')); oid = int(meta['clip_key'].split(':')[0])
z = np.load(f'artifacts/mv/{case}/hands/hands.npz'); side = str(z['side']).lower()
gt = load_run(meta['run'], oid, side); A, B = meta['move_start'], meta['move_end']
P = np.load(f'artifacts/mv/{case}/track_fp_ml/poses.npz'); Twc = P['T_world_from_cam']
I = np.load(f'artifacts/mv/{case}/hands/hands_icp.npz')
rows = []
for j, k in enumerate(z['frames']):
    f = gt[k]
    if 'landmarks' not in f: continue
    g = f['landmarks'][[THUMB, INDEX, WRIST]]
    fix = z['landmarks_world'][j]
    raw = z['vertices_cam_raw'][j]; T = Twc[k]
    # raw landmarks: thumb/index vertices from the raw mesh; raw wrist = fixed wrist minus the applied shift
    shift = z['vertices_cam'][j].mean(0) - raw.mean(0)
    rawl = (z['landmarks_cam'][j] - shift) @ T[:3, :3].T + T[:3, 3]
    vi = I['vertices_cam'][j].astype(float); wi = z['landmarks_cam'][j][2] - shift + I['shift_cam'][j]
    fix = np.stack([vi[745], vi[317], wi]) @ T[:3, :3].T + T[:3, 3]
    rows.append(dict(frame=int(k), fix=np.linalg.norm(fix - g, axis=1) * 1000, raw=np.linalg.norm(rawl - g, axis=1) * 1000,
                     grip_pred=np.linalg.norm(fix[0] - fix[1]) * 1000, grip_gt=np.linalg.norm(g[0] - g[1]) * 1000))
print(f'{case}: active hand predicted {side}, annotated {meta["active_hand"]}; frames scored {len(rows)}; carry = {A}..{B}')
def line(lo, hi, name):
    r = [x for x in rows if lo <= x['frame'] <= hi]
    if not r: return
    for key, lab in (('raw', 'HaWoR only     '), ('fix', '+ depth ICP    ')):
        e = np.stack([x[key] for x in r])
        print(f'  {name:14s} n={len(r):3d} {lab} median error  thumb tip {np.median(e[:, 0]):6.1f} mm  index tip {np.median(e[:, 1]):6.1f} mm  wrist {np.median(e[:, 2]):6.1f} mm   p90 wrist {np.percentile(e[:, 2], 90):6.1f} mm')
    ge = np.array([x['grip_pred'] - x['grip_gt'] for x in r])
    print(f'  {name:14s}       thumb-index opening error: median |.| {np.median(abs(ge)):5.1f} mm, mean signed {ge.mean():+5.1f} mm')
line(max(0, A - 30), A - 1, 'approach'); line(A, B, 'carry'); line(B + 1, B + 30, 'after release')
json.dump([dict(frame=x['frame'], raw=x['raw'].tolist(), fix=x['fix'].tolist(), grip_pred=x['grip_pred'], grip_gt=x['grip_gt']) for x in rows], open(f'artifacts/mv/{case}/hands/score.json', 'w'))
