"""Hand extraction in the multi-view frame: HaWoR (video hand mesh model) on the rectified left view, then the predicted
hand is moved along its viewing ray so that its visible surface agrees with the stereo depth (perception/mv/stereo_learned.py).
No ground truth is read. Inputs: rectified colour frames, stereo depth, intrinsics/camera pose from the device calibration,
predicted object masks (SAM2) to decide which hand is the active one.

Rule (written before running, 2026-12-09):
  1. WiLoR detector boxes per frame (same settings as perception/hand_ruler.py).
  2. Active side = the side whose box touches the predicted object mask (box-to-mask distance 0) in more of the frames of the demonstration window in which
     the tracked object moves (own track artifacts/mv/<case>/<TRACK>/poses.npz: centre displacement over +-2 frames > 3 mm/frame).
     (v1 voted over all frames and picked the wrong hand on the BBQ bottle: the other hand rests next to the bottle before the grasp.)
  3. HaWoR per contiguous run of frames with a box of that side, with the true focal / principal point of the virtual pinhole.
  4. Depth fix per frame: front-most projected vertices (z-buffer, 4 px cells, within 5 mm of the cell minimum) -> ratio
     stereo depth / predicted depth; s = median ratio; the hand is translated by (s - 1) * centroid (size and rotation unchanged).
     Frames with < 30 valid vertices keep s from the nearest frame that has one.
Run (repo root):  YOLO_AUTOINSTALL=false PYTHONPATH=. tools/hand_mesh_env/bin/python perception/mv/hands_mv.py CASE [TRACK=track_fp_ml]
Writes artifacts/mv/<case>/hands/hands.npz (frames, vertices_cam_raw, vertices_cam, vertices_world, depth_scale, side) + report.json
"""
import glob, json, os, pickle, sys
from pathlib import Path
import cv2, numpy as np

from perception.hand_ruler import box_mask_distance, detect
from perception.hand_track_window import hawor_seq, THUMB_V, INDEX_V

case = sys.argv[1]; D = Path(f'artifacts/mv/{case}'); S = D / 'stereo'; out = D / 'hands'; out.mkdir(exist_ok=True)
names = sorted(os.path.basename(f)[:-8] for f in glob.glob(str(S / '*_rgb.png')))
paths = [S / f'{n}_rgb.png' for n in names]
cam = [np.load(S / f'{n}_cam.npz') for n in names]; K = cam[0]['K'].astype(np.float64)
dp = out / 'dets.pkl'
if dp.exists():
    dets = pickle.load(open(dp, 'rb'))
else:
    dets = detect(paths); pickle.dump(dets, open(dp, 'wb'))
# demonstration window: which part of the long recording is "the demonstration" (the recording contains several manipulations of the
# same object). It is an input of the pipeline (a trimmed demo video); here it is the selected clip segment +-30 frames (meta.json).
meta = json.load(open(f'artifacts/req_wp4/nominal_req_v5/{case}/meta.json'))
W0, W1 = max(0, meta['move_start'] - 30), min(len(names) - 1, meta['move_end'] + 30)
zt = np.load(D / (sys.argv[2] if len(sys.argv) > 2 else 'track_fp_ml') / 'poses.npz'); cw = zt['T_world_from_obj'][:, :3, 3]
spd = np.array([np.linalg.norm(cw[min(len(cw) - 1, i + 2)] - cw[max(0, i - 2)]) / (min(len(cw) - 1, i + 2) - max(0, i - 2)) for i in range(len(cw))])
moving = spd > 0.003
touch = {'Left': 0, 'Right': 0}
for i, d in enumerate(dets):
    mp = D / f'sam2/masks/{i:06d}.png'
    if not d or not mp.exists() or not moving[i] or not W0 <= i <= W1:
        continue
    m = cv2.imread(str(mp), 0) > 127
    if m.sum() < 300:
        continue
    for x in d:
        if box_mask_distance(x['box'], m) == 0:
            touch[x['side']] += 1
side = max(touch, key=touch.get)
boxes = [max((x for x in d if x['side'] == side), key=lambda x: x['score'], default=None) for d in dets]
runs, cur = [], []
for k, b in enumerate(boxes):
    if b is None:
        if cur: runs.append(cur); cur = []
    else:
        cur.append(k)
if cur: runs.append(cur)
verts = {}
for r in runs:
    if len(r) < 2:
        continue
    V = hawor_seq([paths[k] for k in r], [boxes[k]['box'] for k in r], float(K[0, 0]), np.array([K[0, 2], K[1, 2]]), side)
    for k, v in zip(r, V):
        verts[k] = v.astype(np.float64)
ks = sorted(verts); scale = {}
for k in ks:
    v = verts[k][:778]; dep = cv2.imread(str(S / f'{names[k]}_depth_learned.png'), -1).astype(np.float64) / 1000
    uv = v @ K.T; uv = uv[:, :2] / uv[:, 2:3]; u = np.round(uv[:, 0]).astype(int); w = np.round(uv[:, 1]).astype(int)
    ok = (v[:, 2] > 0.05) & (u >= 0) & (u < dep.shape[1]) & (w >= 0) & (w < dep.shape[0])
    cell = (u // 4) * 10000 + (w // 4); zmin = {}
    for c, z in zip(cell[ok], v[ok, 2]):
        zmin[c] = min(z, zmin.get(c, 9.0))
    front = ok & np.array([v[j, 2] <= zmin.get(cell[j], -1) + 0.005 for j in range(778)])
    ds = np.where(front, dep[np.clip(w, 0, dep.shape[0] - 1), np.clip(u, 0, dep.shape[1] - 1)], 0)
    good = front & (ds > 0.05)
    if good.sum() >= 30:
        scale[k] = float(np.median(ds[good] / v[good, 2]))
have = np.array(sorted(scale))
Vraw, Vcam, Vw, sc = [], [], [], []
for k in ks:
    s = scale[k] if k in scale else scale[int(have[np.argmin(abs(have - k))])]
    v = verts[k]; f = v + (s - 1) * v[:778].mean(0)
    T = cam[k]['T_world_from_cam']
    Vraw.append(v); Vcam.append(f); Vw.append(f @ T[:3, :3].T + T[:3, 3]); sc.append(s)
Vraw, Vcam, Vw = map(np.stack, (Vraw, Vcam, Vw))
lm = lambda A: np.stack([A[:, THUMB_V], A[:, INDEX_V], A[:, 778]], 1)
np.savez_compressed(out / 'hands.npz', frames=np.array(ks), names=np.array([names[k] for k in ks]), vertices_cam_raw=Vraw[:, :778].astype(np.float32),
                    vertices_cam=Vcam[:, :778].astype(np.float32), vertices_world=Vw[:, :778].astype(np.float32),
                    landmarks_world=lm(Vw).astype(np.float32), landmarks_cam=lm(Vcam).astype(np.float32),
                    depth_scale=np.array(sc), depth_scale_measured=np.array([k in scale for k in ks]), side=side, K=K)
rep = dict(rule='hands_mv v3', demo_window=[W0, W1], moving_frames=[int(np.nonzero(moving)[0].min()), int(np.nonzero(moving)[0].max()), int(moving.sum())], side=side, touch_votes=touch, frames_total=len(names), frames_with_hand=len(ks),
           runs=[[r[0], r[-1]] for r in runs], depth_scale_median=float(np.median(sc)), depth_scale_p10_p90=[float(np.percentile(sc, 10)), float(np.percentile(sc, 90))],
           frames_scale_measured=int(len(scale)), gt_used=False, note='HaWoR training config includes HOT3D (overlap disclosed)')
json.dump(rep, open(out / 'report.json', 'w'), indent=1); print(json.dumps(rep))
