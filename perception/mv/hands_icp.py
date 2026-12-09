"""Metric hand placement as in Human2Sim2Robot (arXiv 2504.12609, Sec. 3 / App. A): the image-only hand mesh is aligned to the
hand's depth points by ICP. Here: hand mask = SAM (box prompt = the active hand's detector box), minus the predicted object mask;
depth = stereo depth; points clustered with a 5 cm link radius, largest cluster kept; translation-only ICP (two-directional,
trimmed) of the camera-facing MANO vertices onto the points. Rotation and hand shape stay as predicted by HaWoR.
No ground truth. Replaces the failed v1 depth fix of hands_mv.py (same-pixel depth lookup along the ray).
Run: YOLO_AUTOINSTALL=false PYTHONPATH=. tools/hand_mesh_env/bin/python perception/mv/hands_icp.py CASE
Adds to artifacts/mv/<case>/hands/: hands_icp.npz (frames, vertices_cam, shift_cam, n_points, ok), masks_hand/*.png
"""
import glob, os, pickle, sys
from pathlib import Path
import cv2, numpy as np, torch, trimesh
from PIL import Image
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from transformers import SamModel, SamProcessor
from perception.detect_mask import snap

case = sys.argv[1]; D = Path(f'artifacts/mv/{case}'); S = D / 'stereo'; out = D / 'hands'; (out / 'masks_hand').mkdir(exist_ok=True)
names = sorted(os.path.basename(f)[:-8] for f in glob.glob(str(S / '*_rgb.png')))
H = np.load(out / 'hands.npz', allow_pickle=True); side = str(H['side']); K = H['K']; dets = pickle.load(open(out / 'dets.pkl', 'rb'))
sp = snap('facebook--sam-vit-base'); proc = SamProcessor.from_pretrained(sp, local_files_only=True); sam = SamModel.from_pretrained(sp, local_files_only=True).cuda().eval()
V2, shift, npts, ok = [], [], [], []
for j, k in enumerate(H['frames']):
    k = int(k); v = H['vertices_cam_raw'][j].astype(np.float64); im = Image.open(S / f'{names[k]}_rgb.png').convert('RGB')
    box = max((x for x in dets[k] if x['side'] == side), key=lambda x: x['score'])['box']
    si = proc(images=im, input_boxes=[[box]], return_tensors='pt').to('cuda')
    with torch.inference_mode():
        p = sam(**si, multimask_output=False)
    m = proc.image_processor.post_process_masks(p.pred_masks.cpu(), si.original_sizes.cpu(), si.reshaped_input_sizes.cpu())[0][0, 0].numpy()
    op = D / f'sam2/masks/{k:06d}.png'
    if op.exists(): m &= ~(cv2.dilate((cv2.imread(str(op), 0) > 127).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0)
    m = cv2.erode(m.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0                         # drop mixed-depth boundary pixels
    cv2.imwrite(str(out / 'masks_hand' / f'{k:06d}.png'), (m * 255).astype(np.uint8))
    dep = cv2.imread(str(S / f'{names[k]}_depth_learned.png'), -1).astype(np.float64) / 1000
    ys, xs = np.nonzero(m & (dep > 0.1) & (dep < 1.5)); z = dep[ys, xs]
    P = np.stack([(xs - K[0, 2]) / K[0, 0] * z, (ys - K[1, 2]) / K[1, 1] * z, z], 1)
    good = False; t = np.zeros(3)
    if len(P) >= 200:
        P = P[::max(1, len(P) // 4000)]
        pr = cKDTree(P).query_pairs(0.05, output_type='ndarray') if len(P) < 1500 else cKDTree(P).query_pairs(0.012, output_type='ndarray')
        # 5 cm link radius (paper) on the subsampled cloud; for dense clouds a 12 mm radius gives the same components much faster
        lab = connected_components(coo_matrix((np.ones(len(pr)), (pr[:, 0], pr[:, 1])), shape=(len(P), len(P))), directed=False)[1]
        P = P[lab == np.bincount(lab).argmax()]
        # camera-facing vertices: closest vertex per 4 px cell (z-buffer)
        uv = v @ K.T; uv = uv[:, :2] / uv[:, 2:3]; cell = (uv[:, 0] // 4).astype(int) * 10000 + (uv[:, 1] // 4).astype(int); zmin = {}
        for c, zz in zip(cell, v[:, 2]): zmin[c] = min(zz, zmin.get(c, 9.0))
        F = v[np.array([v[i, 2] <= zmin[cell[i]] + 0.006 for i in range(len(v))])]
        tp = cKDTree(P); t = np.median(P, 0) - np.median(F, 0)                               # start: centroids together
        for it in range(40):
            Fm = F + t; d1, i1 = tp.query(Fm); k1 = d1 <= np.percentile(d1, 80)              # vertices -> points, trimmed
            d2, i2 = cKDTree(Fm).query(P); k2 = d2 <= np.percentile(d2, 80)                  # points -> vertices, trimmed
            dt = 0.5 * (P[i1[k1]] - Fm[k1]).mean(0) + 0.5 * (P[k2] - Fm[i2[k2]]).mean(0); t = t + dt
            if np.linalg.norm(dt) < 1e-4: break
        good = len(P) >= 150 and np.linalg.norm(t) < 0.15
    if not good: t = np.zeros(3)
    V2.append(v + t); shift.append(t); npts.append(len(P)); ok.append(good)
shift = np.array(shift); ok = np.array(ok)
np.savez_compressed(out / 'hands_icp.npz', frames=H['frames'], vertices_cam=np.stack(V2).astype(np.float32), shift_cam=shift, n_points=np.array(npts), ok=ok, side=side, K=K)
print(case, 'frames', len(ok), 'icp ok', int(ok.sum()), 'median |shift| mm', round(float(np.median(np.linalg.norm(shift[ok], axis=1)) * 1000), 1))
