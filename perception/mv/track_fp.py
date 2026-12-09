"""Object 6D pose tracking with FoundationPose (arXiv 2312.08344; code + weights in tools/RGBTrack, a fork that keeps the original
depth-based estimator) on the rectified left view with stereo depth (perception/mv/stereo_learned.py) and the dataset object model.
No ground truth: inputs are colour, stereo depth, intrinsics, the object model and ONE predicted mask at the registration frame.
Run with tools/rgbtrack_env/bin/python:
    python perception/mv/track_fp.py CASE --reg FRAME_INDEX [--iters 2] [--reg_iters 5]
Reads artifacts/mv/<case>/stereo/, artifacts/mv/<case>/reg/mask.png ; writes artifacts/mv/<case>/track_fp/poses.npz
(T_cam_from_obj per frame in the rectified left camera, T_world_from_obj, frame names).
"""
import argparse, glob, json, os, sys, types
from pathlib import Path
import cv2, numpy as np, trimesh

ap = argparse.ArgumentParser(); ap.add_argument('case'); ap.add_argument('--reg', type=int, required=True)
ap.add_argument('--iters', type=int, default=2); ap.add_argument('--reg_iters', type=int, default=5); ap.add_argument('--tag', default='track_fp')
ap.add_argument('--masks', default=None, help='dir with per-frame predicted object masks (SAM2): depth outside the dilated mask is dropped, and the track is re-registered when it disagrees with the mask')
ap.add_argument('--roll_lock', type=float, default=0.0, help='if > 0: in frames where the visible fraction of the object (mask area / projected model area) is below this value, the rotation about the model long axis is carried over from the previous frame (it is not observable under heavy occlusion)')
ap.add_argument('--recover', default='local', choices=['local', 'global']); ap.add_argument('--dilate', type=int, default=5); ap.add_argument('--min_px', type=int, default=300)
a = ap.parse_args()
RT = Path('tools/RGBTrack').resolve(); D = Path(f'artifacts/mv/{a.case}'); S = D / 'stereo'
oid = int(json.load(open(f'artifacts/req_wp4/nominal_req_v5/{a.case}/meta.json'))['clip_key'].split(':')[0])
names = sorted(os.path.basename(f)[:-8] for f in glob.glob(str(S / '*_rgb.png')))
rgb = lambda i: cv2.cvtColor(cv2.imread(str(S / f'{names[i]}_rgb.png')), cv2.COLOR_BGR2RGB)
dep = lambda i: cv2.imread(str(S / f'{names[i]}_depth_learned.png'), -1).astype(np.float32) / 1000
cam = lambda i: np.load(S / f'{names[i]}_cam.npz')
K = cam(0)['K'].astype(np.float64)
mesh = trimesh.load(f'artifacts/object_selection_v1/hot3d_models/object_models/obj_{oid:06d}.glb', force='mesh')
if hasattr(mesh.visual, 'material') and not hasattr(mesh.visual.material, 'image'):
    mesh.visual.material = mesh.visual.material.to_simple()        # glb PBR material -> simple material with the same colour texture
mask = cv2.imread(str(D / 'reg/mask.png'), 0) > 127

try:
    import tensorrt  # noqa: F401
except Exception:
    sys.modules['tensorrt'] = types.ModuleType('tensorrt'); sys.modules['tensorrt'].__version__ = 'stub'
cwd = os.getcwd(); sys.path.insert(0, str(RT)); os.chdir(RT)
import torch
import nvdiffrast.torch as dr
from estimater import FoundationPose, ScorePredictor, PoseRefinePredictor
os.chdir(cwd)
est = FoundationPose(model_pts=mesh.vertices, model_normals=mesh.vertex_normals, mesh=mesh, scorer=ScorePredictor(),
                     refiner=PoseRefinePredictor(), debug_dir='/tmp/_fp_dbg', debug=0, glctx=dr.RasterizeCudaContext())
T0 = np.asarray(est.register(K=K, rgb=rgb(a.reg), depth=dep(a.reg), ob_mask=mask, iteration=a.reg_iters), np.float64).reshape(4, 4)
Tc = np.eye(4); Tc[:3, 3] = est.model_center
poses = {a.reg: T0}; rereg = []; locked = []
Vm = np.asarray(mesh.vertices); Cm = Vm - Vm.mean(0); AX = np.linalg.eigh(Cm.T @ Cm)[1][:, -1]     # model long axis
msk = (lambda i: None) if a.masks is None else (lambda i: (cv2.imread(f'{a.masks}/{i:06d}.png', 0) > 127))
for step in (+1, -1):
    est.pose_last = torch.as_tensor(T0 @ Tc, device='cuda', dtype=torch.float)
    i = a.reg + step
    while 0 <= i < len(names):
        d = dep(i); m = msk(i)
        if m is not None:
            d = d * cv2.dilate(m.astype(np.uint8), np.ones((2 * a.dilate + 1,) * 2, np.uint8)).astype(np.float32)
        poses[i] = np.asarray(est.track_one(rgb=rgb(i), depth=d, K=K, iteration=a.iters), np.float64).reshape(4, 4)
        if m is not None and m.sum() >= a.min_px:
            # loss check against the mask: projected model centre vs mask centroid, pose depth vs stereo depth inside the mask
            c = poses[i] @ np.r_[est.model_center, 1]; uv = (K @ c[:3])[:2] / c[2]
            ys, xs = np.nonzero(m); cen = np.array([xs.mean(), ys.mean()]); zz = dep(i)[m]; zz = zz[zz > 0]
            off = np.linalg.norm(uv - cen) / np.sqrt(m.sum()); dz = abs(np.median(zz) - c[2]) if len(zz) > 50 else 0.0
            if off > 0.6 or dz > 0.06:
                if a.recover == 'global':
                    poses[i] = np.asarray(est.register(K=K, rgb=rgb(i), depth=dep(i), ob_mask=m, iteration=a.reg_iters), np.float64).reshape(4, 4)
                else:
                    # local recovery: keep the last rotation (temporal continuity; a global search can flip a near-symmetric object),
                    # move the model centre onto the masked stereo points, then refine with more iterations
                    P = np.stack([(xs - K[0, 2]) / K[0, 0], (ys - K[1, 2]) / K[1, 1], np.ones(len(xs))], 1) * dep(i)[m][:, None]; P = P[P[:, 2] > 0]
                    G = poses[i - step].copy() @ Tc
                    if len(P) > 50: G[:3, 3] = np.median(P, 0)
                    est.pose_last = torch.as_tensor(G, device='cuda', dtype=torch.float)
                    poses[i] = np.asarray(est.track_one(rgb=rgb(i), depth=d, K=K, iteration=a.reg_iters), np.float64).reshape(4, 4)
                rereg.append(i)
        if a.roll_lock > 0 and m is not None:
            Pv = Vm @ poses[i][:3, :3].T + poses[i][:3, 3]; q = Pv @ K.T; q = (q[:, :2] / q[:, 2:3]).astype(np.float32)
            vis = m.sum() / max(1.0, cv2.contourArea(cv2.convexHull(q)))
            if vis < a.roll_lock:
                Rp, Rn = poses[i - step][:3, :3], poses[i][:3, :3]; u, v = Rp @ AX, Rn @ AX
                w = np.cross(u, v); sn, cs = np.linalg.norm(w), float(u @ v)
                if sn > 1e-8:
                    k = w / sn; Kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]]); Rmin = np.eye(3) + sn * Kx + (1 - cs) * Kx @ Kx
                else:
                    Rmin = np.eye(3)
                cen = poses[i] @ np.r_[est.model_center, 1]
                Tn = np.eye(4); Tn[:3, :3] = Rmin @ Rp; Tn[:3, 3] = cen[:3] - Tn[:3, :3] @ est.model_center
                poses[i] = Tn; est.pose_last = torch.as_tensor(Tn @ Tc, device='cuda', dtype=torch.float); locked.append(i)
        i += step
out = D / a.tag; out.mkdir(exist_ok=True)
Tco = np.stack([poses[i] for i in range(len(names))]); Twc = np.stack([cam(i)['T_world_from_cam'] for i in range(len(names))])
np.savez(out / 'poses.npz', T_cam_from_obj=Tco, T_world_from_cam=Twc, T_world_from_obj=Twc @ Tco, names=np.array(names), K=K, reg=a.reg, rereg=np.array(rereg))
V = np.asarray(mesh.vertices); E = mesh.edges_unique[:: max(1, len(mesh.edges_unique) // 3000)]
for i in sorted({0, a.reg, len(names) - 1, *range(0, len(names), 10)}):
    im = cv2.cvtColor(rgb(i), cv2.COLOR_RGB2BGR); P = V @ poses[i][:3, :3].T + poses[i][:3, 3]; uv = P @ K.T; uv = (uv[:, :2] / uv[:, 2:3]).astype(int)
    for e0, e1 in E: cv2.line(im, tuple(uv[e0]), tuple(uv[e1]), (0, 255, 0), 1)
    cv2.imwrite(str(out / f'overlay_{i:03d}.jpg'), im)
print('TRACK_FP_OK', a.case, len(names), 'frames, registered at', a.reg, names[a.reg], 'recovered at', len(rereg), 'frames; roll carried over in', len(locked), 'frames')
