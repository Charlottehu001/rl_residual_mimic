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
poses = {a.reg: T0}
for step in (+1, -1):
    est.pose_last = torch.as_tensor(T0 @ Tc, device='cuda', dtype=torch.float)
    i = a.reg + step
    while 0 <= i < len(names):
        poses[i] = np.asarray(est.track_one(rgb=rgb(i), depth=dep(i), K=K, iteration=a.iters), np.float64).reshape(4, 4)
        i += step
out = D / a.tag; out.mkdir(exist_ok=True)
Tco = np.stack([poses[i] for i in range(len(names))]); Twc = np.stack([cam(i)['T_world_from_cam'] for i in range(len(names))])
np.savez(out / 'poses.npz', T_cam_from_obj=Tco, T_world_from_cam=Twc, T_world_from_obj=Twc @ Tco, names=np.array(names), K=K, reg=a.reg)
V = np.asarray(mesh.vertices); E = mesh.edges_unique[:: max(1, len(mesh.edges_unique) // 3000)]
for i in sorted({0, a.reg, len(names) - 1, *range(0, len(names), 10)}):
    im = cv2.cvtColor(rgb(i), cv2.COLOR_RGB2BGR); P = V @ poses[i][:3, :3].T + poses[i][:3, 3]; uv = P @ K.T; uv = (uv[:, :2] / uv[:, 2:3]).astype(int)
    for e0, e1 in E: cv2.line(im, tuple(uv[e0]), tuple(uv[e1]), (0, 255, 0), 1)
    cv2.imwrite(str(out / f'overlay_{i:03d}.jpg'), im)
print('TRACK_FP_OK', a.case, len(names), 'frames, registered at', a.reg, names[a.reg])
