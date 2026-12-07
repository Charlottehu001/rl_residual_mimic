"""Module C candidate tracker: RGBTrack (arXiv 2506.17119; depth-free FoundationPose, tools/RGBTrack) on the existing RGB chain.

RGB-only at inference: frames, the perceived metric mesh, the start pose and intrinsics all come from the existing chain
(`<base>__fh/track_v2d`); no GT is read. Only the per-frame tracking is replaced: starting from the same start pose as tracker v2d,
the FoundationPose refiner network (render-and-compare) updates the pose frame to frame with zero depth input (RGBTrack "mode 0").

Run with tools/rgbtrack_env/bin/python (see tools/rgbtrack_install.md for the environment variables):
    python perception/track_rgbtrack.py <base> [--tag __rt] [--iters 2] [--texture start]
Output: artifacts/m3_rgb/<base><tag>/ (links of <base>__fh) with its own track_v2d/track.json (same schema as track_object_6d).
"""
import argparse, json, os, sys, types
from pathlib import Path

import numpy as np

ROOT = Path('artifacts/m3_rgb').resolve()
RT = Path('tools/RGBTrack').resolve()
SRC = '__fh'


def project_colors(V, F, T, K, img):
    """Colour vertices visible in the start frame with that frame's pixels (others stay grey). Visibility by a z-buffer of vertices."""
    import cv2
    P = V @ T[:3, :3].T + T[:3, 3]
    uv = P @ K.T; uv = uv[:, :2] / uv[:, 2:3]
    H, W = img.shape[:2]
    u, v = np.round(uv[:, 0]).astype(int), np.round(uv[:, 1]).astype(int)
    ok = (u >= 0) & (u < W) & (v >= 0) & (v < H) & (P[:, 2] > 0)
    zb = np.full((H, W), np.inf)
    np.minimum.at(zb, (v[ok], u[ok]), P[ok, 2])
    zb = cv2.erode(zb, np.ones((5, 5)))                       # min-filter: fill holes between projected vertices
    vis = ok.copy(); vis[ok] = P[ok, 2] <= zb[v[ok], u[ok]] + 0.01
    col = np.full((len(V), 3), 128, np.uint8)
    col[vis] = img[v[vis], u[vis]]
    return col, float(vis.mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('base'); ap.add_argument('--tag', default='__rt'); ap.add_argument('--iters', type=int, default=2)
    ap.add_argument('--texture', default='none', choices=['none', 'start'])
    ap.add_argument('--mask', type=int, default=0, help='1: upstream mask-guided depth-free tracking with loss recovery (SAM2 masks)')
    a = ap.parse_args()
    src = ROOT / (a.base + SRC)
    tr = json.load(open(src / 'track_v2d/track.json'))
    assert not tr.get('gt_used'), 'source track must be the RGB chain'
    z = np.load(src / 'track_v2d/object_mesh_metric.npz')
    V, F = z['vertices'].astype(np.float64), z['faces']
    K = np.array(tr['intrinsics'])
    frames_dir = Path(tr['frames_dir'])
    n, start = tr['frames'], tr['start_frame']
    rec = {r['frame']: r for r in tr['poses']}
    T0 = np.eye(4); T0[:3, :3] = rec[start]['R_cam_from_obj']; T0[:3, 3] = rec[start]['t_cam_from_obj_m']

    import cv2, trimesh
    rgb = lambda i: cv2.cvtColor(cv2.imread(str(frames_dir / f'{i:06d}.png')), cv2.COLOR_BGR2RGB)
    mesh = trimesh.Trimesh(V, F, process=False)
    cov = None
    if a.texture == 'start':
        col, cov = project_colors(V, F, T0, K, rgb(start))
        mesh.visual = trimesh.visual.ColorVisuals(mesh, vertex_colors=np.c_[col, np.full(len(col), 255, np.uint8)])
    else:
        mesh.visual = trimesh.visual.ColorVisuals(mesh, vertex_colors=np.tile(np.array([128, 128, 128, 255], np.uint8), (len(V), 1)))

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
                         refiner=PoseRefinePredictor(), debug_dir='/tmp/_rgbtrack_dbg', debug=0, glctx=dr.RasterizeCudaContext())
    Tc = np.eye(4); Tc[:3, 3] = est.model_center                 # pose_last is the pose of the centred mesh
    H, W = rgb(start).shape[:2]
    zero = np.zeros((H, W), np.float32)
    poses = {start: T0}
    masks_dir = Path(tr['masks_dir'])
    def msk(i):
        m = cv2.imread(str(masks_dir / f'{i:06d}.png'), cv2.IMREAD_GRAYSCALE)
        return np.zeros((H, W), bool) if m is None else m > 127
    from scipy.spatial.transform import Rotation
    n_rec = 0
    for step in (+1, -1):
        P0 = T0 @ Tc
        est.pose_last = torch.as_tensor(P0, device='cuda', dtype=torch.float)
        if a.mask:                                               # same state that upstream register() leaves behind
            est.tracker = type(est.tracker)()
            est.tracker.initialize(P0[:3, 3].reshape(3, 1), Rotation.from_matrix(P0[:3, :3]).as_euler('xyz').reshape(3, 1))
            est.track_good = True; est.mask_last = msk(start); est.last_depth = np.ones((H, W)) * P0[2, 3]
        i = start + step
        while 0 <= i < n:
            if a.mask:
                n_rec += est.track_good is False
                poses[i] = np.asarray(est.track_one_new_without_depth(rgb=rgb(i), K=K, mask=msk(i), iteration=a.iters), np.float64).reshape(4, 4)
            else:
                poses[i] = est.track_one(rgb=rgb(i), depth=zero, K=K, iteration=a.iters).astype(np.float64)
            i += step

    dst = ROOT / (a.base + a.tag); dst.mkdir(exist_ok=True)
    for p in src.iterdir():
        if p.name != 'track_v2d' and not (dst / p.name).exists():
            os.symlink(os.readlink(p) if p.is_symlink() else os.path.relpath(p, dst), dst / p.name)
    t = dst / 'track_v2d'; t.mkdir(exist_ok=True)
    if not (t / 'object_mesh_metric.npz').exists():
        os.symlink(os.path.relpath((src / 'track_v2d/object_mesh_metric.npz').resolve(), t), t / 'object_mesh_metric.npz')
    rows = [dict(frame=i, status='start' if i == start else 'tracked', n_tracked=0, n_inliers=0, mask_iou=None,
                 R_cam_from_obj=poses[i][:3, :3].tolist(), t_cam_from_obj_m=poses[i][:3, 3].tolist()) for i in range(n)]
    out = {k: v for k, v in tr.items() if k != 'poses'}
    out.update(rule=f'rgbtrack mode0 iters{a.iters} texture-{a.texture} mask{a.mask} (start pose from {tr["rule"]})', frames_with_pose=n, lost_at=[],
               gap_frames=0, mask_recovered=0, reseeds=int(n_rec), gt_used=False, texture_coverage=cov, poses=rows)
    json.dump(out, open(t / 'track.json', 'w'), indent=1)

    edges = mesh.edges_unique[:: max(1, len(mesh.edges_unique) // 4000)]
    for i in sorted({0, start, n - 1, *range(0, n, 15)}):
        im = cv2.cvtColor(rgb(i), cv2.COLOR_RGB2BGR)
        P = V @ poses[i][:3, :3].T + poses[i][:3, 3]; uv = P @ K.T; uv = (uv[:, :2] / uv[:, 2:3]).astype(int)
        for e0, e1 in edges:
            cv2.line(im, tuple(uv[e0]), tuple(uv[e1]), (0, 255, 0), 1)
        c = uv.mean(0).astype(int); h = 200
        x0, y0 = int(np.clip(c[0] - h, 0, W - 2 * h)), int(np.clip(c[1] - h, 0, H - 2 * h))
        cv2.imwrite(str(t / f'frame_{i:03d}.jpg'), np.hstack([cv2.resize(im, (600, 600)), cv2.resize(im[y0:y0 + 2 * h, x0:x0 + 2 * h], (600, 600))]))
    print(f'RGBTRACK_OK {a.base}{a.tag} frames {n} start {start} texture_cov {cov}')


if __name__ == '__main__':
    main()
