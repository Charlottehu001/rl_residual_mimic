"""Put a ForeHOI mesh (normalized, canonical frame) into the place of the SAM 3D mesh, so the frozen tracker v2d,
camera motion and RGB-nominal code run on it unchanged. RGB only (no GT).

Rule (fixed before running on the dev objects):
  1. Metric SAM 3D object in the camera frame of the input view: tracker.load_object (unit mesh x SAM 3D scale x k_v2).
  2. Orientation: ForeHOI points scaled to the SAM 3D RMS radius, 24 principal-axis rotations, each refined by ICP to the
     SAM 3D points; the 4 best by Chamfer are kept as candidates.
  3. Size and position: for each candidate, Nelder-Mead on (log scale, x, y) maximising silhouette IoU with the input
     mask under the true pinhole intrinsics; the depth of the centroid stays at the SAM 3D (hand-ruler) depth, so
     the metric size comes from the observed outline at the hand-anchored depth. Best IoU wins.
  4. Write a SAM 3D-format run dir: mesh.glb holds the ForeHOI vertices expressed in the SAM 3D unit-mesh frame (so
     load_object() reproduces the registered pose), report.json/tensors.pt are the SAM 3D ones.

usage (tools/hand_mesh_env python, PYOPENGL_PLATFORM=egl):
  python -m perception.forehoi_register SAM3D_DIR FOREHOI_MESH INPUT_MASK FRAMES_DIR HAND_RULER_JSON OUT_DIR
"""
import json
import os
import shutil
import sys
from pathlib import Path

os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
import cv2
import numpy as np
import pyrender
import trimesh
from scipy.optimize import minimize
from scipy.spatial import cKDTree

from perception.track_object_6d import Y_UP, Renderer, iou, load_object

sys.path.insert(0, 'scripts')
from eval_mesh_shape import rotations  # noqa: E402


def cluster_simplify(mesh, cell):
    """Vertex clustering (copy of rl/m3/rgb_nominal.cluster_simplify)."""
    q = np.round(mesh.vertices / cell).astype(np.int64)
    _, inv = np.unique(q, axis=0, return_inverse=True); inv = inv.reshape(-1)
    V = np.zeros((inv.max() + 1, 3)); np.add.at(V, inv, mesh.vertices); V /= np.bincount(inv)[:, None]
    F = inv[mesh.faces]
    F = F[(F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 0] != F[:, 2])]
    F = F[np.unique(np.sort(F, axis=1), axis=0, return_index=True)[1]]
    return trimesh.Trimesh(V, F, process=False)


def icp(Q, tree, G, it=30):
    for _ in range(it):
        _, i = tree.query(Q)
        mq, mg = Q.mean(0), G[i].mean(0)
        U, _, Vt = np.linalg.svd((Q - mq).T @ (G[i] - mg))
        if np.linalg.det(U @ Vt) < 0:
            U[:, -1] *= -1
        Q = (Q - mq) @ (U @ Vt) + mg
    d = tree.query(Q)[0]
    return Q, d.mean() + cKDTree(Q).query(G)[0].mean()


def main(sam3d_dir, fh_mesh, mask_path, frames_dir, ruler_json, out):
    sam3d_dir, out = Path(sam3d_dir), Path(out); out.mkdir(parents=True, exist_ok=True)
    k = json.load(open(ruler_json))['scale_factor_k_handpix_v2']
    V, F, R_cv, t_cv = load_object(sam3d_dir, k)
    S = V @ R_cv.T + t_cv                                     # SAM 3D metric points, camera frame
    und = json.load(open(Path(frames_dir) / 'undistort_report.json'))
    f, c = und['pinhole_focal_px'], und['pinhole_principal_point']
    K = np.array([[f, 0, c[0]], [0, f, c[1]], [0, 0, 1.]])
    mask = cv2.imread(str(mask_path), 0) > 127
    H, W = mask.shape
    fh = trimesh.load(fh_mesh, force='mesh')
    fh = cluster_simplify(fh, 0.01)                          # unit-cube mesh, 1 cm-of-unit cells (same rule as rl/m3)
    P = fh.vertices - fh.vertices.mean(0)
    rs = np.sqrt(((S - S.mean(0)) ** 2).sum(1).mean())
    P = P / np.sqrt((P ** 2).sum(1).mean()) * rs
    Sc = S - S.mean(0); tree = cKDTree(Sc)
    cands = []
    for R in rotations():
        Q, ch = icp(P @ R.T, tree, Sc)
        cands.append((ch, Q))
    cands = sorted(cands, key=lambda x: x[0])[:4]
    ren = Renderer(np.zeros((3, 3)), np.array([[0, 1, 2]]), K, (W, H))
    best = None
    for ch, Q in cands:
        # Q (centred, SAM 3D size) -> camera points X = s*Q + S.mean + [dx, dy, 0]
        mesh_q = trimesh.Trimesh(Q, fh.faces, process=False)
        ren.scene.remove_node(ren.node)
        ren.node = ren.scene.add(pyrender.Mesh.from_trimesh(mesh_q))
        c0 = S.mean(0)

        def cost(x):
            s, dx, dy = np.exp(x[0]), x[1], x[2]
            # Q is centred: pose = similarity [s*I | c0 + (dx, dy, 0)] (centroid depth fixed), OpenCV -> GL camera
            T = np.eye(4); T[:3, :3] *= s; T[:3, 3] = c0 + np.r_[dx, dy, 0]
            ren.scene.set_pose(ren.node, np.diag([1., -1., -1., 1.]) @ T)
            sil = ren.r.render(ren.scene, flags=pyrender.RenderFlags.DEPTH_ONLY) > 0
            return 1 - iou(sil, mask)
        res = minimize(cost, np.zeros(3), method='Nelder-Mead',
                       options=dict(initial_simplex=np.vstack([np.zeros(3), np.diag([.1, .005, .005])]), maxiter=200, xatol=1e-4, fatol=1e-4))
        if best is None or res.fun < best[0]:
            best = (res.fun, res.x, Q, ch)
    fun, x, Q, ch = best
    s = np.exp(x[0]); X = s * Q + S.mean(0) + np.r_[x[1], x[2], 0]
    # SAM 3D-frame vertices so that load_object() gives X: (G @ Y_UP.T)*scale*k = R_cv^T (X - t_cv)
    pose = json.load(open(sam3d_dir / 'report.json'))['pose_camera_frame']
    obj = (X - t_cv) @ R_cv / (pose['scale'][0] * k)
    G = obj @ np.linalg.inv(Y_UP.T)
    trimesh.Trimesh(G, fh.faces, process=False).export(out / 'mesh.glb')
    shutil.copy(sam3d_dir / 'report.json', out / 'report.json')
    if not (out / 'tensors.pt').exists():
        os.symlink((sam3d_dir / 'tensors.pt').resolve(), out / 'tensors.pt')
    # IoU of the SAM 3D mesh at the same depth rule, for reference
    ren.scene.remove_node(ren.node)
    ren.node = ren.scene.add(pyrender.Mesh.from_trimesh(trimesh.Trimesh(S, F, process=False)))
    ren.scene.set_pose(ren.node, np.diag([1., -1., -1., 1.]))
    iou_sam = iou(ren.r.render(ren.scene, flags=pyrender.RenderFlags.DEPTH_ONLY) > 0, mask)
    ext = lambda A: sorted((A.max(0) - A.min(0)) * 1000, reverse=True)
    rep = dict(rule=__doc__.split('usage')[0].strip(), sam3d_dir=str(sam3d_dir), forehoi_mesh=str(fh_mesh), k_v2=k,
               chamfer_to_sam3d_m=float(ch), scale_vs_sam3d_rms=float(s), xy_shift_m=[float(x[1]), float(x[2])],
               iou_input_mask=float(1 - fun), iou_sam3d_same_view=float(iou_sam),
               extents_mm_forehoi=[float(e) for e in ext(X)], extents_mm_sam3d=[float(e) for e in ext(S)], gt_used=False)
    json.dump(rep, open(out / 'register.json', 'w'), indent=1)
    print(json.dumps({k_: rep[k_] for k_ in ('iou_input_mask', 'iou_sam3d_same_view', 'extents_mm_forehoi', 'extents_mm_sam3d', 'scale_vs_sam3d_rms')}))


if __name__ == '__main__':
    main(*sys.argv[1:])
