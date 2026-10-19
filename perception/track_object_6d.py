"""Minimal 6D object tracking from RGB: optical flow + PnP (charter P2, minimal version).

Inputs (all RGB-arm products, no GT):
  - undistorted pinhole frames + their intrinsics report (perception/undistort_aria.py --frames)
  - SAM 3D mesh + pose for the start frame, and the predicted object mask of that frame
  - hand-ruler scale factor (frozen rule v2, perception/hand_ruler.py)

Rule v1 (2026-10-20, fixed before running):
  1. Metric object = SAM 3D unit mesh x SAM 3D scale x k_v2. Start rotation = SAM 3D rotation.
     Start translation is refit (Nelder-Mead on silhouette IoU) so the metric mesh matches the
     predicted mask under the TRUE pinhole intrinsics (SAM 3D placed it with its own guessed focal).
  2. Seed: Shi-Tomasi corners inside the eroded rendered silhouette; 3D points = rendered depth
     back-projected into the object frame.
  3. Each frame: pyramidal Lucas-Kanade flow with forward-backward check (<1 px), then
     solvePnPRansac (3 px, previous pose as guess) and LM refinement on inliers.
  4. Reseed (add new corners at the current pose) when inliers < max(15, half of the last seed).
     Lost when fewer than 8 inliers or no PnP solution: that direction stops there; no pose is
     filled in afterwards.
  Tracking runs forward and backward from the start frame.
Hand pixels are not removed (disclosed): while the object is held, the hand moves with it.

usage (repo root, tools/hand_mesh_env python, PYOPENGL_PLATFORM=egl):
    python -m perception.track_object_6d FRAMES_DIR START_FRAME MASK SAM3D_RUN_DIR HAND_RULER_JSON OUT_DIR
"""
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
import cv2
import numpy as np
import pyrender
import trimesh
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation

Y_UP = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], float)  # SAM 3D glb (z-up) -> its local frame
P3D_TO_CV = np.diag([-1.0, -1.0, 1.0])                       # pytorch3d camera -> OpenCV camera
GL_FROM_CV = np.diag([1.0, -1.0, -1.0, 1.0])
LK = dict(winSize=(21, 21), maxLevel=3, criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))
MIN_INLIERS, LOST_INLIERS = 15, 8


def load_object(run_dir, k):
    """Metric object-frame vertices/faces and the SAM 3D start pose in OpenCV camera coordinates."""
    g = trimesh.load(run_dir / "mesh.glb", force="mesh")
    pose = json.load(open(run_dir / "report.json"))["pose_camera_frame"]
    w, x, y, z = pose["rotation"]
    R = Rotation.from_quat([x, y, z, w]).as_matrix()       # column-vector matrix; pytorch3d applies p @ R
    s = pose["scale"][0]
    verts = (g.vertices @ Y_UP.T) * s * k                   # object frame, metres (hand-ruler scaled)
    R_cv = P3D_TO_CV @ R.T
    t_cv = P3D_TO_CV @ np.array(pose["translation"]) * k
    return verts, g.faces, R_cv, t_cv


class Renderer:
    def __init__(self, verts, faces, K, size):
        self.r = pyrender.OffscreenRenderer(size[0], size[1])
        self.scene = pyrender.Scene(bg_color=[0, 0, 0, 0])
        self.node = self.scene.add(pyrender.Mesh.from_trimesh(trimesh.Trimesh(verts, faces, process=False)))
        self.scene.add(pyrender.IntrinsicsCamera(K[0, 0], K[1, 1], K[0, 2], K[1, 2], znear=0.01, zfar=10))

    def depth(self, R, t):
        T = np.eye(4); T[:3, :3] = R; T[:3, 3] = t
        self.scene.set_pose(self.node, GL_FROM_CV @ T)
        return self.r.render(self.scene, flags=pyrender.RenderFlags.DEPTH_ONLY)


def iou(a, b):
    return float((a & b).sum() / max(1, (a | b).sum()))


def fit_translation(ren, R, t0, mask):
    """Refit start translation so the metric mesh silhouette matches the predicted mask."""
    area = mask.sum()
    sil = ren.depth(R, t0) > 0
    t = t0 * np.sqrt(max(sil.sum(), 1) / area)               # depth so the silhouette area matches
    ys, xs = np.nonzero(mask); sil = ren.depth(R, t) > 0; ys2, xs2 = np.nonzero(sil)
    f = ren.K[0, 0]
    t[:2] += (np.r_[xs.mean() - xs2.mean(), ys.mean() - ys2.mean()]) * t[2] / f
    cost = lambda d: 1 - iou(ren.depth(R, t + d) > 0, mask)
    res = minimize(cost, np.zeros(3), method="Nelder-Mead",
                   options=dict(initial_simplex=np.vstack([np.zeros(3), np.diag([.005, .005, .02])]), maxiter=150, xatol=1e-4, fatol=1e-4))
    return t + res.x, 1 - res.fun, 1 - cost(t0 - t)


def seed(ren, K, gray, R, t, keep_uv=None):
    d = ren.depth(R, t)
    m = cv2.erode((d > 0).astype(np.uint8), np.ones((7, 7), np.uint8))
    if keep_uv is not None:
        for u, v in keep_uv.astype(int):
            cv2.circle(m, (u, v), 4, 0, -1)
    c = cv2.goodFeaturesToTrack(gray, maxCorners=300, qualityLevel=0.01, minDistance=3, mask=m)
    if c is None:
        return np.zeros((0, 2), np.float32), np.zeros((0, 3))
    uv = c.reshape(-1, 2)
    z = d[uv[:, 1].astype(int), uv[:, 0].astype(int)]
    ok = z > 0; uv, z = uv[ok], z[ok]
    Xc = np.c_[(uv[:, 0] - K[0, 2]) / K[0, 0], (uv[:, 1] - K[1, 2]) / K[1, 1], np.ones(len(uv))] * z[:, None]
    return uv.astype(np.float32), (Xc - t) @ R                # object frame: R^T (Xc - t)


def track(frames, start, ren, K, R0, t0, step):
    grays = {}
    g = lambda i: grays.setdefault(i, cv2.cvtColor(cv2.imread(str(frames[i])), cv2.COLOR_BGR2GRAY))
    R, t = R0, t0
    uv, X = seed(ren, K, g(start), R, t); n_seed = len(uv)
    out = {start: dict(R=R, t=t, status="start", n_tracked=len(uv), n_inliers=len(uv), inlier_uv=uv, outlier_uv=uv[:0])}
    i = start
    while 0 <= i + step < len(frames):
        j = i + step
        p1, st, _ = cv2.calcOpticalFlowPyrLK(g(i), g(j), uv.reshape(-1, 1, 2), None, **LK)
        p0, st2, _ = cv2.calcOpticalFlowPyrLK(g(j), g(i), p1, None, **LK)
        good = (st[:, 0] == 1) & (st2[:, 0] == 1) & (np.linalg.norm(p0.reshape(-1, 2) - uv, axis=1) < 1.0)
        uv1, X1 = p1.reshape(-1, 2)[good], X[good]
        status = "tracked"
        if len(uv1) < LOST_INLIERS:
            out[j] = dict(status="lost", n_tracked=len(uv1), n_inliers=0); break
        rvec = cv2.Rodrigues(R)[0]; tvec = t.reshape(3, 1).copy()
        ok, rvec, tvec, inl = cv2.solvePnPRansac(X1, uv1, K, None, rvec, tvec, useExtrinsicGuess=True,
                                                 iterationsCount=200, reprojectionError=3.0, flags=cv2.SOLVEPNP_ITERATIVE)
        if not ok or inl is None or len(inl) < LOST_INLIERS:
            out[j] = dict(status="lost", n_tracked=len(uv1), n_inliers=0 if inl is None else len(inl)); break
        inl = inl[:, 0]
        rvec, tvec = cv2.solvePnPRefineLM(X1[inl], uv1[inl], K, None, rvec, tvec)
        R, t = cv2.Rodrigues(rvec)[0], tvec[:, 0]
        mask_out = np.ones(len(uv1), bool); mask_out[inl] = False
        rec = dict(R=R, t=t, n_tracked=len(uv1), n_inliers=len(inl), inlier_uv=uv1[inl], outlier_uv=uv1[mask_out])
        uv, X = uv1[inl], X1[inl]
        if len(uv) < max(MIN_INLIERS, n_seed // 2):
            nu, nX = seed(ren, K, g(j), R, t, keep_uv=uv)
            uv, X = np.r_[uv, nu].astype(np.float32), np.r_[X, nX]; n_seed = len(uv); status = "reseeded"
        rec["status"] = status; out[j] = rec; i = j
    return out


def draw(frame_path, rec, ren, K, label):
    im = cv2.imread(str(frame_path))
    if "R" in rec:
        sil = (ren.depth(rec["R"], rec["t"]) > 0).astype(np.uint8)
        cs, _ = cv2.findContours(sil, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(im, cs, -1, (255, 140, 40), 2)
        ax = np.float32([[0, 0, 0], [.05, 0, 0], [0, .05, 0], [0, 0, .05]])
        p, _ = cv2.projectPoints(ax, cv2.Rodrigues(rec["R"])[0], rec["t"], K, None); p = p.reshape(-1, 2).astype(int)
        for q, c in zip(p[1:], [(60, 60, 255), (60, 220, 60), (255, 120, 60)]):
            cv2.line(im, tuple(p[0]), tuple(q), c, 2)
        for u, v in rec["inlier_uv"].astype(int):
            cv2.circle(im, (u, v), 2, (80, 230, 80), -1)
        for u, v in rec["outlier_uv"].astype(int):
            cv2.circle(im, (u, v), 2, (60, 60, 255), -1)
    color = (60, 60, 255) if rec["status"] == "lost" else (255, 255, 255)
    cv2.putText(im, label, (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.2, color, 3)
    return im


def main(frames_dir, start, mask_path, run_dir, ruler_json, out):
    frames_dir, run_dir, out, start = Path(frames_dir), Path(run_dir), Path(out), int(start)
    out.mkdir(parents=True, exist_ok=True)
    und = json.load(open(frames_dir / "undistort_report.json"))
    frames = [frames_dir / f"{f:06d}.png" for f in und["frames"]]
    assert und["frames"] == list(range(len(frames)))
    f, (cx, cy) = und["pinhole_focal_px"], und["pinhole_principal_point"]
    K = np.array([[f, 0, cx], [0, f, cy], [0, 0, 1.0]])
    k = json.load(open(ruler_json))["scale_factor_k_handpix_v2"]
    verts, faces, R0, t_sam = load_object(run_dir, k)
    W, H = und["pinhole_size"]
    ren = Renderer(verts, faces, K, (W, H)); ren.K = K
    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE) > 127
    t0, iou_fit, iou_sam_t = fit_translation(ren, R0, t_sam, mask)
    print(f"start translation refit: IoU {iou_sam_t:.3f} -> {iou_fit:.3f}; t {np.round(t_sam, 3)} -> {np.round(t0, 3)}")
    recs = track(frames, start, ren, K, R0, t0, +1)
    recs.update(track(frames, start, ren, K, R0, t0, -1))
    lost = [i for i, r in recs.items() if r["status"] == "lost"]
    rows = []
    for i in range(len(frames)):
        r = recs.get(i)
        if r is None or "R" not in r:
            rows.append(dict(frame=i, status="lost" if r else "not_reached", n_tracked=r["n_tracked"] if r else 0))
            continue
        rows.append(dict(frame=i, status=r["status"], n_tracked=r["n_tracked"], n_inliers=r["n_inliers"],
                         R_cam_from_obj=r["R"].tolist(), t_cam_from_obj_m=r["t"].tolist()))
    fps = 30
    vw = cv2.VideoWriter(str(out / "_track.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, (1200, 600))
    for i in range(len(frames)):
        r = recs.get(i, dict(status="not_reached"))
        lab = f"frame {i}  {r['status']}" + (f"  inliers {r['n_inliers']}" if "R" in r else "")
        im = draw(frames[i], r, ren, K, lab)
        ys, xs = np.nonzero(mask); c = np.r_[xs.mean(), ys.mean()]
        if "R" in r:
            c = (K @ r["t"])[:2] / r["t"][2]
        h = 160; x0 = int(np.clip(c[0] - h, 0, W - 2 * h)); y0 = int(np.clip(c[1] - h, 0, H - 2 * h))
        crop = cv2.resize(im[y0:y0 + 2 * h, x0:x0 + 2 * h], (600, 600))
        full = cv2.resize(im, (600, 600)); cv2.rectangle(full, (x0 * 600 // W, y0 * 600 // H), ((x0 + 2 * h) * 600 // W, (y0 + 2 * h) * 600 // H), (0, 255, 255), 2)
        vw.write(np.hstack([full, crop]))
        if i in (0, start, len(frames) - 1) or i % 30 == 0:
            cv2.imwrite(str(out / f"frame_{i:03d}.jpg"), np.hstack([full, crop]))
    vw.release()
    os.system(f"ffmpeg -loglevel error -y -i {out/'_track.mp4'} -c:v libx264 -pix_fmt yuv420p {out/'track.mp4'} && rm {out/'_track.mp4'}")
    n_ok = sum(1 for r in rows if "R_cam_from_obj" in r)
    rep = dict(rule="track_object_6d v1 (flow + PnP)", start_frame=start, frames=len(frames), frames_with_pose=n_ok,
               lost_at=lost, reseeds=sum(1 for r in rows if r["status"] == "reseeded"),
               k_v2=k, start_iou_sam_translation=iou_sam_t, start_iou_refit=iou_fit,
               t_start_sam_scaled=t_sam.tolist(), t_start_refit=t0.tolist(),
               intrinsics=K.tolist(), gt_used=False, hand_pixels_removed=False, poses=rows)
    json.dump(rep, open(out / "track.json", "w"), indent=1)
    np.savez_compressed(out / "object_mesh_metric.npz", vertices=verts.astype(np.float32), faces=faces)
    print(f"poses {n_ok}/{len(frames)}  lost at {lost}  reseeds {rep['reseeds']}")


if __name__ == "__main__":
    main(*sys.argv[1:])
