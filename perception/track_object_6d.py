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

Rule v2 (2026-10-20, written after seeing v1 dev results, before running v2; disclosed):
  v2a  + SAM 2 masks propagated from the start mask (perception/sam2_propagate.py). A mask is usable
       when it has >= 300 px and does not touch the border. Every frame with a usable mask: after PnP,
       Nelder-Mead refit of the translation only (rotation kept) to maximise silhouette IoU.
       When flow/PnP fails but the mask is usable: translation refit to the mask from the last pose
       (rotation carried over, status "mask_recovered"), then reseed. Lost only when both fail.
  v2b  v2a + new corners only where the eroded SAM 2 mask also covers the object (hand pixels that
       occlude the object fall outside the mask).
  v2c  v2a, but the silhouette is fitted to the convex hull of the SAM 2 mask (fingers in front of the
       object cut notches into the visible mask; the hull restores the outline). Written after seeing
       v2a/v2b (occlusion pushed the object away) and a failed WiLoR-box+SAM hand-mask attempt.
  v2d  v2c + up to 3 consecutive frames may have neither flow/PnP nor a usable mask (single-frame
       SAM 2 drop-outs, a glitched frame); they get no pose (status "gap"), flow resumes from the
       last good frame. Written after seeing v2c lose the vegetable box at one empty-mask frame.
Frozen 2026-10-23 (charter v2.0): v2d is the object-line tracking rule for M3/M4; not changed after this date.

usage (repo root, tools/hand_mesh_env python, PYOPENGL_PLATFORM=egl):
    python -m perception.track_object_6d FRAMES_DIR START_FRAME MASK SAM3D_RUN_DIR HAND_RULER_JSON OUT_DIR [v2a|v2b|v2c|v2d MASKS_DIR]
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
try:
    import imageio_ffmpeg
    FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
except ImportError:
    FFMPEG = "ffmpeg"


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


def refine_translation(ren, R, t, mask):
    """v2: local silhouette fit of the translation to the SAM 2 mask (rotation kept)."""
    cost = lambda d: 1 - iou(ren.depth(R, t + d) > 0, mask)
    res = minimize(cost, np.zeros(3), method="Nelder-Mead",
                   options=dict(initial_simplex=np.vstack([np.zeros(3), np.diag([.003, .003, .015])]), maxiter=80, xatol=2e-4, fatol=1e-3))
    return t + res.x, 1 - res.fun


def hull(m):
    if not m.any():
        return m
    pts = cv2.findNonZero(m.astype(np.uint8))
    h = np.zeros(m.shape, np.uint8); cv2.fillConvexPoly(h, cv2.convexHull(pts), 1)
    return h.astype(bool)


def mask_ok(m):
    return m is not None and m.sum() >= 300 and not (m[0].any() or m[-1].any() or m[:, 0].any() or m[:, -1].any())


def seed(ren, K, gray, R, t, keep_uv=None, region=None):
    d = ren.depth(R, t)
    m = cv2.erode((d > 0).astype(np.uint8), np.ones((7, 7), np.uint8))
    if region is not None:  # v2b: only where the SAM 2 mask also sees the object (drops hand pixels)
        m &= cv2.erode(region.astype(np.uint8), np.ones((7, 7), np.uint8))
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


def track(frames, start, ren, K, R0, t0, step, masks=None, seed_in_mask=False, max_gap=0):
    """masks=None is rule v1. With masks (v2a): silhouette refinement of t each frame, and recovery
    from a flow/PnP loss by refitting t to the mask (rotation carried over). seed_in_mask adds v2b."""
    grays = {}
    g = lambda i: grays.setdefault(i, cv2.cvtColor(cv2.imread(str(frames[i])), cv2.COLOR_BGR2GRAY))
    M = lambda i: masks.get(i) if masks is not None else None
    region = lambda i: M(i) if seed_in_mask and mask_ok(M(i)) else None
    R, t = R0, t0
    uv, X = seed(ren, K, g(start), R, t, region=region(start)); n_seed = len(uv)
    out = {start: dict(R=R, t=t, status="start", n_tracked=len(uv), n_inliers=len(uv), inlier_uv=uv, outlier_uv=uv[:0])}
    i, gap = start, 0
    while 0 <= i + step * (gap + 1) < len(frames):
        j = i + step * (gap + 1)       # gap > 0: flow from the last good frame i over skipped frames
        status, rec = "tracked", None
        if len(uv):
            p1, st, _ = cv2.calcOpticalFlowPyrLK(g(i), g(j), uv.reshape(-1, 1, 2), None, **LK)
            p0, st2, _ = cv2.calcOpticalFlowPyrLK(g(j), g(i), p1, None, **LK)
            good = (st[:, 0] == 1) & (st2[:, 0] == 1) & (np.linalg.norm(p0.reshape(-1, 2) - uv, axis=1) < 1.0)
            uv1, X1 = p1.reshape(-1, 2)[good], X[good]
        else:
            uv1, X1 = uv, X
        inl = None
        if len(uv1) >= LOST_INLIERS:
            rvec = cv2.Rodrigues(R)[0]; tvec = t.reshape(3, 1).copy()
            ok, rvec, tvec, inl = cv2.solvePnPRansac(X1, uv1, K, None, rvec, tvec, useExtrinsicGuess=True,
                                                     iterationsCount=200, reprojectionError=3.0, flags=cv2.SOLVEPNP_ITERATIVE)
            if not ok or inl is None or len(inl) < LOST_INLIERS:
                inl = None
        if inl is not None:
            inl = inl[:, 0]
            rvec, tvec = cv2.solvePnPRefineLM(X1[inl], uv1[inl], K, None, rvec, tvec)
            R, t = cv2.Rodrigues(rvec)[0], tvec[:, 0]
            mask_out = np.ones(len(uv1), bool); mask_out[inl] = False
            rec = dict(n_tracked=len(uv1), n_inliers=len(inl), inlier_uv=uv1[inl], outlier_uv=uv1[mask_out])
            uv, X = uv1[inl], X1[inl]
        elif mask_ok(M(j)):
            t, _, _ = fit_translation(ren, R, t, M(j))          # recovery: rotation from the last good frame
            rec = dict(n_tracked=len(uv1), n_inliers=0, inlier_uv=uv1[:0], outlier_uv=uv1)
            uv, X = uv1[:0], X1[:0]; status = "mask_recovered"
        elif gap < max_gap:
            out[j] = dict(status="gap", n_tracked=len(uv1), n_inliers=0); gap += 1; continue
        else:
            out[j] = dict(status="lost", n_tracked=len(uv1), n_inliers=0 if inl is None else len(inl)); break
        if mask_ok(M(j)) and status != "mask_recovered":
            t, rec["mask_iou"] = refine_translation(ren, R, t, M(j))
        if len(uv) < max(MIN_INLIERS, n_seed // 2):
            nu, nX = seed(ren, K, g(j), R, t, keep_uv=uv, region=region(j))
            uv, X = np.r_[uv, nu].astype(np.float32), np.r_[X, nX]; n_seed = len(uv)
            status = status if status == "mask_recovered" else "reseeded"
        rec.update(R=R, t=t, status=status); out[j] = rec; i, gap = j, 0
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


def main(frames_dir, start, mask_path, run_dir, ruler_json, out, variant="v1", masks_dir=None):
    frames_dir, run_dir, out, start = Path(frames_dir), Path(run_dir), Path(out), int(start)
    assert variant in ("v1", "v2a", "v2b", "v2c", "v2d") and (variant == "v1") == (masks_dir is None)
    masks = None if masks_dir is None else {int(p.stem): cv2.imread(str(p), cv2.IMREAD_GRAYSCALE) > 127 for p in Path(masks_dir).glob("*.png")}
    if variant in ("v2c", "v2d"):
        masks = {i: hull(m) for i, m in masks.items()}
    out.mkdir(parents=True, exist_ok=True)
    und = json.load(open(frames_dir / "undistort_report.json"))
    frames = [frames_dir / f"{f:06d}.png" for f in und["frames"]]
    assert und["frames"] == list(range(len(frames)))
    f, (cx, cy) = und["pinhole_focal_px"], und["pinhole_principal_point"]
    K = np.array([[f, 0, cx], [0, f, cy], [0, 0, 1.0]])
    ruler = json.load(open(ruler_json))
    oracle = "scale_factor_oracle_gt" in ruler          # "ideal perception" diagnostic arm (GT size), labelled
    k = ruler["scale_factor_oracle_gt"] if oracle else ruler["scale_factor_k_handpix_v2"]
    verts, faces, R0, t_sam = load_object(run_dir, k)
    W, H = und["pinhole_size"]
    ren = Renderer(verts, faces, K, (W, H)); ren.K = K
    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE) > 127
    t0, iou_fit, iou_sam_t = fit_translation(ren, R0, t_sam, mask)
    print(f"start translation refit: IoU {iou_sam_t:.3f} -> {iou_fit:.3f}; t {np.round(t_sam, 3)} -> {np.round(t0, 3)}")
    kw = dict(masks=masks, seed_in_mask=variant == "v2b", max_gap=3 if variant == "v2d" else 0)
    recs = track(frames, start, ren, K, R0, t0, +1, **kw)
    recs.update(track(frames, start, ren, K, R0, t0, -1, **kw))
    lost = [i for i, r in recs.items() if r["status"] == "lost"]
    rows = []
    for i in range(len(frames)):
        r = recs.get(i)
        if r is None or "R" not in r:
            rows.append(dict(frame=i, status=r["status"] if r else "not_reached", n_tracked=r["n_tracked"] if r else 0))
            continue
        rows.append(dict(frame=i, status=r["status"], n_tracked=r["n_tracked"], n_inliers=r["n_inliers"],
                         mask_iou=r.get("mask_iou"), R_cam_from_obj=r["R"].tolist(), t_cam_from_obj_m=r["t"].tolist()))
    fps = 30
    vw = cv2.VideoWriter(str(out / "_track.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, (1200, 600))
    for i in range(len(frames)):
        r = recs.get(i, dict(status="not_reached"))
        lab = f"frame {i}  {r['status']}" + (f"  inliers {r['n_inliers']}" if "R" in r else "")
        im = draw(frames[i], r, ren, K, lab)
        if masks is not None and masks.get(i) is not None:
            cs, _ = cv2.findContours(masks[i].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            cv2.drawContours(im, cs, -1, (0, 230, 255), 1)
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
    os.system(f"{FFMPEG} -loglevel error -y -i {out/'_track.mp4'} -c:v libx264 -pix_fmt yuv420p {out/'track.mp4'} && rm {out/'_track.mp4'}")
    n_ok = sum(1 for r in rows if "R_cam_from_obj" in r)
    rep = dict(rule=f"track_object_6d {variant}", frames_dir=str(frames_dir), masks_dir=masks_dir, start_frame=start, frames=len(frames), frames_with_pose=n_ok,
               lost_at=lost, gap_frames=sum(1 for r in rows if r["status"] == "gap"), mask_recovered=sum(1 for r in rows if r["status"] == "mask_recovered"), reseeds=sum(1 for r in rows if r["status"] == "reseeded"),
               k_v2=k, start_iou_sam_translation=iou_sam_t, start_iou_refit=iou_fit,
               t_start_sam_scaled=t_sam.tolist(), t_start_refit=t0.tolist(),
               intrinsics=K.tolist(), gt_used=oracle, oracle_scale_gt=oracle, hand_pixels_removed=variant == "v2b", poses=rows)
    json.dump(rep, open(out / "track.json", "w"), indent=1)
    np.savez_compressed(out / "object_mesh_metric.npz", vertices=verts.astype(np.float32), faces=faces)
    print(f"poses {n_ok}/{len(frames)}  lost at {lost}  reseeds {rep['reseeds']}")


if __name__ == "__main__":
    main(*sys.argv[1:])
