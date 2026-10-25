"""Camera ego-motion and table-up direction from RGB for the M3 RGB nominal (object line <-> hand line common frame).

Rule (written before running, 2026-10-23):
  1. MoGe-2 (Ruicheng/moge-2-vitl-normal, project-local code/weights as perception/dev_round1_depth.py) on keyframes
     every KEY_STEP frames plus the reference frame, full 1408 px pinhole image, fov_x from the pinhole intrinsics.
  2. Static pixels = not (object mask dilated 25 px) and not (projected hand vertices' hull dilated 25 px), 20 px border cut.
  3. SIFT on static pixels, ratio test 0.75. Keyframe chain from the reference frame outward (forward and backward):
     3D points of keyframe k (its depth, scaled to the chain) + 2D in keyframe k' -> PnP RANSAC (3 px) + LM refine;
     depth scale of k' = median(predicted z / MoGe z) over the PnP inliers.
     Every frame t then gets PnP against its nearest chained keyframe.
  4. Metric scale: the reference depth is scaled so the median MoGe depth over the object mask equals the median
     visible-surface depth of the tracked metric object mesh at the reference frame (hand-ruler scale, frozen v2).
  5. Up: RANSAC plane (1 cm) on reference-frame static 3D points in a ring 25-160 px around the object mask;
     normal pointing toward the camera. World frame: origin = reference camera, z = up, x = camera forward on the table.
     v1.1 (2026-10-23, after the isolated GT check found an 87 deg up error on carton_milk -- the ring fit a wall/shelf
     plane behind the object): ring pixels must lie below the object mask centroid in the image, and RANSAC
     hypotheses must face up in the image (normal_y < -0.3 after orienting toward the camera).
     v1.2 (2026-10-25, M4-v2, post-hoc and disclosed: the held-out carton_oj fit a vertical shelf side, 85 deg up error,
     camera 5 cm above the "table"): a hypothesis must face clearly up (normal_y < -0.5) and the camera must be >= 0.2 m
     above it (a person looking at a table); if the ring has no such plane (< 200 inliers), the same test on all static
     pixels below the object centroid. Selected by env CAMERA_UP_RULE=v1.2 (default v1.1 stays frozen).
No GT is read.

usage (repo root, tools/object_mesh_env python):
    python -m perception.camera_motion FRAMES_DIR REF_FRAME MASKS_DIR HANDS_NPZ TRACK_DIR OUT_DIR [TRACK_FRAME_OFFSET]
"""
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

KEY_STEP = 5
MODEL = Path("tools/rgb_models/MoGe2/model.pt")


def moge_depth(paths, fov_x):
    sys.path[:0] = ["tools/MoGe", "tools/utils3d-moge"]
    from moge.model.v2 import MoGeModel
    model = MoGeModel.from_pretrained(MODEL).cuda().eval().requires_grad_(False)
    out = {}
    for k, p in paths.items():
        im = np.asarray(Image.open(p).convert("RGB"))
        x = torch.from_numpy(im.copy()).float().cuda().permute(2, 0, 1) / 255
        with torch.inference_mode():
            pred = model.infer(x, fov_x=fov_x, resolution_level=9, use_fp16=True)
        d = pred["depth"].float().cpu().numpy()
        d[~(pred["mask"].cpu().numpy() > 0)] = np.nan
        out[k] = d.astype(np.float32)
    del model; torch.cuda.empty_cache()
    return out


def static_mask(shape, obj_mask, hand_uv):
    m = np.ones(shape, np.uint8)
    ker = np.ones((51, 51), np.uint8)
    if obj_mask is not None:
        m[cv2.dilate(obj_mask.astype(np.uint8), ker) > 0] = 0
    if hand_uv is not None and len(hand_uv):
        h = np.zeros(shape, np.uint8)
        cv2.fillConvexPoly(h, cv2.convexHull(hand_uv.astype(np.int32)), 1)
        m[cv2.dilate(h, ker) > 0] = 0
    m[:20], m[-20:], m[:, :20], m[:, -20:] = 0, 0, 0, 0
    return m


def backproject(uv, z, K):
    return np.c_[(uv[:, 0] - K[0, 2]) / K[0, 0] * z, (uv[:, 1] - K[1, 2]) / K[1, 1] * z, z]


def pnp(kp_a, des_a, z_a, img_b_feats, K, sift_matcher):
    """3D from frame a (scaled depth z_a), 2D in b -> T_b_from_a (4x4), inlier 3D in a, inlier count."""
    kp_b, des_b = img_b_feats
    if des_a is None or des_b is None or len(kp_a) < 8 or len(kp_b) < 8:
        return None
    ms = sift_matcher.knnMatch(des_a, des_b, k=2)
    good = [m for m, n in (x for x in ms if len(x) == 2) if m.distance < 0.75 * n.distance]
    if len(good) < 12:
        return None
    ua = np.float32([kp_a[m.queryIdx].pt for m in good]); ub = np.float32([kp_b[m.trainIdx].pt for m in good])
    za = z_a[np.clip(ua[:, 1].astype(int), 0, z_a.shape[0] - 1), np.clip(ua[:, 0].astype(int), 0, z_a.shape[1] - 1)]
    ok = np.isfinite(za) & (za > 0.05)
    if ok.sum() < 12:
        return None
    P = backproject(ua[ok], za[ok], K); ub = ub[ok]
    r, rv, tv, inl = cv2.solvePnPRansac(P, ub, K, None, reprojectionError=3.0, iterationsCount=500, flags=cv2.SOLVEPNP_EPNP)
    if not r or inl is None or len(inl) < 10:
        return None
    inl = inl[:, 0]
    rv, tv = cv2.solvePnPRefineLM(P[inl], ub[inl], K, None, rv, tv)
    T = np.eye(4); T[:3, :3] = cv2.Rodrigues(rv)[0]; T[:3, 3] = tv[:, 0]
    return T, P[inl], ub[inl], len(inl)


UP_RULE = os.environ.get("CAMERA_UP_RULE", "v1.1")
MIN_NY, MIN_CAM_HEIGHT = (-0.5, 0.2) if UP_RULE == "v1.2" else (-0.3, 0.0)


def fit_plane(P, thr=0.01, iters=1000, seed=0):
    rng = np.random.default_rng(seed); best = (0, None)
    for _ in range(iters):
        a, b, c = P[rng.choice(len(P), 3, replace=False)]
        n = np.cross(b - a, c - a); nn = np.linalg.norm(n)
        if nn < 1e-9:
            continue
        n /= nn
        if n @ (-a) < 0:
            n = -n
        if n[1] > MIN_NY or n @ (-a) < MIN_CAM_HEIGHT:
            continue
        inl = np.abs((P - a) @ n) < thr
        if inl.sum() > best[0]:
            best = (inl.sum(), inl)
    if best[1] is None:
        return None, None, 0
    Q = P[best[1]]; c = Q.mean(0)
    n = np.linalg.svd(Q - c)[2][-1]
    if n @ (-c) < 0:
        n = -n
    return n, c, int(best[0])


def main(frames_dir, ref, masks_dir, hands_npz, track_dir, out, track_offset=0):
    frames_dir, masks_dir, track_dir, out = map(Path, (frames_dir, masks_dir, track_dir, out)); out.mkdir(parents=True, exist_ok=True)
    ref = int(ref)
    und = json.load(open(frames_dir / "undistort_report.json"))
    f, cxy = und["pinhole_focal_px"], und["pinhole_principal_point"]
    K = np.array([[f, 0, cxy[0]], [0, f, cxy[1]], [0, 0, 1.]])
    paths = {int(p.stem): p for p in sorted(frames_dir.glob("[0-9]*.png"))}
    idx = sorted(paths); W = Image.open(paths[ref]).size[0]
    fov_x = float(np.degrees(2 * np.arctan(W / 2 / f)))
    hands = np.load(hands_npz); hv = {int(k): v for k, v in zip(hands["frames"], hands["vertices"])}

    def mask(t):
        p = masks_dir / f"{t:06d}.png"
        return np.array(Image.open(p).convert("L")) > 127 if p.exists() else None

    def hand_uv(t):
        if t not in hv:
            return None
        v = hv[t]; v = v[v[:, 2] > 0.05]
        return v[:, :2] / v[:, 2:] * f + np.array(cxy)

    keys = sorted(set([ref] + [t for t in idx if (t - ref) % KEY_STEP == 0]))
    depth = moge_depth({k: paths[k] for k in keys}, fov_x)

    sift = cv2.SIFT_create(4000); bf = cv2.BFMatcher(cv2.NORM_L2)
    feats = {}

    def feat(t):
        if t not in feats:
            g = cv2.cvtColor(cv2.imread(str(paths[t])), cv2.COLOR_BGR2GRAY)
            sm = static_mask(g.shape, mask(t), hand_uv(t))
            feats[t] = sift.detectAndCompute(g, sm * 255)
        return feats[t]

    # 4. metric scale of the reference depth from the tracked metric mesh
    tr = json.load(open(track_dir / "track.json")); mesh = np.load(track_dir / "object_mesh_metric.npz")
    pose = {p["frame"] + int(track_offset): p for p in tr["poses"] if "R_cam_from_obj" in p}
    pr = pose[ref]; R, t0 = np.array(pr["R_cam_from_obj"]), np.array(pr["t_cam_from_obj_m"])
    Vc = mesh["vertices"] @ R.T + t0
    uv = (Vc[:, :2] / Vc[:, 2:] * f + np.array(cxy)).astype(int)
    m_ref = mask(ref); H = m_ref.shape[0]
    zbuf = np.full(m_ref.shape, np.inf)
    okv = (uv[:, 0] >= 0) & (uv[:, 0] < W) & (uv[:, 1] >= 0) & (uv[:, 1] < H)
    np.minimum.at(zbuf, (uv[okv, 1], uv[okv, 0]), Vc[okv, 2])
    z_mesh = float(np.median(zbuf[m_ref & np.isfinite(zbuf)]))
    z_moge = float(np.nanmedian(depth[ref][m_ref]))
    scale = {ref: z_mesh / z_moge}

    # 3. keyframe chain outward from the reference
    T_from_ref = {ref: np.eye(4)}   # T_cam_t_from_cam_ref
    chain_log = []
    for direction in (1, -1):
        seq = [k for k in keys if (k - ref) * direction > 0]
        seq = sorted(seq, key=lambda k: abs(k - ref))
        prev = ref
        for k in seq:
            kp, des = feat(prev)
            r = pnp(kp, des, depth[prev] * scale[prev], feat(k), K, bf)
            if r is None:
                chain_log.append(dict(key=k, from_key=prev, ok=False)); break
            T, P, ub, n = r
            Pk = P @ T[:3, :3].T + T[:3, 3]
            zk = depth[k][np.clip(ub[:, 1].astype(int), 0, H - 1), np.clip(ub[:, 0].astype(int), 0, W - 1)]
            ok = np.isfinite(zk) & (zk > 0.05)
            scale[k] = float(np.median(Pk[ok, 2] / zk[ok]))
            T_from_ref[k] = T @ T_from_ref[prev]
            chain_log.append(dict(key=k, from_key=prev, ok=True, inliers=n, scale=scale[k]))
            prev = k
    chained = sorted(T_from_ref)
    poses, frame_log = {}, []
    for t in idx:
        k = min(chained, key=lambda c: abs(c - t))
        if t == k:
            poses[t] = T_from_ref[k]; frame_log.append(dict(frame=t, key=k, inliers=None)); continue
        kp, des = feat(k)
        r = pnp(kp, des, depth[k] * scale[k], feat(t), K, bf)
        if r is None:
            frame_log.append(dict(frame=t, key=k, inliers=0)); continue
        poses[t] = r[0] @ T_from_ref[k]; frame_log.append(dict(frame=t, key=k, inliers=r[3]))

    # 5. table up from the reference frame
    ring = cv2.dilate(m_ref.astype(np.uint8), np.ones((321, 321), np.uint8)) > 0
    ring &= static_mask(m_ref.shape, m_ref, hand_uv(ref)) > 0
    ring[: int(np.nonzero(m_ref)[0].mean())] = False
    ys, xs = np.nonzero(ring & np.isfinite(depth[ref]))
    sel = np.random.default_rng(0).choice(len(xs), min(20000, len(xs)), replace=False)
    Pr = backproject(np.c_[xs[sel], ys[sel]].astype(float), depth[ref][ys[sel], xs[sel]] * scale[ref], K)
    n, c, ninl = fit_plane(Pr)
    if UP_RULE == "v1.2" and ninl < 200:   # no clear support plane in the ring: all static pixels below the object
        below = static_mask(m_ref.shape, m_ref, hand_uv(ref)) > 0
        below[: int(np.nonzero(m_ref)[0].mean())] = False
        ys, xs = np.nonzero(below & np.isfinite(depth[ref]))
        sel = np.random.default_rng(0).choice(len(xs), min(20000, len(xs)), replace=False)
        Pr = backproject(np.c_[xs[sel], ys[sel]].astype(float), depth[ref][ys[sel], xs[sel]] * scale[ref], K)
        n, c, ninl = fit_plane(Pr)
    z = n; x = np.array([0, 0, 1.]) - (np.array([0, 0, 1.]) @ z) * z; x /= np.linalg.norm(x)
    R_w_camref = np.stack([x, np.cross(z, x), z], 0)   # rows: world axes in camera coords
    T_w_camref = np.eye(4); T_w_camref[:3, :3] = R_w_camref
    T_w_cam = {t: T_w_camref @ np.linalg.inv(T) for t, T in poses.items()}
    np.savez_compressed(out / "camera_motion.npz", frames=np.array(sorted(T_w_cam)),
                        T_world_from_cam=np.stack([T_w_cam[t] for t in sorted(T_w_cam)]), K=K)
    rep = dict(rule="camera_motion " + UP_RULE, ref_frame=ref, key_step=KEY_STEP, fov_x_deg=fov_x, keyframes=keys,
               chained_keyframes=chained, chain=chain_log, frames_total=len(idx), frames_with_pose=len(poses),
               metric_scale=dict(z_mesh_surface_m=z_mesh, z_moge_mask=z_moge, factor=scale[ref]),
               table_plane=dict(normal_cam=n.tolist(), point_cam=c.tolist(), inliers=ninl, of=len(Pr),
                                camera_height_m=float(-(n @ c))),
               frame_log=frame_log, gt_used=False)
    json.dump(rep, open(out / "report.json", "w"), indent=1)
    np.save(out / "depth_ref.npy", depth[ref] * scale[ref])
    tr_c = np.array([T_w_cam[t][:3, 3] for t in sorted(T_w_cam)])
    print("frames with camera pose", len(poses), "/", len(idx), "chained keys", len(chained), "/", len(keys),
          "scale", round(scale[ref], 3), "cam height", round(rep["table_plane"]["camera_height_m"], 3),
          "cam travel", np.round(tr_c.max(0) - tr_c.min(0), 3))


if __name__ == "__main__":
    main(*sys.argv[1:])
