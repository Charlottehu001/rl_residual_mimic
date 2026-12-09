"""Metric depth from two headset cameras (Aria RGB 214-1 + right monochrome 1201-2), no ground truth in the computation.

Per frame: build a rectified virtual pinhole pair at the two physical camera centres (x-axis along the baseline, z close to the
RGB optical axis), resample both fisheye images into it with the device calibration, match with semi-global block matching,
depth = f * baseline / disparity. Output is in the virtual LEFT camera (rectified RGB view): colour image, depth, intrinsics K and
T_world_from_virtual (headset pose from the device, used only to express results in the world frame).

--score: uses the ground-truth object pose + dataset mesh ONLY to measure the depth error on the object (not saved into outputs).

usage: PYTHONPATH=tools/hand_tracking_toolkit:. python perception/mv/stereo_depth.py CASE [--score] [--every 10] [--f 400] [--size 800]
"""
import argparse, io, json, tarfile
from pathlib import Path
import cv2
import numpy as np
from hand_tracking_toolkit.camera import from_json as camera_from_json
from rl.m1.gt_nominal import T_of, TAR, MODELS

ROOT = Path('artifacts/req_wp4/nominal_req_v5')
OUT = Path('artifacts/mv')
L, R = '214-1', '1201-2'


def rect_frame(Tl, Tr):
    """Rotation world_from_virtual: x along the baseline (left -> right centre), z = left optical axis made orthogonal to x."""
    x = Tr[:3, 3] - Tl[:3, 3]; b = np.linalg.norm(x); x = x / b
    z = Tl[:3, 2] - x * (Tl[:3, 2] @ x); z = z / np.linalg.norm(z)
    y = np.cross(z, x)
    return np.stack([x, y, z], 1), b


def remap(img, cam, T_phys, Rv, f, size):
    """Sample the physical fisheye image for every pixel of a virtual pinhole (focal f, size x size) with rotation Rv (world_from_virtual)."""
    u, v = np.meshgrid(np.arange(size, dtype=np.float64), np.arange(size, dtype=np.float64))
    c = (size - 1) / 2
    rays = np.stack([(u - c) / f, (v - c) / f, np.ones_like(u)], -1).reshape(-1, 3)
    eye = rays @ (T_phys[:3, :3].T @ Rv).T                      # virtual -> world -> physical camera frame
    w = cam.eye_to_window(eye)
    w[eye[:, 2] <= 1e-6] = -1
    m = w.reshape(size, size, 2).astype(np.float32)
    return cv2.remap(img, m[..., 0], m[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('case'); ap.add_argument('--score', action='store_true'); ap.add_argument('--every', type=int, default=1)
    ap.add_argument('--f', type=float, default=400.0); ap.add_argument('--size', type=int, default=800)
    ap.add_argument('--zmin', type=float, default=0.25); ap.add_argument('--save', action='store_true')
    ap.add_argument('--ext', default=None, help='score the saved <frame>_depth_<ext>.png (e.g. learned) instead of computing SGBM depth')
    a = ap.parse_args()
    meta = json.loads((ROOT / a.case / 'meta.json').read_text())
    oid = int(meta['clip_key'].split(':')[0])
    out = OUT / a.case / 'stereo'; out.mkdir(parents=True, exist_ok=True)
    ndisp = int(np.ceil(a.f * 0.13 / a.zmin / 16) * 16)
    sgbm = cv2.StereoSGBM_create(minDisparity=0, numDisparities=ndisp, blockSize=5, P1=8 * 25, P2=32 * 25, disp12MaxDiff=1,
                                 uniquenessRatio=10, speckleWindowSize=100, speckleRange=2, mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)
    clahe = cv2.createCLAHE(2.0, (8, 8))
    if a.score:
        import trimesh
        mesh = trimesh.load(MODELS / f'obj_{oid:06d}.glb', force='mesh'); V = np.asarray(mesh.vertices)
        V = V[np.random.default_rng(0).choice(len(V), min(len(V), 20000), replace=False)]
    K = np.array([[a.f, 0, (a.size - 1) / 2], [0, a.f, (a.size - 1) / 2], [0, 0, 1]])
    rows = []; idx = 0
    for clip in meta['run']:
        with tarfile.open(TAR / f'clip-{clip:06d}.tar') as tar:
            keys = sorted({n.split('.')[0] for n in tar.getnames() if n.endswith('.cameras.json')})
            for k in keys:
                idx += 1
                if (idx - 1) % a.every: continue
                cams = json.load(tar.extractfile(k + '.cameras.json'))
                Tl, Tr = T_of(cams[L]['T_world_from_camera']), T_of(cams[R]['T_world_from_camera'])
                Rv, b = rect_frame(Tl, Tr)
                rd = lambda c: cv2.imdecode(np.frombuffer(tar.extractfile(f'{k}.image_{c}.jpg').read(), np.uint8), cv2.IMREAD_UNCHANGED)
                il, ir = rd(L), rd(R)
                vl = remap(il, camera_from_json(cams[L]), Tl, Rv, a.f, a.size)
                vr = remap(ir, camera_from_json(cams[R]), Tr, Rv, a.f, a.size)
                gl = clahe.apply(cv2.cvtColor(vl, cv2.COLOR_BGR2GRAY) if vl.ndim == 3 else vl)
                gr = clahe.apply(cv2.cvtColor(vr, cv2.COLOR_BGR2GRAY) if vr.ndim == 3 else vr)
                name = f'{clip:06d}_{k}'
                if a.ext:
                    depth = cv2.imread(str(out / f'{name}_depth_{a.ext}.png'), -1).astype(np.float32) / 1000
                else:
                    disp = sgbm.compute(gl, gr).astype(np.float32) / 16
                    depth = np.where(disp > 0.5, a.f * b / np.maximum(disp, 0.5), 0).astype(np.float32)
                Tv = np.eye(4); Tv[:3, :3] = Rv; Tv[:3, 3] = Tl[:3, 3]
                name = f'{clip:06d}_{k}'
                if a.save and not a.ext:
                    cv2.imwrite(str(out / f'{name}_rgb.png'), vl); cv2.imwrite(str(out / f'{name}_right.png'), vr)
                    cv2.imwrite(str(out / f'{name}_depth.png'), (depth * 1000).astype(np.uint16))
                    np.savez(out / f'{name}_cam.npz', K=K, T_world_from_cam=Tv, baseline_m=b)
                row = dict(frame=name, baseline_mm=b * 1000)
                if a.score:
                    objs = json.load(tar.extractfile(k + '.objects.json'))
                    if str(oid) in objs:
                        To = T_of(objs[str(oid)][0]['T_world_from_object'])
                        P = (np.linalg.inv(Tv) @ To @ np.c_[V, np.ones(len(V))].T).T[:, :3]
                        uv = P @ K.T; uv = np.round(uv[:, :2] / uv[:, 2:3]).astype(int)
                        ok = (P[:, 2] > 0) & (uv >= 0).all(1) & (uv < a.size).all(1)
                        zb = np.full((a.size, a.size), np.inf); np.minimum.at(zb, (uv[ok, 1], uv[ok, 0]), P[ok, 2])
                        m = np.isfinite(zb); val = m & (depth > 0)
                        row.update(obj_px=int(m.sum()), cover=float(val.sum() / max(1, m.sum())), gt_z=float(np.median(zb[m])) if m.any() else None)
                        if val.sum() > 20:
                            e = depth[val] - zb[val]
                            row.update(err_med_mm=float(np.median(e) * 1000), err_abs_med_mm=float(np.median(np.abs(e)) * 1000),
                                       err_abs_p90_mm=float(np.percentile(np.abs(e), 90) * 1000))
                        if a.save and m.any():
                            vis = vl.copy() if vl.ndim == 3 else cv2.cvtColor(vl, cv2.COLOR_GRAY2BGR)
                            vis[m] = (0.5 * vis[m] + 0.5 * np.array([0, 255, 0])).astype(np.uint8)
                            cv2.imwrite(str(out / f'{name}_gtmask_check.jpg'), vis)
                rows.append(row)
    json.dump(rows, open(out / f'score{"_" + a.ext if a.ext else ""}.json', 'w'), indent=1)
    if a.score:
        S = [r for r in rows if 'err_abs_med_mm' in r]
        g = lambda key: np.array([r[key] for r in S])
        print(f'{a.case}: frames {len(rows)}, object visible in left view {sum("obj_px" in r and r["obj_px"] > 0 for r in rows)}, scored {len(S)}')
        if S:
            print('  coverage of object pixels with valid depth: median %.0f %%' % (100 * np.median(g('cover'))))
            print('  signed depth error per frame (median over object pixels): median %.1f mm, 10-90 %% [%.1f, %.1f]' % (np.median(g('err_med_mm')), *np.percentile(g('err_med_mm'), [10, 90])))
            print('  abs depth error: per-frame median -> median %.1f mm, worst frame %.1f mm; per-frame p90 -> median %.1f mm' % (np.median(g('err_abs_med_mm')), g('err_abs_med_mm').max(), np.median(g('err_abs_p90_mm'))))
            print('  object depth (GT) median %.2f m' % np.median(g('gt_z')))


if __name__ == '__main__':
    main()
