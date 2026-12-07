"""U-pipeline: GraspGenX (NVlabs, CVPR 2026) grasp candidates for the Robotiq 2F-85 on a single-view object point cloud.

Point-cloud arm A (robot-side depth cameras, the standard input of Aff-Grasp / ZeroMimic): the simulated "real" object
(meta object.usda at its initial pose) is seen from three fixed tabletop cameras (front, left, right; a multi-camera rig as
in DROID-style setups; one view leaves the back faces unseen, which broke the 72 mm carton grasp on the 85 mm gripper);
visible surface points are kept with hidden point removal (Katz et al. 2007), merged, and 1 mm Gaussian noise is added. Arm B (pure RGB): points sampled on the RGB mesh at the
pose the RGB plan put it.
Output: candidates as TCP command frames in our convention (columns: x = closing x approach, y = closing axis, z = approach;
command point = open-pad centre + (TCP_OFFSET_Z - PAD_CENTER_Z) along the approach), GraspGenX confidences.

GraspGenX 2F-85 frame (ext/gripper_descriptions/.../robotiq_2f_85/config.json): +z approach, +x closing, pad region centred
at z = 0.13 m (sweep_volume.offset).

usage (tools/graspgenx_env): python perception/u_grasp_gen.py CASE_DIR OUT_JSON [--arm A|B] [--cam x,y,z]
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import trimesh

REPO = Path(__file__).resolve().parents[1]
GGX = REPO / 'tools' / 'GraspGenX'
sys.path.insert(0, str(GGX))
PAD_Z = 0.13                        # GraspGenX 2F-85 pad-region centre along +z
TCP_BEYOND_PAD = 0.165 - 0.12784    # rl/m1/gt_nominal: TCP_OFFSET_Z - PAD_CENTER_Z
R_FIX = np.array([[0., 1., 0.], [-1., 0., 0.], [0., 0., 1.]])   # columns (grasp-frame coords): our x = -y_g, our y = x_g, our z = z_g


def quat_wxyz_to_R(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def usda_mesh(path):
    """Points and faces of /Object/Mesh written by rl/m1/gt_nominal.write_usda (plain-text USDA)."""
    txt = Path(path).read_text()
    def arr(key):
        s = txt[txt.index(key):]; s = s[s.index('= [') + 3:]; s = s[:s.index(']')]
        return s
    pts = np.array([float(v) for v in arr('point3f[] points').replace('(', ' ').replace(')', ' ').replace(',', ' ').split()]).reshape(-1, 3)
    counts = np.array([int(v) for v in arr('int[] faceVertexCounts').replace(',', ' ').split()])
    idx = np.array([int(v) for v in arr('int[] faceVertexIndices').replace(',', ' ').split()])
    assert (counts == 3).all()
    return trimesh.Trimesh(pts, idx.reshape(-1, 3), process=False)


def hidden_point_removal(P, cam, radius_scale=100.0):
    """Katz, Tal, Basri 2007 'Direct visibility of point sets': spherical flipping + convex hull."""
    Q = P - cam
    nrm = np.linalg.norm(Q, axis=1, keepdims=True)
    R = nrm.max() * radius_scale
    flipped = Q + 2 * (R - nrm) * Q / nrm
    from scipy.spatial import ConvexHull
    vis = ConvexHull(np.vstack([flipped, np.zeros((1, 3))])).vertices
    return vis[vis < len(P)]


VIS = None


def object_cloud(case, arm, cam, n=6000, seed=0):
    meta = json.loads((case / 'meta.json').read_text())
    rng = np.random.default_rng(seed)
    if arm == 'A':
        mesh = usda_mesh(case / meta['object']['usda'])
        ip = meta['object']['initial_pose_world']
        T = np.eye(4); T[:3, :3] = quat_wxyz_to_R(ip[3:]); T[:3, 3] = ip[:3]
    else:
        plan = json.loads((case / 'plan.json').read_text())
        z = np.load(Path(meta['perception']['track_dir']) / 'object_mesh_metric.npz')
        mesh = trimesh.Trimesh(z['vertices'], z['faces'], process=False)
        T = np.array(plan['rgb_mesh_start'])
    np.random.seed(seed)
    P = trimesh.sample.sample_surface(mesh, n)[0] @ T[:3, :3].T + T[:3, 3]
    global VIS
    if os.environ.get('U_CLOUD') == 'raycast':      # v1.2: true line-of-sight per camera (a depth camera also sees into cavities;
        mw = mesh.copy(); mw.apply_transform(T)     # hidden-point removal, a point-set approximation, hides every concave interior)
        vm = np.zeros((len(P), len(np.atleast_2d(cam))), bool)
        for j, c in enumerate(np.atleast_2d(cam)):
            d = P - c; L = np.linalg.norm(d, axis=1); d /= L[:, None]
            loc, ray, _ = mw.ray.intersects_location(np.repeat(c[None], len(P), 0), d, multiple_hits=False)
            first = np.full(len(P), np.inf); first[ray] = np.linalg.norm(loc - c, axis=1)
            vm[:, j] = first > L - 0.002
        keep = vm.any(1) & (P[:, 2] > 0.003)
        VIS = vm[keep]
        return P[keep] + rng.normal(0, 0.001, (keep.sum(), 3)), T
    VIS = None
    vis = np.unique(np.concatenate([hidden_point_removal(P, c) for c in np.atleast_2d(cam)]))
    P = P[vis]
    P = P[P[:, 2] > 0.003]                          # the table hides the bottom
    return P + rng.normal(0, 0.001, P.shape), T


def to_tcp(Tg):
    """GraspGenX grasp frame (4x4) -> our TCP command frame."""
    Tt = np.eye(4)
    Tt[:3, :3] = Tg[:3, :3] @ R_FIX
    Tt[:3, 3] = Tg[:3, 3] + (PAD_Z + TCP_BEYOND_PAD) * Tg[:3, 2]
    return Tt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('case', type=Path); ap.add_argument('out', type=Path)
    ap.add_argument('--arm', default='A'); ap.add_argument('--cam', default='1.10,0.0,0.55;0.50,0.70,0.50;0.50,-0.70,0.50')
    ap.add_argument('--num_grasps', type=int, default=400)
    a = ap.parse_args()
    from graspgenx import get_checkpoints_version_dir
    from graspgenx.grasp_server import GraspGenXSampler
    from graspgenx.samplers import run_planner_on_object
    from graspgenx.utils.checkpoint_io import load_model_cfg
    cam = np.array([[float(v) for v in c.split(',')] for c in a.cam.split(';')])
    P, T_obj = object_cloud(a.case, a.arm, cam)
    ck = Path(get_checkpoints_version_dir())          # <repo>/ext/graspgenx_checkpoints/release
    cfg = load_model_cfg(str(ck / 'gen'), str(ck / 'dis'), None, None)
    sampler = GraspGenXSampler(cfg, 'robotiq_2f_85', assets_dir=str(GGX / 'assets'))
    mu = P.mean(0)
    grasps, conf, tags, _ = run_planner_on_object(P - mu, sampler, num_grasps=a.num_grasps)
    grasps = np.asarray(grasps, np.float64); grasps[:, :3, 3] += mu
    tcp = np.stack([to_tcp(g) for g in grasps]) if len(grasps) else np.zeros((0, 4, 4))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    json.dump(dict(case=str(a.case), arm=a.arm, cam=cam.tolist(), n_points=len(P), T_obj0=T_obj.tolist(),
                   grasps_graspgenx=grasps.tolist(), T_world_tcp=tcp.tolist(), conf=np.asarray(conf).tolist(), tags=list(tags)),
              open(a.out, 'w'))
    np.save(a.out.with_suffix('.pc.npy'), P)
    if VIS is not None:
        np.save(a.out.with_suffix('.vis.npy'), VIS)
    print(f'{a.case.name} arm {a.arm}: {len(P)} points, {len(grasps)} grasps, conf max {np.max(conf) if len(conf) else 0:.3f}')


if __name__ == '__main__':
    main()
