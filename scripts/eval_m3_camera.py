"""ISOLATED GT EVALUATION of perception/camera_motion.py (nothing feeds back).

Per frame: camera motion relative to the reference frame, predicted vs HOT3D GT (translation error mm, rotation error deg),
and the angle between the predicted table normal and GT world up (HOT3D world is z-up) at the reference frame.

usage: python scripts/eval_m3_camera.py CAMERA_DIR RUN_CLIPS(comma) OUT_PNG
"""
import json
import sys
import tarfile
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial.transform import Rotation

UPRIGHT_FROM_RAW = np.diag([1.0, 1.0, 1.0, 1.0]); UPRIGHT_FROM_RAW[:2, :2] = [[0, -1], [1, 0]]


def T_of(p):
    m = np.eye(4); q = p['quaternion_wxyz']
    m[:3, :3] = Rotation.from_quat([*q[1:], q[0]]).as_matrix(); m[:3, 3] = p['translation_xyz']
    return m


def gt_world_from_cam(run, f):
    clip, k = run[f // 150], f % 150
    with tarfile.open(f'tools/hot3d_data/clip-{clip:06d}.tar') as tar:
        T = T_of(json.load(tar.extractfile(f'{k:06d}.cameras.json'))['214-1']['T_world_from_camera'])
    return T @ np.linalg.inv(UPRIGHT_FROM_RAW)      # world <- upright camera


def main(cam_dir, run, out_png):
    cam_dir = Path(cam_dir); run = [int(x) for x in run.split(',')]
    rep = json.load(open(cam_dir / 'report.json')); ref = rep['ref_frame']
    d = np.load(cam_dir / 'camera_motion.npz'); P = {int(f): T for f, T in zip(d['frames'], d['T_world_from_cam'])}
    Gr = gt_world_from_cam(run, ref); Pr = P[ref]
    rows = []
    for f in sorted(P):
        Gt = gt_world_from_cam(run, f)
        g_rel = np.linalg.inv(Gr) @ Gt; p_rel = np.linalg.inv(Pr) @ P[f]     # cam_ref <- cam_t
        dR = g_rel[:3, :3].T @ p_rel[:3, :3]
        rows.append(dict(frame=f, t_err_mm=float(np.linalg.norm(g_rel[:3, 3] - p_rel[:3, 3]) * 1000),
                         r_err_deg=float(np.degrees(np.arccos(np.clip((np.trace(dR) - 1) / 2, -1, 1)))),
                         gt_travel_mm=float(np.linalg.norm(g_rel[:3, 3]) * 1000),
                         gt_rot_deg=float(np.degrees(Rotation.from_matrix(g_rel[:3, :3]).magnitude()))))
    up_pred_cam = np.array(rep['table_plane']['normal_cam'])
    up_gt_cam = np.linalg.inv(Gr)[:3, :3] @ np.array([0, 0, 1.])
    up_err = float(np.degrees(np.arccos(np.clip(up_pred_cam @ up_gt_cam, -1, 1))))
    s = dict(frames=len(rows), up_error_deg=up_err,
             t_err_mm_median=float(np.median([r['t_err_mm'] for r in rows])), t_err_mm_max=float(max(r['t_err_mm'] for r in rows)),
             r_err_deg_median=float(np.median([r['r_err_deg'] for r in rows])), r_err_deg_max=float(max(r['r_err_deg'] for r in rows)),
             gt_travel_mm_max=float(max(r['gt_travel_mm'] for r in rows)), gt_rot_deg_max=float(max(r['gt_rot_deg'] for r in rows)))
    json.dump(dict(summary=s, rows=rows, isolated_gt_evaluation=True), open(cam_dir / 'gt_eval_camera.json', 'w'), indent=1)
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.2), dpi=120)
    f = [r['frame'] for r in rows]
    ax[0].plot(f, [r['gt_travel_mm'] for r in rows], label='GT camera travel'); ax[0].plot(f, [r['t_err_mm'] for r in rows], label='estimate error')
    ax[1].plot(f, [r['gt_rot_deg'] for r in rows], label='GT camera rotation'); ax[1].plot(f, [r['r_err_deg'] for r in rows], label='estimate error')
    ax[0].set_ylabel('mm'); ax[1].set_ylabel('deg')
    for a in ax:
        a.set_xlabel('frame'); a.legend(frameon=False, fontsize=8); a.grid(alpha=.3)
    fig.suptitle(f'{cam_dir.parent.name}: camera motion vs GT (eval only), table-up error {up_err:.1f} deg', fontsize=10)
    fig.tight_layout(); fig.savefig(out_png)
    print(json.dumps(s))


if __name__ == '__main__':
    main(*sys.argv[1:])
