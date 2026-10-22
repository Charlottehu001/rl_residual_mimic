"""Figures for the M3 RGB nominal: (1) RGB frame with the tracked SAM 3D mesh and HaWoR thumb/index tips at a held frame;
(2) RGB vs GT nominal TCP paths in the robot base frame (top and side views).

usage (tools/hand_mesh_env python): python scripts/plot_m3_nominal.py CASE [CASE ...]
"""
import glob
import json
import sys
from pathlib import Path

import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager as fm

R = Path('artifacts/m3_rgb')
LABEL = dict(can_soup='罐头 10', carton_milk='牛奶盒 17', bottle_bbq='BBQ 瓶 14')
TRACK = {'can_soup': R / 'can_soup/track_v2d', 'bottle_bbq': R / 'bottle_bbq/track_v2d',
         'carton_milk': Path('artifacts/sam3d_v1/track_v2d/carton_milk_2075_016')}
FRAMES = {'can_soup': R / 'can_soup/frames', 'bottle_bbq': R / 'bottle_bbq/frames',
          'carton_milk': Path('artifacts/sam3d_v1/track_v1/carton_milk_2075_016/frames')}
FONT = glob.glob('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')[0]
fm.fontManager.addfont(FONT); plt.rcParams['font.family'] = fm.FontProperties(fname=FONT).get_name()


def overlay(case):
    plan = json.load(open(R / 'nominal_rgb' / case / 'plan.json'))
    f = plan['grasp']['held_frames'][len(plan['grasp']['held_frames']) // 2]
    tr = json.load(open(TRACK[case] / 'track.json'))
    off = json.load(open(R / case / 'local/offset.json'))['run_offset'] if (R / case / 'local/offset.json').exists() else 0
    p = next(q for q in tr['poses'] if q['frame'] + off == f)
    K = np.array(tr['intrinsics']); V = np.load(TRACK[case] / 'object_mesh_metric.npz')['vertices']
    Vc = V @ np.array(p['R_cam_from_obj']).T + np.array(p['t_cam_from_obj_m'])
    h = np.load(R / case / 'hands/hands.npz'); k = list(h['frames']).index(f)
    im = cv2.imread(str(FRAMES[case] / f'{f:06d}.png'))
    proj = lambda X: (X[:, :2] / X[:, 2:] * K[0, 0] + K[:2, 2]).astype(int)
    for x, y in proj(Vc[::max(1, len(Vc) // 2500)]):
        cv2.circle(im, (x, y), 1, (255, 255, 0), -1)
    for x, y in proj(h['vertices'][k][::3]):
        cv2.circle(im, (x, y), 1, (200, 120, 255), -1)
    for (x, y), col in zip(proj(h['landmarks_thumb_index_wrist'][k]), [(0, 0, 255), (255, 0, 0), (0, 200, 0)]):
        cv2.circle(im, (x, y), 9, col, -1)
    uv = proj(Vc); c = uv.mean(0).astype(int); s = int(max(np.ptp(uv, 0)) * 1.6) + 120
    x0, y0 = max(0, c[0] - s), max(0, c[1] - s)
    crop = im[y0:c[1] + s, x0:c[0] + s]
    crop = cv2.resize(crop, (520, int(520 * crop.shape[0] / crop.shape[1])))
    cv2.putText(crop, f'{case} frame {f}', (10, 26), cv2.FONT_HERSHEY_SIMPLEX, .7, (255, 255, 255), 2)
    return crop[:, :, ::-1]


def main(*cases):
    fig, ax = plt.subplots(len(cases), 3, figsize=(15, 4.6 * len(cases)), dpi=110, squeeze=False)
    for r, case in enumerate(cases):
        ax[r, 0].imshow(overlay(case)); ax[r, 0].axis('off')
        ax[r, 0].set_title(f'{LABEL[case]}：RGB 感知（青=SAM 3D 网格，紫=HaWoR 手，红/蓝=拇指/食指尖）', fontsize=9)
        for arm, col in (('gt', '#2a78d6'), ('rgb', '#eb6834')):
            d = Path('artifacts/m1_b0/nominal_gt' if arm == 'gt' else 'artifacts/m3_rgb/nominal_rgb') / case
            t = np.load(d / 'nominal.npz')['tcp_command_base'][::40]
            lab = 'GT 名义（理想感知）' if arm == 'gt' else 'RGB 名义（两条感知线）'
            ax[r, 1].plot(t[:, 0], t[:, 1], color=col, lw=2, label=lab)
            ax[r, 2].plot(t[:, 0], t[:, 2], color=col, lw=2, label=lab)
            m = json.load(open(d / 'meta.json'))
            p0 = m['object']['initial_pose_world']; g = np.array(p0[:2]) + np.array(m['place_displacement_world_m'][:2])
            ax[r, 1].scatter(*p0[:2], color=col, marker='o', s=50); ax[r, 1].scatter(*g, color=col, marker='x', s=70)
        ax[r, 1].set_title('俯视：TCP 路径（圆=物体起点，叉=放置目标）', fontsize=9); ax[r, 1].set_xlabel('x (m)'); ax[r, 1].set_ylabel('y (m)')
        ax[r, 1].axis('equal'); ax[r, 2].set_title('侧视：TCP 高度', fontsize=9); ax[r, 2].set_xlabel('x (m)'); ax[r, 2].set_ylabel('z (m)')
        for a in ax[r, 1:]:
            a.grid(alpha=.3); a.legend(frameon=False, fontsize=8)
    fig.tight_layout(); out = R / 'nominal_rgb' / 'rgb_vs_gt_nominal.png'; fig.savefig(out); print(out)


if __name__ == '__main__':
    main(*sys.argv[1:])
