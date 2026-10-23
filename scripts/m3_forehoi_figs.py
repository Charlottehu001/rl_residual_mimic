"""Object-line comparison figure: metric planning meshes from SAM 3D vs ForeHOI (both hand-ruler scaled, RGB only)
next to the HOT3D CAD (GT, shown for evaluation only), plus the ForeHOI input views.

usage (tools/hand_mesh_env python): python scripts/m3_forehoi_figs.py  -> artifacts/m3_rgb/report/forehoi/
"""
import glob
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import trimesh
from matplotlib import font_manager as fm

FONT = glob.glob('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')[0]
fm.fontManager.addfont(FONT); plt.rcParams['font.family'] = fm.FontProperties(fname=FONT).get_name()
R = Path('artifacts/m3_rgb'); OUT = R / 'report/forehoi'
CAD = Path('artifacts/object_selection_v1/hot3d_models/object_models')
CASES = [('can_soup', 10, '罐头 10', R / 'can_soup/track_v2d'), ('bottle_bbq', 14, 'BBQ 瓶 14', R / 'bottle_bbq/track_v2d'),
         ('carton_milk', 17, '牛奶盒 17', Path('artifacts/sam3d_v1/track_v2d/carton_milk_2075_016'))]


def pca_pts(V, n=6000):
    V = V - V.mean(0); w, v = np.linalg.eigh(np.cov(V.T)); Q = V @ v[:, ::-1]
    Q = Q - (Q.max(0) + Q.min(0)) / 2
    return Q[np.random.default_rng(0).choice(len(Q), min(n, len(Q)), replace=False)], np.sort(Q.max(0) - Q.min(0))[::-1]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    shape = {}
    for c, oid, _, _ in CASES:
        p = R / 'forehoi' / c / 'shape_eval.json'
        shape[c] = json.load(open(p)) if p.exists() else None
    fig, axs = plt.subplots(len(CASES), 3, figsize=(10, 4.3 * len(CASES)), dpi=110)
    for i, (c, oid, lab, sam_dir) in enumerate(CASES):
        srcs = [('SAM 3D（单张图）', np.load(sam_dir / 'object_mesh_metric.npz')['vertices'], '#eb6834'),
                ('ForeHOI（8 帧视频）', None, '#8a5cd1'),
                ('真实 CAD（仅评估）', trimesh.load(CAD / f'obj_{oid:06d}.glb', force='mesh').vertices, '#2a78d6')]
        fh = R / 'forehoi' / c / 'track_v2d/object_mesh_metric.npz'
        if fh.exists():
            srcs[1] = (srcs[1][0], np.load(fh)['vertices'], srcs[1][2])
        for j, (name, V, col) in enumerate(srcs):
            a = axs[i, j]
            if V is None:
                a.text(.5, .5, '运行中', ha='center', transform=a.transAxes); a.axis('off'); continue
            Q, e = pca_pts(V * 1000)
            a.scatter(Q[:, 1], Q[:, 0], s=.4, c=col)
            a.set_aspect('equal'); a.set_xlim(-110, 110); a.set_ylim(-110, 110); a.grid(alpha=.2)
            a.set_title(f'{lab} · {name}\n{e[0]:.0f} × {e[1]:.0f} × {e[2]:.0f} mm', fontsize=9.5)
    fig.suptitle('规划用物体网格（米制，手尺定尺度）：SAM 3D vs ForeHOI vs 真实 CAD；主轴对齐、最长轴竖直', x=.01, ha='left', fontsize=11)
    fig.tight_layout(); fig.savefig(OUT / 'mesh_sam3d_vs_forehoi.png'); plt.close(fig)
    print(OUT / 'mesh_sam3d_vs_forehoi.png')


if __name__ == '__main__':
    main()
