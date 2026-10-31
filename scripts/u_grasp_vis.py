"""Plot an object point cloud with the top-K GraspGenX candidates drawn as 2F-85 jaws in our TCP convention
(pad centre = TCP - 0.0372 m along z, fingers +-42.5 mm along y, approach along z). usage: python scripts/u_grasp_vis.py GRASP_JSON OUT_PNG [K]"""
import json, sys
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
d = json.load(open(sys.argv[1])); P = np.load(sys.argv[1].replace('.json', '.pc.npy')); K = int(sys.argv[3]) if len(sys.argv) > 3 else 8
T = np.array(d['T_world_tcp']); c = np.array(d['conf']); order = np.argsort(-c)[:K]
fig = plt.figure(figsize=(12, 5))
for v, (el, az) in enumerate([(25, -60), (85, -90)]):
    ax = fig.add_subplot(1, 2, v + 1, projection='3d'); ax.scatter(*P.T, s=1, c='#999999')
    for j, i in enumerate(order):
        R, t = T[i][:3, :3], T[i][:3, 3]; pad = t - 0.0372 * R[:, 2]
        a, b = pad + 0.0425 * R[:, 1], pad - 0.0425 * R[:, 1]
        col = plt.cm.viridis(j / max(K - 1, 1))
        for f in (a, b):
            ax.plot(*np.stack([f - 0.04 * R[:, 2], f]).T, color=col, lw=2)
        ax.plot(*np.stack([a - 0.04 * R[:, 2], b - 0.04 * R[:, 2]]).T, color=col, lw=2)
        ax.plot(*np.stack([pad - 0.04 * R[:, 2], pad - 0.12 * R[:, 2]]).T, color=col, lw=1)
    m = P.mean(0); r = 0.12; ax.set_xlim(m[0] - r, m[0] + r); ax.set_ylim(m[1] - r, m[1] + r); ax.set_zlim(0, 2 * r); ax.view_init(el, az)
    ax.set_title(f"{d['case'].split('/')[-1]} arm {d['arm']}: top {K} of {len(c)} (conf {c[order[0]]:.2f}-{c[order[-1]]:.2f})")
plt.tight_layout(); plt.savefig(sys.argv[2], dpi=110); print('saved')
