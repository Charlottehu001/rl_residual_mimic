"""Cluster training cases by the planning-mesh shape code (rl/m2/residual_env.shape_descriptor), k-means, and assign test
cases (RGB meshes) to the nearest centroid -- the expert-selection rule of the shape-clustered specialists (UniDexGrasp++
generalist-specialist learning; ResDex mixture of experts). usage: python scripts/m5_shape_clusters.py TRAIN_ROOT K OUT_JSON"""
import json, sys
from pathlib import Path
import numpy as np, trimesh

src = open('rl/m2/residual_env.py').read()
ns = {'np': np, 'trimesh': trimesh}; exec(src[src.index('N_SLICE = 8'):src.index('class ResidualEnv')], ns)
desc, surf = ns['shape_descriptor'], ns['_surface']


def code(case):
    m = json.loads((case / 'meta.json').read_text())
    if (case / 'plan_mesh.glb').exists():
        return desc(surf(trimesh.load(case / 'plan_mesh.glb', force='mesh')))
    z = np.load(Path(m['perception']['track_dir']) / 'object_mesh_metric.npz')
    return desc(surf(trimesh.Trimesh(z['vertices'], z['faces'], process=False)))


root, K, out = Path(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
cases = sorted(c for c in root.iterdir() if (c / 'meta.json').exists())
X = np.stack([code(c) for c in cases]); mu, sd = X.mean(0), X.std(0) + 1e-6; Z = (X - mu) / sd
rng = np.random.default_rng(0); best = None
for rep in range(20):   # k-means++ restarts
    C = Z[[rng.integers(len(Z))]]
    while len(C) < K:
        d = ((Z[:, None] - C[None]) ** 2).sum(-1).min(1); C = np.vstack([C, Z[rng.choice(len(Z), p=d / d.sum())]])
    for _ in range(100):
        lab = ((Z[:, None] - C[None]) ** 2).sum(-1).argmin(1)
        C = np.stack([Z[lab == k].mean(0) if (lab == k).any() else C[k] for k in range(K)])
    inertia = ((Z - C[lab]) ** 2).sum()
    if best is None or inertia < best[0]:
        best = (inertia, C, lab)
_, C, lab = best
tests = {t: code(Path('artifacts/m3_rgb/nominal_rgb_v14') / t) for t in ('bottle_ranch__fh', 'can_soup__fh', 'bottle_bbq__fh')}
res = dict(K=K, mu=mu.tolist(), sd=sd.tolist(), centroids=C.tolist(),
           clusters={k: [c.name for c, l in zip(cases, lab) if l == k] for k in range(K)},
           test_assign={t: int((((v - mu) / sd - C) ** 2).sum(1).argmin()) for t, v in tests.items()})
json.dump(res, open(out, 'w'), indent=1)
for k in range(K):
    names = res['clusters'][k]; objs = sorted({n.split('_')[0] for n in names})
    print(k, len(names), 'cases; objects', objs, 'mean extents dm', np.round(X[lab == k, :3].mean(0), 2))
print('test assignment', res['test_assign'])
