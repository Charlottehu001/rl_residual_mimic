"""Shape-only accuracy of a reconstructed object mesh vs the HOT3D CAD (GT used for evaluation only).

Both meshes are centred and scaled to unit RMS radius (so scale error is removed; scale is the hand ruler's job),
then aligned: 24 proper rotations of the principal axes, each refined by ICP; the best is kept.
Metrics: symmetric Chamfer distance (mean nearest-surface distance, in units of RMS radius, x100 = percent),
F-score at 5% of RMS radius, and sorted-extent aspect ratios (long/mid, mid/short).

usage (tools/hand_mesh_env python): python scripts/eval_mesh_shape.py OID MESH [MESH ...]   (.glb/.ply/.obj or .npz with 'vertices')
"""
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import trimesh
from scipy.spatial import cKDTree

CAD = Path('artifacts/object_selection_v1/hot3d_models/object_models')


def points(path, n=20000):
    p = Path(path)
    if p.suffix == '.npz':
        V = np.load(p)['vertices']
        return V[np.random.default_rng(0).choice(len(V), min(n, len(V)), replace=False)].astype(np.float64)
    m = trimesh.load(p, force='mesh')
    return trimesh.sample.sample_surface(m, n, seed=0)[0]


def normalize(P):
    P = P - P.mean(0)
    return P / np.sqrt((P ** 2).sum(1).mean())


def rotations():
    out = []
    for perm in itertools.permutations(range(3)):
        for s in itertools.product([1, -1], repeat=3):
            R = np.zeros((3, 3))
            for i, (j, si) in enumerate(zip(perm, s)):
                R[i, j] = si
            if np.linalg.det(R) > 0:
                out.append(R)
    return out


def pca(P):
    w, v = np.linalg.eigh(np.cov(P.T))
    v = v[:, ::-1]
    if np.linalg.det(v) < 0:
        v[:, 2] *= -1
    return P @ v


def chamfer(A, B):
    da = cKDTree(B).query(A)[0]; db = cKDTree(A).query(B)[0]
    return da, db


def evaluate(P, G):
    P, G = pca(normalize(P)), pca(normalize(G))
    tg = cKDTree(G); best = None
    for R in rotations():
        Q = P @ R.T
        for _ in range(30):   # point-to-point ICP, rotation + translation
            d, i = tg.query(Q)
            mq, mg = Q.mean(0), G[i].mean(0)
            U, _, Vt = np.linalg.svd((Q - mq).T @ (G[i] - mg))
            Ri = (U @ Vt).T
            if np.linalg.det(Ri) < 0:
                U[:, -1] *= -1; Ri = (U @ Vt).T
            Q = (Q - mq) @ Ri.T + mg
        da, db = chamfer(Q, G); c = (da.mean() + db.mean()) / 2
        if best is None or c < best[0]:
            best = (c, da, db, Q)
    c, da, db, Q = best
    t = 0.05
    prec, rec = (da < t).mean(), (db < t).mean()
    ext = lambda X: np.sort(X.max(0) - X.min(0))[::-1]
    e, eg = ext(Q), ext(G)
    return dict(chamfer_pct=100 * c, fscore_5pct=float(2 * prec * rec / max(prec + rec, 1e-9)),
                aspect=[float(e[0] / e[1]), float(e[1] / e[2])], aspect_cad=[float(eg[0] / eg[1]), float(eg[1] / eg[2])])


def main(oid, *meshes):
    G = points(CAD / f'obj_{int(oid):06d}.glb')
    res = {}
    for m in meshes:
        res[m] = evaluate(points(m), G)
        r = res[m]
        print(f"{m}: chamfer {r['chamfer_pct']:.1f}%  F@5% {r['fscore_5pct']:.2f}  aspect {r['aspect'][0]:.2f}/{r['aspect'][1]:.2f}"
              f"  (CAD {r['aspect_cad'][0]:.2f}/{r['aspect_cad'][1]:.2f})")
    return res


if __name__ == '__main__':
    out = main(*sys.argv[1:])
    print(json.dumps(out))
