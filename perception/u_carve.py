"""U-pipeline rehearsal shape v2: free-space carving of the robot-side cloud (instead of its convex hull).

The convex hull marks everything between observed surface points as solid, so a cup's cavity or the gap between a holder's
walls is filled and every grasp that puts a finger there fails in rehearsal although it works on the real object.
Space carving (Kutulakos & Seitz 2000, "A Theory of Shape by Space Carving"; free-space rule of volumetric depth fusion,
Curless & Levoy 1996): a voxel is solid unless one camera saw THROUGH it, i.e. it lies in front of the surface that camera
observed along the same viewing ray. Unobserved space stays solid (conservative).

Input : <grasp>.pc.npy (merged cloud, world frame) and the camera positions stored in <grasp>.json.
Output: <grasp>.carve.ply (watertight marching-cubes surface, world frame).
usage (tools/rgbtrack_env python; needs scikit-image): python perception/u_carve.py GRASP_JSON [voxel_m]
"""
import json
import sys

import numpy as np
import trimesh
from scipy import ndimage
from scipy.spatial import Delaunay
from skimage import measure

BIN = 0.006      # angular depth-map cell, in metres at the object's distance
MARGIN = 0.004   # a voxel must be this far in front of the observed surface to be carved


def hpr(P, cam, radius_scale=100.0):
    Q = P - cam; nrm = np.linalg.norm(Q, axis=1, keepdims=True); R = nrm.max() * radius_scale
    from scipy.spatial import ConvexHull
    v = ConvexHull(np.vstack([Q + 2 * (R - nrm) * Q / nrm, np.zeros((1, 3))])).vertices
    return v[v < len(P)]


def carve(P, cams, vox=0.003, vis=None):
    lo, hi = P.min(0) - 2 * vox, P.max(0) + 2 * vox
    ax = [np.arange(lo[k], hi[k] + vox, vox) for k in range(3)]
    X = np.stack(np.meshgrid(*ax, indexing='ij'), -1).reshape(-1, 3)
    solid = Delaunay(P).find_simplex(X) >= 0                          # start from the hull
    c0 = P.mean(0)
    for j, c in enumerate(cams):
        d0 = np.linalg.norm(c0 - c); da = BIN / d0

        def ang(Q):
            v = Q - c; r = np.linalg.norm(v, axis=1)
            return np.arctan2(v[:, 1], v[:, 0]), np.arcsin(v[:, 2] / r), r
        a, e, r = ang(P[hpr(P, c)] if vis is None else P[vis[:, j]])                                     # only the points this camera can see (Katz et al. 2007)
        a0, e0 = a.min() - 2 * da, e.min() - 2 * da
        na, ne = int((a.max() - a0) / da) + 3, int((e.max() - e0) / da) + 3
        D = np.full((na, ne), np.inf)
        np.minimum.at(D, (((a - a0) / da).astype(int), ((e - e0) / da).astype(int)), r)
        av, ev, rv = ang(X)
        ia, ie = ((av - a0) / da).astype(int), ((ev - e0) / da).astype(int)
        ok = (ia >= 0) & (ia < na) & (ie >= 0) & (ie < ne)
        dv = np.full(len(X), -np.inf); dv[ok] = D[ia[ok], ie[ok]]       # rays without an observation carve nothing
        solid &= ~(np.isfinite(dv) & (rv < dv - MARGIN))
    G = solid.reshape([len(a_) for a_ in ax])
    G = ndimage.binary_closing(np.pad(G, 3), iterations=1)[3:-3, 3:-3, 3:-3] & (Delaunay(P).find_simplex(X) >= 0).reshape(G.shape)  # fill pinholes
    lab, n = ndimage.label(G)
    if n > 1:
        G = lab == (np.argmax(ndimage.sum(G, lab, range(1, n + 1))) + 1)
    G = np.pad(G, 1)
    V, F, _, _ = measure.marching_cubes(ndimage.gaussian_filter(G.astype(float), 0.7), 0.5)
    m = trimesh.Trimesh((V - 1) * vox + lo, F[:, ::-1])
    m = max(m.split(only_watertight=False), key=lambda s: len(s.faces))
    return m


if __name__ == '__main__':
    gj = sys.argv[1]; vox = float(sys.argv[2]) if len(sys.argv) > 2 else 0.003
    P = np.load(gj.replace('.json', '.pc.npy')); cams = np.array(json.load(open(gj))['cam'])
    import os
    vf = gj.replace('.json', '.vis.npy')
    m = carve(P, cams, vox, np.load(vf) if os.path.exists(vf) else None); hull = trimesh.convex.convex_hull(P)
    if len(m.faces) > 20000:
        m = m.simplify_quadric_decimation(face_count=20000) if hasattr(m, 'simplify_quadric_decimation') else m
    m.export(gj.replace('.json', '.carve.ply'))
    print(f'CARVE_OK {gj} hull {hull.volume*1e6:.0f} cm3 -> carved {abs(m.volume)*1e6:.0f} cm3 ({abs(m.volume)/hull.volume:.0%}), faces {len(m.faces)}, watertight {m.is_watertight}')
