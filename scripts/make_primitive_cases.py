"""Primitive-shape versions of the objects (user request 2026-12-11): same nominal, object mesh replaced by a box (cartons,
puzzle toy) or a cylinder (can, bottle) with the same axis-aligned bounds in the object frame. Evaluation only.
Usage: python scripts/make_primitive_cases.py  ->  artifacts/req_wp4/nominal_own_v1_prim/CASE/"""
import re, shutil, json
from pathlib import Path
import numpy as np, trimesh

SRC, DST = Path('artifacts/req_wp4/nominal_own_v1'), Path('artifacts/req_wp4/nominal_own_v1_prim')
SHAPE = dict(carton_milk='box', carton_oj='box', puzzle_toy='box', can_parmesan='cylinder', bottle_bbq='cylinder')
arr = lambda name: re.compile(r'(' + re.escape(name) + r' = )\[.*?\]\n', re.S)
for case, shape in SHAPE.items():
    t = (SRC / case / 'object.usda').read_text()
    pts = np.array(re.findall(r'\(([-\d.e]+), ([-\d.e]+), ([-\d.e]+)\)', arr('point3f[] points').search(t).group(0)), float)
    lo, hi = pts.min(0), pts.max(0); ext, c = hi - lo, (hi + lo) / 2
    if shape == 'box':
        m = trimesh.creation.box(extents=ext)
    else:
        ax = int(np.argmax(ext)); o = [i for i in range(3) if i != ax]
        m = trimesh.creation.cylinder(radius=float(ext[o].mean() / 2), height=float(ext[ax]), sections=48)
        R = np.eye(4); R[:3, :3] = np.eye(3)[:, [o[0], o[1], ax]]   # cylinder z axis -> the object's long axis
        if np.linalg.det(R[:3, :3]) < 0:
            R[:3, 0] *= -1
        m.apply_transform(R)
    m.apply_translation(c)
    f = lambda a, fmt: '[' + ', '.join(fmt(x) for x in a) + ']\n'
    t = arr('int[] faceVertexCounts').sub(lambda k: k.group(1) + f([3] * len(m.faces), str), t)
    t = arr('int[] faceVertexIndices').sub(lambda k: k.group(1) + f(m.faces.reshape(-1), str), t)
    t = arr('point3f[] points').sub(lambda k: k.group(1) + f(m.vertices, lambda v: '(%.6f, %.6f, %.6f)' % tuple(v)), t)
    d = DST / case; d.mkdir(parents=True, exist_ok=True)
    for p in (SRC / case).iterdir():
        if p.name != 'object.usda':
            shutil.copy(p, d / p.name)
    (d / 'object.usda').write_text(t)
    print(case, shape, 'extents mm', np.round(ext * 1000, 1), 'volume ratio primitive/mesh hull', round(float(m.volume / trimesh.PointCloud(pts).convex_hull.volume), 2))
