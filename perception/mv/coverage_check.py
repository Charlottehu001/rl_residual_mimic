"""Diagnostic (uses ground truth for scoring only): how often is the object inside each of the three Aria views, and what
stereo baselines do the views have. Decides which camera pairs can triangulate the object.
usage: PYTHONPATH=tools/hand_tracking_toolkit:. python perception/mv/coverage_check.py CASE [CASE ...]
"""
import json, sys, tarfile
from pathlib import Path
import numpy as np
from hand_tracking_toolkit.camera import from_json as camera_from_json
from rl.m1.gt_nominal import T_of, TAR

ROOT = Path('artifacts/req_wp4/nominal_req_v5')
CAMS = ('214-1', '1201-1', '1201-2')
for case in sys.argv[1:]:
    meta = json.loads((ROOT / case / 'meta.json').read_text())
    oid = None
    inside = {c: [] for c in CAMS}; depth = {c: [] for c in CAMS}; base = {}
    for clip in meta['run']:
        with tarfile.open(TAR / f'clip-{clip:06d}.tar') as tar:
            keys = sorted({n.split('.')[0] for n in tar.getnames() if n.endswith('.objects.json')})
            for k in keys:
                objs = json.load(tar.extractfile(k + '.objects.json'))
                if oid is None:
                    oid = int(meta['clip_key'].split(':')[0])
                    if oid is None:
                        print('objects in frame:', list(objs.keys())); oid = sys.modules['__main__'].__dict__.setdefault('OID', None)
                cams = json.load(tar.extractfile(k + '.cameras.json'))
                for o in ([str(oid)] if oid else list(objs.keys())):
                    if o not in objs: continue
                    p = T_of(objs[o][0]['T_world_from_object'])[:3, 3]
                    for c in CAMS:
                        cam = camera_from_json(cams[c]); Tc = T_of(cams[c]['T_world_from_camera'])
                        pc = np.linalg.inv(Tc) @ np.r_[p, 1]
                        uv = cam.eye_to_window(pc[None, :3])[0] if hasattr(cam, 'eye_to_window') else cam.project(pc[None, :3])[0]
                        ok = pc[2] > 0 and 0 <= uv[0] < cam.width and 0 <= uv[1] < cam.height
                        inside[c].append(ok); depth[c].append(pc[2])
                if not base:
                    C = {c: T_of(cams[c]['T_world_from_camera'])[:3, 3] for c in CAMS}
                    base = {f'{a}|{b}': round(float(np.linalg.norm(C[a] - C[b])) * 1000, 1) for a in CAMS for b in CAMS if a < b}
    print(case, 'oid', oid, 'frames', len(inside['214-1']), 'baselines mm', base)
    for c in CAMS: print('  ', c, 'object centre inside image: %.0f %%' % (100 * np.mean(inside[c])), 'median depth %.2f m' % np.median(depth[c]))
    both = np.array(inside['1201-1']) & np.array(inside['1201-2']); print('   inside both monochrome views: %.0f %%' % (100 * both.mean()), '| RGB + at least one monochrome: %.0f %%' % (100 * (np.array(inside['214-1']) & (np.array(inside['1201-1']) | np.array(inside['1201-2']))).mean()))
