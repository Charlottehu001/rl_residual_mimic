"""Real-to-sim training case from the RGB demonstration alone (Human2Sim2Robot, CoRL 2025; Video2Sim2Real, 2026: RL in a
simulator built from the human video). Copies an RGB nominal and replaces the simulated object by the RGB-reconstructed mesh
(the same metric, simplified mesh the nominal was planned on), at the pose the plan put it (plan.json rgb_mesh_start), with the
place goal the plan used. No GT geometry or pose enters the case; the original RGB nominal (HOT3D CAD as the "real" object)
stays the evaluation world.

usage (isaaclab env): PYTHONPATH=tools/hand_tracking_toolkit:. python -m rl.m3.r2s_case NAME [NAME ...]
  -> artifacts/m3_rgb/nominal_rgb_v14_r2s/<NAME>/
"""
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np

os.environ['NOMINAL_WITHDRAW'] = 'retreat'
import rl.m1.gt_nominal as G  # noqa: E402
import rl.m3.rgb_nominal as RN  # noqa: E402

SRC = Path('artifacts/m3_rgb/nominal_rgb_v14')
OUT = Path('artifacts/m3_rgb/nominal_rgb_v14_r2s')


def build(name):
    src, out = SRC / name, OUT / name
    out.mkdir(parents=True, exist_ok=True)
    plan = json.loads((src / 'plan.json').read_text())
    meta = json.loads((src / 'meta.json').read_text())
    mesh = RN.load_world(name)[0]
    T_obj = np.array(plan['rgb_mesh_start'])
    T_obj_place = np.array(plan['place_tcp']) @ np.linalg.inv(np.array(plan['grasp_tcp'])) @ T_obj
    for f in ('nominal.npz', 'plan.json'):
        shutil.copy(src / f, out / f)
    G.write_usda(out / 'object.usda', mesh)
    meta['object'] = dict(meta['object'], initial_pose_world=[*T_obj[:3, 3].tolist(), *G.wxyz(T_obj[:3, :3])],
                          cad_extents_m=mesh.extents.tolist())
    meta.update(case_id=name, nominal_source='rgb (real-to-sim: RGB mesh is the simulated object)',
                place_displacement_world_m=(T_obj_place[:3, 3] - T_obj[:3, 3]).tolist(),
                gt_used=['GT object motion: clip selection only (charter v2.0 sec.6c); no GT geometry or pose in this case'],
                r2s=dict(source=str(src), rule=__doc__.split('usage')[0].strip()))
    (out / 'meta.json').write_text(json.dumps(meta, indent=2))
    print(name, 'r2s extents mm', np.round(mesh.extents * 1000).tolist(), 'start', np.round(T_obj[:3, 3], 3).tolist(),
          'place disp', np.round(T_obj_place[:3, 3] - T_obj[:3, 3], 3).tolist(), flush=True)


if __name__ == '__main__':
    sys.setrecursionlimit(10000)
    for n in sys.argv[1:]:
        build(n)
