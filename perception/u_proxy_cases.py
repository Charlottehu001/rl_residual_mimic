"""U-pipeline grasp verification on the PERCEIVED geometry (Real2Sim2Real, Wang et al. 2022, arXiv 2210.02685: simulate on a
replica reconstructed from the robot's own observation before executing).

For the top-K selected candidates (feasible + IK-reachable, best score first) this writes one simulation case each, in
which the simulated object is the convex hull of the robot's merged depth cloud (perception/u_grasp_gen.py arm A) -- not the
dataset CAD. rl.m2.eval then runs each case on a verification seed that is never used for reporting (seed 100), and
perception/u_proxy_pick.py takes the candidate with the highest proxy success. The demo's own (human-rule) grasp is
added as candidate 'kh', so the human demonstration competes with the grasp model on equal terms.

usage (isaaclab env): python -m perception.u_proxy_cases CASE_DIR GRASP_JSON OUT_ROOT K
  -> OUT_ROOT/<case>__k<j>/ (nominal regrasped with candidate j, object.usda = hull of the observed cloud)
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import trimesh

sys.path.insert(0, 'tools/hand_tracking_toolkit')
from perception.u_grasp_select import select, MAX_IK  # noqa: E402
from perception.u_reach import trajectory_reachable  # noqa: E402
from rl.m3.regrasp_nominal import regrasp, T_of  # noqa: E402
import rl.m1.gt_nominal as G  # noqa: E402


def main(case, gj, out_root, K):
    case, out_root, K = Path(case), Path(out_root), int(K)
    _, T, rows, _, _ = select(case, gj)          # runs the IK check only until the first reachable one
    feas = sorted([r for r in rows if r['table'] and r['not_below'] and r['span']], key=lambda r: -r['score'])
    picked = []
    for r in feas[:MAX_IK]:
        Tn, ph, idx = regrasp(case, None, T[r['i']], 'probe', write=False)
        ok, worst = trajectory_reachable(Tn[np.where(ph >= idx['approach_above'])[0][::40]])
        if ok:
            picked.append(r)
        if len(picked) == K:
            break
    meta = json.loads((case / 'meta.json').read_text()); ip = meta['object']['initial_pose_world']
    T0 = T_of(ip[:3], ip[3:])
    P = np.load(str(gj).replace('.json', '.pc.npy'))
    carve = os.environ.get('U_PROXY_SHAPE') == 'carve'      # rehearsal shape v2: free-space carved cloud (perception/u_carve.py)
    hull = trimesh.load(str(gj).replace('.json', '.carve.ply'), force='mesh', process=False) if carve else trimesh.convex.convex_hull(P)
    hull.vertices = (hull.vertices - T0[:3, 3]) @ T0[:3, :3]        # world -> object frame of the simulated pose
    # the human-demonstration grasp (the demo nominal's own grasp) competes as candidate 'h'
    n = np.load(case / 'nominal.npz'); k = int(np.where(n['phase_id'] == meta['phases'].index('close'))[0][0])
    t = n['tcp_command_base'][k]
    T = np.concatenate([T, T_of(t[:3], t[3:])[None]])
    picked.append(dict(i=len(T) - 1, conf=float('nan'), score=float('nan'), human_dist=0.0, source='human demo grasp'))
    for j, r in enumerate(picked):
        out = out_root / (f'{case.name}__k{j}' if r.get('source') is None else f'{case.name}__kh')
        regrasp(case, out, T[r['i']], source=f'proxy-verification candidate {r["i"]}')
        G.write_usda(out / 'object.usda', hull)
        m = json.loads((out / 'meta.json').read_text())
        m['case_id'] = out.name
        m['proxy'] = dict(candidate=r, object='free-space carved robot-side depth cloud (no CAD)' if carve else 'convex hull of the merged robot-side depth cloud (no CAD)', cloud=str(gj))
        (out / 'meta.json').write_text(json.dumps(m, indent=2))
        print(out.name, 'cand', r['i'], 'conf', round(r['conf'], 3), 'score', round(r['score'], 3), flush=True)


if __name__ == '__main__':
    main(*sys.argv[1:])
