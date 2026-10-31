"""U-pipeline: pick one GraspGenX candidate and write the regrasped nominal.

Filters (standard grasp-candidate feasibility screening; no per-object tuning):
  * table clearance: jaw tips and pad centre >= 1.0 cm above the table, gripper body (pad centre - 4..12 cm along the
    approach) >= 2 cm above it;
  * approach not from below the table plane (approach z-component <= 0.2);
  * kinematic reachability (Vahrenkamp et al. 2013): the whole regrasped TCP trajectory (approach .. withdraw) must have
    Franka IK solutions within limits, without configuration jumps (perception/u_reach.py); candidates are checked best
    score first (MAX_IK) and the first reachable one is taken;
  * closing span: candidate jaws must straddle points of the cloud (>= 20 points between the jaws).
Score = GraspGenX confidence - W_HUMAN * distance(pad centre, human pinch centre of the demo nominal) [m].
The human pinch centre is the pad centre of the demo nominal's grasp (rl/m1 or rl/m3 grasp rule), i.e. where the human
held the object. W_HUMAN = 5 /m (5 cm costs 0.25 confidence) -- fixed before any evaluation.

usage (isaaclab env): python -m perception.u_grasp_select CASE_DIR GRASP_JSON OUT_CASE_DIR
"""
import json
import sys
from pathlib import Path

import numpy as np

PAD_BACK = 0.165 - 0.12784
W_HUMAN = 5.0
MAX_IK = 60      # candidates checked with IK, best score first
IK_STRIDE = 40  # every 40th control step (0.1 s) of the trajectory


def T_of(p, q):
    from scipy.spatial.transform import Rotation
    T = np.eye(4); T[:3, :3] = Rotation.from_quat([q[1], q[2], q[3], q[0]]).as_matrix(); T[:3, 3] = p
    return T


def select(case, gj):
    meta = json.loads((case / 'meta.json').read_text())
    n = np.load(case / 'nominal.npz'); ph = n['phase_id']; idx = {p: i for i, p in enumerate(meta['phases'])}
    k = int(np.where(ph == idx['close'])[0][0]); t = n['tcp_command_base'][k]
    Th = T_of(t[:3], t[3:]); human_pad = Th[:3, 3] - PAD_BACK * Th[:3, 2]
    d = json.loads(Path(gj).read_text()); P = np.load(str(gj).replace('.json', '.pc.npy'))
    T = np.array(d['T_world_tcp']); conf = np.array(d['conf'])
    obj_xy = P.mean(0)[:2]
    rows = []
    for i, Ti in enumerate(T):
        R, tc = Ti[:3, :3], Ti[:3, 3]; app, clo = R[:, 2], R[:, 1]; pad = tc - PAD_BACK * app
        tips = [pad + 0.0425 * clo, pad - 0.0425 * clo]
        body = [pad - s * app for s in (0.04, 0.08, 0.12)]
        rel = P - pad; along = rel @ clo; lateral = np.linalg.norm(rel - np.outer(along, clo), axis=1)
        between = int(((np.abs(along) < 0.0425) & (lateral < 0.012)).sum())
        ok = dict(table=bool(min(p_[2] for p_ in tips + [pad]) >= 0.010 and min(b[2] for b in body) >= 0.02),
                  not_below=bool(app[2] <= 0.2), span=bool(between >= 20))
        score = conf[i] - W_HUMAN * float(np.linalg.norm(pad - human_pad))
        rows.append(dict(i=int(i), conf=float(conf[i]), score=score, human_dist=float(np.linalg.norm(pad - human_pad)), **ok))
    feas = sorted([r for r in rows if r['table'] and r['not_below'] and r['span']], key=lambda r: -r['score'])
    # kinematic reachability of the whole regrasped trajectory (approach .. withdraw), best score first
    from perception.u_reach import trajectory_reachable
    from rl.m3.regrasp_nominal import regrasp
    best = None
    for r in feas[:MAX_IK]:
        Tn, ph_, idx_ = regrasp(case, None, T[r['i']], 'probe', write=False)
        ks = np.where(ph_ >= idx_['approach_above'])[0][::IK_STRIDE]
        ok_, worst = trajectory_reachable(Tn[ks])
        r['ik'] = dict(ok=bool(ok_), **{k_: round(float(v), 2) for k_, v in worst.items()})
        if ok_:
            best = r; break
    stats = {k_: sum(r[k_] for r in rows) for k_ in ('table', 'not_below', 'span')}; stats['ik_checked'] = sum('ik' in r for r in rows)
    return best, T, rows, stats, len(feas)


if __name__ == '__main__':
    import os
    sys.path.insert(0, 'tools/hand_tracking_toolkit')
    case, gj, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    best, T, rows, stats, nf = select(case, gj)
    print(f'{case.name}: {len(rows)} candidates, pass counts {stats}, feasible {nf}')
    if best is None:
        print('NO_FEASIBLE_GRASP'); sys.exit(2)
    print('chosen', {k: (round(v, 3) if isinstance(v, float) else v) for k, v in best.items()})
    from rl.m3.regrasp_nominal import regrasp
    regrasp(case, out, T[best['i']], source=f'GraspGenX robotiq_2f_85, {gj}, candidate {best["i"]}')
    meta = json.loads((out / 'meta.json').read_text())
    meta['regrasp'].update(selection=dict(chosen=best, pass_counts=stats, n_feasible=nf, w_human=W_HUMAN))
    (out / 'meta.json').write_text(json.dumps(meta, indent=2))
