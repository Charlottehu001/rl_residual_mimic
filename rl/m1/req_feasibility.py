"""Requirement doc WP4 feasibility filter, replay part: write the unreachable segments measured in an unperturbed open-loop
replay (rl.m2.eval --feas) back into reference.npz and report them.

A control step is marked unreachable when, in that replay, the differential-IK joint target left the arm's soft joint limits
(and was clamped) in at least half of the environments. Joint speed is reported against the Franka limits; the TCP tracking
error per phase is reported as measured.

usage: python -m rl.m1.req_feasibility <nominal case dir> <replay output dir>
"""
import json
import sys
from pathlib import Path

import numpy as np

case, rep = Path(sys.argv[1]), Path(sys.argv[2])
ref = dict(np.load(case / 'reference.npz', allow_pickle=True))
fz = np.load(rep / 'feasibility.npz', allow_pickle=True)
summ = json.loads((rep / 'summary.json').read_text())
names = [str(x) for x in fz['phases']]
T = len(ref['phase_id'])
if 'clamp_trace' in fz.files and len(fz['clamp_trace']) >= T:
    un = fz['clamp_trace'][:T] >= 0.5
else:                                   # older replay: per-phase fraction only
    un = fz['clamp_frac'].mean(0)[ref['phase_id']] >= 0.5
ref['unreachable'] = un
np.savez_compressed(case / 'reference.npz', **ref)
ph = ref['phase_id']
rows = {n: dict(unreachable_frac=float(un[ph == i].mean()), clamp_frac=float(fz['clamp_frac'].mean(0)[i]),
                tcp_err_max_mm=float(1000 * fz['tcp_err_max_m'].max(0)[i])) for i, n in enumerate(names)}
out = dict(replay=str(rep), success_rate=summ['success_rate'], check_rates=summ['check_rates'], unreachable_steps=int(un.sum()), steps=T,
           joint_speed_ratio_max=float(fz['joint_speed_ratio_max'].max()), reach_err_at_first_contact_mm=1000 * summ['track']['reach_err_at_first_contact_m'],
           per_phase=rows)
(case / 'feasibility.json').write_text(json.dumps(out, indent=1))
print(case.name, f"success {summ['success_rate']:.2f}", f"unreachable {int(un.sum())}/{T}", f"contact err {out['reach_err_at_first_contact_mm']:.1f} mm",
      {n: round(r['unreachable_frac'], 2) for n, r in rows.items() if r['unreachable_frac'] > 0})
