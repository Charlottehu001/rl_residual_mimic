"""Aggregate the A-to-B evaluation summaries into the numbers used in the report (docs/paper/paper_numbers_v2.json).
Reads artifacts/ab_*/<case>_<arm>_s<seed>/summary.json; no simulation. Run: python3 scripts/paper_tables.py"""
import json, glob, math, re
from pathlib import Path
CASES = ['carton_milk', 'carton_oj', 'can_parmesan', 'bottle_bbq', 'puzzle_toy']
def agg(root, case, arm):
    ds = sorted(glob.glob(f'artifacts/{root}/{case}_{arm}_s[0-9]/summary.json'))
    if not ds: return None
    S = [json.load(open(d)) for d in ds]
    n = sum(s['num_envs'] for s in S); k = sum(round(s['success_rate'] * s['num_envs']) for s in S)
    w = lambda f: sum(f(s) * s['num_envs'] for s in S) / n
    out = dict(n=n, k=k, pct=round(100 * k / n, 1),
               track_mm=round(1000 * w(lambda s: s['track']['track_pos_carry_mean_m']), 1),
               track_deg=round(math.degrees(w(lambda s: s['track']['track_rot_carry_mean_rad'])), 1),
               checks={c: round(100 * w(lambda s: s['check_rates'][c]), 1) for c in S[0]['check_rates']})
    if 'residual_mean_abs' in S[0] and S[0]['residual_mean_abs']:
        out['res_abs'] = [round(w(lambda s: s['residual_mean_abs'][i]), 3) for i in range(7)]
    return out
R = {}
for c in CASES:
    R[c] = dict(
        main_nominal=agg('ab_main', c, 'nominal'), main_strong=agg('ab_main', c, 'res0'),
        main_weak=agg('ab_weak', c, 'res0') or agg('ab_weak2', c, 'res0'),
        aug_fixed=agg('ab_aug', c, 'fixed'), aug_nominal=agg('ab_aug', c, 'nominal'), aug_strong=agg('ab_aug', c, 'res0'),
        aug_weak=agg('ab_augw', c, 'res0'), wide_nominal=agg('ab_aug', c, 'wide_nominal'),
        wide_strong=agg('ab_aug', c, 'wide_res0'), wide_weak=agg('ab_augw', c, 'wide_res0'))
Path('docs/paper').mkdir(exist_ok=True)
json.dump(R, open('docs/paper/paper_numbers_v2.json', 'w'), indent=1)
for c in CASES:
    print(c)
    for k, v in R[c].items():
        if v: print(f"  {k:13s} {v['k']:3d}/{v['n']:3d} = {v['pct']:5.1f} %  track {v['track_mm']:6.1f} mm {v['track_deg']:5.1f} deg  checks {v['checks']}" + (f"  res {v['res_abs']}" if 'res_abs' in v else ''))
        else: print(f"  {k:13s} MISSING")
