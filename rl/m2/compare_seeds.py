"""Paired per-seed comparison of two eval protocols on identical perturbations (same seed, same env index).

usage: python rl/m2/compare_seeds.py --a_label B1-se2 --a 'artifacts/m1_b0/runs_gt_v14/can_soup_B1se2_random_s{s}' \
          --b_label residual --b 'artifacts/m2/eval_v14/can_soup_sac2e_se2_random_s{s}' --seeds 0 1 2 3 [--json out.json]
Prints per-seed success, pooled success with Wilson 95% CI, the paired 2x2 table (a-only / b-only successes) and the
first failed check per protocol; only envs present in both runs are paired (dx/dy/yaw asserted equal).
"""
import argparse, json, math
from collections import Counter
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument('--a', required=True); ap.add_argument('--b', required=True)
ap.add_argument('--a_label', default='A'); ap.add_argument('--b_label', default='B')
ap.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2, 3]); ap.add_argument('--json', default=None)
args = ap.parse_args()
CHECKS = ['lift', 'hold', 'carry_two_finger_95', 'release_drop', 'released_near_table', 'gripper_reopened', 'placed_within_30mm',
          'withdraw_object_still', 'withdraw_axis_still', 'withdraw_no_finger_contact']


def wilson(k, n, z=1.96):
    if n == 0: return (float('nan'),) * 2
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def first_fail(e):
    for c in CHECKS:
        if not e.get(f'check_{c}', True): return c
    return 'none'


rows, both, a_only, b_only, neither = [], 0, 0, 0, 0
ff_a, ff_b, wdF_a, wdF_b, place_a, place_b = Counter(), Counter(), [], [], [], []
ka = kb = n = 0
for s in args.seeds:
    pa, pb = Path(args.a.format(s=s)) / 'per_env.json', Path(args.b.format(s=s)) / 'per_env.json'
    if not (pa.exists() and pb.exists()):
        rows.append((s, 'missing' if not pa.exists() else '', 'missing' if not pb.exists() else '')); continue
    A, B = json.loads(pa.read_text()), json.loads(pb.read_text())
    assert len(A) == len(B)
    sa = sb = 0
    for ea, eb in zip(A, B):
        assert abs(ea['dx'] - eb['dx']) < 1e-9 and abs(ea['yaw_deg'] - eb['yaw_deg']) < 1e-9, 'perturbations differ: not the same protocol/seed'
        xa, xb = bool(ea['success']), bool(eb['success']); sa += xa; sb += xb
        both += xa and xb; a_only += xa and not xb; b_only += xb and not xa; neither += not xa and not xb
        ff_a[first_fail(ea)] += 1; ff_b[first_fail(eb)] += 1
        wdF_a.append(ea['withdraw_finger_force_max_N']); wdF_b.append(eb['withdraw_finger_force_max_N'])
        place_a.append(ea['place_xy_error_m']); place_b.append(eb['place_xy_error_m'])
    rows.append((s, f'{sa}/{len(A)}', f'{sb}/{len(B)}')); ka += sa; kb += sb; n += len(A)
print(f'{"seed":>5} {args.a_label:>12} {args.b_label:>12}')
for r in rows: print(f'{r[0]:>5} {r[1]:>12} {r[2]:>12}')
if n:
    la, lb = wilson(ka, n), wilson(kb, n)
    print(f'pooled {args.a_label}: {ka}/{n} = {100*ka/n:.1f}% (Wilson {100*la[0]:.0f}-{100*la[1]:.0f}%)')
    print(f'pooled {args.b_label}: {kb}/{n} = {100*kb/n:.1f}% (Wilson {100*lb[0]:.0f}-{100*lb[1]:.0f}%)')
    print(f'paired: both {both}, {args.a_label}-only {a_only}, {args.b_label}-only {b_only}, neither {neither}')
    med = lambda v: sorted(v)[len(v) // 2]
    print(f'median withdraw finger force N: {args.a_label} {med(wdF_a):.3f}  {args.b_label} {med(wdF_b):.3f}')
    print(f'median place xy error mm: {args.a_label} {1000*med(place_a):.1f}  {args.b_label} {1000*med(place_b):.1f}')
    print(f'first failed check {args.a_label}: {dict(ff_a)}')
    print(f'first failed check {args.b_label}: {dict(ff_b)}')
    if args.json:
        Path(args.json).write_text(json.dumps(dict(a=args.a_label, b=args.b_label, rows=rows, pooled=dict(a=[ka, n], b=[kb, n]),
                                                   paired=dict(both=both, a_only=a_only, b_only=b_only, neither=neither),
                                                   first_fail=dict(a=dict(ff_a), b=dict(ff_b))), indent=1))
