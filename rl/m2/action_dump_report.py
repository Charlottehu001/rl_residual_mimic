"""Per-phase residual statistics from rl.m2.eval --dump_actions (actions.npz): what the residual actually commands, by phase.

usage: python rl/m2/action_dump_report.py RUN_DIR [RUN_DIR_BASE]  -> prints a table and writes RUN_DIR/action_phase_stats.json
Columns per phase: mean signed residual (fraction of the box) for dx, dy, dz, rot|.|, width; the physical units are
pos * 20 mm, rot * 10 deg, width * 10 mm. Also the width command the base would send vs. with the residual at 'close'.
"""
import json, sys
from pathlib import Path
import numpy as np

run = Path(sys.argv[1]); d = np.load(run / 'actions.npz')
act, ph, wcmd, names = d['act'], d['phase'], d['width_cmd'], list(d['phases'])   # act (steps, n, 7), ph (steps, n)
per = json.load(open(run / 'per_env.json'))
rows = {}
for i, name in enumerate(names):
    m = ph == i
    if not m.any():
        continue
    a = act[m]                                  # (k, 7)
    rows[name] = dict(steps=int(m.sum()), dx=float(a[:, 0].mean()), dy=float(a[:, 1].mean()), dz=float(a[:, 2].mean()),
                      rot_abs=float(np.abs(a[:, 3:6]).mean()), width=float(a[:, 6].mean()), width_abs=float(np.abs(a[:, 6]).mean()),
                      pos_abs=float(np.abs(a[:, :3]).mean()))
print(f'{"phase":16s} {"steps":>6s} {"dx mm":>7s} {"dy mm":>7s} {"dz mm":>7s} {"|rot| deg":>9s} {"width mm":>9s} {"|width| mm":>10s}')
for k, r in rows.items():
    print(f'{k:16s} {r["steps"]:6d} {20 * r["dx"]:7.2f} {20 * r["dy"]:7.2f} {20 * r["dz"]:7.2f} {10 * r["rot_abs"]:9.2f} {10 * r["width"]:9.2f} {10 * r["width_abs"]:10.2f}')
# lift-failed (base) vs lifted envs: width residual during 'close' per env
ci = names.index('close')
wclose = [float(act[:, e, 6][ph[:, e] == ci].mean()) for e in range(act.shape[1])]
dzclose = [float(act[:, e, 2][ph[:, e] == ci].mean()) for e in range(act.shape[1])]
print('per env: size_scale, lift, width residual at close (mm), dz at close (mm), base width cmd at close (mm)')
for e, p in enumerate(per):
    wc = wcmd[:, e][ph[:, e] == ci]
    print(f'  env {e:2d}: {p["size_scale"]:.3f} lift={int(p["check_lift"])} width {10 * wclose[e]:+6.2f}  dz {20 * dzclose[e]:+6.2f}  base_width {1000 * wc.mean():6.1f}')
json.dump(dict(phases=rows, close_width_mm=[10 * w for w in wclose], close_dz_mm=[20 * z for z in dzclose]), open(run / 'action_phase_stats.json', 'w'), indent=1)
