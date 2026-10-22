"""M2 report: B0 (open-loop nominal) vs B1 (rigid re-targeting) vs residual policy, same perturbation seeds.

usage: python -m rl.m2.m2_report can_soup carton_milk bottle_bbq
reads  artifacts/m1_b0/runs_gt/<case>_{random_s*,sweep_*}, artifacts/m2/eval/<case>_{random_s*,sweep_*,B1_*}
writes artifacts/m2/report/{m2_summary.json, m2_random_bins.png, m2_sweeps.png}
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager

from rl.m1.b0_report import CHECK_ZH, NAMES, SWEEP_LABEL, style, wilson, INK, SURF

for f in ['Noto Sans CJK SC', 'Noto Sans CJK JP', 'WenQuanYi Zen Hei']:
    if any(f == x.name for x in font_manager.fontManager.ttflist):
        plt.rcParams['font.sans-serif'] = [f]
        break
plt.rcParams['axes.unicode_minus'] = False
B0 = Path('artifacts/m1_b0/runs_gt')
EV = Path('artifacts/m2/eval')
OUT = Path('artifacts/m2/report')
ARMS = [('B0 名义开环', B0, ''), ('B1 刚性重定向', EV, 'B1_'), ('残差 PPO', EV, '')]
COL = ['#52514e', '#d8730f', '#2a78d6']
BINS = [(0, .02), (.02, .035), (.035, .05)]


def rows(root, prefix, case, kind):
    out = []
    names = [f'{case}_{prefix}random_s{s}' for s in range(4)] if kind == 'random' else [f'{case}_{prefix}{kind}']
    for nm in names:
        p = root / nm / 'per_env.json'
        if p.exists():
            out += json.loads(p.read_text())
    return out


def first_fail(r):
    return next((CHECK_ZH[k] for k in CHECK_ZH if not r.get(f'check_{k}', True)), None)


def main(cases):
    OUT.mkdir(parents=True, exist_ok=True)
    summary = {}
    fig, axes = plt.subplots(1, len(cases), figsize=(5.6 * len(cases), 4.6), facecolor=SURF, squeeze=False)
    for ax, c in zip(axes[0], cases):
        style(ax)
        summary[c] = {}
        for ai, (label, root, pre) in enumerate(ARMS):
            rr = rows(root, pre, c, 'random')
            if not rr:
                continue
            ok = np.array([r['success'] for r in rr])
            d = np.hypot([r['dx'] for r in rr], [r['dy'] for r in rr])
            lo, hi = wilson(ok.sum(), len(ok))
            ff = {}
            for r in rr:
                if not r['success']:
                    ff[first_fail(r)] = ff.get(first_fail(r), 0) + 1
            ent = dict(n=len(ok), success=int(ok.sum()), rate=float(ok.mean()), wilson95=[lo, hi], first_failed_check=ff,
                       by_radius={f'{a * 100:.1f}-{b * 100:.1f}cm': dict(n=int(((d >= a) & (d < b)).sum()),
                                                                        rate=float(ok[(d >= a) & (d < b)].mean()) if ((d >= a) & (d < b)).any() else None)
                                  for a, b in BINS})
            if 'residual_mean_abs' in rr[0]:
                ent['residual_mean_abs'] = np.mean([r['residual_mean_abs'] for r in rr], 0).round(3).tolist()
            summary[c][label] = ent
            ys = [ok[(d >= a) & (d < b)].mean() * 100 if ((d >= a) & (d < b)).any() else 0 for a, b in BINS]
            x = np.arange(len(BINS)) + (ai - 1) * 0.26
            ax.bar(x, ys, 0.24, color=COL[ai], label=f'{label} {ok.mean() * 100:.0f}% (n={len(ok)})')
        ax.set_xticks(range(len(BINS)))
        ax.set_xticklabels([f'{a * 100:.0f}–{b * 100:.1f} cm' for a, b in BINS])
        ax.set_xlabel('初始位置偏移半径', color=INK)
        ax.set_ylabel('成功率 %', color=INK)
        ax.set_ylim(0, 105)
        ax.set_title(NAMES.get(c, c), color=INK)
        ax.legend(frameon=False, fontsize=8, loc='upper right')
    fig.suptitle('随机扰动（位置/偏航/质量/摩擦/尺度同时随机，相同种子）：三种控制方式的成功率', color=INK, fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(OUT / 'm2_random_bins.png', dpi=110)

    sweeps = list(SWEEP_LABEL)
    fig, axes = plt.subplots(len(cases), len(sweeps), figsize=(4.2 * len(sweeps), 3.4 * len(cases)), facecolor=SURF, squeeze=False)
    for ci, c in enumerate(cases):
        for si, sw in enumerate(sweeps):
            ax = axes[ci, si]
            style(ax)
            for ai, (label, root, pre) in enumerate(ARMS):
                rr = rows(root, pre, c, sw)
                if not rr:
                    continue
                lv = np.array([abs(r['level']) for r in rr])
                ok = np.array([r['success'] for r in rr])
                xs = sorted(set(lv))
                ys = [ok[lv == x].mean() * 100 for x in xs]
                xp = [x * 100 for x in xs] if sw == 'sweep_xy' else xs
                ax.plot(xp, ys, color=COL[ai], lw=2, marker='o', ms=5, mec=SURF, label=label)
                summary[c].setdefault('sweeps', {}).setdefault(sw, {})[label] = dict(levels=[float(x) for x in xp], success_pct=[float(y) for y in ys])
            ax.set_ylim(-5, 105)
            ax.set_xlabel(SWEEP_LABEL[sw], color=INK, fontsize=9)
            if si == 0:
                ax.set_ylabel(f'{NAMES.get(c, c)}\n成功率 %', color=INK)
            if ci == 0 and si == 0:
                ax.legend(frameon=False, fontsize=8)
    fig.suptitle('单因素扫描（每档 8 环境）：B0 / B1 / 残差', color=INK, fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(OUT / 'm2_sweeps.png', dpi=100)
    (OUT / 'm2_summary.json').write_text(json.dumps(summary, indent=1, ensure_ascii=False))
    for c in cases:
        for label, ent in summary[c].items():
            if label != 'sweeps':
                print(c, label, f"{ent['success']}/{ent['n']} = {ent['rate'] * 100:.1f}%  CI {ent['wilson95'][0] * 100:.0f}-{ent['wilson95'][1] * 100:.0f}", ent['first_failed_check'])


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('cases', nargs='+')
    main(ap.parse_args().cases)
