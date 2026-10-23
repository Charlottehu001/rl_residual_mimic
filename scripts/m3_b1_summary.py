"""Strict success under random perturbations (same seeds for every arm), all arms that exist so far.

Arms: GT / RGB(SAM 3D) / RGB(ForeHOI) nominal x B0 (open loop) / B1-se2 (rigid re-targeting, translation + yaw), plus GT
B1-full (translation only). Each bar: k/n over the seeds found, Wilson 95% interval, n printed on the bar.
usage (tools/hand_mesh_env python): python scripts/m3_b1_summary.py  -> artifacts/m3_rgb/report/forehoi/b1_summary.{png,json}
"""
import glob
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager as fm

FONT = glob.glob('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')[0]
fm.fontManager.addfont(FONT); plt.rcParams['font.family'] = fm.FontProperties(fname=FONT).get_name()
OUT = Path('artifacts/m3_rgb/report/forehoi')
CASES = [('can_soup', '罐头 10'), ('bottle_bbq', 'BBQ 瓶 14'), ('carton_milk', '牛奶盒 17')]
G, GV, RV = Path('artifacts/m1_b0/runs_gt'), Path('artifacts/m1_b0/runs_gt_v14'), Path('artifacts/m3_rgb/runs_rgb_v14')
ARMS = [('GT 名义 · B0 开环（旧撤离 v1.3）', lambda c: [G / f'{c}_random_s{s}' for s in range(4)], '#9db8dc'),
        ('GT 名义 · B1 仅平移', lambda c: [GV / f'{c}_B1_random_s{s}' for s in range(4)], '#5a8fd0'),
        ('GT 名义 · B1-se2', lambda c: [GV / f'{c}_B1se2_random_s{s}' for s in range(4)], '#1f5fb0'),
        ('RGB(SAM 3D) · B0 开环（旧撤离 v1.3）', lambda c: [Path('artifacts/m3_rgb/runs_rgb') / f'{c}_random_s{s}' for s in range(4)], '#f3b08a'),
        ('RGB(SAM 3D) · B1-se2', lambda c: [RV / f'{c}_B1se2_random_s{s}' for s in range(4)], '#eb6834'),
        ('RGB(ForeHOI) · B1-se2', lambda c: [RV / f'{c}__fh_B1se2_random_s{s}' for s in range(4)], '#8a5cd1')]


def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    tab = {}
    for c, _ in CASES:
        for name, dirs, _ in ARMS:
            rows = sum((json.load(open(d / 'per_env.json')) for d in dirs(c) if (d / 'per_env.json').exists()), [])
            k, n = sum(r['success'] for r in rows), len(rows)
            tab.setdefault(c, {})[name] = dict(k=k, n=n, rate=k / n if n else None, wilson95=wilson(k, n) if n else None)
    json.dump(tab, open(OUT / 'b1_summary.json', 'w'), indent=1, ensure_ascii=False, default=float)
    fig, ax = plt.subplots(figsize=(12, 4.6), dpi=120)
    x = np.arange(len(CASES)); w = .8 / len(ARMS)
    for i, (name, _, col) in enumerate(ARMS):
        for j, (c, _) in enumerate(CASES):
            t = tab[c][name]
            if not t['n']:
                continue
            xx = x[j] + (i - (len(ARMS) - 1) / 2) * w; v = 100 * t['rate']; lo, hi = 100 * np.array(t['wilson95'])
            ax.bar(xx, v, w * .92, color=col, label=name if j == 0 or name not in [h.get_label() for h in ax.patches] else None)
            ax.errorbar(xx, v, yerr=[[v - lo], [hi - v]], color='k', capsize=2, lw=.8)
            ax.text(xx, hi + 1.5, f"{t['k']}/{t['n']}", ha='center', fontsize=6.5, rotation=90)
    h, l = ax.get_legend_handles_labels(); seen = {}
    for hh, ll in zip(h, l):
        seen.setdefault(ll, hh)
    ax.legend(seen.values(), seen.keys(), frameon=False, fontsize=8, ncol=3, loc='upper right')
    ax.set_xticks(x, [lab for _, lab in CASES]); ax.set_ylim(0, 118); ax.set_ylabel('严格成功率 %（随机扰动）')
    ax.spines[['top', 'right']].set_visible(False); ax.grid(axis='y', alpha=.25)
    ax.set_title('同一批扰动（种子 0–3 × 64 环境，已跑完的部分）、同一判据：开环 B0 vs 刚性重定向 B1；GT / RGB 两种名义来源', fontsize=10, loc='left')
    fig.tight_layout(); fig.savefig(OUT / 'b1_summary.png'); plt.close(fig)
    for c, lab in CASES:
        print(lab, {k: f"{v['k']}/{v['n']}" for k, v in tab[c].items()})


if __name__ == '__main__':
    main()
