"""Summarise M1 B0 runs: sweep curves, random-perturbation success, failure causes.

usage: python -m rl.m1.b0_report [--root artifacts/m1_b0/runs_gt --out artifacts/m1_b0/report_gt] can_soup carton_milk bottle_bbq
writes <out>/{b0_sweeps.png, b0_random_xy.png, b0_summary.json}
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager

for f in ['Noto Sans CJK SC', 'Noto Sans CJK JP', 'WenQuanYi Zen Hei']:
    if any(f == x.name for x in font_manager.fontManager.ttflist):
        plt.rcParams['font.sans-serif'] = [f]
        break
plt.rcParams['axes.unicode_minus'] = False
R = Path('artifacts/m1_b0/runs')
OUT = Path('artifacts/m1_b0/report')
COLORS = ['#2a78d6', '#d8730f', '#1e8a4c']  # categorical slots, fixed order by case
INK, MUTED, GRID, SURF = '#0b0b0b', '#52514e', '#e4e3df', '#fcfcfb'
NAMES = dict(D01='D01 哑铃', D03='D03 瓶子', can_soup='罐头 10', carton_milk='牛奶盒 17', bottle_bbq='BBQ 瓶 14')
SWEEP_LABEL = dict(sweep_xy='物体初始位置偏移（厘米）', sweep_yaw='物体初始偏航角（度，取绝对值）',
                   sweep_mass='质量倍数', sweep_friction='摩擦系数倍数', sweep_scale='物体尺度倍数')
CHECK_ZH = dict(lift='没抬起', carry_two_finger_95='搬运中非双指夹持', hold='保持中滑动', release_drop='松开没落下',
                released_near_table='没放到桌面', gripper_reopened='夹爪没张开', placed_within_30mm='放置偏差>30mm',
                withdraw_object_still='撤离时碰动物体', withdraw_axis_still='撤离时物体翻转',
                withdraw_no_finger_contact='撤离时手指仍接触')


def wilson(k, n, z=1.96):
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)


def load(name):
    p = R / name / 'per_env.json'
    return json.loads(p.read_text()) if p.exists() else None


def style(ax):
    ax.set_facecolor(SURF)
    ax.grid(axis='y', color=GRID, lw=0.8)
    for s in ['top', 'right']:
        ax.spines[s].set_visible(False)
    ax.tick_params(colors=MUTED, labelsize=9)


def main(cases):
    OUT.mkdir(parents=True, exist_ok=True)
    summary = {}
    sweeps = [k for k in SWEEP_LABEL if any((R / f'{c}_{k}' / 'per_env.json').exists() for c in cases)]
    ncol = 3 if len(sweeps) > 4 else 2
    nrow = int(np.ceil(len(sweeps) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(6 * ncol, 4 * nrow), facecolor=SURF, squeeze=False)
    for ax in axes.flat[len(sweeps):]:
        ax.axis('off')
    for ax, sweep in zip(axes.flat, sweeps):
        style(ax)
        for ci, c in enumerate(cases):
            rows = load(f'{c}_{sweep}')
            if rows is None:
                continue
            lv = np.array([abs(r['level']) for r in rows])
            ok = np.array([r['success'] for r in rows])
            xs = sorted(set(lv))
            ys = [ok[lv == x].mean() * 100 for x in xs]
            if sweep == 'sweep_xy':
                xs = [x * 100 for x in xs]
            ax.plot(xs, ys, color=COLORS[ci], lw=2, marker='o', ms=6, mec=SURF, mew=1.5, label=NAMES.get(c, c))
            summary.setdefault(c, {})[sweep] = dict(levels=[float(x) for x in xs], success_pct=[float(y) for y in ys],
                                                    n_per_level=int((lv == lv[0]).sum()))
        ax.set_xlabel(SWEEP_LABEL[sweep], color=INK)
        ax.set_ylabel('开环成功率 %', color=INK)
        ax.set_ylim(-5, 105)
        ax.legend(frameon=False, fontsize=9)
    fig.suptitle('B0：名义动作开环回放，单因素扰动下的成功率（每个点 8 个并行场景，其余因素保持原值）', color=INK, fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(OUT / 'b0_sweeps.png', dpi=110)

    fig, axes = plt.subplots(1, len(cases), figsize=(6 * len(cases), 5.6), facecolor=SURF, squeeze=False)
    for ax, c in zip(axes[0], cases):
        rows = sum([load(f'{c}_random_s{s}') or [] for s in range(4)], [])
        if not rows:
            continue
        style(ax)
        ok = np.array([r['success'] for r in rows])
        dx = np.array([r['dx'] for r in rows]) * 100
        dy = np.array([r['dy'] for r in rows]) * 100
        ax.scatter(dx[~ok], dy[~ok], marker='x', s=40, color='#b3261e', label=f'失败 {int((~ok).sum())}')
        ax.scatter(dx[ok], dy[ok], marker='o', s=40, color='#1e8a4c', edgecolor=SURF, lw=1, label=f'成功 {int(ok.sum())}')
        ax.set_aspect('equal')
        ax.set_xlabel('初始位置偏移 x（厘米）', color=INK)
        ax.set_ylabel('初始位置偏移 y（厘米）', color=INK)
        lo, hi = wilson(ok.sum(), len(ok))
        ax.set_title(f'{NAMES.get(c, c)}：{ok.mean() * 100:.1f}%（95%区间 {lo * 100:.0f}–{hi * 100:.0f}%，n={len(ok)}）', color=INK, fontsize=11)
        ax.legend(frameon=False, fontsize=9, loc='upper right')
        fails = {}
        for r in rows:
            if not r['success']:
                first = next(k for k in CHECK_ZH if not r.get(f'check_{k}', True))
                fails[first] = fails.get(first, 0) + 1
        summary.setdefault(c, {})['random'] = dict(n=len(ok), success=int(ok.sum()), rate=float(ok.mean()), wilson95=[lo, hi],
                                                   first_failed_check={CHECK_ZH[k]: v for k, v in fails.items()})
    fig.suptitle('B0 随机扰动（位置 0–5cm、偏航 ±30°、质量 ×0.5–2、摩擦 ×0.5–1.2' + ('、尺度 ×0.9–1.1' if any('size_scale' in r for r in rows) else '') + ' 同时随机）', color=INK, fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(OUT / 'b0_random_xy.png', dpi=110)
    (OUT / 'b0_summary.json').write_text(json.dumps(summary, indent=1, ensure_ascii=False))
    print(json.dumps(summary, indent=1, ensure_ascii=False))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('cases', nargs='+')
    ap.add_argument('--root', default=str(R))
    ap.add_argument('--out', default=str(OUT))
    a = ap.parse_args()
    R = Path(a.root)
    OUT = Path(a.out)
    main(a.cases)
