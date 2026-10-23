"""RQ-P table + chart: open-loop B0 success, GT nominal vs RGB nominal (vs RGB with GT size, diagnostic).

Reads per_env.json of rl.m1.b0_eval runs:
  GT    artifacts/m1_b0/runs_gt/<case>_{none16,random_s0..3}
  RGB   artifacts/m3_rgb/runs_rgb/<case>_...
  RGB+GT size  artifacts/m3_rgb/runs_rgb_oracle/<case>_...
usage (tools/hand_mesh_env python): python scripts/m3_b0_compare.py
"""
import glob
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager as fm

CASES = ['can_soup', 'carton_milk', 'bottle_bbq']
LABEL = dict(can_soup='罐头 10', carton_milk='牛奶盒 17', bottle_bbq='BBQ 瓶 14')
ARMS = [('GT 名义（理想感知）', Path('artifacts/m1_b0/runs_gt'), '#2a78d6'),
        ('RGB 名义（两条感知线）', Path('artifacts/m3_rgb/runs_rgb'), '#eb6834'),
        ('RGB 名义 + GT 尺寸（诊断）', Path('artifacts/m3_rgb/runs_rgb_oracle'), '#1baf7a'),
        ('RGB 名义·无遮挡输入帧（探索）', Path('artifacts/m3_rgb/runs_rgb'), '#8a5cd1')]
SUFFIX = {'RGB 名义·无遮挡输入帧（探索）': '__unocc'}   # can_soup: the rule picks the same input frame -> same runs as the RGB arm
FONT = glob.glob('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')[0]
fm.fontManager.addfont(FONT); plt.rcParams['font.family'] = fm.FontProperties(fname=FONT).get_name()
OUT = Path('artifacts/m3_rgb/report')


def wilson(k, n, z=1.96):
    if n == 0:
        return (np.nan, np.nan)
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)


def rows(root, case, kind, suffix=''):
    if suffix and not list(root.glob(f'{case}{suffix}_*')):
        suffix = ''
    case = case + suffix
    pats = [f'{case}_none16'] if kind == 'none' else [f'{case}_random_s{s}' for s in range(4)]
    out = []
    for p in pats:
        f = root / p / 'per_env.json'
        if f.exists():
            out += json.load(open(f))
    return out


def first_fail(r):
    order = ['lift', 'carry_two_finger_95', 'hold', 'release_drop', 'released_near_table', 'gripper_reopened',
             'placed_within_30mm', 'withdraw_object_still', 'withdraw_axis_still', 'withdraw_no_finger_contact']
    return next((k for k in order if not r.get(f'check_{k}', True)), None)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    table = {}
    for name, root, _ in ARMS:
        for c in CASES:
            d = {}
            for kind in ('none', 'random'):
                rr = rows(root, c, kind, SUFFIX.get(name, ''))
                k = sum(bool(r['success']) for r in rr)
                fails = {}
                for r in rr:
                    if not r['success']:
                        ff = first_fail(r); fails[ff] = fails.get(ff, 0) + 1
                d[kind] = dict(n=len(rr), success=k, rate=k / len(rr) if rr else None, wilson95=wilson(k, len(rr)), first_fail=fails)
            table.setdefault(name, {})[c] = d
    json.dump(table, open(OUT / 'b0_gt_vs_rgb.json', 'w'), indent=1, ensure_ascii=False, default=float)
    md = ['| 物体 | 组 | 无扰动 | 随机扰动（4×64） | 95% 区间 |', '|---|---|---|---|---|']
    for c in CASES:
        for name, _, _ in ARMS:
            d = table[name][c]
            if not d['none']['n'] and not d['random']['n']:
                continue
            nn = f"{d['none']['success']}/{d['none']['n']}" if d['none']['n'] else '—'
            rd = d['random']
            rs = f"{rd['success']}/{rd['n']} = {100 * rd['rate']:.0f}%" if rd['n'] else '—'
            ci = f"{100 * rd['wilson95'][0]:.0f}–{100 * rd['wilson95'][1]:.0f}%" if rd['n'] else '—'
            md.append(f'| {LABEL[c]} | {name} | {nn} | {rs} | {ci} |')
    (OUT / 'b0_gt_vs_rgb.md').write_text('\n'.join(md) + '\n')
    fig, ax = plt.subplots(1, 2, figsize=(11, 4), dpi=130)
    x = np.arange(len(CASES)); w = .8 / len(ARMS)
    for i, (name, _, col) in enumerate(ARMS):
        for a, kind in zip(ax, ('none', 'random')):
            v = [table[name][c][kind]['rate'] for c in CASES]
            v = [np.nan if q is None else 100 * q for q in v]
            lo = [100 * table[name][c][kind]['wilson95'][0] if table[name][c][kind]['n'] else np.nan for c in CASES]
            hi = [100 * table[name][c][kind]['wilson95'][1] if table[name][c][kind]['n'] else np.nan for c in CASES]
            err = np.array([np.array(v) - np.array(lo), np.array(hi) - np.array(v)])
            a.bar(x + (i - (len(ARMS) - 1) / 2) * w, v, w * .92, color=col, label=name, yerr=err if kind == 'random' else None, capsize=3)
    ax[0].set_title('无扰动（16 环境）', fontsize=10); ax[1].set_title('随机扰动（256 次，误差线 = 95% 区间）', fontsize=10)
    for a in ax:
        a.set_xticks(x, [LABEL[c] for c in CASES]); a.set_ylim(0, 105); a.set_ylabel('开环成功率 %'); a.grid(axis='y', alpha=.25)
        a.spines[['top', 'right']].set_visible(False)
    ax[1].legend(frameon=False, fontsize=8, loc='upper right')
    fig.suptitle('B0 开环回放：GT 名义 vs RGB 名义（同一物理、同一扰动、同一判据）', x=.01, ha='left', fontsize=11)
    fig.tight_layout(); fig.savefig(OUT / 'b0_gt_vs_rgb.png')
    print('\n'.join(md))


if __name__ == '__main__':
    main()
