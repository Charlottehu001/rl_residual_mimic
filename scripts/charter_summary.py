"""Tables for the charter batch (rl/m2/charter_batch.sh): strict success over s0-3 x 64 random perturbations, paired exact McNemar
of each arm vs B1-se2 on the same episodes, and the per-check failure counts. Prints markdown; writes charter_v1/fig_rq1.png."""
import collections
import json
from math import comb
from pathlib import Path

E = Path('artifacts/m2/charter_v1')
OBJ = {'can_soup': '汤罐 can', 'bottle_bbq': 'BBQ 瓶', 'carton_milk': '牛奶盒'}


def load(arm, arm_case):
    rows = []
    for s in range(4):
        p = E / f'{arm}_{arm_case}_s{s}' / 'per_env.json'
        if not p.exists():
            return None
        rows += json.loads(p.read_text())
    return rows


def mcnemar(r, b):
    w = sum(x['success'] and not y['success'] for x, y in zip(r, b)); l = sum(y['success'] and not x['success'] for x, y in zip(r, b))
    n = w + l
    return w, l, (min(1, 2 * sum(comb(n, i) for i in range(min(w, l) + 1)) / 2 ** n) if n else 1.0)


def cell(r, b):
    if r is None:
        return '—'
    s = sum(x['success'] for x in r)
    if b is None or r is b:
        return f'{s}/{len(r)} ({100 * s / len(r):.0f}%)'
    w, l, p = mcnemar(r, b)
    return f'{s}/{len(r)} ({100 * s / len(r):.0f}%) · {w}/{l}, p={p:.2g}'


res = {}
for arm_tag, suffix in (('rgb', '__fh'), ('gt', '')):
    print(f'\n### {"RGB 名义（两条感知线）" if arm_tag == "rgb" else "GT 名义（理想感知对照组）"}\n')
    print('| 物体 | B0 开环 | B1-se2 刚性重定向 | B1-se2 + 残差（vs B1：赢/输，p） |\n|---|---|---|---|')
    for o, name in OBJ.items():
        c = o + suffix
        b0, b1, rr = load(f'B0_{arm_tag}', c), load(f'B1_{arm_tag}', c), load(f'RES_{arm_tag}', c)
        res[(arm_tag, o)] = (b0, b1, rr)
        print(f'| {name} | {cell(b0, None)} | {cell(b1, None)} | {cell(rr, b1)} |')
print('\n### 章程 M5 消融（汤罐，RGB 名义）\n')
print('| 变体 | 成功（vs B1：赢/输，p） |\n|---|---|')
b1 = load('B1_rgb', 'can_soup__fh')
for arm, name in (('RES_rgb', '残差（主方案：无 mimic 项，有幅度惩罚）'), ('RESmimic_rgb', '+ mimic 奖励'), ('RESnoact_rgb', '去掉幅度惩罚')):
    print(f'| {name} | {cell(load(arm, "can_soup__fh"), b1)} |')
print('\n### 失败出在哪项检查（RGB 名义，256 回合中未通过的回合数）\n')
for o, name in OBJ.items():
    b0, b1, rr = res[('rgb', o)]
    for tag, rows in (('B1', b1), ('B1+残差', rr)):
        if rows:
            c = collections.Counter(k[6:] for x in rows if not x['success'] for k, v in x.items() if k.startswith('check_') and not v)
            print(f'- {name} {tag}: ' + ', '.join(f'{k} {v}' for k, v in c.most_common(5)))

try:
    import matplotlib; matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    import numpy as np
    for f in font_manager.findSystemFonts():
        if 'NotoSansCJK' in f:
            font_manager.fontManager.addfont(f)
    plt.rcParams['font.family'] = ['Noto Sans CJK JP']
    SURF, GRID, INK2 = '#fcfcfb', '#e4e3df', '#52514e'
    COLS = {'B0 开环': '#d9d7cf', 'B1-se2': '#b4b2a9', 'B1-se2 + 残差': '#2a78d6'}
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.2), facecolor=SURF, sharey=True)
    for ax, arm_tag, title in zip(axes, ('rgb', 'gt'), ('RGB 名义（主线）', 'GT 名义（理想感知对照）')):
        ax.set_facecolor(SURF); [ax.spines[k].set_visible(False) for k in ('top', 'right')]; ax.grid(axis='y', color=GRID); ax.set_axisbelow(True)
        x = np.arange(len(OBJ)); w = 0.26
        for j, (lab, col) in enumerate(COLS.items()):
            vals = [(lambda r: 100 * sum(e['success'] for e in r) / len(r) if r else 0)(res[(arm_tag, o)][j]) for o in OBJ]
            ax.bar(x + (j - 1) * (w + .02), vals, w, color=col, label=lab)
            for xi, v in zip(x, vals):
                ax.text(xi + (j - 1) * (w + .02), v + 1, f'{v:.0f}', ha='center', fontsize=8, color=INK2)
        ax.set_xticks(x, list(OBJ.values())); ax.set_title(title, loc='left', fontsize=11); ax.set_ylim(0, 105)
    axes[0].set_ylabel('严格成功率 %（4 种子 × 64 随机扰动）', color=INK2, fontsize=9); axes[0].legend(frameon=False, fontsize=9, ncol=3, loc='upper left')
    fig.tight_layout(); fig.savefig(E / 'fig_rq1.png', dpi=130, facecolor=SURF); print(f'\n图：{E / "fig_rq1.png"}')
except Exception as e:  # the tables above are the deliverable; a plotting failure must not hide them
    print('plot failed:', e)
