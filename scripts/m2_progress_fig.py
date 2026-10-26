"""Progress figure for the many-object residual runs: training success curves + paired held-out ranch result vs the B1-se2r base.
usage: python scripts/m2_progress_fig.py OUT.png [run=label ...]   (reads tensorboard + eval_m4 per_env.json)"""
import glob, json, sys
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
for f in font_manager.findSystemFonts():
    if 'NotoSerifCJK' in f or 'NotoSansCJK' in f:
        font_manager.fontManager.addfont(f)
plt.rcParams['font.family'] = [n for n in ('Noto Sans CJK JP', 'Noto Serif CJK JP') if n in {x.name for x in font_manager.fontManager.ttflist}][:1] or ['DejaVu Sans']
INK, INK2, GRID, SURF = '#0b0b0b', '#52514e', '#e4e3df', '#fcfcfb'
COL = ['#2a78d6', '#eb6834', '#1baf7a', '#eda100']
TRAIN = [('goid_sac10_geom', 'SAC-10  α=2.5（拉力强）'), ('goid_sac11_bc10', 'SAC-11  α=10（拉力弱）'), ('goid_sac11_bc0', 'SAC-11  α=0（不拉）')]
RANCH = [('base', '底座 B1-se2r'), ('sac8', 'SAC-8'), ('sac8b', 'SAC-8b'), ('sac10', 'SAC-10'), ('sac11_bc10', 'SAC-11 α=10'), ('sac11_bc0', 'SAC-11 α=0')]


def curve(run):
    f = sorted(glob.glob(f'artifacts/m2/runs/{run}/**/events*', recursive=True))
    if not f:
        return None
    e = EventAccumulator(f[-1], size_guidance={'scalars': 0}); e.Reload()
    t = [k for k in e.Tags()['scalars'] if 'episode_rate' in k]
    v = np.array([s.value for s in e.Scalars(t[0])]) if t else np.array([])
    if len(v) < 60:
        return None
    k = 50
    return np.arange(k - 1, len(v)) * 10, np.convolve(v, np.ones(k) / k, 'valid')


def ranch(tag):
    p = ('artifacts/m3_rgb/runs_rgb_v14/bottle_ranch__fh_B1se2r_random_s{s}/per_env.json' if tag == 'base'
         else f'artifacts/m2/eval_m4/{tag}_bottle_ranch__fh_random_s{{s}}/per_env.json')
    try:
        return sum(([e['success'] for e in json.load(open(p.format(s=s)))] for s in range(4)), [])
    except FileNotFoundError:
        return None


def mcnemar(r, b):
    from math import comb
    w = sum(x and not y for x, y in zip(r, b)); l = sum(y and not x for x, y in zip(r, b)); n = w + l
    return w, l, (min(1, 2 * sum(comb(n, i) for i in range(min(w, l) + 1)) / 2 ** n) if n else 1)


fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 4.8), facecolor=SURF, gridspec_kw=dict(width_ratios=[1.15, 1]))
for a in (a1, a2):
    a.set_facecolor(SURF); [a.spines[s].set_visible(False) for s in ('top', 'right')]
    a.spines['left'].set_color(GRID); a.spines['bottom'].set_color(GRID); a.tick_params(colors=INK2, labelsize=9)
    a.grid(axis='y', color=GRID, lw=0.8); a.set_axisbelow(True)
for i, (run, lab) in enumerate(TRAIN):
    c = curve(run)
    if c is None:
        continue
    a1.plot(*c, color=COL[i], lw=2, label=lab)
    a1.annotate(f'{c[1][-1]:.2f}', (c[0][-1], c[1][-1]), xytext=(4, 0), textcoords='offset points', color=INK2, fontsize=9, va='center')
a1.set_title('训练成功率（30 个训练物体，50 回合滑动平均）', color=INK, fontsize=11, loc='left')
a1.set_xlabel('训练步数', color=INK2, fontsize=9); a1.set_ylim(0, 0.6); a1.legend(frameon=False, fontsize=9, labelcolor=INK2, loc='lower right')
base = ranch('base')
labs, vals, notes = [], [], []
for tag, lab in RANCH:
    r = ranch(tag)
    if r is None:
        continue
    labs.append(lab); vals.append(sum(r))
    notes.append('' if tag == 'base' else '赢{} 输{}  p={:.2f}'.format(*mcnemar(r, base)))
y = np.arange(len(labs))[::-1]
a2.barh(y, vals, height=0.6, color=['#b4b2a9'] + [COL[0]] * (len(vals) - 1), edgecolor=SURF, linewidth=2)
for yi, v, n in zip(y, vals, notes):
    a2.text(v + 2, yi, f'{v}/256  {n}', va='center', color=INK, fontsize=9)
a2.axvline(vals[0], color=INK2, lw=1, ls='--')
a2.set_yticks(y, labs); a2.set_xlim(150, 280); a2.grid(axis='y', visible=False); a2.grid(axis='x', color=GRID, lw=0.8)
a2.set_title('未见物体 ranch：严格成功回合数（4 种子×64，同一扰动配对）', color=INK, fontsize=11, loc='left')
a2.set_xlabel('成功回合数（虚线 = 底座）', color=INK2, fontsize=9)
fig.tight_layout(); fig.savefig(sys.argv[1], dpi=130, facecolor=SURF)
print('saved', sys.argv[1])
