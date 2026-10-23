"""Per-step residual (dz and width, mm) of every env in an actions.npz dump, coloured by size_scale, phase bands from the nominal.
usage: python rl/m2/plot_action_dump.py RUN_DIR OUT.png"""
import json, sys
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
for f in __import__('glob').glob('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'):
    fm.fontManager.addfont(f)
plt.rcParams['font.family'] = ['Noto Sans CJK JP', 'DejaVu Sans']
run, out = Path(sys.argv[1]), sys.argv[2]
d = np.load(run / 'actions.npz'); act, ph, names = d['act'], d['phase'], list(d['phases']); per = json.load(open(run / 'per_env.json'))
steps, n = act.shape[:2]; t = np.arange(steps) * 20 * 0.0025   # policy step = 20 physics steps of 2.5 ms
fig, axes = plt.subplots(2, 1, figsize=(13, 7), sharex=True)
cmap = plt.get_cmap('viridis'); ss = np.array([p['size_scale'] for p in per]); norm = plt.Normalize(ss.min(), ss.max())
for e in range(n):
    lw = 2.2 if not per[e]['check_lift'] else 1.0
    axes[0].plot(t, 20 * act[:, e, 2], color=cmap(norm(ss[e])), lw=lw, alpha=0.9)
    axes[1].plot(t, 10 * act[:, e, 6], color=cmap(norm(ss[e])), lw=lw, alpha=0.9)
for ax, lab in zip(axes, ['竖直位置残差 dz（mm，负 = 压低）', '夹宽残差（mm）']):
    ax.set_ylabel(lab); ax.axhline(0, color='k', lw=0.5); ax.grid(alpha=0.3)
    pe = ph[:, 0]
    for i, name in enumerate(names):
        k = np.where(pe == i)[0]
        if len(k):
            ax.axvspan(t[k[0]], t[k[-1]], color='grey', alpha=0.08 if i % 2 else 0.0)
            if ax is axes[0]: ax.text(t[k[0]], ax.get_ylim()[1] if False else 0.9, name, rotation=90, fontsize=7, va='bottom')
axes[1].set_xlabel('时间 (s)，相位带按环境 0 的名义；粗线 = 该环境抬起失败')
sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm); sm.set_array([]); fig.colorbar(sm, ax=axes, label='物体尺寸缩放 size_scale', pad=0.01)
fig.suptitle(f'{run.name}: 残差逐步命令（16 环境，种子 0）')
fig.savefig(out, dpi=110, bbox_inches='tight'); print(out)
# per-env minimum dz during descend+close
ci = [names.index('descend'), names.index('close')]
print('per env: size_scale, lift, min dz over descend+close (mm), mean dz close (mm)')
for e in range(n):
    m = np.isin(ph[:, e], ci); print(f'  {ss[e]:.3f} lift={int(per[e]["check_lift"])} min_dz {20 * act[m, e, 2].min():+6.2f}  mean_close {20 * act[ph[:, e] == ci[1], e, 2].mean():+6.2f}')
