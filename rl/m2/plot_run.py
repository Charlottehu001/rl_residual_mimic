"""Training curves of one or more rl/m2 runs -> PNG.  usage: python artifacts/m2/plot_run.py out.png run1 [run2 ...]"""
import sys, glob
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as _fm
for _f in glob.glob('/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc') + glob.glob('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'):
    _fm.fontManager.addfont(_f)
plt.rcParams['font.family'] = ['Noto Sans CJK JP', 'DejaVu Sans']
from tensorboard.backend.event_processing import event_accumulator
out, runs = sys.argv[1], sys.argv[2:]
tags = [('/success/episode_rate', '训练中成功率（随机扰动）'), ('/metric/err_at_close_mm', '闭合时刻到达误差 mm'),
        ('/rew/wd_contact', '撤离蹭物惩罚（批均值）'), ('/residual/pos_mean_abs', '位置残差幅值 |a|（0–1）'),
        ('Loss/value_function', '价值损失'), ('Train/mean_reward', '回合回报')]
fig, axes = plt.subplots(2, 3, figsize=(14, 7))
for run in runs:
    ev = sorted(glob.glob(f'artifacts/m2/runs/{run}/events*'))
    if not ev: continue
    ea = event_accumulator.EventAccumulator(ev[-1]); ea.Reload()
    for ax, (t, title) in zip(axes.flat, tags):
        if t in ea.Tags()['scalars']:
            s = ea.Scalars(t); ax.plot([x.step for x in s], [x.value for x in s], label=run, lw=1.2)
        ax.set_title(title, fontsize=10); ax.set_xlabel('迭代'); ax.grid(alpha=.3)
axes.flat[0].legend(fontsize=8)
fig.tight_layout(); fig.savefig(out, dpi=110); print('wrote', out)
