"""Training curves of an rl/m2 SAC run (skrl tensorboard tags) -> PNG.  usage: python rl/m2/plot_sac.py out.png run"""
import sys, glob
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as _fm
for _f in glob.glob('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'):
    _fm.fontManager.addfont(_f)
plt.rcParams['font.family'] = ['Noto Sans CJK JP', 'DejaVu Sans']
from tensorboard.backend.event_processing import event_accumulator
out, run = sys.argv[1], sys.argv[2]
tags = [('/success/episode_rate', '训练中成功率（随机扰动，含探索噪声）'), ('/check/withdraw_no_finger_contact', '撤离无指接触 通过率'),
        ('/residual/pos_mean_abs', '位置残差幅值 |a|（0–1）'), ('Loss / BC term', '执行者"回到底座"项 ‖μ‖²'),
        ('Q-network / Q (policy, mean)', 'Q(s, μ(s)) 均值'), ('Loss / Critic loss', '评论家损失')]
ea = event_accumulator.EventAccumulator(sorted(glob.glob(f'artifacts/m2/runs/{run}/events*'))[-1]); ea.Reload()
fig, axes = plt.subplots(2, 3, figsize=(14, 7))
for ax, (t, title) in zip(axes.flat, tags):
    if t in ea.Tags()['scalars']:
        s = ea.Scalars(t); ax.plot([x.step for x in s], [x.value for x in s], lw=1.2)
    ax.set_title(title, fontsize=10); ax.set_xlabel('训练时步（每步 256 环境各走一步）'); ax.grid(alpha=.3)
    ax.axvline(700, color='gray', ls='--', lw=0.8)
fig.suptitle(f'{run}: 虚线 = 首次参数更新（之前为零残差回放预热）', fontsize=10)
fig.tight_layout(); fig.savefig(out, dpi=110); print('wrote', out)
