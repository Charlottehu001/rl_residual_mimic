"""Teaching figure: nominal TCP xyz + gripper width vs time, phases shaded.

usage: python -m rl.m1.plot_nominal D01 [D03 ...]
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager

for f in ['Noto Sans CJK SC', 'Noto Sans CJK JP', 'WenQuanYi Zen Hei', 'SimHei']:
    if any(f == x.name for x in font_manager.fontManager.ttflist):
        plt.rcParams['font.sans-serif'] = [f]
        break
plt.rcParams['axes.unicode_minus'] = False

ZH = dict(settle='落稳', approach_above='到上方', approach_converge_0='到位确认', descend='下降', close='闭合',
          lift='抬起', hold='保持', transport='搬运', lower_place='放下', release='松开',
          after_release='松开后', withdraw='撤离', observe_clear='观察')
INK, MUTED, LINE = '#0b0b0b', '#52514e', '#2a78d6'


def main(case_id):
    d = Path('artifacts/m1_b0/nominal') / case_id
    n = np.load(d / 'nominal.npz')
    meta = json.loads((d / 'meta.json').read_text())
    t = n['time_s']
    cmd = n['tcp_command_base']
    series = [('夹爪中心 x（米）', cmd[:, 0]), ('夹爪中心 y（米）', cmd[:, 1]),
              ('夹爪中心 z 高度（米）', cmd[:, 2]), ('夹爪张开宽度指令（毫米）', n['gripper_width_m'] * 1000)]
    fig, axes = plt.subplots(4, 1, figsize=(13, 9), sharex=True, facecolor='#fcfcfb')
    pid = n['phase_id']
    edges = np.r_[0, np.flatnonzero(np.diff(pid)) + 1, len(pid)]
    for ax, (label, y) in zip(axes, series):
        ax.set_facecolor('#fcfcfb')
        for k in range(len(edges) - 1):
            if k % 2:
                ax.axvspan(t[edges[k]], t[edges[k + 1] - 1], color='#000000', alpha=0.05, lw=0)
        ax.plot(t, y, color=LINE, lw=2)
        ax.set_ylabel(label, color=INK, fontsize=10, rotation=0, ha='right', va='center')
        ax.grid(axis='y', color='#e4e3df', lw=0.8)
        for s in ['top', 'right']:
            ax.spines[s].set_visible(False)
        ax.tick_params(colors=MUTED, labelsize=9)
    for k in range(len(edges) - 1):
        ph = meta['phases'][pid[edges[k]]]
        axes[0].text((t[edges[k]] + t[edges[k + 1] - 1]) / 2, 1.04, ZH.get(ph, ph), transform=axes[0].get_xaxis_transform(),
                     ha='center', fontsize=9, color=INK)
    axes[-1].set_xlabel('时间（秒）', color=INK)
    fig.suptitle(f'{case_id} 名义动作（由 RGB 感知链生成，开环回放用；共 {len(t)} 个物理步，每步 {meta["physics_dt"]*1000:.1f} ms）',
                 color=INK, fontsize=12, y=0.995)
    fig.tight_layout(rect=(0.03, 0, 1, 0.965))
    fig.savefig(d / 'nominal.png', dpi=110)
    print('saved', d / 'nominal.png')


if __name__ == '__main__':
    for c in sys.argv[1:]:
        main(c)
