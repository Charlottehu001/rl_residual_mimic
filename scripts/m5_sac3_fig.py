"""RQ1 headline under the seeded protocol: SAC-3 (single-object residual, RGB can) vs base B1-se2, can s0-3, paired."""
import json, collections
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
for f in font_manager.findSystemFonts():
    if 'NotoSansCJK' in f: font_manager.fontManager.addfont(f)
plt.rcParams['font.family'] = ['Noto Sans CJK JP']
INK, INK2, GRID, SURF, BASE, RES = '#0b0b0b', '#52514e', '#e4e3df', '#fcfcfb', '#b4b2a9', '#2a78d6'
L = lambda a, s: json.load(open(f'artifacts/m2/eval_m5/{a}_det0_can_soup__fh_s{s}/per_env.json'))
B = {s: L('basese2', s) for s in range(4)}; R = {s: L('sac3se2', s) for s in range(4)}
fig, (a1, a2) = plt.subplots(1, 2, figsize=(12.5, 4.4), facecolor=SURF, gridspec_kw=dict(width_ratios=[1, 1.25]))
for a in (a1, a2):
    a.set_facecolor(SURF); [a.spines[k].set_visible(False) for k in ('top', 'right')]
    a.spines['left'].set_color(GRID); a.spines['bottom'].set_color(GRID); a.tick_params(colors=INK2, labelsize=9); a.set_axisbelow(True)
x = np.arange(4); w = 0.36
bs = [sum(e['success'] for e in B[s]) for s in range(4)]; rs = [sum(e['success'] for e in R[s]) for s in range(4)]
a1.bar(x - w / 2 - .01, bs, w, color=BASE, label='底座 B1-se2（无残差）'); a1.bar(x + w / 2 + .01, rs, w, color=RES, label='底座 + 残差 SAC-3')
for i in range(4):
    a1.text(x[i] - w / 2, bs[i] + 1, bs[i], ha='center', fontsize=9, color=INK2); a1.text(x[i] + w / 2, rs[i] + 1, rs[i], ha='center', fontsize=9, color=INK)
a1.set_xticks(x, [f'种子 {s}' for s in range(4)]); a1.set_ylim(0, 82); a1.set_ylabel('严格成功回合（每种子 64）', color=INK2, fontsize=9)
a1.grid(axis='y', color=GRID); a1.legend(frameon=False, fontsize=9, labelcolor=INK2, loc='upper left', ncol=2)
a1.set_title(f'can：{sum(rs)}/256 vs {sum(bs)}/256（赢 43 / 输 4，p=2.8e-9）', loc='left', fontsize=11, color=INK)
def fc(D):
    c = collections.Counter()
    for s in D:
        for e in D[s]:
            if not e['success']:
                for k, v in e.items():
                    if k.startswith('check_') and not v: c[k[6:]] += 1
    return c
cb, cr = fc(B), fc(R)
NAMES = {'lift': '抬起', 'hold': '保持', 'carry_two_finger_95': '搬运双指接触', 'placed_within_30mm': '放置 30mm 内',
         'withdraw_no_finger_contact': '撤离不碰物体', 'withdraw_object_still': '撤离物体不动', 'withdraw_axis_still': '撤离物体不倒'}
ks = [k for k in NAMES if cb[k] or cr[k]]
y = np.arange(len(ks))[::-1]
a2.barh(y + .2, [cb[k] for k in ks], .38, color=BASE, label='底座'); a2.barh(y - .2, [cr[k] for k in ks], .38, color=RES, label='+ 残差')
for yi, k in zip(y, ks):
    a2.text(cb[k] + 1, yi + .2, cb[k], va='center', fontsize=8, color=INK2); a2.text(cr[k] + 1, yi - .2, cr[k], va='center', fontsize=8, color=INK)
a2.set_yticks(y, [NAMES[k] for k in ks]); a2.grid(axis='x', color=GRID); a2.set_xlabel('该检查未通过的回合数（256 回合）', color=INK2, fontsize=9)
a2.set_title('失败出在哪一步：残差把"抬不起来"减少了一半以上', loc='left', fontsize=11, color=INK); a2.legend(frameon=False, fontsize=9, labelcolor=INK2)
fig.tight_layout(); fig.savefig('artifacts/m2/figs/sac3_verified.png', dpi=130, facecolor=SURF); print('saved')
