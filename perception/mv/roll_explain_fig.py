"""Annotated figure for the step "roll about the long axis from the hand" (perception/mv/roll_from_hand.py).
Ground truth is drawn ONLY as the dashed reference / in the error curve (scoring), never used by the method.
usage: PYTHONPATH=tools/hand_tracking_toolkit:. ~/miniconda3/envs/isaaclab/bin/python perception/mv/roll_explain_fig.py bottle_bbq 232 244 256 268
"""
import json, sys, tarfile
import cv2, numpy as np, trimesh
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from rl.m1.gt_nominal import T_of, TAR
for f in font_manager.findSystemFonts():
    if any(k in f for k in ('NotoSansCJK', 'NotoSerifCJK', 'wqy', 'WenQuanYi', 'DroidSansFallback')):
        font_manager.fontManager.addfont(f); plt.rcParams['font.family'] = font_manager.FontProperties(fname=f).get_name(); break
case = sys.argv[1]; fr = [int(x) for x in sys.argv[2:]]; D = f'artifacts/mv/{case}'
meta = json.load(open(f'artifacts/req_wp4/nominal_req_v5/{case}/meta.json')); oid = int(meta['clip_key'].split(':')[0])
A = np.load(f'{D}/track_fp_ml/poses.npz', allow_pickle=True); B = np.load(f'{D}/track_fp_mlh/poses.npz', allow_pickle=True); H = np.load(f'{D}/hands/hands.npz', allow_pickle=True)
rep = json.load(open(f'{D}/track_fp_mlh/report.json')); sa = json.load(open(f'{D}/track_fp_ml/score.json')); sb = json.load(open(f'{D}/track_fp_mlh/score.json'))
names = [str(n) for n in A['names']]; K = A['K']; Twc = A['T_world_from_cam']
Vm = np.asarray(trimesh.load(f'artifacts/object_selection_v1/hot3d_models/object_models/obj_{oid:06d}.glb', force='mesh').vertices)
c0 = Vm.mean(0); Cm = Vm - c0; ev = np.linalg.eigh(Cm.T @ Cm)[1]; ax_long, ax_side = ev[:, -1], ev[:, 0]
def gt_pose(n):
    with tarfile.open(TAR / f'clip-{int(n[:6]):06d}.tar') as tar:
        return T_of(json.load(tar.extractfile(n.split('_')[1] + '.objects.json'))[str(oid)][0]['T_world_from_object'])
def proj(Pw, i):
    T = np.linalg.inv(Twc[i]); p = Pw @ T[:3, :3].T + T[:3, 3]; q = p @ K.T; return q[:, :2] / q[:, 2:3]
def crop_box(i):
    c = proj((B['T_world_from_obj'][i] @ np.r_[c0, 1])[None, :3], i)[0]; return int(c[0]) - 110, int(c[1]) - 110
def draw(ax, i, Two, title, gt=None, hand=False):
    img = cv2.cvtColor(cv2.imread(f'{D}/stereo/{names[i]}_rgb.png'), cv2.COLOR_BGR2RGB); x0, y0 = crop_box(i)
    ax.imshow(img); ax.set_xlim(x0, x0 + 220); ax.set_ylim(y0 + 220, y0); ax.set_xticks([]); ax.set_yticks([]); ax.set_title(title, fontsize=9)
    if hand:
        j = list(H['frames']).index(i); q = H['vertices_cam_raw'][j] @ K.T; q = q[:, :2] / q[:, 2:3]; ax.scatter(q[:, 0], q[:, 1], s=1.5, c='#00d0ff', alpha=.6)
        return
    for T, ls, lw in ((Two, '-', 2.2), (gt, (0, (2, 2)), 1.6)):
        if T is None: continue
        o = T[:3, :3] @ c0 + T[:3, 3]; pl = proj(np.stack([o - .09 * T[:3, :3] @ ax_long, o + .09 * T[:3, :3] @ ax_long]), i); ps = proj(np.stack([o, o + .05 * T[:3, :3] @ ax_side]), i)
        ax.plot(pl[:, 0], pl[:, 1], color='yellow', ls=ls, lw=lw); ax.plot(ps[:, 0], ps[:, 1], color='red', ls=ls, lw=lw)
fig = plt.figure(figsize=(13, 12.5)); gs = fig.add_gridspec(4, len(fr), height_ratios=[1, 1, 1, .95], hspace=.28, wspace=.06)
for c, i in enumerate(fr):
    g = gt_pose(names[i])
    draw(fig.add_subplot(gs[0, c]), i, A['T_world_from_obj'][i], f'第 {i} 帧 ① 只用跟踪器\n朝向误差 {sa[i]["rot_deg"]:.0f}°', g)
    draw(fig.add_subplot(gs[1, c]), i, None, '② 提取的手网格（HaWoR，青色点）\n' + (f'相对基准帧，手转了 {rep["hand_turn_by_frame"][str(i)]:.0f}°' if str(i) in rep['hand_turn_by_frame'] else '（握住区间之外）'), hand=True)
    draw(fig.add_subplot(gs[2, c]), i, B['T_world_from_obj'][i], f'③ 长轴用跟踪器 + 自转用手\n朝向误差 {sb[i]["rot_deg"]:.0f}°', g)
ax = fig.add_subplot(gs[3, :]); x = np.arange(len(names)); lo = rep['demo_window'][0]
ax.plot(x[lo:], [s['rot_deg'] for s in sa[lo:]], color='#c0392b', label='只用跟踪器（FoundationPose + 立体深度 + 掩码）')
ax.plot(x[lo:], [s['rot_deg'] for s in sb[lo:]], color='#1e8449', label='加上“自转取自手的转动”')
ax.axvspan(rep['held'][0], rep['held'][1], color='#f1c40f', alpha=.2, label=f'自己判定的“物体被握住”区间（第 {rep["held"][0]}–{rep["held"][1]} 帧）')
ax.axvline(rep['anchor'], color='k', ls=':', lw=1); ax.text(rep['anchor'] - .5, 150, f'基准帧 {rep["anchor"]}\n（抓起前最后一个\n跟踪可靠的帧）', ha='right', fontsize=8)
ax.set_xlabel('帧号（30 帧 = 1 秒）'); ax.set_ylabel('物体朝向误差（度）\n与数据集真值比较，真值只用于打分'); ax.legend(fontsize=9, loc='center right'); ax.grid(alpha=.3)
fig.suptitle('烧烤酱瓶：握住时瓶身被手挡住，跟踪器看不出瓶子绕长轴的自转 → 自转改用手的转动量\n'
             '黄线 = 瓶子长轴，红线 = 瓶身侧向（用来看自转）；实线 = 我们的估计，虚线 = 数据集真值（事后，仅作对照）；使用了真实物体模型', fontsize=11)
fig.savefig(f'{D}/track_fp_mlh/explain_roll.png', dpi=110, bbox_inches='tight'); print(f'{D}/track_fp_mlh/explain_roll.png')
