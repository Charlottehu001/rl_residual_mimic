"""Teaching figures for the M3 B0 results (what '16 envs', 'random perturbation' and 'GT-size diagnostic' mean).

  perturb_<case>.png      the 256 sampled perturbations of the random B0 runs, coloured by strict success,
                          plus the first frame of random_s0 grid16.mp4 (16 envs, each with its own object offset)
  withdraw_bbq.png        BBQ none16 env0: contact force object<->gripper parts over time, and withdraw-phase frames
  mesh_scale.png          planning meshes: RGB (hand-ruler scale) / RGB with GT-size scale (diagnostic) / HOT3D CAD
usage (tools/hand_mesh_env python): python scripts/m3_explain_figs.py   -> artifacts/m3_rgb/report/explain/
"""
import glob
import json
import subprocess
import tempfile
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import trimesh
from matplotlib import font_manager as fm
from PIL import Image

FONT = glob.glob('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')[0]
fm.fontManager.addfont(FONT); plt.rcParams['font.family'] = fm.FontProperties(fname=FONT).get_name()
FF = '/home/jiajia/miniconda3/envs/isaaclab/lib/python3.11/site-packages/imageio_ffmpeg/binaries/ffmpeg-linux-x86_64-v7.0.2'
R = Path('artifacts/m3_rgb'); OUT = R / 'report/explain'
CAD = Path('artifacts/object_selection_v1/hot3d_models/object_models')
OID = dict(can_soup=10, bottle_bbq=14, carton_milk=17)
LABEL = dict(can_soup='罐头 10', carton_milk='牛奶盒 17', bottle_bbq='BBQ 瓶 14')
MESH_RGB = dict(can_soup=R / 'can_soup/track_v2d', bottle_bbq=R / 'bottle_bbq/track_v2d',
                carton_milk=Path('artifacts/sam3d_v1/track_v2d/carton_milk_2075_016'))
GROUPS = [('左指垫', [0]), ('右指垫', [1]), ('左侧连杆', [3, 4, 5]), ('右侧连杆', [6, 7, 8]), ('夹爪底座', [9])]


def frame(video, t):
    p = Path(tempfile.mkdtemp()) / 'f.png'
    subprocess.run([FF, '-loglevel', 'error', '-y', '-ss', f'{t:.2f}', '-i', str(video), '-frames:v', '1', str(p)], check=True)
    return Image.open(p).convert('RGB')


def perturb(case):
    rows = sum((json.load(open(R / 'runs_rgb' / f'{case}_random_s{s}/per_env.json')) for s in range(4)), [])
    ok = np.array([r['success'] for r in rows]); dx = np.array([r['dx'] for r in rows]) * 1000; dy = np.array([r['dy'] for r in rows]) * 1000
    fig = plt.figure(figsize=(15, 4.6), dpi=120)
    a = fig.add_subplot(1, 4, 1)
    a.add_patch(plt.Circle((0, 0), 50, fill=False, ls='--', color='grey'))
    a.scatter(dx[~ok], dy[~ok], s=14, c='#c9c9c9', label=f'失败 {(~ok).sum()}')
    a.scatter(dx[ok], dy[ok], s=22, c='#eb6834', label=f'严格成功 {ok.sum()}')
    a.set_aspect('equal'); a.set_xlim(-58, 58); a.set_ylim(-58, 58); a.set_xlabel('初始 X 偏移 mm'); a.set_ylabel('初始 Y 偏移 mm')
    a.set_title('① 初始位置偏移（半径 5 cm 圆内均匀）', fontsize=9); a.legend(fontsize=7, loc='lower right')
    for i, (k, lab, lo, hi, lg) in enumerate([('yaw_deg', '② 初始朝向 yaw（±30°）', -30, 30, False),
                                               ('mass_scale', '③ 质量倍数（0.5–2，对数均匀）', .5, 2, True)]):
        a = fig.add_subplot(1, 4, 2 + i); v = np.array([r[k] for r in rows])
        bins = np.geomspace(lo, hi, 9) if lg else np.linspace(lo, hi, 9)
        a.hist([v[ok], v[~ok]], bins=bins, stacked=True, color=['#eb6834', '#c9c9c9'])
        if lg:
            a.set_xscale('log'); a.set_xticks([.5, 1, 2], ['0.5', '1', '2'])
        a.set_title(lab, fontsize=9); a.set_ylabel('次数')
    r = np.hypot(dx, dy); edges = [0, 10, 20, 30, 40, 50]
    a = fig.add_subplot(1, 4, 4)
    rate = [100 * ok[(r >= lo) & (r < hi)].mean() for lo, hi in zip(edges[:-1], edges[1:])]
    cnt = [((r >= lo) & (r < hi)).sum() for lo, hi in zip(edges[:-1], edges[1:])]
    a.bar(range(5), rate, color='#eb6834')
    for i, (q, c) in enumerate(zip(rate, cnt)):
        a.text(i, q + 1, f'{q:.0f}%\nn={c}', ha='center', fontsize=7)
    a.set_xticks(range(5), ['0–1', '1–2', '2–3', '3–4', '4–5']); a.set_xlabel('初始偏移距离 cm'); a.set_ylabel('严格成功率 %')
    a.set_ylim(0, max(rate) + 18); a.set_title('④ 成功率随偏移距离', fontsize=9)
    fig.suptitle(f'{LABEL[case]}：RGB 名义的随机扰动 = 4 个随机种子 × 64 个并行环境 = 256 次（灰 = 失败，橙 = 严格成功）', x=.01, ha='left', fontsize=11)
    fig.tight_layout(); fig.savefig(OUT / f'perturb_{case}.png'); plt.close(fig)
    frame(R / 'runs_rgb' / f'{case}_random_s0/grid16.mp4', 0.5).save(OUT / f'perturb_{case}_grid_t0.jpg', quality=88)


def withdraw():
    run = R / 'runs_rgb/bottle_bbq_none16'; nom = R / 'nominal_rgb/bottle_bbq'
    meta = json.load(open(nom / 'meta.json')); ph = meta['phases']; dt = meta['physics_dt']
    d = np.load(run / 'trace_env0.npz'); t = d['step'] * dt; f = d['finger_force']; p = d['phase']
    env = json.load(open(run / 'per_env.json'))
    fig, ax = plt.subplots(figsize=(13, 4.2), dpi=120)
    shade = {'close': '闭合', 'lift': '抬起', 'hold': '保持', 'transport': '搬运', 'lower_place': '放下', 'release': '松开', 'withdraw': '撤离', 'observe_clear': '观察'}
    for i, n in enumerate(ph):
        s = t[p == i]
        if len(s) and n in shade:
            ax.axvspan(s[0], s[-1], color='#f2e6ff' if n in ('withdraw', 'observe_clear') else '#f3f3f3', zorder=0)
            ax.text((s[0] + s[-1]) / 2, 70, shade[n], ha='center', fontsize=8)
    for (lab, idx), col in zip(GROUPS, ['#2a78d6', '#1baf7a', '#8a5cd1', '#eb6834', '#555555']):
        ax.plot(t, f[:, idx].sum(1), color=col, lw=1.4, label=lab)
    ax.axhline(0.05, color='red', lw=.8, ls=':'); ax.text(t[-1], 0.6, '门槛 0.05 N', color='red', ha='right', fontsize=8)
    ax.set_yscale('symlog', linthresh=0.1); ax.set_ylim(0, 90); ax.set_xlabel('仿真时间 s'); ax.set_ylabel('物体与夹爪各部件接触力 N')
    ax.legend(fontsize=8, ncol=5, loc='upper left')
    fmax = max(e['withdraw_finger_force_max_N'] for e in env); fmin = min(e['withdraw_finger_force_max_N'] for e in env)
    ax.set_title(f'BBQ 瓶 RGB 名义、无扰动环境 0：撤离阶段（紫底）最大接触力 {fmin:.1f}–{fmax:.1f} N（16 个环境，逐物理步），'
                 f'曲线是每 0.05 s 采样一次', fontsize=10)
    fig.tight_layout(); fig.savefig(OUT / 'withdraw_bbq.png'); plt.close(fig)
    ts = [float(t[p == ph.index('release')][-1]), float(t[p == ph.index('withdraw')][len(t[p == ph.index('withdraw')]) // 3]),
          float(t[p == ph.index('withdraw')][-1])]
    tiles = []
    for x in ts:
        im = frame(run / 'grid16.mp4', x); w, h = im.size
        tiles.append(im.crop((0, 0, w // 4, h // 4)).resize((480, 360)))
    strip = Image.new('RGB', (480 * 3, 360))
    for i, im in enumerate(tiles):
        strip.paste(im, (480 * i, 0))
    strip.save(OUT / 'withdraw_bbq_frames.jpg', quality=90)


def mesh_scale():
    cases = ['bottle_bbq', 'carton_milk']
    fig, axs = plt.subplots(1, 6, figsize=(15, 5.2), dpi=120, sharey=True)
    for ci, c in enumerate(cases):
        V = np.load(MESH_RGB[c] / 'object_mesh_metric.npz')['vertices'] * 1000
        k = json.load(open(R / c / 'oracle_scale.json')); s = k['scale_factor_oracle_gt'] / k['scale_factor_k_handpix_v2']
        cad = trimesh.load(CAD / f'obj_{OID[c]:06d}.glb', force='mesh').vertices * 1000
        for j, (lab, P, col) in enumerate([('RGB 网格\n（手尺定尺度）', V, '#eb6834'), ('RGB 网格 × GT 尺寸\n（诊断）', V * s, '#1baf7a'),
                                           ('HOT3D CAD\n（仿真里的真物体）', cad, '#2a78d6')]):
            P = P - P.mean(0); w, vecs = np.linalg.eigh(np.cov(P[::7].T)); Q = P @ vecs[:, ::-1]   # longest axis first
            Q = Q - (Q.max(0) + Q.min(0)) / 2
            Q = Q[np.random.default_rng(0).choice(len(Q), min(len(Q), 6000), replace=False)]
            a = axs[3 * ci + j]; a.scatter(Q[:, 1], Q[:, 0], s=.4, c=col)
            ext = Q.max(0) - Q.min(0)
            a.set_title(f'{LABEL[c]}\n{lab}\n高 {ext[0]:.0f} · 宽 {ext[1]:.0f} · 厚 {ext[2]:.0f} mm', fontsize=8.5)
            a.set_aspect('equal'); a.set_xlim(-60, 60); a.set_ylim(-102, 102); a.grid(alpha=.2)
    axs[0].set_ylabel('mm（主轴对齐，最长轴竖直；上下朝向不定）')
    fig.suptitle('规划用的物体网格：RGB 尺度 vs GT 尺寸诊断（只改整体大小、不改形状） vs 真实 CAD', x=.01, ha='left', fontsize=11)
    fig.tight_layout(); fig.savefig(OUT / 'mesh_scale.png'); plt.close(fig)


if __name__ == '__main__':
    OUT.mkdir(parents=True, exist_ok=True)
    for c in ('bottle_bbq', 'can_soup'):
        perturb(c)
    withdraw(); mesh_scale(); print(OUT)
