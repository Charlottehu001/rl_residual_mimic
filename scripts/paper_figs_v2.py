"""Figures of the Forschungspraxis report (rewrite of 2026-12-13). Reads docs/paper/paper_numbers_v2.json (scripts/paper_tables.py)
and two recorded images; writes PDFs into the Overleaf clone. Run: python3 scripts/paper_tables.py && python3 scripts/paper_figs_v2.py"""
import json
from pathlib import Path
import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

OUT = Path.home() / 'repos/fp_paper_overleaf/img'
plt.rcParams.update({'font.family': 'serif', 'font.size': 8, 'axes.linewidth': 0.6, 'pdf.fonttype': 42})
R = json.load(open('docs/paper/paper_numbers_v2.json'))
CASES = ['carton_milk', 'carton_oj', 'can_parmesan', 'bottle_bbq', 'puzzle_toy']
NAMES = ['Milk\ncarton', 'Juice\ncarton', 'Parmesan\ncan', 'BBQ\nbottle', 'Puzzle\ntoy']
GREY, BLUE, ORANGE = '#9a9a9a', '#3b6fb6', '#e08a1e'


def bars(ax, arms, labels, colors, title):
    w = 0.8 / len(arms)
    for i, (arm, lab, col) in enumerate(zip(arms, labels, colors)):
        v = [R[c][arm]['pct'] for c in CASES]
        x = [j - 0.4 + w * (i + 0.5) for j in range(len(CASES))]
        ax.bar(x, v, w * 0.92, color=col, label=lab, linewidth=0)
        for xx, vv in zip(x, v):
            ax.text(xx, vv + 1.5, f'{vv:.0f}', ha='center', va='bottom', fontsize=6)
    ax.set_xticks(range(len(CASES))); ax.set_xticklabels(NAMES); ax.set_ylim(0, 112); ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel('Success rate (%)'); ax.set_title(title, fontsize=8, loc='left', pad=3)
    ax.spines[['top', 'right']].set_visible(False); ax.tick_params(length=2, width=0.6)
    ax.legend(frameon=False, fontsize=7, ncol=len(arms), loc='upper center', bbox_to_anchor=(0.5, 1.0), handlelength=1.2, columnspacing=1.0)


def fig_results():
    fig, ax = plt.subplots(2, 1, figsize=(3.45, 3.7))
    bars(ax[0], ['main_nominal', 'main_weak'], ['Nominal', 'Nominal + residual'], [BLUE, ORANGE], '(a) Random start pose')
    bars(ax[1], ['aug_fixed', 'aug_nominal', 'aug_weak'], ['Replay', 'Nominal', 'Nominal + residual'], [GREY, BLUE, ORANGE],
         '(b) Random start pose, goal and object size')
    for a in ax: a.set_ylim(0, 128)
    fig.tight_layout(pad=0.3, h_pad=0.8); fig.savefig(OUT / 'fig_results.pdf'); plt.close(fig)


def fig_overview():
    demo = cv2.cvtColor(cv2.imread('artifacts/mv/carton_milk/frames/000079.png'), cv2.COLOR_BGR2RGB)[430:700, 400:720]
    cap = cv2.VideoCapture('artifacts/req_ownraw/carton_milk_ownraw_seed1/grid16.mp4'); n = int(cap.get(7))
    cap.set(1, int(n * 0.38)); sim = cv2.cvtColor(cap.read()[1][0:240, 0:320], cv2.COLOR_BGR2RGB)
    fig = plt.figure(figsize=(7.16, 1.55))
    a0 = fig.add_axes([0.005, 0.12, 0.155, 0.74]); a0.imshow(demo); a0.set_title('Egocentric video', fontsize=7.5, pad=2)
    a2 = fig.add_axes([0.84, 0.12, 0.155, 0.74]); a2.imshow(sim); a2.set_title('Simulation', fontsize=7.5, pad=2)
    for a in (a0, a2): a.set_xticks([]); a.set_yticks([])
    ax = fig.add_axes([0.165, 0.0, 0.67, 1.0]); ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.axis('off')
    def box(x, y, w, h, text, fc):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.3,rounding_size=1.5', fc=fc, ec='#444444', lw=0.6))
        ax.text(x + w / 2, y + h / 2, text, ha='center', va='center', fontsize=7, linespacing=1.25)
    def arrow(x0, y0, x1, y1): ax.annotate('', xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle='-|>', lw=0.7, color='#333333', mutation_scale=7))
    box(3, 56, 27, 30, 'Object line\nstereo depth,\n6-D pose tracking', '#e4ecf7')
    box(3, 14, 27, 30, 'Hand line\nhand pose,\nthumb and index tips', '#e4ecf7')
    box(37, 30, 24, 40, 'Hand-to-gripper\nmapping\n$\\rightarrow$ nominal trajectory,\nreference trajectory', '#eeeeee')
    box(68, 30, 28, 40, 'Residual policy\n(PPO in simulation)\nbounded correction,\ntracks reference trajectory', '#fbe7cc')
    arrow(0, 71, 3, 71); arrow(0, 29, 3, 29); arrow(30.6, 71, 37, 58); arrow(30.6, 29, 37, 42); arrow(61.6, 50, 68, 50); arrow(96.6, 50, 100, 50)
    fig.savefig(OUT / 'fig_overview.pdf', dpi=300); plt.close(fig)




def fig_perception(case='carton_milk', oid=17, idx=79, out='fig_perception.pdf'):
    """One carry frame through the perception chain. Every panel is an output of the chain; no dataset annotation is drawn."""
    import numpy as np, trimesh
    c = f'artifacts/mv/{case}'
    P = np.load(f'{c}/track_fp_mlh/poses.npz', allow_pickle=True); name = str(P['names'][idx]); K = P['K']
    rgb = cv2.cvtColor(cv2.imread(f'{c}/stereo/{name}_rgb.png'), cv2.COLOR_BGR2RGB)
    right = cv2.imread(f'{c}/stereo/{name}_right.png', 0)
    depth = cv2.imread(f'{c}/stereo/{name}_depth_learned.png', -1) / 1000.0
    mask = cv2.imread(f'{c}/sam2/masks/{idx:06d}.png', 0) > 0
    H = np.load(f'{c}/hands/hands.npz', allow_pickle=True); hi = list(H['names']).index(name)
    proj = lambda X: (X @ K.T)[:, :2] / X[:, 2:3]
    V = np.asarray(trimesh.load(f'artifacts/object_selection_v1/hot3d_models/object_models/obj_{oid:06d}.glb', force='mesh').vertices)
    T = P['T_cam_from_obj'][idx]; uvo = proj(V @ T[:3, :3].T + T[:3, 3])
    hull = cv2.convexHull(uvo.astype(np.float32))[:, 0]; hull = np.r_[hull, hull[:1]]
    uvh = proj(H['vertices_cam'][hi]); lm = proj(H['landmarks_cam'][hi])
    ys, xs = np.nonzero(mask); cx, cy = int(xs.mean()), int(ys.mean()); r = 150
    x0, y0 = max(0, min(cx - r, rgb.shape[1] - 2 * r)), max(0, min(cy - r - 20, rgb.shape[0] - 2 * r)); win = (slice(y0, y0 + 2 * r), slice(x0, x0 + 2 * r))
    fig, ax = plt.subplots(1, 5, figsize=(7.16, 1.62))
    ax[0].imshow(rgb); ax[0].add_patch(plt.Rectangle((x0, y0), 2 * r, 2 * r, fill=False, ec='w', lw=0.8, ls='--'))
    ax[1].imshow(right, cmap='gray')
    d = np.where(depth > 0, depth, np.nan); im = ax[2].imshow(d, cmap='turbo_r', vmin=0.3, vmax=1.5)
    cb = fig.colorbar(im, ax=ax[2], fraction=0.046, pad=0.02); cb.ax.tick_params(labelsize=6, length=2); cb.ax.set_title('m', fontsize=6, pad=2)
    ov = rgb.copy(); ov[mask] = (0.55 * ov[mask] + 0.45 * np.array([255, 200, 0])).astype(np.uint8)
    ax[3].imshow(ov[win], extent=(x0, x0 + 2 * r, y0 + 2 * r, y0)); ax[3].plot(hull[:, 0], hull[:, 1], color='#00e5ff', lw=1.0)
    ax[3].set_xlim(x0, x0 + 2 * r); ax[3].set_ylim(y0 + 2 * r, y0)
    ax[4].imshow(rgb[win], extent=(x0, x0 + 2 * r, y0 + 2 * r, y0)); ax[4].scatter(uvh[:, 0], uvh[:, 1], s=1.4, color='#ff4fd8', linewidths=0)
    ax[4].plot(lm[:2, 0], lm[:2, 1], color='w', lw=1.0); ax[4].scatter(lm[:2, 0], lm[:2, 1], s=9, color='#ffe600', edgecolors='k', linewidths=0.4, zorder=3)
    ax[4].set_xlim(x0, x0 + 2 * r); ax[4].set_ylim(y0 + 2 * r, y0)
    for a, t in zip(ax, ['(a) Colour camera', '(b) Right monochrome', '(c) Stereo depth', '(d) Object mask and pose', '(e) Hand and fingertips']):
        a.set_xticks([]); a.set_yticks([]); a.set_title(t, fontsize=7.5, pad=2)
    fig.subplots_adjust(left=0.003, right=0.997, top=0.9, bottom=0.01, wspace=0.05); fig.savefig(OUT / out, dpi=300); plt.close(fig)
    print('landmarks (px):', lm.round(1).tolist())


def fig_rollout(case='bottle_bbq', env=0, out='fig_rollout.pdf'):
    """Same episode (same start pose) with the nominal action alone and with the residual; frames from the recorded evaluation videos."""
    fr = [0.25, 0.36, 0.45, 0.55, 0.72, 0.97]; lab = ['Approach', 'Descend', 'Close', 'Lift', 'Transport', 'After release']
    fig, ax = plt.subplots(2, len(fr), figsize=(7.16, 1.92))
    for r, (arm, name) in enumerate([('nominal', 'Nominal only'), ('res', 'With residual')]):
        cap = cv2.VideoCapture(f'artifacts/paper_viz/{case}_{arm}_wide/grid16.mp4'); n, w, h = int(cap.get(7)), int(cap.get(3)) // 4, int(cap.get(4)) // 4
        for k, f in enumerate(fr):
            cap.set(1, int(n * f)); img = cv2.cvtColor(cap.read()[1][(env // 4) * h:(env // 4 + 1) * h, (env % 4) * w:(env % 4 + 1) * w], cv2.COLOR_BGR2RGB)
            ax[r, k].imshow(img[:, :300]); ax[r, k].set_xticks([]); ax[r, k].set_yticks([])
            if r == 0: ax[r, k].set_title(lab[k], fontsize=7.5, pad=2)
        ax[r, 0].set_ylabel(name, fontsize=7.5, labelpad=2)
    fig.subplots_adjust(left=0.022, right=0.998, top=0.92, bottom=0.01, wspace=0.03, hspace=0.04); fig.savefig(OUT / out, dpi=300); plt.close(fig)


if __name__ == '__main__':
    fig_results(); fig_overview(); fig_perception(); fig_rollout(); print('written to', OUT)
