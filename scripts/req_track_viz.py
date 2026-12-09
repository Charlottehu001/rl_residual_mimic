"""Requirement doc WP5 deliverable: reference (demonstrated) object trajectory vs executed object trajectory.

Input: one or more rl.m2.eval output dirs made with --dump_traj (traj.npz) and optionally --video (grid16.mp4).
Output (in --out): track_compare.png  top view / height / position error over time for every arm, phases shaded
                   track_compare_<label>.mp4  env-0 video tile next to its top-view and height plots with a moving time marker

usage: python scripts/req_track_viz.py --out artifacts/req_wp5/viz_can_soup --title "soup can" \
           "no residual=artifacts/..../b1" "residual=artifacts/.../ppo2" "residual + tracking reward=artifacts/.../track"
"""
import argparse
from pathlib import Path

import imageio.v2 as imageio
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument('--out', type=Path, required=True)
ap.add_argument('--title', default='')
ap.add_argument('--sub', default='random start perturbation, 16 episodes', help='second title line: evaluation condition')
ap.add_argument('--env', type=int, default=0, help='env shown as the single example (and in the video)')
ap.add_argument('arms', nargs='+', help='label=eval_dir')
a = ap.parse_args()
a.out.mkdir(parents=True, exist_ok=True)
DT = 0.05   # policy step (20 Hz)
COL = ['tab:gray', 'tab:blue', 'tab:red', 'tab:green']

arms = []
for s in a.arms:
    lab, d = s.split('=', 1)
    z = np.load(Path(d) / 'traj.npz', allow_pickle=True)
    arms.append(dict(label=lab, dir=Path(d), **{k: z[k] for k in z.files}))
ph = arms[0]['phase'][:, a.env]
names = list(arms[0]['phases'])
t = np.arange(len(ph)) * DT
edges = [0, *(np.nonzero(np.diff(ph))[0] + 1), len(ph)]


def shade(ax, label=False):
    for i in range(len(edges) - 1):
        if i % 2 == 0:
            ax.axvspan(t[edges[i]], t[min(edges[i + 1], len(t) - 1)], color='0.93', lw=0)
        if label and edges[i + 1] - edges[i] > 2:
            ax.text((t[edges[i]] + t[min(edges[i + 1], len(t) - 1)]) / 2, 1.01, names[ph[edges[i]]], rotation=60, fontsize=7,
                    ha='left', va='bottom', transform=ax.get_xaxis_transform())


# ---------------- figure ----------------
fig, ax = plt.subplots(2, 2, figsize=(14, 10))
e = a.env
ref = arms[0]['ref_p'][:, e]
ax[0, 0].plot(ref[:, 0], ref[:, 1], 'k--', lw=2, label='reference (demonstrated object path)')
ax[0, 1].plot(t, 1000 * ref[:, 2], 'k--', lw=2, label='reference')
for arm, c in zip(arms, COL):
    p = arm['obj_p'][:, e]
    ok = 'success' if arm['success'][e] else 'fail'
    ax[0, 0].plot(p[:, 0], p[:, 1], color=c, lw=1.6, label=f"{arm['label']} (this episode: {ok})")
    ax[0, 1].plot(t, 1000 * p[:, 2], color=c, lw=1.6, label=arm['label'])
    err = 1000 * arm['pos_err']
    ax[1, 0].plot(t, np.median(err, 1), color=c, lw=1.8, label=f"{arm['label']}: median of {err.shape[1]} episodes")
    ax[1, 0].fill_between(t, np.percentile(err, 25, 1), np.percentile(err, 75, 1), color=c, alpha=0.18, lw=0)
    rot = np.degrees(arm['rot_err'])
    ax[1, 1].plot(t, np.median(rot, 1), color=c, lw=1.8, label=arm['label'])
    ax[1, 1].fill_between(t, np.percentile(rot, 25, 1), np.percentile(rot, 75, 1), color=c, alpha=0.18, lw=0)
ax[0, 0].set_aspect('equal'); ax[0, 0].set_xlabel('x: forward from robot base (m)'); ax[0, 0].set_ylabel('y: left of robot base (m)')
ax[0, 0].set_title(f'top view, example episode {e}'); ax[0, 0].legend(fontsize=8, loc='upper center', bbox_to_anchor=(0.5, -0.14))
ax[0, 1].set_xlabel('time since episode start (s)'); ax[0, 1].set_ylabel('object centre height above table (mm)'); ax[0, 1].set_title(f'height, example episode {e}', pad=58)
shade(ax[0, 1], True); ax[0, 1].legend(fontsize=8)
ax[1, 0].set_xlabel('time since episode start (s)'); ax[1, 0].set_ylabel('distance between executed and\nreference object position (mm)'); ax[1, 0].set_title('position tracking error (band: 25-75 %)')
shade(ax[1, 0]); ax[1, 0].legend(fontsize=8)
ax[1, 1].set_xlabel('time since episode start (s)'); ax[1, 1].set_ylabel('angle between executed and\nreference object orientation (deg)'); ax[1, 1].set_title('orientation tracking error')
shade(ax[1, 1]); ax[1, 1].legend(fontsize=8)
fig.suptitle(f'{a.title}: demonstrated object trajectory vs executed object trajectory\n({a.sub})', y=0.995)
fig.tight_layout()
fig.savefig(a.out / 'track_compare.png', dpi=110)
plt.close(fig)
print('wrote', a.out / 'track_compare.png')

# ---------------- video: env-0 tile + moving marker ----------------
for arm, c in zip(arms, COL):
    vid = arm['dir'] / 'grid16.mp4'
    if not vid.exists() or a.env >= 16:
        continue
    rd = imageio.get_reader(vid)
    n = min(rd.count_frames(), len(t))
    m = 4
    r0, c0 = (a.env // m) * 240, (a.env % m) * 320
    p = arm['obj_p'][:, e]
    wr = imageio.get_writer(a.out / f"track_compare_{arm['label'].replace(' ', '_').replace('+', 'plus')}.mp4", fps=20, codec='libx264', macro_block_size=1)
    fig, axs = plt.subplots(1, 2, figsize=(8, 3.6), dpi=100)
    axs[0].plot(ref[:, 0], ref[:, 1], 'k--', lw=1.5, label='reference'); axs[0].plot(p[:, 0], p[:, 1], color=c, lw=1.2, label='executed')
    axs[0].set_aspect('equal'); axs[0].set_title('top view of the object path', fontsize=9); axs[0].legend(fontsize=7)
    axs[0].set_xlabel('x: forward from robot base (m)', fontsize=8); axs[0].set_ylabel('y: left of robot base (m)', fontsize=8)
    axs[1].plot(t, 1000 * ref[:, 2], 'k--', lw=1.5); axs[1].plot(t, 1000 * p[:, 2], color=c, lw=1.2)
    axs[1].set_title('object height over time', fontsize=9)
    axs[1].set_xlabel('time since episode start (s)', fontsize=8); axs[1].set_ylabel('object centre height above table (mm)', fontsize=8)
    axs[1].plot([], [], 'k--', label='reference'); axs[1].plot([], [], color=c, label='executed'); axs[1].legend(fontsize=7)
    mk = [axs[0].plot([], [], 'ko', ms=7, mfc='none')[0], axs[0].plot([], [], 'o', color=c, ms=6)[0], axs[1].axvline(0, color='0.3', lw=1)]
    txt = fig.suptitle('', fontsize=9)
    fig.tight_layout()
    for i in range(n):
        tile = rd.get_data(i)[r0:r0 + 240, c0:c0 + 320]
        mk[0].set_data([ref[i, 0]], [ref[i, 1]]); mk[1].set_data([p[i, 0]], [p[i, 1]]); mk[2].set_xdata([t[i], t[i]])
        txt.set_text(f"{a.title} | {arm['label']} | phase: {names[ph[i]]} | error {1000 * arm['pos_err'][i, e]:.0f} mm")
        fig.canvas.draw()
        plot = np.asarray(fig.canvas.buffer_rgba())[..., :3]
        big = np.kron(tile, np.ones((2, 2, 1), np.uint8))[:plot.shape[0]] if plot.shape[0] <= 480 else tile
        canvas = np.zeros((max(big.shape[0], plot.shape[0]), big.shape[1] + plot.shape[1], 3), np.uint8)
        canvas[:big.shape[0], :big.shape[1]] = big
        canvas[:plot.shape[0], big.shape[1]:] = plot
        wr.append_data(canvas)
    wr.close(); plt.close(fig)
    print('wrote video for', arm['label'])
