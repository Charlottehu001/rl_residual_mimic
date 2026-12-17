"""README demo from the recordings of scripts/demo_videos.sh: one column per object, top row nominal trajectory alone, bottom row with the
residual policy, same environment (same randomised start pose) in both rows. For each object the first environment is taken in which the
residual policy succeeds and the nominal trajectory fails; if there is none, the first environment. Writes docs/media/demo.gif (double
speed) and docs/media/demo.mp4. Run: python3 scripts/make_demo_gif.py"""
import json
from pathlib import Path
import cv2
import imageio
import numpy as np

SRC, OUT = Path('artifacts/demo_viz'), Path('docs/media')
CASES = [('carton_milk', 'Milk carton'), ('carton_oj', 'Juice carton'), ('can_parmesan', 'Parmesan can'), ('bottle_bbq', 'BBQ bottle'),
         ('puzzle_toy', 'Puzzle toy')]
GREEN, RED = (40, 160, 60), (200, 50, 50)


def ok(case, arm):
    rows = json.load(open(SRC / f'{case}_{arm}' / 'per_env.json'))
    rows = rows['episodes'] if isinstance(rows, dict) else rows
    return [bool(r['success']) for r in rows]


def cells(case, arm, env):
    cap = cv2.VideoCapture(str(SRC / f'{case}_{arm}' / 'grid16.mp4')); w, h = int(cap.get(3)) // 4, int(cap.get(4)) // 4
    r, c = divmod(env, 4); out = []
    while True:
        good, f = cap.read()
        if not good:
            break
        out.append(cv2.cvtColor(f[r * h:(r + 1) * h, c * w:(c + 1) * w], cv2.COLOR_BGR2RGB))
    return out[:-1]          # the last recorded frame already shows the scene after the reset


def label(img, text, color=(255, 255, 255)):
    cv2.putText(img, text, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(img, text, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)


cols, picks = [], {}
for case, name in CASES:
    n, r = ok(case, 'nominal'), ok(case, 'res')
    env = next((i for i in range(len(n)) if r[i] and not n[i]), 0); picks[case] = dict(env=env, nominal=n[env], residual=r[env],
                                                                                      nominal_16=sum(n), residual_16=sum(r))
    cols.append((name, cells(case, 'nominal', env), n[env], cells(case, 'res', env), r[env]))
T = max(max(len(a), len(b)) for _, a, _, b, _ in cols)
frames = []
for t in range(T):
    rows = [[], []]
    for name, a, sa, b, sb in cols:
        for k, (seq, s, tag) in enumerate([(a, sa, 'nominal'), (b, sb, 'with residual policy')]):
            done = t >= len(seq) - 1; im = seq[min(t, len(seq) - 1)].copy()
            label(im, f'{name}: {tag}')
            if done:
                cv2.rectangle(im, (0, 0), (im.shape[1] - 1, im.shape[0] - 1), GREEN if s else RED, 6)
                label(im[im.shape[0] - 30:], 'success' if s else 'failure', GREEN if s else RED)
            rows[k].append(im)
    frames.append(np.vstack([np.hstack(rows[0]), np.hstack(rows[1])]))
frames += [frames[-1]] * 30
OUT.mkdir(parents=True, exist_ok=True)
imageio.mimsave(OUT / 'demo.mp4', frames, fps=20, codec='libx264', macro_block_size=1, quality=7)
small = [cv2.resize(f, (f.shape[1] * 9 // 16, f.shape[0] * 9 // 16), interpolation=cv2.INTER_AREA) for f in frames[::6]]
imageio.mimsave(OUT / 'demo.gif', small, duration=0.15, loop=0)
json.dump(picks, open(OUT / 'demo_selection.json', 'w'), indent=1)
print(picks, frames[0].shape, len(frames), (OUT / 'demo.gif').stat().st_size // 1024, 'kB gif', (OUT / 'demo.mp4').stat().st_size // 1024, 'kB mp4')
