"""MP4 of the two perception lines over a whole demo window: tracked SAM 3D mesh (cyan), HaWoR hand (magenta),
thumb/index tips (red/blue). One clip per case, plus a 3x1 contact sheet of the carry.

usage (tools/hand_mesh_env python): python scripts/m3_perception_video.py CASE [CASE ...]
"""
import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, 'scripts')
from plot_m3_nominal import FRAMES, R, TRACK  # noqa: E402

FFMPEG = '/home/jiajia/miniconda3/envs/isaaclab/lib/python3.11/site-packages/imageio_ffmpeg/binaries/ffmpeg-linux-x86_64-v7.0.2'


def render(case):
    track = TRACK.get(case, R / case / 'track_v2d'); frames = FRAMES.get(case, R / case / 'frames')
    nom = next(d for d in (R / 'nominal_rgb' / case, R / 'nominal_rgb_v14' / case) if (d / 'plan.json').exists())
    tr = json.load(open(track / 'track.json'))
    off = json.load(open(R / case / 'local/offset.json'))['run_offset'] if (R / case / 'local/offset.json').exists() else 0
    poses = {p['frame'] + off: p for p in tr['poses'] if 'R_cam_from_obj' in p}
    K = np.array(tr['intrinsics']); V = np.load(track / 'object_mesh_metric.npz')['vertices'][::40]
    h = np.load(R / case / 'hands/hands.npz'); hidx = {int(f): i for i, f in enumerate(h['frames'])}
    plan = json.load(open(nom / 'plan.json')); win = plan['carry_frames']
    proj = lambda X: (X[:, :2] / X[:, 2:] * K[0, 0] + K[:2, 2]).astype(int)
    out = nom / 'perception.mp4'
    W = 700
    p = subprocess.Popen([FFMPEG, '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', f'{W}x{W}', '-r', '15',
                          '-i', '-', '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '23', str(out)], stdin=subprocess.PIPE)
    sheet = []
    for f in sorted(poses):
        im = cv2.imread(str(frames / f'{f:06d}.png'))
        q = poses[f]
        Vc = V @ np.array(q['R_cam_from_obj']).T + np.array(q['t_cam_from_obj_m'])
        for x, y in proj(Vc):
            cv2.circle(im, (x, y), 2, (255, 255, 0), -1)
        if f in hidx:
            k = hidx[f]
            for x, y in proj(h['vertices'][k][::4]):
                cv2.circle(im, (x, y), 2, (200, 80, 255), -1)
            for (x, y), col in zip(proj(h['landmarks_thumb_index_wrist'][k][:2]), [(0, 0, 255), (255, 0, 0)]):
                cv2.circle(im, (x, y), 9, col, -1)
        tag = 'carry' if win[0] <= f <= win[-1] else ''
        im = cv2.resize(im, (W, W))
        cv2.putText(im, f'{case}  frame {f}  {tag}', (12, 30), cv2.FONT_HERSHEY_SIMPLEX, .8, (255, 255, 255), 2)
        cv2.putText(im, ('cyan: ForeHOI' if case.endswith('__fh') else 'cyan: SAM3D') + ' mesh (tracked)  magenta: HaWoR hand', (12, W - 16), cv2.FONT_HERSHEY_SIMPLEX, .6, (255, 255, 255), 2)
        p.stdin.write(im.tobytes())
        if f in (win[0], win[len(win) // 2], win[-1]):
            sheet.append(cv2.resize(im, (420, 420)))
    p.stdin.close(); p.wait()
    cv2.imwrite(str(nom / 'perception_sheet.jpg'), np.hstack(sheet))
    print(out)


if __name__ == '__main__':
    for c in sys.argv[1:]:
        render(c)
