"""Dev exploration (2026-10-23, written before running; not the frozen rule): SAM 3D input frame = the latest frame in
[move_start - 45, move_start] whose object mask (SAM2) is covered < 2% by the convex hull of the projected HaWoR hand.

usage (tools/hand_mesh_env python): python -m rl.m3.pick_unoccluded CASE MOVE_START MASKS_DIR
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


def main(case, ms, md):
    ms, md = int(ms), Path(md)
    h = np.load(f'artifacts/m3_rgb/{case}/hands/hands.npz'); hv = {int(f): v for f, v in zip(h['frames'], h['vertices'])}
    rep = json.load(open(f'artifacts/m3_rgb/{case}/hands/report.json')); f0, cc = rep['focal_px'], np.array(rep['center'])
    for f in range(ms, ms - 46, -1):
        p = md / f'{f:06d}.png'
        if not p.exists():
            continue
        m = np.array(Image.open(p).convert('L')) > 127
        if m.sum() < 300:
            continue
        occ = 0.0
        if f in hv:
            uv = hv[f][:, :2] / hv[f][:, 2:] * f0 + cc
            hm = np.zeros(m.shape, np.uint8); cv2.fillConvexPoly(hm, cv2.convexHull(uv.astype(np.int32)), 1)
            occ = float((hm.astype(bool) & m).sum() / m.sum())
        if occ < 0.02:
            print(f); return
    print(ms)


if __name__ == '__main__':
    main(*sys.argv[1:])
