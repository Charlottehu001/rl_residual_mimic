"""Contact sheet of propagated SAM 2 object masks for visual review.
usage: python scripts/mask_sheet.py TRACK_V1_CASE_DIR OUT_JPG FRAME [...]"""
import sys

import cv2
import numpy as np


def main(d, out, *frames):
    tiles = []
    for i in map(int, frames):
        im = cv2.imread(f"{d}/frames/{i:06d}.png"); m = cv2.imread(f"{d}/sam2/masks/{i:06d}.png", 0) > 127
        im[m] = (.5 * im[m] + .5 * np.array([120, 255, 0])).astype(np.uint8)
        cx, cy = (np.nonzero(m)[1].mean(), np.nonzero(m)[0].mean()) if m.any() else (704, 704)
        r = 240; x0 = int(np.clip(cx - r, 0, 1408 - 2 * r)); y0 = int(np.clip(cy - r, 0, 1408 - 2 * r))
        t = cv2.resize(im[y0:y0 + 2 * r, x0:x0 + 2 * r], (300, 300))
        cv2.putText(t, f"{i} area {int(m.sum())}", (8, 26), 0, .7, (255, 255, 255), 2); tiles.append(t)
    while len(tiles) % 6:
        tiles.append(np.zeros_like(tiles[0]))
    cv2.imwrite(out, np.vstack([np.hstack(tiles[k:k + 6]) for k in range(0, len(tiles), 6)]))


if __name__ == "__main__":
    main(*sys.argv[1:])
