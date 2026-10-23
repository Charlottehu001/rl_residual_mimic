"""ForeHOI inputs for one demo, from what the RGB chain already produced (no GT):
  frames      undistorted pinhole RGB (run-indexed PNGs)
  obj masks   SAM2 propagation of the input-frame mask (sam2/masks)
  hand masks  convex hull of the HaWoR hand vertices projected with the tracker intrinsics (one active hand)
View choice (fixed rule): the SAM 3D input frame first (ForeHOI stage 2 uses only view 0), then 7 frames evenly
spaced over the frames that have an object mask >= 30% of the median mask area (drops near-empty / out-of-view masks).

usage (tools/hand_mesh_env python): python perception/forehoi_inputs.py CASE_DIR REF_FRAME OUT_DIR [N_VIEWS [spread|largest]]
  -> OUT_DIR/{frames,obj_masks,hand_masks}/<frame>.png, OUT_DIR/views.json
"""
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np


def main(case, ref, out, n_views=8, rule='spread'):
    case, out, ref = Path(case), Path(out), int(ref)
    masks = {int(p.stem): p for p in (case / 'sam2/masks').glob('*.png')}
    area = {f: int((cv2.imread(str(p), 0) > 127).sum()) for f, p in masks.items()}
    med = np.median([a for a in area.values() if a > 0])
    ok = sorted(f for f, a in area.items() if a >= 0.3 * med and (case / 'frames' / f'{f:06d}.png').exists())
    rest = [f for f in ok if f != ref]
    if rule == 'spread':
        pick = [rest[int(round(i))] for i in np.linspace(0, len(rest) - 1, n_views - 1)]
    else:   # 'largest': the n_views-1 frames with the largest object mask (object closest / least occluded), >= 5 frames apart
        pick = []
        for f in sorted(rest, key=lambda f: -area[f]):
            if all(abs(f - g) >= 5 for g in pick + [ref]):
                pick.append(f)
            if len(pick) == n_views - 1:
                break
    views = [ref] + sorted(set(pick) - {ref})
    tr = json.load(open(next((case / d / 'track.json' for d in ('track_v2d',) if (case / d / 'track.json').exists()))))
    K = np.array(tr['intrinsics'])
    h = np.load(case / 'hands/hands.npz'); hidx = {int(f): i for i, f in enumerate(h['frames'])}
    for d in ('frames', 'obj_masks', 'hand_masks'):
        (out / d).mkdir(parents=True, exist_ok=True)
    hand_px = {}
    for f in views:
        im = cv2.imread(str(case / 'frames' / f'{f:06d}.png'))
        dst = out / 'frames' / f'{f:06d}.png'
        if not dst.exists():
            os.link(case / 'frames' / f'{f:06d}.png', dst)
        cv2.imwrite(str(out / 'obj_masks' / f'{f:06d}.png'), ((cv2.imread(str(masks[f]), 0) > 127) * 255).astype(np.uint8))
        hm = np.zeros(im.shape[:2], np.uint8)
        if f in hidx:
            V = h['vertices'][hidx[f]]
            uv = (V[:, :2] / V[:, 2:] * K[0, 0] + K[:2, 2]).astype(np.int32)
            cv2.fillConvexPoly(hm, cv2.convexHull(uv), 255)
        hand_px[f] = int((hm > 0).sum())
        cv2.imwrite(str(out / 'hand_masks' / f'{f:06d}.png'), hm)
    json.dump(dict(case=str(case), ref_frame=ref, views=views, obj_mask_px={f: area[f] for f in views}, hand_mask_px=hand_px,
                   rule=f'ref first + {rule} ({n_views} views) over frames with mask >= 0.3 median area', hand_mask='convex hull of HaWoR vertices',
                   gt_used=False), open(out / 'views.json', 'w'), indent=1)
    sheet = [cv2.resize(cv2.addWeighted(cv2.imread(str(out / 'frames' / f'{f:06d}.png')), .6,
                                        cv2.merge([cv2.imread(str(out / 'hand_masks' / f'{f:06d}.png'), 0) * 0,
                                                   cv2.imread(str(out / 'obj_masks' / f'{f:06d}.png'), 0),
                                                   cv2.imread(str(out / 'hand_masks' / f'{f:06d}.png'), 0)]), .4, 0), (300, 300)) for f in views]
    cv2.imwrite(str(out / 'views_sheet.jpg'), np.vstack([np.hstack(sheet[:4]), np.hstack(sheet[4:8] + [np.zeros_like(sheet[0])] * (8 - len(sheet)))]))
    print(out, views)


if __name__ == '__main__':
    main(*sys.argv[1:4], *(int(x) for x in sys.argv[4:5]), *sys.argv[5:6])
