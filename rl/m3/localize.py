"""Make a 0-based view (hard links) of a run-indexed frame directory for the frozen tracker, which asserts
frames == range(N), and for perception/sam2_propagate.py, whose START is a list position. Writes <case>/local/frames and
local/offset.json (run index of local frame 0). SAM2 then runs on local/frames into <case>/sam2_local; its masks are linked
as local/masks (tracker) and, shifted by the offset, as sam2/masks (run-indexed, for camera_motion).

usage: python -m rl.m3.localize CASE_DIR
"""
import json
import os
import sys
from pathlib import Path


def main(case):
    case = Path(case); src = case / 'frames'; out = case / 'local'
    r = json.load(open(src / 'undistort_report.json')); off = r['frames'][0]
    assert r['frames'] == list(range(off, off + len(r['frames'])))
    for sub, d in (('frames', src),):
        (out / sub).mkdir(parents=True, exist_ok=True)
        for p in d.glob('[0-9]*.png'):
            q = out / sub / f'{int(p.stem) - off:06d}.png'
            if not q.exists():
                os.link(p, q)
    r2 = dict(r, frames=list(range(len(r['frames']))), run_offset=off)
    json.dump(r2, open(out / 'frames/undistort_report.json', 'w'), indent=1)
    json.dump(dict(run_offset=off), open(out / 'offset.json', 'w'))
    print(case.name, 'offset', off, 'frames', len(r['frames']))


if __name__ == '__main__':
    main(sys.argv[1])
