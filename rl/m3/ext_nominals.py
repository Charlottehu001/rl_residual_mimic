"""RQ-U extended RGB arm: GT nominal (needed by rl/m3/rgb_nominal as the demo/timing reference and as the oracle arm) and
RGB nominal for the 10 extended objects, using a given screened demo (not the shortest-path rule of gt_nominal.candidates).

usage (isaaclab env): PYTHONPATH=tools/hand_tracking_toolkit:. python -m rl.m3.ext_nominals gt|rgb NAME OBJ_ID SCREEN_KEY
"""
import glob
import json
import os
import sys

os.environ['NOMINAL_WITHDRAW'] = 'retreat'
import rl.m1.gt_nominal as G  # noqa: E402


def screened(key):
    s = {}
    for f in glob.glob('artifacts/m5_data/screen_unique_full_*.json'):
        s.update(json.load(open(f)))
    return s[key]


def main(mode, name, oid, key):
    G.IDS[name] = int(oid)
    if key != 'held-out':                      # held-out M4 objects keep gt_nominal's own clip choice
        scr = screened(key)
        G.candidates = lambda _oid: [(key, scr)]
    if mode == 'gt':
        G.build(name)
    else:
        sys.setrecursionlimit(10000)
        import rl.m3.rgb_nominal as RN
        if os.environ.get('RGBNOM_OUT'):
            from pathlib import Path
            RN.OUT = Path(os.environ['RGBNOM_OUT'])
        RN.build(name + '__fh')


if __name__ == '__main__':
    main(*sys.argv[1:])
