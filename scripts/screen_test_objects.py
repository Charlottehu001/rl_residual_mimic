"""Charter v2.0 held-out test set: one size-only gripper rule applied to every HOT3D object (no test video is opened).

Rule (derived from the Robotiq 2F-85 geometry used in M1, artifacts/m1_b0/robot_open_geometry.npz):
  - graspable in its flattest resting pose (smallest axis vertical): second-smallest axis < 80 mm (85 mm opening,
    5 mm margin) and smallest axis >= 30 mm: the finger tip reaches 20.6 mm beyond the pad centre (pad centre z 0.1278 m, tip z 0.1484 m
    in the panda_hand frame) and must stay >= 8 mm above the table (M1 TABLE_CLEAR), so the pad centre sits >= 28.6 mm
    up; an object lying on its largest face must be taller than that. Same rule rejects dev object 21 (20 mm), which
    M1's full feasibility search also found infeasible.
  - charter v1.3 exclusions kept: strong symmetry (puzzle cube, marker), complex/thin shape (glasses, phone, keyboard).
  - never used in development: dev set 10/14/17, P2 dev 13/21, old baseline D01 dumbbell 22.
Every object that passes is in the test set (no hand-picking). Clip availability is counted from the GT object-motion
index (charter v1.3 allows GT motion for clip selection only).

usage: python scripts/screen_test_objects.py
"""
import collections
import json
from pathlib import Path

D = Path('artifacts/object_selection_v1')
MIN_AXIS_MM = 30.0
GRASP_AXIS_MM = 80.0
EXCLUDED_SHAPE = {23: 'complex (glasses)', 24: 'thin (phone)', 28: 'thin/long (keyboard)', 30: 'symmetric (cube)',
                  32: 'symmetric (marker)'}
USED_IN_DEV = {10: 'dev', 14: 'dev', 17: 'dev', 13: 'P2 dev', 21: 'P2 dev', 22: 'old baseline D01'}
FAMILY = {11: 'can', 12: 'can', 15: 'bottle', 18: 'carton', 29: 'new: low block', 31: 'new: rounded mouse'}


def main():
    objs = json.load(open(D / 'hot3d_objects_table.json'))
    moved = collections.Counter()
    for line in open(D / 'clip_scan/train_aria_index.jsonl'):
        r = json.loads(line)
        for o, d in r.get('start_end_disp_m', {}).items():
            moved[int(o)] += d > 0.15
    rows, test = [], []
    for o in objs:
        dims = sorted(o['dims_mm'])
        why = []
        if dims[1] >= GRASP_AXIS_MM:
            why.append(f'lying flat, grasp width {dims[1]:.0f} mm >= {GRASP_AXIS_MM:.0f} mm')
        if dims[0] < MIN_AXIS_MM:
            why.append(f'smallest axis {dims[0]:.0f} mm < {MIN_AXIS_MM:.0f} mm')
        if o['id'] in EXCLUDED_SHAPE:
            why.append(EXCLUDED_SHAPE[o['id']])
        if o['id'] in USED_IN_DEV:
            why.append('used in ' + USED_IN_DEV[o['id']])
        ok = not why
        rows.append(dict(id=o['id'], name=o['name'], dims_mm=[round(x) for x in dims], test=ok, reasons=why,
                         family=FAMILY.get(o['id']), clips_moved_15cm=moved[o['id']]))
        if ok:
            test.append(o['id'])
    out = dict(rule=dict(min_axis_mm=MIN_AXIS_MM, grasp_axis_mm=GRASP_AXIS_MM, excluded_shape=EXCLUDED_SHAPE,
                         used_in_dev=USED_IN_DEV), test_ids=test, objects=rows, gt_used='object-motion index for clip counts only')
    (D / 'test_set_v2.json').write_text(json.dumps(out, indent=1, ensure_ascii=False))
    for r in rows:
        print(r['id'], r['name'], r['dims_mm'], 'TEST' if r['test'] else '-', '; '.join(r['reasons']), r['clips_moved_15cm'])
    print('test set:', test)


if __name__ == '__main__':
    main()
