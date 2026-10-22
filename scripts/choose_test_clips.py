"""M4 prep: final demo choice per held-out object, the dev rule of rl/m1/gt_nominal.build: among screened runs, shortest
object path first; skip runs where the other hand's thumb/index tip touches the object during the carry (hand-over).
GT (object motion, hands) is used only for this choice (charter v2.0 sec.6c). Output: clip_scan/test_choice.json.

usage (isaaclab env): PYTHONPATH=tools/hand_tracking_toolkit:. python scripts/choose_test_clips.py
"""
import json
from pathlib import Path

import trimesh

import rl.m1.gt_nominal as G

D = Path('artifacts/object_selection_v1')


def main():
    screen = json.load(open(D / 'clip_scan/test_screen.json'))
    test = json.load(open(D / 'test_set_v2.json'))['test_ids']
    out = {}
    for oid in test:
        mesh = trimesh.load(G.MODELS / f'obj_{oid:06d}.glb', force='mesh')
        ok = sorted(((k, v) for k, v in screen.items() if v.get('ok') and k.split(':')[0] == str(oid)), key=lambda kv: kv[1]['path_m'])
        rejected, chosen = {}, None
        for key, scr in ok:
            hit = G.other_hand_contact(mesh, scr['run'], oid, scr['active_hand'], scr['move_start'], scr['move_end'])
            if not hit:
                chosen = dict(key=key, **scr); break
            rejected[key] = f'other hand touches object in {len(hit)} carry frames'
        out[str(oid)] = dict(chosen=chosen, rejected=rejected, screened_ok=len(ok))
        print(oid, chosen and chosen['key'], chosen and round(chosen['path_m'], 2), 'rejected', len(rejected), 'ok', len(ok), flush=True)
    json.dump(out, open(D / 'clip_scan/test_choice.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
