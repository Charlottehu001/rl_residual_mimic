"""M4 prep: pick one single-hand pick-move-place demo per held-out test object (charter v2.0 sec.6c: GT object motion
may select clips; nothing else). Same rules as the dev objects:
  candidates  clips where the object is the sole mover (start-end displacement >= 0.20 m, every other object < 0.05 m),
              run = the candidate plus its index neighbours (time-continuous recording), largest displacement first,
              at most MAX_CAND (20, as many as the dev objects got) per object;
  screen      scripts/screen_pickplace_clips.screen (free -> one hand -> free elsewhere, >= 15 cm);
  choice      later, in rl/m1/gt_nominal.candidates order (shortest object path, no hand-over) -- not decided here.
Only clip tars are downloaded (public HOT3D train_aria); no perception is run on test objects here.

usage: python scripts/select_test_clips.py   -> artifacts/object_selection_v1/clip_scan/test_screen.json
"""
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, 'scripts')
from screen_pickplace_clips import screen  # noqa: E402

D = Path('artifacts/object_selection_v1')
TAR = Path('tools/hot3d_data')
URL = 'https://huggingface.co/datasets/bop-benchmark/hot3d/resolve/main/train_aria/clip-{:06d}.tar'
MAX_CAND = 20   # dev objects had ~19 candidates screened each


def fetch(c):
    p = TAR / f'clip-{c:06d}.tar'
    if not p.exists():
        tmp = p.with_suffix('.part')
        subprocess.run(['curl', '-sSL', '--fail', '-o', str(tmp), URL.format(c)], check=True)
        tmp.rename(p)
    return p


def main():
    test = json.load(open(D / 'test_set_v2.json'))['test_ids']
    rows = {}
    for line in open(D / 'clip_scan/train_aria_index.jsonl'):
        r = json.loads(line)
        if 'start_end_disp_m' in r:
            rows[r['clip']] = r
    out_p = D / 'clip_scan/test_screen.json'
    res = json.load(open(out_p)) if out_p.exists() else {}
    for oid in test:
        o = str(oid)
        cand = [(c, r['start_end_disp_m'][o]) for c, r in rows.items() if r['start_end_disp_m'].get(o, 0) >= 0.20
                and all(v < 0.05 for k, v in r['start_end_disp_m'].items() if k != o)]
        cand = sorted(cand, key=lambda x: -x[1])[:MAX_CAND]
        for c, disp in cand:
            key = f'{o}:{c}'
            if key in res:
                continue
            run = [x for x in (c - 1, c, c + 1) if x in rows]
            try:
                paths = [fetch(x) for x in run]
                r = screen([str(p) for p in paths], o)
            except Exception as e:
                r = dict(ok=False, why=f'error {e}')
            r['run'] = run; r['index_disp_m'] = disp
            res[key] = r
            json.dump(res, open(out_p, 'w'), indent=1)
            print(key, r.get('ok'), r.get('why', ''), r.get('path_m'), flush=True)
    print('ok per object', {o: sum(v.get('ok', False) for k, v in res.items() if k.split(':')[0] == str(o)) for o in test})


if __name__ == '__main__':
    main()
