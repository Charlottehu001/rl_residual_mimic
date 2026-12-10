"""Frozen protocol 2026-12-10: choose ONE demonstration of an object from the GT OBJECT motion only (no hand record, no image).

Rule: go through the clips that contain the object in ascending clip id. Run = the clip plus its time-continuous neighbours
(object pose jump across the clip border < 2 cm), at most one on each side. Episode = object still for >= 1 s (30 frames, speed
< 3 mm/frame, 3-frame mean) -> moves -> still for >= 1 s, end >= 15 cm from the start, with the motion starting inside the clip.
The first clip with such an episode is the demonstration. Later perception failures count as failures; the clip is not replaced.

usage: python scripts/select_clip_objmotion.py OBJECT_ID
"""
import json, sys, tarfile
from pathlib import Path
import numpy as np

TAR = Path('tools/hot3d_data'); MOVE, REST, MIN_DISP, JUMP = 0.003, 30, 0.15, 0.02
oid = sys.argv[1]
idx = [json.loads(l) for l in open('artifacts/object_selection_v1/clip_scan/train_aria_index.jsonl')]
has = sorted(r['clip'] for r in idx if oid in r.get('objects_first', []))


def pos(c):
    f = TAR / f'clip-{c:06d}.tar'
    if c not in has or not f.exists():
        return None
    with tarfile.open(f) as t:
        P = []
        for n in sorted(x for x in t.getnames() if x.endswith('.objects.json')):
            d = json.load(t.extractfile(n))
            if oid not in d:
                return None
            P.append(d[oid][0]['T_world_from_object']['translation_xyz'])
    return np.array(P)


log = []
for c in has:
    p = pos(c)
    if p is None:
        log.append((c, 'not local / object missing in some frame')); continue
    run, parts, off = [c], [p], 0
    q = pos(c - 1)
    if q is not None and np.linalg.norm(q[-1] - p[0]) < JUMP:
        run, parts, off = [c - 1, c], [q, p], len(q)
    q = pos(c + 1)
    if q is not None and np.linalg.norm(q[0] - p[-1]) < JUMP:
        run.append(c + 1); parts.append(q)
    P = np.concatenate(parts); n = len(P)
    v = np.convolve(np.r_[0, np.linalg.norm(np.diff(P, axis=0), axis=1)], np.ones(3) / 3, mode='same')
    still = v < MOVE
    mv = np.where(~still)[0]
    found = None
    if len(mv):
        segs = np.split(mv, np.where(np.diff(mv) > 1)[0] + 1)
        for i, s in enumerate(segs):            # episode may contain short pauses: extend to the next >= 1 s rest
            a = s[0] - 1
            if not (off <= s[0] < off + len(p)) or a < REST - 1 or not still[a - REST + 1:a + 1].all():
                continue
            for e in segs[i:]:
                b = e[-1] + 1
                if b + REST <= n and still[b:b + REST].all():
                    break
            else:
                continue
            d = float(np.linalg.norm(P[b] - P[a]))
            if d >= MIN_DISP:
                found = (int(a), int(b), d); break
            log.append((c, f'episode {a}-{b} moves only {d:.2f} m'))
    if found:
        print(json.dumps(dict(object=int(oid), clip_key=f'{oid}:{c}', run=run, move_start=found[0], move_end=found[1], disp_m=found[2], frames=n, skipped=log)))
        break
    log.append((c, 'no still-move-still episode starting in this clip'))
else:
    print('NONE', log)
