"""Level-2 test set (charter sec.8 'second-level test'): HO-Cap objects and demo clips, chosen from GT meshes, metadata and GT
object motion only (charter sec.6c). No RGB frame, perception output or simulation result of HO-Cap is opened.

Rules (same as the HOT3D held-out set, scripts/screen_test_objects.py + scripts/choose_test_clips.py + M4 protocol):
  1. Size: oriented bounding box of the cleaned GT mesh, flattest resting pose: smallest axis >= 30 mm and second axis < 80 mm.
     Every object that passes AND has a valid clip is in the test set (no hand-picking, no shape exclusions added).
  2. Clip candidates: single-hand recordings only (meta mano_sides has one entry, so no hand-over is possible); a movement
     segment of the object = frames with GT speed > 0.05 m/s, gaps <= 15 frames merged, >= 10 frames long; the object is at
     rest before and after; start-to-end displacement >= 0.15 m; no other object of the recording moves (> 0.05 m/s for
     >= 5 frames) inside the segment; HoloLens PV pose valid over the processing window.
  3. Choice: shortest object path first (the HOT3D dev/M4 rule); one clip per object.
  4. Input frame = move_start; processing window = [move_start - 30, move_end + 60], clipped to the recording (M4 rule).
  5. Prompt = 'a <HO-Cap object descriptor with spaces>.' (dataset metadata, no geometry).

usage (rgb_perception env): python scripts/select_hocap_level2.py --root ~/repos/datasets_ext/hocap_data
output: artifacts/level2_hocap/test_choice.json
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import trimesh
import yaml

MIN_AXIS_MM, GRASP_AXIS_MM = 30.0, 80.0
FPS, SPEED, GAP, MIN_LEN, MIN_DISP = 30.0, 0.05, 15, 10, 0.15
OUT = Path('artifacts/level2_hocap')


def segments(x):
    v = np.linalg.norm(np.diff(x, axis=0), axis=1) * FPS
    segs = []
    for j in np.where(v > SPEED)[0]:
        if segs and j - segs[-1][1] <= GAP:
            segs[-1][1] = j
        else:
            segs.append([int(j), int(j)])
    return [s for s in segs if s[1] - s[0] >= MIN_LEN], v


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', type=Path, required=True)
    ap.add_argument('--info', type=Path, default=Path.home() / 'repos/datasets_ext/hocap_toolkit/config/hocap_info.yaml')
    a = ap.parse_args()
    names = yaml.safe_load(open(a.info))['object_descriptors']
    meta = json.load(open(a.root / 'meta_all.json'))

    size = {}
    for d in sorted((a.root / 'models').iterdir()):
        mesh = trimesh.load(d / 'cleaned_mesh_10000.obj', force='mesh')
        ext = sorted(float(e) * 1000 for e in mesh.bounding_box_oriented.primitive.extents)
        why = []
        if ext[1] >= GRASP_AXIS_MM:
            why.append(f'grasp width {ext[1]:.0f} mm >= {GRASP_AXIS_MM:.0f}')
        if ext[0] < MIN_AXIS_MM:
            why.append(f'smallest axis {ext[0]:.0f} mm < {MIN_AXIS_MM:.0f}')
        size[d.name] = dict(name=names[d.name], dims_mm=[round(e, 1) for e in ext], watertight=bool(mesh.is_watertight),
                            size_ok=not why, reasons=why)

    cands = {o: [] for o, s in size.items() if s['size_ok']}
    for key, m in sorted(meta.items()):
        rec = key.rsplit('/', 1)[0]
        if len(m['mano_sides']) != 1:
            continue
        P = np.load(a.root / rec / 'poses_o.npy')
        pv = np.load(a.root / rec / 'poses_pv.npy')
        n = P.shape[1]
        speeds = [segments(P[i, :, 4:])[1] for i in range(len(m['object_ids']))]
        for i, oid in enumerate(m['object_ids']):
            if oid not in cands:
                continue
            x = P[i, :, 4:]
            for s0, s1 in segments(x)[0]:
                a0, a1 = max(s0 - 5, 0), min(s1 + 6, n - 1)
                disp = float(np.linalg.norm(x[a1] - x[a0]))
                if disp < MIN_DISP or s0 < 5 or s1 + 6 > n - 1:
                    continue
                others = [m['object_ids'][j] for j in range(len(speeds)) if j != i
                          and (speeds[j][s0:s1 + 1] > SPEED).sum() >= 5]
                w0, w1 = max(s0 - 30, 0), min(s1 + 1 + 60, n - 1)
                pv_ok = bool(np.isfinite(pv[w0:w1 + 1]).all() and (np.abs(pv[w0:w1 + 1]).sum(1) > 0).all())
                path = float(np.linalg.norm(np.diff(x[s0:s1 + 2], axis=0), axis=1).sum())
                c = dict(recording=rec, object_index=i, hand=m['mano_sides'][0], task_id=m['task_id'], move_start=s0,
                         move_end=s1 + 1, disp_m=round(disp, 3), path_m=round(path, 3), window=[w0, w1],
                         other_objects_moving=others, hololens_pose_ok=pv_ok, num_frames=n)
                c['ok'] = not others and pv_ok
                cands[oid].append(c)

    choice = {}
    for oid, cs in cands.items():
        ok = sorted((c for c in cs if c['ok']), key=lambda c: c['path_m'])
        ch = ok[0] if ok else None
        if ch:
            ch = dict(ch, prompt=f"a {size[oid]['name'].replace('_', ' ')}.")
        choice[oid] = dict(name=size[oid]['name'], dims_mm=size[oid]['dims_mm'], chosen=ch, n_candidates=len(cs), n_ok=len(ok))
        print(oid, size[oid]['name'], ch and (ch['recording'], ch['move_start'], ch['move_end'], ch['path_m']), 'ok', len(ok))

    test = [o for o, c in choice.items() if c['chosen']]
    src = Path(__file__).read_bytes()
    OUT.mkdir(parents=True, exist_ok=True)
    out = dict(dataset='HO-Cap (Wang et al. 2024, CC BY 4.0)', rule=__doc__, test_objects=test, choice=choice, size=size,
               gt_used='GT meshes (size), metadata (hand count, object ids), GT object/HoloLens poses (clip choice) only',
               script_sha256=hashlib.sha256(src).hexdigest())
    (OUT / 'test_choice.json').write_text(json.dumps(out, indent=1, ensure_ascii=False, default=int))
    print('test objects:', len(test), test)


if __name__ == '__main__':
    main()
