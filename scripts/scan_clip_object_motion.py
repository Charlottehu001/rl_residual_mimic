"""Scan HOT3D clip tars for per-object GT motion (clip *selection* only).

Approved design-time use of GT (2026-10-18): object motion decides which clips
enter the study. Nothing produced here enters RGB-arm inference.

usage: python scan_clip_object_motion.py OUT_JSON CLIP_TAR [CLIP_TAR ...]
"""
import json
import sys
import tarfile

import numpy as np

STILL_M_PER_FRAME = 0.002  # <2 mm/frame (~6 cm/s at 30 Hz) counts as resting


def scan(path):
    tracks, frames = {}, 0
    with tarfile.open(path) as tar:
        members = sorted(m.name for m in tar.getmembers() if m.name.endswith(".objects.json"))
        for i, name in enumerate(members):
            objs = json.load(tar.extractfile(name))
            for oid, insts in objs.items():
                t = insts[0]["T_world_from_object"]["translation_xyz"]
                tracks.setdefault(oid, {})[i] = t
            frames = i + 1
    out = {}
    for oid, d in tracks.items():
        idx = sorted(d)
        p = np.array([d[k] for k in idx])
        step = np.linalg.norm(np.diff(p, axis=0), axis=1) if len(p) > 1 else np.zeros(1)
        moving = step > STILL_M_PER_FRAME
        out[oid] = {
            "frames_visible": len(idx),
            "max_disp_from_start_m": float(np.linalg.norm(p - p[0], axis=1).max()),
            "start_end_disp_m": float(np.linalg.norm(p[-1] - p[0])),
            "path_len_m": float(step.sum()),
            "moving_frames": int(moving.sum()),
            "first_moving": int(np.argmax(moving)) if moving.any() else None,
            "last_moving": int(len(moving) - 1 - np.argmax(moving[::-1])) if moving.any() else None,
        }
    return {"frames": frames, "objects": out}


def main(out, *tars):
    res = {}
    for t in tars:
        res[t.split("/")[-1].removesuffix(".tar")] = scan(t)
        print(t, flush=True)
    json.dump(res, open(out, "w"), indent=1)


if __name__ == "__main__":
    main(*sys.argv[1:])
