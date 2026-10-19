"""Screen HOT3D clips for single-hand pick-move-place of one target object.

Design-time GT use only (charter v1.3: GT object motion may select clips). The
selected clip ids are the only thing passed on; no GT enters RGB inference.

usage: python screen_pickplace_clips.py RUNS_JSON TAR_DIR OUT_JSON
RUNS_JSON maps "objid:clip" -> list of time-continuous clip ids.
"""
import json
import sys
import tarfile

import numpy as np

MOVE = 0.003      # m/frame on 3-frame smoothed speed; below = still
REST_FRAMES = 5   # need >=5 free-standing frames before pick and after place
NEAR_HAND = 0.22  # active wrist within 22 cm of object centre while moving (was 0.15; too strict for 19 cm cartons)
FAR_HAND = 0.25   # other hand must stay farther than 25 cm (or be absent)
FREE_HAND = 0.20  # object counts as free-standing only if both wrists are >20 cm away
MIN_DISP = 0.15   # object must end >=15 cm from where it was picked (excludes pick-and-return)


def load(paths, oid):
    """Concatenate frames of time-continuous clips (gap = one frame)."""
    obj, hands, base = {}, {"left": {}, "right": {}}, 0
    for path in paths:
        base += _load(path, oid, obj, hands, base)
    return base, obj, hands


def _load(path, oid, obj, hands, base):
    with tarfile.open(path) as tar:
        names = sorted(n for n in tar.getnames() if n.endswith(".objects.json"))
        for i, n in enumerate(names):
            i += base
            o = json.load(tar.extractfile(n))
            if oid in o:
                obj[i] = o[oid][0]["T_world_from_object"]["translation_xyz"]
            h = json.load(tar.extractfile(n.replace("objects", "hands")))
            for side in hands:
                x = h.get(side)
                if x and "umetrack_pose" in x:
                    hands[side][i] = x["umetrack_pose"]["T_world_from_wrist"]["translation_xyz"]
    return len(names)


def screen(paths, oid):
    """Episode = free-standing -> carried by one hand -> free-standing elsewhere.

    free-standing frame: object speed < MOVE and both wrists > FREE_HAND (or absent).
    """
    n, obj, hands = load(paths, oid)
    if len(obj) < n:
        return {"ok": False, "why": f"object visible {len(obj)}/{n} frames"}
    p = np.array([obj[i] for i in range(n)])
    v = np.r_[0, np.linalg.norm(np.diff(p, axis=0), axis=1)]
    v = np.convolve(v, np.ones(3) / 3, mode="same")
    wd = {s: np.array([np.linalg.norm(np.array(d[i]) - p[i]) if i in d else np.inf for i in range(n)])
          for s, d in hands.items()}
    free = (v < MOVE) & (wd["left"] > FREE_HAND) & (wd["right"] > FREE_HAND)
    fr = np.where(free)[0]
    best = None
    for x, y in zip(fr[:-1], fr[1:]):          # consecutive free frames bracketing a handled gap
        if y - x < 10:
            continue
        before = free[max(0, x - REST_FRAMES + 1):x + 1].all() and x >= REST_FRAMES - 1
        after = free[y:y + REST_FRAMES].all() and y + REST_FRAMES <= n
        disp = float(np.linalg.norm(p[y] - p[x]))
        if before and after and (best is None or disp > best[2]):
            best = (int(x), int(y), disp)
    if best is None:
        return {"ok": False, "why": "no free-handled-free episode"}
    a, b, disp = best
    med = {s: float(np.median(d[a + 1:b][np.isfinite(d[a + 1:b])])) if np.isfinite(d[a + 1:b]).any() else None
           for s, d in wd.items()}
    act = min((s for s in med if med[s] is not None), key=lambda s: med[s], default=None)
    other = {"left": "right", "right": "left"}.get(act)
    od = med[other] if other else None
    res = {"frames": n, "move_start": a, "move_end": b, "disp_m": disp, "path_m": float(v[a:b + 1].sum()),
           "active_hand": act, "active_hand_median_dist_m": med[act] if act else None,
           "other_hand_median_dist_m": od}
    res["single_hand"] = bool(act and med[act] < NEAR_HAND and (od is None or od > FAR_HAND))
    res["ok"] = bool(res["single_hand"] and disp >= MIN_DISP)
    return res


def main(runs, tar_dir, out):
    runs = json.load(open(runs))
    res = {}
    for key, run in runs.items():
        oid, cid = key.split(":")
        r = screen([f"{tar_dir}/clip-{c:06d}.tar" for c in run], oid)
        r["run"] = run
        res[key] = r
        print(oid, cid, r.get("ok"), r.get("why", ""), {k: r.get(k) for k in ("move_start", "move_end", "disp_m", "active_hand", "other_hand_median_dist_m")}, flush=True)
    json.dump(res, open(out, "w"), indent=1)


if __name__ == "__main__":
    main(*sys.argv[1:])
