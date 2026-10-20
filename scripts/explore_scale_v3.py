"""EXPLORATION ONLY (dev objects; frozen rule v2 is unchanged): candidate scale rule v3.

Idea: the silhouette-fitted depth of the mesh scales linearly with the mesh scale, so choose the
scale at which the fitted front surface sits at the HaWoR fingertip depth:
    k_v3 = k_v2 * Z_hand_near / median(rendered mesh depth inside the mask at the v2c start pose)
RGB-arm inputs only; the GT size ratio is read afterwards for evaluation (isolated).
usage (tools/hand_mesh_env python, PYOPENGL_PLATFORM=egl): python scripts/explore_scale_v3.py OUT_JSON
"""
import json
import os
import sys

os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
import cv2
import numpy as np

from perception.track_object_6d import Renderer

CASES = ["can_soup_2029_072", "bottle_mustard_2573_090", "carton_milk_2075_016", "food_vegetables_2401_085"]


def main(out):
    gt = {r["case"]: r for r in json.load(open("artifacts/sam3d_v1/hand_ruler/gt_eval_hand_ruler.json"))["rows"]}
    rows = []
    for c in CASES:
        tr = json.load(open(f"artifacts/sam3d_v1/track_v2c/{c}/track.json"))
        hr = json.load(open(f"artifacts/sam3d_v1/hand_ruler/{c}/hand_ruler.json"))
        m = np.load(f"artifacts/sam3d_v1/track_v2c/{c}/object_mesh_metric.npz")
        K = np.array(tr["intrinsics"]); p = tr["poses"][tr["start_frame"]]
        ren = Renderer(m["vertices"], m["faces"], K, (1408, 1408))
        d = ren.depth(np.array(p["R_cam_from_obj"]), np.array(p["t_cam_from_obj_m"]))
        mask = cv2.imread(f"artifacts/sam3d_v1/dev_inputs_pinhole/{c}/mask.png", 0) > 127
        front = float(np.median(d[mask & (d > 0)])); ren.r.delete()
        k3 = tr["k_v2"] * hr["z_hand_m"] / front
        ratio_v2 = gt[c]["size_ratio_after_v2"]
        rows.append(dict(case=c, k_v2=tr["k_v2"], z_hand_near_m=hr["z_hand_m"], z_front_fit_v2_m=front, k_v3=k3,
                         size_ratio_v2=ratio_v2, size_ratio_v3=ratio_v2 * k3 / tr["k_v2"]))
        print(c, {k: round(v, 3) for k, v in rows[-1].items() if k != "case"})
    lg = lambda k: float(np.mean([abs(np.log(r[k])) for r in rows]))
    summ = dict(mean_abs_log_v2=lg("size_ratio_v2"), mean_abs_log_v3=lg("size_ratio_v3"))
    print(summ)
    json.dump(dict(rows=rows, summary=summ, exploration_only=True, frozen_rule_unchanged="v2"), open(out, "w"), indent=1)


if __name__ == "__main__":
    main(*sys.argv[1:])
