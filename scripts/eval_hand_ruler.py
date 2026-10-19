"""ISOLATED GT EVALUATION of the hand-ruler scale correction. Reads HOT3D GT camera
extrinsics, object poses and hand wrist poses; nothing here feeds back into the pipeline.

usage (repo root, tools/hand_mesh_env python):
    python scripts/eval_hand_ruler.py OUT_JSON CASE:CLIP:FRAME:OBJ_ID [...]
Needs artifacts/sam3d_v1/{hand_ruler,dev_runs_pinhole}/CASE.
"""
import json
import math
import sys
import tarfile

import numpy as np
import inspect
inspect.getargspec = getattr(inspect, "getargspec", inspect.getfullargspec)  # chumpy compat for MANO pkl
for _n, _t in dict(bool=bool, int=int, float=float, complex=complex, object=object, unicode=str, str=str).items():
    setattr(np, _n, getattr(np, _n, _t)) if _n not in np.__dict__ else None
import smplx  # noqa: E402
import torch

R = "artifacts/sam3d_v1"


def T(d):
    w, x, y, z = d["quaternion_wxyz"]
    q = np.array([w, x, y, z]) / np.linalg.norm([w, x, y, z]); w, x, y, z = q
    M = np.eye(4)
    M[:3, :3] = [[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                 [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                 [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]
    M[:3, 3] = d["translation_xyz"]
    return M


def main(out, *cases):
    gt_eval = json.load(open(f"{R}/dev_runs_pinhole/gt_eval.json"))
    gt_eval = {r["name"] if "name" in r else k: r for k, r in (gt_eval.items() if isinstance(gt_eval, dict) else enumerate(gt_eval))}
    rows = []
    for spec in cases:
        case, clip, frame, oid = spec.split(":"); frame = int(frame)
        hr = json.load(open(f"{R}/hand_ruler/{case}/hand_ruler.json"))
        hv = np.load(f"{R}/hand_ruler/{case}/hand_vertices_camera.npz")
        side = str(hv["side"])
        mano = smplx.MANO("tools/mano", is_rhand=side == "Right", use_pca=False)
        J = mano.J_regressor.numpy()
        wrist_pred = J[0] @ hv["vertices"]
        t = tarfile.open(f"tools/hot3d_data/clip-00{clip}.tar")
        cam_inv = np.linalg.inv(T(json.load(t.extractfile(f"{frame:06d}.cameras.json"))["214-1"]["T_world_from_camera"]))
        o = json.load(t.extractfile(f"{frame:06d}.objects.json"))[oid]; o = o[0] if isinstance(o, list) else o
        obj_c = (cam_inv @ T(o["T_world_from_object"]))[:3, 3]
        wr = json.load(t.extractfile(f"{frame:06d}.hands.json"))[side.lower()]["umetrack_pose"]["T_world_from_wrist"]
        wrist_gt = (cam_inv @ T(wr))[:3, 3]
        ev = next(v for k, v in gt_eval.items() if case in str(k) or case in str(v.get("pred", "")))
        ratio = np.array(ev["extent_ratio_pred_over_gt"]); k = hr["scale_factor_k"]
        rows.append(dict(case=case, side=side, k=k,
                         size_ratio_before=float(np.prod(ratio) ** (1 / 3)), size_ratio_after=float(np.prod(ratio * k) ** (1 / 3)),
                         size_ratio_after_v2=float(np.prod(ratio * hr["scale_factor_k_handpix_v2"]) ** (1 / 3)),
                         extent_ratio_after=(ratio * k).round(3).tolist(),
                         z_hand_near_object_pred=hr["z_hand_m"], z_obj_pointmap=hr["z_obj_pointmap"],
                         z_obj_centre_gt=float(obj_c[2]),
                         wrist_range_pred=float(np.linalg.norm(wrist_pred)), wrist_range_gt=float(np.linalg.norm(wrist_gt)),
                         wrist_z_pred=float(wrist_pred[2]), wrist_z_gt=float(wrist_gt[2]),
                         ideal_k_from_gt_centre=float(obj_c[2] / hr["z_obj_pointmap"])))
        r = rows[-1]
        print(f"{case:26s} k={k:.3f} size {r['size_ratio_before']:.2f}->{r['size_ratio_after']:.2f} | "
              f"hand-near-obj z {r['z_hand_near_object_pred']:.3f} vs GT obj centre z {r['z_obj_centre_gt']:.3f} | "
              f"wrist range pred {r['wrist_range_pred']:.3f} GT {r['wrist_range_gt']:.3f}")
    m = lambda key: float(np.mean([r[key] for r in rows]))
    summ = dict(mean_size_ratio_before=m("size_ratio_before"), mean_size_ratio_after=m("size_ratio_after"),
                mean_abs_log_error_before=float(np.mean([abs(math.log(r["size_ratio_before"])) for r in rows])),
                mean_abs_log_error_after=float(np.mean([abs(math.log(r["size_ratio_after"])) for r in rows])),
                mean_size_ratio_after_v2=m("size_ratio_after_v2"),
                mean_abs_log_error_after_v2=float(np.mean([abs(math.log(r["size_ratio_after_v2"])) for r in rows])))
    print(summ)
    json.dump(dict(rows=rows, summary=summ, isolated_gt_evaluation=True), open(out, "w"), indent=1)


if __name__ == "__main__":
    main(*sys.argv[1:])
