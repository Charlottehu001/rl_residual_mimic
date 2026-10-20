"""Table + chart of isolated-GT tracking results: variants x dev objects.

usage (tools/hand_mesh_env python): python scripts/summarize_tracking.py OUT_DIR VARIANT [...]
Reads artifacts/sam3d_v1/track_<variant>/<case>/gt_eval_track.json.
"""
import glob
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager as fm

CASES = ["can_soup_2029_072", "bottle_mustard_2573_090", "carton_milk_2075_016", "food_vegetables_2401_085"]
LABEL = {"can_soup_2029_072": "罐头", "bottle_mustard_2573_090": "芥末瓶", "carton_milk_2075_016": "牛奶盒", "food_vegetables_2401_085": "蔬菜盒"}
NAME = {"v1": "v1 光流+PnP", "v2c": "v2c +SAM2 凸包轮廓", "v2d": "v2d +允许≤3帧空缺", "v2c_oracle": "v2c + GT 尺寸（理想感知诊断）"}
COLORS = ["#eb6834", "#eda100", "#2a78d6", "#1baf7a"]
FONT = glob.glob("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")[0]


def main(out, *variants):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    rows = []
    for v in variants:
        for c in CASES:
            p = Path(f"artifacts/sam3d_v1/track_{v}/{c}/gt_eval_track.json")
            if not p.exists():
                continue
            s = json.load(open(p))["summary"]; t = json.load(open(p.parent / "track.json"))
            rows.append(dict(variant=v, case=c, frames_with_pose=s["frames_with_pose"], centre_err_mm=s["centre_err_mm"],
                             static_centre_err_mm=s["static_centre_err_mm"], add_rel_mm=s["add_rel_mm"], adds_rel_mm=s["adds_rel_mm"],
                             rot_rel_deg=s["rot_rel_deg"], gt_used_in_arm=bool(t.get("oracle_scale_gt", False))))
    json.dump(rows, open(out / "tracking_summary.json", "w"), indent=1)
    md = ["| 版本 | 物体 | 有位姿帧 /150 | 中心误差 mm | 不跟踪 mm | ADD 漂移 mm | ADD-S mm | 旋转漂移 ° |", "|---|---|---|---|---|---|---|---|"]
    md += [f"| {r['variant']} | {LABEL[r['case']]} | {r['frames_with_pose']} | {r['centre_err_mm']:.0f} | {r['static_centre_err_mm']:.0f} | "
           f"{r['add_rel_mm']:.0f} | {r['adds_rel_mm']:.0f} | {r['rot_rel_deg']:.0f} |" for r in rows]
    (out / "tracking_summary.md").write_text("\n".join(md) + "\n")
    fm.fontManager.addfont(FONT); plt.rcParams["font.family"] = fm.FontProperties(fname=FONT).get_name()
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2), dpi=130)
    x = np.arange(len(CASES)); w = .8 / len(variants)
    for k, v in enumerate(variants):
        for a, key in zip(ax, ("centre_err_mm", "frames_with_pose")):
            vals = [next((r[key] for r in rows if r["variant"] == v and r["case"] == c), np.nan) for c in CASES]
            a.bar(x + (k - (len(variants) - 1) / 2) * w, vals, w * .92, color=COLORS[k % 4], label=NAME.get(v, v))
    ax[0].set_ylabel("平均物体中心误差 (mm)，越低越好"); ax[1].set_ylabel("有位姿的帧数（共 150）")
    for a in ax:
        a.set_xticks(x, [LABEL[c] for c in CASES]); a.grid(axis="y", alpha=.25); a.spines[["top", "right"]].set_visible(False)
    ax[0].legend(frameon=False, fontsize=9)
    ax[0].text(0, -.16, "注：各版本的平均值来自各自有位姿的帧，帧集合不同。", transform=ax[0].transAxes, fontsize=8, color="#666666")
    fig.suptitle("6D 跟踪各版本 × 4 个开发物体（GT 仅用于评估）", x=.01, ha="left", fontsize=12)
    fig.tight_layout(); fig.savefig(out / "tracking_summary.png")
    print("\n".join(md))


if __name__ == "__main__":
    main(*sys.argv[1:])
