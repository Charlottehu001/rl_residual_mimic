"""Plot isolated-GT tracking errors of several tracker variants for one case.

usage (tools/hand_mesh_env python): python scripts/plot_track_compare.py CASE OUT_PNG VARIANT [...]
Reads artifacts/sam3d_v1/track_<variant>/<case>/{track,gt_eval_track}.json.
"""
import glob
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm

FONT = glob.glob("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")[0]
fm.fontManager.addfont(FONT); plt.rcParams["font.family"] = fm.FontProperties(fname=FONT).get_name()
COLORS = {"v1": "#eb6834", "v2a": "#eda100", "v2b": "#1baf7a", "v2c": "#2a78d6", "v2d": "#1baf7a", "v2c_oracle": "#eda100"}
MARKERS = {"v1": "s", "v2a": "^", "v2b": "D", "v2c": "o", "v2d": "D", "v2c_oracle": "^"}
NAMES = {"v1": "v1 光流+PnP", "v2a": "v2a +SAM2 轮廓校正", "v2b": "v2b +只在掩码内取点", "v2c": "v2c +掩码凸包", "v2d": "v2d +允许≤3帧空缺", "v2c_oracle": "v2c + GT 尺寸（理想感知诊断）"}


def main(case, out, *variants):
    fig, ax = plt.subplots(2, 1, figsize=(9, 6.4), sharex=True, dpi=130)
    gt = None
    for v in variants:
        d = f"artifacts/sam3d_v1/track_{v}/{case}/"
        rows = json.load(open(d + "gt_eval_track.json"))["rows"]
        t = {p["frame"]: p for p in json.load(open(d + "track.json"))["poses"]}
        f = [r["frame"] for r in rows]
        kw = dict(color=COLORS[v], lw=1.8, marker=MARKERS[v], ms=3)
        ax[0].plot(f, [r["centre_err_mm"] for r in rows], label=NAMES[v], **kw)
        ax[1].plot(f, [t[i]["t_cam_from_obj_m"][2] for i in f], **kw)
        if gt is None or len(rows) > len(gt):
            gt = rows
    ax[1].plot([r["frame"] for r in gt], [r["gt_centre_cam_m"][2] for r in gt], color="#222222", lw=2.2, label="GT（仅评估）")
    ax[0].set_ylabel("物体中心误差 (mm)"); ax[0].set_yscale("log")
    ax[1].set_ylabel("离相机距离 z (m)"); ax[1].set_xlabel("帧号（30 帧 = 1 秒）")
    ax[0].set_title(f"{case}：各跟踪版本的误差（GT 仅用于评估）", loc="left", fontsize=12)
    for a in ax:
        a.grid(alpha=.25); a.spines[["top", "right"]].set_visible(False); a.legend(frameon=False, fontsize=9, loc="best")
    fig.tight_layout(); fig.savefig(out)


if __name__ == "__main__":
    main(*sys.argv[1:])
