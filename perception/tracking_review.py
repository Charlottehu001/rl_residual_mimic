"""Review saved per-physics-step tracking evidence; never reads dataset annotations."""
import argparse
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties

PHASES = {"settle": "物体落稳", "approach_above": "到达上方", "descend": "下降接近", "close": "闭合", "lift": "抬升", "hold": "保持", "release": "张开", "after_release": "释放后"}
FONT = FontProperties(fname="/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")

def review(folder):
    folder = folder.resolve()
    allowed = Path("artifacts/rgb_only").resolve()
    if not folder.is_relative_to(allowed):
        raise ValueError("Only RGB-pipeline trial artifacts are allowed")
    protocol = json.loads((folder / "protocol.json").read_text())
    limits = np.array(protocol["arm_soft_limits_rad"])
    names = protocol["arm_joint_names"]
    records, summaries = [], {}
    for phase in PHASES:
        path = folder / (phase + "_physics.json")
        if not path.exists():
            continue
        rows = json.loads(path.read_text())
        if not rows:
            raise ValueError("Empty physics trace")
        errors = np.array([r["tcp_position_error_m"] for r in rows])
        q = np.array([r["arm_position_rad"] for r in rows])
        raw = np.array([r["arm_raw_target_rad"] for r in rows])
        clipped = np.clip(raw, limits[:, 0], limits[:, 1])
        targets = np.array([r["arm_target_rad"] for r in rows])
        if not np.allclose(targets, clipped, atol=1e-6):
            raise ValueError("Logged IK clamps do not match applied position targets")
        clamps = np.array([r["arm_clamped"] for r in rows])
        if not np.isfinite(errors).all() or not np.isfinite(q).all():
            raise ValueError("Nonfinite state")
        last = rows[-1]
        summaries[phase] = {
            "samples": len(rows),
            "final_tcp_position_error_mm": (errors[-1] * 1000).tolist(),
            "final_tcp_horizontal_error_mm": float(np.linalg.norm(errors[-1, :2]) * 1000),
            "final_tcp_rotation_error_deg": last["tcp_rotation_error_deg"],
            "clamped_samples_per_joint": dict(zip(names, clamps.sum(0).tolist())),
            "final_joint_limit_margin_deg": np.rad2deg(np.minimum(q[-1] - limits[:, 0], limits[:, 1] - q[-1])).tolist(),
            "final_joint_target_error_deg": np.rad2deg(q[-1] - targets[-1]).tolist(),
            "final_object_bottom_mm": last["object_bottom_m"] * 1000,
            "final_pad_gap_mm": last["measured_pad_gap_m"] * 1000,
        }
        records.extend(rows)
    if not records:
        raise ValueError("No completed phase traces")
    t = np.array([r["simulator_time_s"] for r in records])
    if np.any(np.diff(t) <= 0):
        raise ValueError("Non-monotonic physics sample times")
    errors = np.array([r["tcp_position_error_m"] for r in records]) * 1000
    fig, axes = plt.subplots(3, 1, figsize=(11, 8), sharex=True, layout="constrained")
    for i, axis in enumerate("XYZ"):
        axes[0].plot(t, errors[:, i], label=axis)
    axes[0].set_ylabel("实际减指令 / mm", fontproperties=FONT)
    axes[0].legend(loc="upper right")
    axes[0].axhline(0, c="gray", lw=.6)
    axes[1].plot(t, [r["tcp_rotation_error_deg"] for r in records], c="#d68128")
    axes[1].set_ylabel("朝向差 / 度", fontproperties=FONT)
    clamps = np.array([r["arm_clamped"] for r in records])
    axes[2].plot(t, clamps.sum(1), c="#a22c59")
    axes[2].set_ylabel("超出限制的关节数", fontproperties=FONT)
    axes[2].set_xlabel("仿真时间 / 秒", fontproperties=FONT)
    seen = set()
    for r in records:
        if r["phase"] in seen:
            continue
        seen.add(r["phase"])
        x = r["simulator_time_s"]
        for ax in axes:
            ax.axvline(x, c="gray", alpha=.3)
        axes[0].text(x, .98, PHASES[r["phase"]], transform=axes[0].get_xaxis_transform(), fontproperties=FONT, va="top", fontsize=9)
    for ax in axes:
        ax.grid(alpha=.2)
    fig.suptitle("真实逐物理步诊断：位置、朝向和关节限制（200 Hz）", fontproperties=FONT)
    fig.savefig(folder / "tracking_diagnostic.png", dpi=140)
    plt.close(fig)
    chosen = np.flatnonzero(clamps.any(0))
    if not len(chosen):
        chosen = np.array([6])
    fig, axes = plt.subplots(len(chosen), 1, figsize=(11, max(3, 2.6 * len(chosen))), squeeze=False, layout="constrained")
    q = np.array([r["arm_position_rad"] for r in records])
    raw = np.array([r["arm_raw_target_rad"] for r in records])
    for idx, ax in zip(chosen, axes[:, 0]):
        ax.plot(t, np.rad2deg(q[:, idx]), label="实际转角")
        ax.plot(t, np.rad2deg(raw[:, idx]), label="限制前目标", alpha=.7)
        for bound in limits[idx]:
            ax.axhline(np.rad2deg(bound), c="red", ls="--")
        ax.set_ylabel(names[idx] + " / 度", fontproperties=FONT)
        ax.legend(prop=FONT)
        ax.grid(alpha=.2)
    axes[-1, 0].set_xlabel("仿真时间 / 秒；红虚线为允许范围", fontproperties=FONT)
    fig.savefig(folder / "joint_limits.png", dpi=140)
    plt.close(fig)
    output = {"trial": str(folder), "phases": summaries, "sample_count": len(records),
              "input_kind": "simulator diagnostic state only; no dataset GT", "not_a_contact_measurement": True,
              "metric_scope": "command tracking in the assumed simulation, not RGB reconstruction accuracy"}
    (folder / "tracking_summary.json").write_text(json.dumps(output, indent=2))
    print(json.dumps(output, indent=2))

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("trial", type=Path)
    review(parser.parse_args().trial)
