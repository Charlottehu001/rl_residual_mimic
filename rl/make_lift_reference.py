"""Create a transparent synthetic grasp-and-lift reference for pipeline tests.

This is deliberately *not* human demonstration data.  It is a small,
inspectable stand-in that lets us test the WP4-to-WP5 file contract before the
perception and retargeting modules are connected.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from rl.reference_trajectory import ReferenceTrajectory
from rl.tracking_reward import gaussian_tracking_reward


def build_reference(dt: float = 0.02) -> ReferenceTrajectory:
    """Create approach, close, lift, and hold phases for Isaac Lab's cube scene."""
    time_s = np.arange(0.0, 4.0 + dt * 0.5, dt)
    count = len(time_s)
    tcp_pos = np.zeros((count, 3), dtype=np.float32)
    object_pos = np.tile(np.array([0.50, 0.0, 0.055], dtype=np.float32), (count, 1))
    width = np.full(count, 0.085, dtype=np.float32)
    phase = np.zeros(count, dtype=np.int64)

    for index, now in enumerate(time_s):
        if now < 1.5:  # approach above the cube
            alpha = now / 1.5
            tcp_pos[index] = [0.40 + 0.10 * alpha, 0.0, 0.35 - 0.22 * alpha]
            phase[index] = 0
        elif now < 2.0:  # close fingers while holding position
            tcp_pos[index] = [0.50, 0.0, 0.13]
            width[index] = 0.085 * (1.0 - (now - 1.5) / 0.5)
            phase[index] = 1
        else:  # lift and hold: the desired object follows the grasp point
            alpha = min((now - 2.0) / 1.0, 1.0)
            height = 0.13 + 0.15 * alpha
            tcp_pos[index] = [0.50, 0.0, height]
            object_pos[index, 2] = 0.055 + 0.15 * alpha
            width[index] = 0.0
            phase[index] = 2 if now < 3.0 else 3

    quat = np.tile(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), (count, 1))
    return ReferenceTrajectory(time_s, tcp_pos, quat, width, object_pos, quat.copy(), phase)


def plot_reference(reference: ReferenceTrajectory, output: Path) -> None:
    """Render the three concepts the first RL task will observe and reward."""
    labels = ["approach", "close", "lift", "hold"]
    fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True, constrained_layout=True)
    axes[0].plot(reference.time_s, reference.tcp_pos_m[:, 2], label="TCP target height", linewidth=2)
    axes[0].plot(reference.time_s, reference.object_pos_m[:, 2], label="Object target height", linewidth=2)
    axes[0].set_ylabel("height (m)")
    axes[0].legend()
    axes[0].grid(alpha=0.3)
    axes[1].plot(reference.time_s, reference.gripper_width_m * 1000, color="tab:orange", linewidth=2)
    axes[1].set_ylabel("gripper width (mm)")
    axes[1].grid(alpha=0.3)
    axes[2].step(reference.time_s, reference.phase, where="post", color="tab:green", linewidth=2)
    axes[2].set_yticks(range(4), labels)
    axes[2].set_ylabel("phase")
    axes[2].set_xlabel("time (s)")
    axes[2].grid(alpha=0.3)
    fig.suptitle("Synthetic reference trajectory: targets for WP5")
    fig.savefig(output, dpi=160)
    plt.close(fig)


def plot_reward_curve(output: Path) -> None:
    """Show how physically meaningful object error becomes a PPO reward term."""
    error_mm = np.linspace(0.0, 100.0, 300)
    fig, axis = plt.subplots(figsize=(8, 4.5), constrained_layout=True)
    for scale_mm, color in ((10.0, "tab:red"), (30.0, "tab:blue"), (50.0, "tab:green")):
        axis.plot(
            error_mm,
            gaussian_tracking_reward(error_mm / 1000.0, scale_mm / 1000.0),
            label=f"scale = {scale_mm:.0f} mm",
            color=color,
            linewidth=2,
        )
    axis.axvline(20.0, linestyle="--", color="black", alpha=0.5, label="20 mm example error")
    axis.set(xlabel="object position error (mm)", ylabel="tracking reward", ylim=(-0.02, 1.05))
    axis.grid(alpha=0.3)
    axis.legend()
    axis.set_title("Object tracking reward: exp(-(error / scale)^2)")
    fig.savefig(output, dpi=160)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/reference_demo"))
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    reference = build_reference()
    reference.save(args.output_dir / "reference.npz")
    plot_reference(reference, args.output_dir / "reference_overview.png")
    plot_reward_curve(args.output_dir / "position_reward_curve.png")
    print(f"Wrote {args.output_dir / 'reference.npz'}")
    print(f"Wrote {args.output_dir / 'reference_overview.png'}")
    print(f"Wrote {args.output_dir / 'position_reward_curve.png'}")


if __name__ == "__main__":
    main()
