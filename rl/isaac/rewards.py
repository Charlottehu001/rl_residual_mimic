"""Reference-tracking reward terms for the Isaac Lab environment."""

from __future__ import annotations

import torch

from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.math import subtract_frame_transforms


def object_reference_position_tracking(
    env, scale_m: float, command_name: str, robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
) -> torch.Tensor:
    """Gaussian reward for object position in the robot base frame."""
    robot = env.scene[robot_cfg.name]
    object = env.scene[object_cfg.name]
    object_pos_b, _ = subtract_frame_transforms(
        robot.data.root_pos_w, robot.data.root_quat_w, object.data.root_pos_w
    )
    target_pos_b = env.command_manager.get_command(command_name)[:, 8:11]
    squared_error = torch.sum(torch.square((object_pos_b - target_pos_b) / scale_m), dim=1)
    return torch.exp(-squared_error)
