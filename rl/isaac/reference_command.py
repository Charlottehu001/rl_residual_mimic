"""Reference trajectory command for Isaac Lab manager-based environments.

The command layout is fixed as
``tcp_pos(3), tcp_quat_wxyz(4), gripper_width(1), object_pos(3),
object_quat_wxyz(4), normalized_phase(1)``.  All poses are expressed in the
robot base frame, matching :mod:`rl.reference_trajectory`.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import MISSING
from pathlib import Path

import numpy as np
import torch

from isaaclab.managers import CommandTerm, CommandTermCfg
from isaaclab.utils import configclass

from rl.reference_trajectory import ReferenceTrajectory


@configclass
class ReferenceTrajectoryCommandCfg(CommandTermCfg):
    """Configuration for a finite reference trajectory sampled at control rate."""

    class_type: type = MISSING
    reference_path: str = MISSING
    control_dt_s: float = 0.02
    random_start: bool = False

    def __post_init__(self) -> None:
        self.class_type = ReferenceTrajectoryCommand
        # It is a finite episode target, never a periodically resampled goal.
        # CommandManager samples this range with ``Tensor.uniform_``, which
        # rejects infinity, so use a duration far beyond any practical run.
        self.resampling_time_range = (1.0e9, 1.0e9)


class ReferenceTrajectoryCommand(CommandTerm):
    """Expose current and future reference frames to an Isaac Lab environment."""

    cfg: ReferenceTrajectoryCommandCfg

    def __init__(self, cfg: ReferenceTrajectoryCommandCfg, env):
        super().__init__(cfg, env)
        reference = ReferenceTrajectory.load(Path(cfg.reference_path))
        self._frame_dt_s = float(np.median(np.diff(reference.time_s)))
        if abs(self._frame_dt_s - cfg.control_dt_s) > 1e-6:
            raise ValueError(
                f"Reference dt ({self._frame_dt_s:.6f}s) must equal environment control dt ({cfg.control_dt_s:.6f}s)."
            )
        self._length = len(reference.time_s)
        self._start_index = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self._command = torch.empty(self.num_envs, 16, dtype=torch.float32, device=self.device)
        self._reference = {
            "tcp_pos": torch.as_tensor(reference.tcp_pos_m, dtype=torch.float32, device=self.device),
            "tcp_quat": torch.as_tensor(reference.tcp_quat_wxyz, dtype=torch.float32, device=self.device),
            "width": torch.as_tensor(reference.gripper_width_m, dtype=torch.float32, device=self.device),
            "object_pos": torch.as_tensor(reference.object_pos_m, dtype=torch.float32, device=self.device),
            "object_quat": torch.as_tensor(reference.object_quat_wxyz, dtype=torch.float32, device=self.device),
            "phase": torch.as_tensor(reference.phase, dtype=torch.float32, device=self.device),
        }
        self._max_phase = max(1.0, float(reference.phase.max()))

    @property
    def command(self) -> torch.Tensor:
        return self._command

    def future_command(self, steps_ahead: int) -> torch.Tensor:
        """Return a future target, clamped to the final demonstration frame."""
        return self._compose(self._frame_indices(steps_ahead))

    def _frame_indices(self, steps_ahead: int = 0) -> torch.Tensor:
        elapsed = self._env.episode_length_buf + steps_ahead
        return torch.clamp(self._start_index + elapsed, max=self._length - 1)

    def _compose(self, indices: torch.Tensor) -> torch.Tensor:
        return torch.cat(
            (
                self._reference["tcp_pos"][indices],
                self._reference["tcp_quat"][indices],
                self._reference["width"][indices, None],
                self._reference["object_pos"][indices],
                self._reference["object_quat"][indices],
                (self._reference["phase"][indices, None] / self._max_phase),
            ),
            dim=1,
        )

    def _update_metrics(self) -> None:
        pass

    def _resample_command(self, env_ids: Sequence[int]) -> None:
        if self.cfg.random_start:
            self._start_index[env_ids] = torch.randint(self._length, (len(env_ids),), device=self.device)
        else:
            self._start_index[env_ids] = 0

    def _update_command(self) -> None:
        self._command[:] = self._compose(self._frame_indices())
