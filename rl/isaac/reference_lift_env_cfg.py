"""Franka Lift environment whose object target advances along ``reference.npz``."""

from __future__ import annotations

from pathlib import Path

from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.utils import configclass
from isaaclab_tasks.manager_based.manipulation.lift.config.franka.joint_pos_env_cfg import FrankaCubeLiftEnvCfg

from rl.isaac import observations, rewards
from rl.isaac.reference_command import ReferenceTrajectoryCommandCfg


REFERENCE_PATH = Path(__file__).resolve().parents[2] / "artifacts/reference_demo/reference.npz"


@configclass
class ReferenceLiftEnvCfg(FrankaCubeLiftEnvCfg):
    """A first trajectory-conditioned PPO task built on Isaac Lab's Franka lift scene."""

    def __post_init__(self) -> None:
        super().__post_init__()
        self.commands.object_pose = ReferenceTrajectoryCommandCfg(
            reference_path=str(REFERENCE_PATH), control_dt_s=self.sim.dt * self.decimation, random_start=False
        )
        # A reference trajectory includes the initial object state.  The stock
        # Lift task randomizes that state independently, which would make the
        # frame-zero target physically inconsistent.  Later domain
        # randomization must transform the reference and object together.
        self.events.reset_object_position = None
        self.observations.policy.future_reference = ObsTerm(
            func=observations.reference_future_targets,
            params={"command_name": "object_pose", "steps_ahead": (0, 5, 15)},
        )
        self.rewards.object_goal_tracking = None
        self.rewards.object_goal_tracking_fine_grained = None
        self.rewards.object_reference_tracking = RewTerm(
            func=rewards.object_reference_position_tracking,
            params={"scale_m": 0.03, "command_name": "object_pose"},
            weight=20.0,
        )
