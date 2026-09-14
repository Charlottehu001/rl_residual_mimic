"""Gym registration only; safe to import before Isaac Sim has launched."""

from __future__ import annotations

import gymnasium as gym


TASK_ID = "ResidualMimic-ReferenceLift-Franka-v0"

if TASK_ID not in gym.registry:
    gym.register(
        id=TASK_ID,
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        kwargs={
            "env_cfg_entry_point": "rl.isaac.reference_lift_env_cfg:ReferenceLiftEnvCfg",
            "rsl_rl_cfg_entry_point": (
                "isaaclab_tasks.manager_based.manipulation.lift.config.franka.agents."
                "rsl_rl_ppo_cfg:LiftCubePPORunnerCfg"
            ),
        },
        disable_env_checker=True,
    )
