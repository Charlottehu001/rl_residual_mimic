"""Observation terms that expose selected future reference frames to a policy."""

from __future__ import annotations

import torch


def reference_future_targets(env, command_name: str, steps_ahead: tuple[int, ...] = (0, 5, 15)) -> torch.Tensor:
    """Concatenate current/future targets so a policy knows what comes next."""
    command = env.command_manager._terms[command_name]
    return torch.cat([command.future_command(step) for step in steps_ahead], dim=1)
