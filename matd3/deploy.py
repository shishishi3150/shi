"""Deployment API for the five-group policies and their safety coordinator."""

from dataclasses import dataclass

import numpy as np

from usv_env.team_observation import Measurements, TeamSensing
from .checkpoint import load_policy


@dataclass(frozen=True)
class DeploymentAction:
    raw: np.ndarray
    executed: np.ndarray
    diagnostics: dict


class TeamDeployment:
    def __init__(self, checkpoint, device="cpu"):
        self.policy, _ = load_policy(checkpoint, device, legacy=False)
        config = self.policy.runtime_config
        self.sensing = TeamSensing(config)
        self.projector = None
        if config["mechanisms"]["reachable_vo"]:
            from usv_env.reachable_vo import get_projector
            self.projector = get_projector(config)

    def reset(self):
        self.sensing.reset()

    def act(self, measurements: Measurements, *, command_available=None) -> DeploymentAction:
        """Return commands only for active lanes controlled by this coordinator."""
        observation, context = self.sensing.encode(measurements)
        active = np.asarray(measurements.active, dtype=bool)
        available = np.ones_like(active) if command_available is None else np.asarray(command_available, dtype=bool)
        if available.shape != active.shape:
            raise ValueError("deployment command mask must have one flag per vessel")
        controlled = active & available
        raw = self.policy.act(observation) * controlled[:, None]
        if self.projector is None:
            return DeploymentAction(raw, raw.copy(), {"enabled": False, "method": "identity",
                                                       "controlled": controlled})
        executed, details = self.projector.project(context, raw, command_available=available)
        return DeploymentAction(raw, executed, details)
