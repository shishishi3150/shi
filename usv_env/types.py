from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .task import RingAssessment


@dataclass
class ShipState:
    pos: np.ndarray
    speed: float
    heading: float
    yaw_rate: float
    unit_type: str
    surfaced: bool = True
    sway_speed: float = 0.0

    @property
    def body_velocity(self) -> np.ndarray:
        """Return the 3-DOF body velocity ``[surge, sway, yaw_rate]``."""

        return np.asarray(
            [self.speed, self.sway_speed, self.yaw_rate], dtype=np.float64
        )

    @property
    def ground_speed(self) -> float:
        """Return the translational speed magnitude ``sqrt(u^2 + v^2)``."""

        return float(np.hypot(self.speed, self.sway_speed))

    @property
    def velocity(self) -> np.ndarray:
        cosine = float(np.cos(self.heading))
        sine = float(np.sin(self.heading))
        return np.asarray(
            [
                cosine * float(self.speed) - sine * float(self.sway_speed),
                sine * float(self.speed) + cosine * float(self.sway_speed),
            ],
            dtype=np.float32,
        )


@dataclass
class EnvInfo:
    step: int
    success: bool
    hold_steps: int
    ring_assessments: dict[str, RingAssessment] = field(default_factory=dict)
    first_formation_step: int | None = None
    first_formation_time_s: float | None = None
    joint_valid_fraction: float = 0.
    post_formation_valid_fraction: float | None = None
    recent_formation_valid_fraction: float = 0.
    joint_hold_max_seconds: float = 0.
    safe_hold: bool = False
    reference_arrived: bool = False
    collision: bool = False
    boundary_violation: bool = False
    terminated: bool = False
    truncated: bool = False
    timeout: bool = False
    terminal_reason: str = ""
    collision_pair: str = ""
    reward_terms: dict[str, Any] = field(default_factory=dict)
    safety_diagnostics: dict[str, Any] = field(default_factory=dict)
    terminal_observation: np.ndarray | None = None
    terminal_state: np.ndarray | None = None
