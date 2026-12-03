"""Shared causal, receiver-local policy features and measured safety broadcasts."""

from dataclasses import dataclass
import math

import numpy as np

from .geometry import rotate, to_local
from .observation import critic_state_dim
from .task import assess_ring, ring_deficits
from .vo_guidance import depth_separated, dimensions


TEAM_OBSERVATION_VERSION = "typed_set_causal_target_v1"
VELOCITY_SCALE = 1.5  # m/s
OWN_FIELDS = (
    "active", "surface", "surge_fraction", "sway_fraction", "yaw_fraction",
    "sin_heading", "cos_heading", "target_local_x_over_world", "target_local_y_over_world",
    "left_over_world", "right_over_world", "bottom_over_world", "top_over_world",
    "previous_force_fraction", "previous_moment_fraction", "previous_action_valid", "remaining_fraction",
)
PEER_FIELDS = (
    "valid", "surface", "surfaced", "local_x_over_world", "local_y_over_world",
    "local_relative_vx_over_1p5", "local_relative_vy_over_1p5", "fresh", "age_fraction",
)
RING_FIELDS = ("radius_deficit", "gap_deficit", "hull_deficit", "valid", "available")
RING_FEATURES = tuple(f"{role}.{name}" for role in ("usv", "auv") for name in RING_FIELDS)
TASK_FIELDS = (
    "signed_radius_offset", "band_error", "radial_approach_over_1p5",
    "local_target_relative_vx_over_1p5", "local_target_relative_vy_over_1p5", "target_velocity_valid",
    "surge_fraction", "sway_fraction", "yaw_fraction",
    *RING_FEATURES, "both_rings_geometric_valid", "both_rings_available",
    "minimum_observed_clearance_over_5", "peer_coverage", "peer_mean_age_fraction",
)
BOTTLENECK_FIELDS = (*RING_FEATURES, "minimum_clearance_over_5", "safe_clearance", "both_rings_valid")
SAFETY_VESSEL_FIELDS = ("active", "x_m", "y_m", "surge_mps", "sway_mps", "yaw_rad_s", "heading_rad")
SAFETY_TARGET_FIELDS = ("target_x_m", "target_y_m", "target_vx_mps", "target_vy_mps", "velocity_valid")


class TeamLayout:
    def __init__(self, config):
        env, ship = (config[key] for key in ("env", "ship"))
        self.surface_count = env["num_surface_blue"]
        self.agents = self.surface_count + env["num_submarines"]
        self.peer_count = self.agents - 1
        self.limits = np.array(
            [[ship["max_surge_force"], ship["max_yaw_moment"]]] * self.surface_count
            + [[ship["submarine_dynamics"]["max_surge_force"],
                ship["submarine_dynamics"]["max_yaw_moment"]]] * env["num_submarines"],
            dtype=np.float32,
        )
        self.local_fields = OWN_FIELDS + tuple(
            f"reef_{reef['name']}.{value}" for reef in config["reefs"]
            for value in ("x_over_world", "y_over_world", "center_clearance_over_world")
        )
        self.task_slice = slice(len(self.local_fields), len(self.local_fields) + len(TASK_FIELDS))
        self.peer_slice = slice(self.task_slice.stop, self.task_slice.stop + self.peer_count * len(PEER_FIELDS))
        self.actor_dim = self.peer_slice.stop
        self.arrival_window = math.ceil(config["task"]["success_hold_seconds"] / env["dt"])
        self.previous_slice = slice(
            critic_state_dim(self.agents, len(config["reefs"]), self.arrival_window),
            critic_state_dim(self.agents, len(config["reefs"]), self.arrival_window) + 2 * self.agents,
        )
        self.action_valid_slice = slice(self.previous_slice.stop, self.previous_slice.stop + self.agents)
        self.bottleneck_slice = slice(self.action_valid_slice.stop, self.action_valid_slice.stop + len(BOTTLENECK_FIELDS))
        self.critic_dim = self.bottleneck_slice.stop
        self.safety_context_dim = self.agents * len(SAFETY_VESSEL_FIELDS) + len(SAFETY_TARGET_FIELDS)

    @property
    def schema(self):
        fields = [*self.local_fields, *("z." + name for name in TASK_FIELDS),
                  *(f"peer_{i}.{name}" for i in range(self.peer_count) for name in PEER_FIELDS)]
        return dict(version=TEAM_OBSERVATION_VERSION, fields=fields, actor_dim=self.actor_dim,
                    base_obs=self.actor_dim, frame_dim=self.actor_dim, critic_dim=self.critic_dim,
                    critic_arrival_window_steps=self.arrival_window,
                    z_fields=list(TASK_FIELDS), z_range=[self.task_slice.start, self.task_slice.stop],
                    peer_range=[self.peer_slice.start, self.peer_slice.stop], peer_fields=list(PEER_FIELDS),
                    critic_action_range=[self.previous_slice.start, self.previous_slice.stop],
                    critic_action_valid_range=[self.action_valid_slice.start, self.action_valid_slice.stop],
                    critic_bottleneck_range=[self.bottleneck_slice.start, self.bottleneck_slice.stop],
                    bottleneck_fields=list(BOTTLENECK_FIELDS),
                    safety_context_dim=self.safety_context_dim,
                    safety_vessel_fields=list(SAFETY_VESSEL_FIELDS),
                    safety_target_fields=list(SAFETY_TARGET_FIELDS),
                    age_unit="fraction_of_max_age_seconds", physical_time_unit="seconds")


@dataclass(frozen=True)
class Measurements:
    """One current frame of self telemetry, target detections and delivered packets.

    The safety coordinator separately consumes a joint broadcast of the same current
    self telemetry and target detections. The policy receives only each local row.
    """

    time_seconds: float
    vessels: list
    active: np.ndarray
    target_local_xy: np.ndarray
    peers: dict
    fresh: np.ndarray
    previous_actions: np.ndarray
    previous_action_valid: np.ndarray


def from_environment(env):
    vessels = env.friendly_states()
    active = env.agent_active_mask()
    return Measurements(
        time_seconds=env.step_count * env.dt, vessels=vessels, active=active,
        target_local_xy=np.stack([to_local(env.reference_position - ship.pos, ship.heading) for ship in vessels]),
        peers=env.communication.cache, fresh=env.communication.fresh,
        previous_actions=env.last_executed_actions,
        previous_action_valid=active * env.previous_execution_valid,
    )


def bottleneck(env):
    active = env.agent_active_mask().astype(bool)
    values = []
    for role, group in env.role_slices.items():
        ring = env.formation[role]
        values.extend([*ring_deficits(ring, role, env.config["task"]), float(ring.valid), float(active[group].all())])
    clearance = env._minimum_clearance()
    safe = env.formation_safe(env.terminal_reason)
    return [*values, float(np.clip(clearance / 5., -1., 1.)), float(safe),
            float(safe and all(ring.valid for ring in env.formation.values()))]


class TeamSensing:
    def __init__(self, config):
        self.layout = TeamLayout(config)
        self.config = config
        self.world = np.asarray(config["env"]["world_size"], dtype=float)
        self.scale = float(self.world.max())
        self.dt = config["env"]["dt"]
        self.duration = self.dt * config["env"]["max_steps"]
        self.age_limit = config["communication"]["max_age_seconds"]
        self.separated = depth_separated(config)
        self.reefs = [(np.asarray(reef["center"], dtype=float), reef["radius"]) for reef in config["reefs"]]
        self.shallow = config["depth"]["reef_shallow_buffer_m"]
        self.hull_radii = np.asarray([.5 * math.hypot(*dimensions(config, surface)) for surface in (True, False)])
        ship = config["ship"]
        self.surge_limits = [ship["max_speed_blue"], ship["max_speed_submarine"]]
        self.sway_limit, self.yaw_limit = ship["max_sway_speed"], ship["max_yaw_rate"]
        self.lead_speed_limit = math.hypot(config["reference"]["max_speed_mps"], self.sway_limit)
        self.reset()

    def reset(self):
        self._previous_xy = None
        self._previous_time = None
        self._previous_active = None
        self._velocity = np.zeros((self.layout.agents, 2), dtype=float)
        self._velocity_valid = np.zeros(self.layout.agents, dtype=bool)

    def _target_motion(self, xy, active, now):
        if self._previous_time is not None and now < self._previous_time:
            raise ValueError("reset the target estimator before starting a new episode")
        if now != self._previous_time:
            if self._previous_time is not None:
                velocity = (xy - self._previous_xy) / (now - self._previous_time)
                norm = np.linalg.norm(velocity, axis=1, keepdims=True)
                speed_factor = np.minimum(1., self.lead_speed_limit / np.maximum(norm, 1.e-8))
                self._velocity_valid = active & self._previous_active
                self._velocity = velocity * speed_factor * self._velocity_valid[:, None]
            self._previous_time, self._previous_xy, self._previous_active = now, xy.copy(), active.copy()
        return self._velocity, self._velocity_valid

    def encode(self, measurements):
        layout, m = self.layout, measurements
        if len(m.vessels) != layout.agents:
            raise ValueError("measurements must contain a self report for every vessel")
        active = np.asarray(m.active, dtype=bool)
        previous = np.asarray(m.previous_actions) / layout.limits
        local_target = np.asarray(m.target_local_xy)
        if (active.shape != (layout.agents,) or previous.shape != (layout.agents, 2)
                or local_target.shape != (layout.agents, 2)
                or np.asarray(m.previous_action_valid).shape != active.shape):
            raise ValueError("invalid current self/target measurement dimensions")
        position = np.stack([ship.pos for ship in m.vessels])
        xy = np.stack([p + rotate(relative, vessel.heading)
                       for p, relative, vessel in zip(position, local_target, m.vessels)])
        velocity, valid = self._target_motion(xy, active, m.time_seconds)
        observations = np.zeros((layout.agents, layout.actor_dim), dtype=np.float32)
        for receiver, ship in enumerate(m.vessels):
            row = self._encode_receiver(receiver, m, ship, xy[receiver], velocity[receiver], valid[receiver],
                                        previous[receiver], active[receiver])
            observations[receiver] = row

        # This is a documented current-time safety broadcast, separate from Actor and Critic.
        reports = [[float(active[i]), *ship.pos, *ship.body_velocity, ship.heading]
                   for i, ship in enumerate(m.vessels)]
        reporting = active if active.any() else np.ones(layout.agents, dtype=bool)
        keep = valid & active
        measured_velocity = velocity[keep].mean(axis=0) if keep.any() else np.zeros(2)
        target = [*xy[reporting].mean(axis=0), *measured_velocity, float(keep.any())]
        safety = np.array([*np.asarray(reports).ravel(), *target], dtype=np.float32)
        if not np.isfinite(observations).all() or not np.isfinite(safety).all():
            raise ValueError("nonfinite team observation or safety broadcast")
        return observations, safety

    def _encode_receiver(self, receiver, m, own, target_xy, target_velocity, velocity_valid, previous, active):
        layout = self.layout
        surface = receiver < layout.surface_count
        role = 0 if surface else 1
        local_target = np.asarray(m.target_local_xy[receiver])
        surge = own.speed / self.surge_limits[role]
        sway, yaw = own.sway_speed / self.sway_limit, own.yaw_rate / self.yaw_limit
        x, y = own.pos
        local = [
            float(active), float(surface), surge, sway, yaw, math.sin(own.heading), math.cos(own.heading),
            *(local_target / self.scale), x / self.scale, (self.world[0] - x) / self.scale,
            y / self.scale, (self.world[1] - y) / self.scale, *previous,
            float(m.previous_action_valid[receiver]), max(0., 1. - m.time_seconds / self.duration),
        ]
        own_radius = self.hull_radii[role]
        clearance = min(x, y, self.world[0] - x, self.world[1] - y) - own_radius
        if surface or not self.separated:
            clearance = min(clearance, np.linalg.norm(local_target) - own_radius - self.hull_radii[0])
        for center, radius in self.reefs:
            offset = center - own.pos
            distance = np.linalg.norm(offset)
            local.extend([*(to_local(offset, own.heading) / self.scale), (distance - radius) / self.scale])
            clearance = min(clearance, distance - radius - self.shallow - own_radius)

        peer_rows = []
        ring_points = [[], []]
        if active:
            ring_points[role].append(own.pos)
        ages = []
        for sender in range(layout.agents):
            if sender == receiver:
                continue
            packet = m.peers.get((receiver, sender)) if active else None
            age = max(0., m.time_seconds - packet.send_step * self.dt) if packet is not None else 0.
            if packet is None or age > self.age_limit + 1.e-8:
                peer_rows.extend([0.] * len(PEER_FIELDS))
                continue
            peer_surface = sender < layout.surface_count
            peer_role = 0 if peer_surface else 1
            ring_points[peer_role].append(packet.position)
            offset = packet.position - own.pos
            if peer_role == role or not self.separated:
                clearance = min(clearance, np.linalg.norm(offset) - own_radius - self.hull_radii[peer_role])
            ages.append(min(1., age / self.age_limit))
            peer_rows.extend([1., float(peer_surface), float(packet.surfaced),
                              *(to_local(offset, own.heading) / self.scale),
                              *(to_local(packet.velocity - own.velocity, own.heading) / VELOCITY_SCALE),
                              float(m.fresh[receiver, sender]), ages[-1]])

        task = self.config["task"]
        own_role = "usv" if surface else "auv"
        radius, tolerance = (task[f"{own_role}_radius_m"], task[f"{own_role}_radius_tolerance_m"])
        distance = np.linalg.norm(local_target)
        relative_velocity = (to_local(target_velocity - own.velocity, own.heading)
                             if velocity_valid else np.zeros(2))
        approach = -(local_target @ relative_velocity) / max(distance, 1.e-8)
        z = [np.clip((distance - radius) / radius, -1., 1.),
             min(1., max(0., abs(distance - radius) - tolerance) / radius),
             approach / VELOCITY_SCALE, *(relative_velocity / VELOCITY_SCALE),
             float(velocity_valid), surge, sway, yaw]
        both_available, both_valid = True, True
        for label, points in zip(("usv", "auv"), ring_points):
            if len(points) == 3:
                ring = assess_ring(target_xy, np.asarray(points), np.ones(3, bool), label, task,
                                   self.config["reward"]["geometry"])
                z.extend([*ring_deficits(ring, label, task), float(ring.valid), 1.])
                both_valid &= ring.valid
            else:
                z.extend([0.] * len(RING_FIELDS))
                both_available = both_valid = False
        z.extend([float(both_valid), float(both_available), np.clip(clearance / 5., -1., 1.),
                  len(ages) / layout.peer_count, float(np.mean(ages)) if ages else 0.])
        return [*local, *z, *peer_rows]
