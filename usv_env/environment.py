"""Six-vessel cooperative formation around a surface reference vessel."""
from collections import deque
from copy import deepcopy
import math
import time

import numpy as np

from .communication import CommunicationNetwork
from .config import is_team, named_seed, validate
from .dynamics import AUVDynamics3DOF, USVDynamics
from .geometry import (
    angle_of, boundary_clearance, capsule_circle_clearance, capsule_clearance,
    capsule_segment,
)
from .history import schema_for_counts
from .observation import build_actor_observation, build_critic_state, critic_state_dim
from .reference_navigation import ReferencePath, reference_action
from .reward import evaluate, snapshot
from .safety import path_contact
from .scene_config import sample_friendly_positions
from .task import assess_ring, ring_radii
from .types import EnvInfo, ShipState
from .vo_guidance import depth_separated
from .waves import RegularLinearWave


class FormationEnv:
    def __init__(self, config, seed=None):
        validate(config)
        self.config = deepcopy(config)
        self.seed = int(config["scenario"]["seed"] if seed is None else seed)
        env, ship, reference = (config[key] for key in ("env", "ship", "reference"))
        self.world_size = np.asarray(env["world_size"], dtype=np.float32)
        self.dt, self.max_steps = float(env["dt"]), int(env["max_steps"])
        self.num_surface_blue = int(env["num_surface_blue"])
        self.num_submarines = int(env["num_submarines"])
        self.num_friendly = self.num_agents = self.num_surface_blue + self.num_submarines
        self.surface_slice = slice(0, self.num_surface_blue)
        self.submarine_slice = slice(self.num_surface_blue, self.num_friendly)
        self.role_slices = {"usv": self.surface_slice, "auv": self.submarine_slice}

        self.surface_length = float(ship["surface_length_m"])
        self.surface_collision_width = float(ship["surface_collision_width_m"])
        self.submarine_length = float(ship["submarine_collision_length_m"])
        self.submarine_collision_width = float(ship["submarine_collision_width_m"])
        self.max_speed_by_type = {"surface": ship["max_speed_blue"], "submarine": ship["max_speed_submarine"]}
        self.max_yaw_rate = float(ship["max_yaw_rate"])
        self.max_sway_speed = float(ship["max_sway_speed"])
        self.surface_action_limit = np.array([ship["max_surge_force"], ship["max_yaw_moment"]], np.float32)
        sub = ship["submarine_dynamics"]
        self.submarine_action_limit = np.array([sub["max_surge_force"], sub["max_yaw_moment"]], np.float32)
        self.agent_action_limits = np.repeat(
            [self.surface_action_limit, self.submarine_action_limit],
            [self.num_surface_blue, self.num_submarines], axis=0,
        )
        self.action_dim = 2
        self.blue_dynamics = self._dynamics(USVDynamics, ship["dynamics"], self.max_speed_by_type["surface"],
                                            ship["blue_reverse_speed_ratio"], self.surface_action_limit)
        self.submarine_dynamics = self._dynamics(AUVDynamics3DOF, sub, self.max_speed_by_type["submarine"],
                                                 ship["submarine_reverse_speed_ratio"], self.submarine_action_limit)

        self.reefs = deepcopy(config["reefs"])
        buffer = config["depth"]["reef_shallow_buffer_m"]
        self._reef_circles = [(np.asarray(reef["center"]), reef["radius"] + buffer) for reef in self.reefs]
        self._depth_separated = depth_separated(config)
        self.reference_path = ReferencePath(self.config["reference"])
        self.reference_start, self.reference_goal = self.reference_path.start, self.reference_path.goal
        self.reference_dynamics = self._dynamics(
            USVDynamics, ship["dynamics"], reference["max_speed_mps"],
            ship["blue_reverse_speed_ratio"], self.surface_action_limit,
        )
        self._reference_hull_radius = .5 * math.hypot(self.surface_length, self.surface_collision_width)
        self._safety_margin = config["depth"]["horizontal_safety_margin_m"]
        self.ring_radii = ring_radii(config["task"])
        self.ring_tolerances = {role: config["task"][f"{role}_radius_tolerance_m"] for role in self.role_slices}
        self.required_hold_steps = math.ceil(config["task"]["success_hold_seconds"] / self.dt)
        self.observation_schema = schema_for_counts(self.num_friendly, len(self.reefs))
        self.team_sensing = None
        if is_team(config):
            from .team_observation import TeamSensing
            self.team_sensing = TeamSensing(self.config)
        self.team_layout = None if self.team_sensing is None else self.team_sensing.layout
        self.observation_dim = (self.observation_schema.sensor_dim if self.team_layout is None
                                else self.team_layout.actor_dim)
        self.critic_state_dim = self.state_dim = (
            critic_state_dim(self.num_friendly, len(self.reefs), self.required_hold_steps)
            if self.team_layout is None else self.team_layout.critic_dim
        )
        self._configured_active_mask = np.ones(self.num_friendly, np.float32)
        self._renderer = None
        self.reset()

    def _dynamics(self, cls, config, speed, reverse_ratio, limits):
        dynamics = cls(dt=self.dt, max_speed=speed, allow_reverse=self.config["ship"]["allow_reverse"],
                       reverse_speed_ratio=reverse_ratio, max_yaw_rate=self.max_yaw_rate,
                       max_sway_speed=self.max_sway_speed, max_surge_force=limits[0],
                       max_yaw_moment=limits[1], parameters=config["parameters"],
                       internal_substeps=config["internal_substeps"],
                       reference_max_acceleration=config["reference_max_acceleration"],
                       reference_max_yaw_acceleration=config["reference_max_yaw_acceleration"],
                       reference_sway_damping=config["reference_sway_damping"])
        dynamics.record_trajectory = True
        return dynamics

    def agent_active_mask(self):
        return self._agent_active_mask.copy()

    def set_active_agents(self, mask):
        mask = np.asarray(mask, np.float32)
        if mask.shape != (self.num_friendly,) or not np.isin(mask, (0, 1)).all():
            raise ValueError("invalid activity mask")
        self._configured_active_mask = mask.copy()

    def friendly_states(self):
        return self.blue_states + self.submarine_states

    def reset(self, seed=None, options=None):
        if seed is not None:
            self.seed = int(seed)
        rng = np.random.default_rng(named_seed(self.seed, "scenario"))
        starts = sample_friendly_positions(self.config, rng)

        def make_states(positions, kind):
            states = []
            for position in positions:
                position = np.asarray(position, np.float32)
                heading = angle_of(self.reference_start - position)
                states.append(ShipState(position, 0., heading, 0., kind, kind == "surface"))
            return states

        self.blue_states = make_states(starts[self.surface_slice], "surface")
        self.submarine_states = make_states(starts[self.submarine_slice], "submarine")
        self._agent_active_mask = self._configured_active_mask.copy()
        self.wave = RegularLinearWave.sample(self.config["wave"], named_seed(self.seed, "waves"))
        self.communication = CommunicationNetwork(self.num_friendly, self.config["communication"],
                                                   named_seed(self.seed, "peer_communication"), dt=self.dt)
        self.communication.reset(self.friendly_states(), active_mask=self._agent_active_mask)
        self.step_count = self.hold_steps = 0
        self.first_formation_step = None
        self.recent_formation = deque([False] * self.required_hold_steps, maxlen=self.required_hold_steps)
        self._valid_steps = self._post_formation_valid_steps = self._longest_hold_steps = 0
        self.terminal_reason = ""
        self._episode_done = False
        self.last_nominal_actions = np.zeros((self.num_friendly, self.action_dim), np.float32)
        self.last_safe_actions = self.last_nominal_actions.copy()
        self.last_executed_actions = self.last_nominal_actions.copy()
        self.safety_diagnostics = {}
        self._safety_projector = None
        self.previous_execution_valid = False
        if self.team_sensing is not None:
            self.team_sensing.reset()
        self.reference_state = ShipState(self.reference_start.copy(), 0., self.reference_path.heading(0.), 0., "surface")
        self._assess_formation(self.friendly_states())
        if self._minimum_clearance() < self._safety_margin:
            raise ValueError("sampled initial vessel pose lacks hull, reef or boundary clearance")
        if self._renderer is not None:
            self._renderer.reset_trails()
        return self._observations()

    @property
    def reference_position(self):
        return self.reference_state.pos

    def _advance_reference(self, states, now):
        previous = self.reference_state
        peers = [ship for i, ship in enumerate(states)
                 if self._agent_active_mask[i] and self._can_collide(ship, previous)]
        action = reference_action(previous, self.reference_path, now, self._reef_circles, peers,
                                  self.world_size, self._reference_hull_radius, self._safety_margin,
                                  self.reference_dynamics)
        flow = self.wave.horizontal_velocity(previous.pos, now)
        following = self.reference_dynamics.step(previous, action, flow)
        return following, self.reference_path.arrived(following)

    def _observations(self):
        if self.team_sensing is None:
            local = np.stack([build_actor_observation(self, i) for i in range(self.num_friendly)])
        else:
            from .team_observation import from_environment
            local, self.safety_context = self.team_sensing.encode(from_environment(self))
        return local, build_critic_state(self)

    def _capsule(self, ship):
        if ship.unit_type == "submarine":
            length, width = self.submarine_length, self.submarine_collision_width
        else:
            length, width = self.surface_length, self.surface_collision_width
        return capsule_segment(ship.pos, ship.heading, length, width)

    def _can_collide(self, first, second):
        return first.unit_type == second.unit_type or not self._depth_separated

    def _assess_formation(self, states):
        positions = np.stack([ship.pos for ship in states])
        active = self._agent_active_mask.astype(bool)
        criteria = self.config["task"]
        settings = self.config["reward"]["geometry"]
        self.formation = {
            role: assess_ring(self.reference_position, positions[group], active[group],
                              role, criteria, settings)
            for role, group in self.role_slices.items()
        }
        capsules = [self._capsule(ship) for ship in states]
        lead_capsule = self._capsule(self.reference_state)
        boundary, reefs = self._static_clearances(lead_capsule)
        self._reference_clearance = min([boundary, *reefs])
        self.clearances = []
        for i, capsule in enumerate(capsules):
            obstacle, reefs = self._static_clearances(capsule)
            if self._can_collide(states[i], self.reference_state):
                obstacle = min(obstacle, capsule_clearance(capsule, lead_capsule))
            peers = [
                (capsule_clearance(capsule, capsules[j]), float(np.linalg.norm(positions[i] - positions[j])))
                for j in range(self.num_friendly)
                if i != j and active[j] and self._can_collide(states[i], states[j])
            ]
            self.clearances.append((obstacle, reefs, peers))

    def _static_clearances(self, capsule):
        return (boundary_clearance(capsule, self.world_size),
                [capsule_circle_clearance(capsule, center, radius)
                 for center, radius in self._reef_circles])

    def _clearances(self, receiver):
        obstacle, reefs, peers = self.clearances[receiver]
        return [obstacle, *reefs, *(clearance for clearance, _ in peers)]

    def _minimum_clearance(self):
        friendly = min((min(self._clearances(i)) for i in np.flatnonzero(self._agent_active_mask)),
                       default=float(max(self.world_size)))
        return min(friendly, self._reference_clearance)

    def _contacts(self, old, new, previous_lead, next_lead):
        active = [int(i) for i in np.flatnonzero(self._agent_active_mask)]
        active.append(self.num_friendly)
        old, new = [*old, previous_lead], [*new, next_lead]
        labels = [str(i) for i in range(self.num_friendly)] + ["reference"]
        for offset, i in enumerate(active):
            if path_contact(self, old[i], new[i], obstacle="boundary"):
                return "out_of_bounds", f"{labels[i]}-boundary"
            for reef, circle in zip(self.reefs, self._reef_circles):
                if path_contact(self, old[i], new[i], obstacle=circle):
                    return "reef_collision", f'{labels[i]}-reef-{reef["name"]}'
            for j in active[offset + 1:]:
                if self._can_collide(new[i], new[j]) and path_contact(self, old[i], new[i], old[j], new[j]):
                    return "collision", f"{labels[i]}-{labels[j]}"
        return "", ""

    def learning_context(self):
        if self.team_layout is not None:
            return {"safety_context": self.safety_context.copy()}
        ages = [[] for _ in range(self.num_friendly)]
        for (receiver, _), packet in self.communication.cache.items():
            ages[receiver].append((self.step_count - packet.send_step) * self.dt)
        maximum_age = self.config["communication"]["max_age_seconds"]
        return {
            "phase_id": int(self.hold_steps > 0),
            "peer_available": [bool(values) for values in ages],
            "peer_age": [float(np.mean(values)) if values else maximum_age for values in ages],
            "peer_coverage": [len(values) / (self.num_friendly - 1) for values in ages],
            "safety_margin": [min(self._clearances(i)) for i in range(self.num_friendly)],
            "quality": float(np.mean([ring.quality for ring in self.formation.values()])),
        }

    def step(self, actions):
        started = time.perf_counter()
        if self._episode_done:
            raise RuntimeError("step called after terminal; reset required")
        actions = np.asarray(actions, dtype=np.float32)
        if actions.shape != self.agent_action_limits.shape:
            raise ValueError(f"expected physical actions {self.agent_action_limits.shape}")
        previous_reward = snapshot(self)
        if not np.isfinite(actions).all():
            return self._numerical_failure(previous_reward, started, "nonfinite_action")

        self.last_nominal_actions = actions.copy()
        if self.config["mechanisms"].get("reachable_vo", False):
            from .reachable_vo import get_projector
            if self._safety_projector is None:
                # The solver is stateless, so reuse the same configuration across episodes.
                self._safety_projector = get_projector(self.config)
            safe, self.safety_diagnostics = self._safety_projector.project(self.safety_context, actions)
        elif self.config["mechanisms"].get("safety_projection", False):
            from .vo_guidance import VOProjector
            if self._safety_projector is None:
                self._safety_projector = VOProjector(self)
            safe, self.safety_diagnostics = self._safety_projector.project(actions)
        else:
            safe = actions
            self.safety_diagnostics = {"enabled": False, "vo_time_s": 0.}
        if not np.isfinite(safe).all():
            return self._numerical_failure(previous_reward, started, "nonfinite_projected_action")
        self.last_safe_actions = np.clip(safe, -self.agent_action_limits, self.agent_action_limits)
        self.last_executed_actions = self.last_safe_actions * self._agent_active_mask[:, None]
        old = self.friendly_states()
        now = self.step_count * self.dt
        new = []
        for i, ship in enumerate(old):
            if not self._agent_active_mask[i]:
                new.append(ship)
                continue
            surface = i < self.num_surface_blue
            dynamics = self.blue_dynamics if surface else self.submarine_dynamics
            flow = self.wave.horizontal_velocity(ship.pos, now) if surface else None
            integrate = dynamics.step if self.team_layout is None else dynamics.step_compiled
            new.append(integrate(ship, self.last_executed_actions[i], flow))
        previous_lead = self.reference_state
        next_lead, arrived = self._advance_reference(old, now)
        if any(not np.isfinite([*ship.pos, *ship.body_velocity, ship.heading]).all()
               for ship in [*new, next_lead]):
            return self._numerical_failure(previous_reward, started, "nonfinite_integration")

        self.blue_states, self.submarine_states = new[self.surface_slice], new[self.submarine_slice]
        self.reference_state = next_lead
        self.previous_execution_valid = True
        if "predicted_positions" in self.safety_diagnostics:
            predicted = self.safety_diagnostics.pop("predicted_positions")
            self.safety_diagnostics["one_step_position_error_m"] = np.linalg.norm(
                np.stack([ship.pos for ship in new]) - predicted, axis=1) * self._agent_active_mask
        self.step_count += 1
        self.communication.step(new, self.step_count, active_mask=self._agent_active_mask)
        reason, pair = self._contacts(old, new, previous_lead, next_lead)
        self._assess_formation(new)
        safe_hold = self.formation_safe(reason)
        jointly_valid = safe_hold and all(ring.valid for ring in self.formation.values())
        self._record_formation_step(jointly_valid)
        if not reason:
            if arrived:
                fraction = sum(self.recent_formation) / self.required_hold_steps
                success = jointly_valid and fraction >= self.config["task"]["arrival_valid_fraction"]
                reason = "success" if success else "reference_arrived"
            elif self.step_count >= self.max_steps:
                reason = "timeout"
        return self._finish_step(previous_reward, started, reason, pair, safe_hold, arrived)

    def formation_safe(self, reason=""):
        return (reason not in ("collision", "reef_collision", "out_of_bounds", "numerical_error")
                and self._minimum_clearance() >= self._safety_margin)

    def _numerical_failure(self, previous_reward, started, category):
        self.previous_execution_valid = False
        self.step_count += 1
        self._record_formation_step(False)
        for actions in (self.last_nominal_actions, self.last_safe_actions, self.last_executed_actions):
            actions.fill(0.)
        self.safety_diagnostics = {"enabled": False, "vo_time_s": 0., "numerical_failure_category": category}
        return self._finish_step(previous_reward, started, "numerical_error", "", False, False)

    def _record_formation_step(self, jointly_valid):
        self.recent_formation.append(jointly_valid)
        self.hold_steps = self.hold_steps + 1 if jointly_valid else 0
        self._longest_hold_steps = max(self._longest_hold_steps, self.hold_steps)
        self._valid_steps += int(jointly_valid)
        if self.first_formation_step is not None:
            self._post_formation_valid_steps += int(jointly_valid)
        elif self.hold_steps == self.required_hold_steps:
            self.first_formation_step = self.step_count

    @property
    def first_formation_time_s(self):
        return None if self.first_formation_step is None else self.first_formation_step * self.dt

    def _finish_step(self, previous_reward, started, reason, pair, safe_hold, arrived):
        self.terminal_reason = reason
        self._episode_done = bool(reason)
        rewards, terms = evaluate(previous_reward, self, reason)
        terms.update(terminated=self._episode_done, truncated=False, timeout_flag=reason == "timeout",
                     bootstrap_mask=float(not self._episode_done))
        observations, state = self._observations()
        self.safety_diagnostics["minimum_actual_clearance"] = self._minimum_clearance()
        self.safety_diagnostics["environment_time_s"] = time.perf_counter() - started
        post_steps = self.step_count - (self.first_formation_step or self.step_count)
        info = EnvInfo(step=self.step_count, success=reason == "success", hold_steps=self.hold_steps,
                       first_formation_step=self.first_formation_step,
                       first_formation_time_s=self.first_formation_time_s,
                       joint_valid_fraction=self._valid_steps / self.step_count,
                       post_formation_valid_fraction=self._post_formation_valid_steps / post_steps if post_steps else None,
                       recent_formation_valid_fraction=sum(self.recent_formation) / self.required_hold_steps,
                       joint_hold_max_seconds=self._longest_hold_steps * self.dt,
                       ring_assessments=self.formation.copy(), safe_hold=bool(safe_hold),
                       reference_arrived=arrived, collision=reason in ("collision", "reef_collision"),
                       boundary_violation=reason == "out_of_bounds", terminated=self._episode_done,
                       timeout=reason == "timeout", terminal_reason=reason, collision_pair=pair,
                       reward_terms=terms, safety_diagnostics=deepcopy(self.safety_diagnostics))
        return observations, state, rewards, self._episode_done, info

    def render_frame(self):
        from .rendering import RenderFrame
        return RenderFrame(
            world_size=self.world_size, reefs=self.reefs,
            surface=self.blue_states, submarines=self.submarine_states,
            active=self.agent_active_mask(), reference=self.reference_state,
            surface_size=(self.surface_length / 2, self.surface_collision_width / 2),
            submarine_size=(self.submarine_length / 2, self.submarine_collision_width / 2),
            reference_goal=self.reference_goal, ring_radii=self.ring_radii,
            ring_valid={role: ring.valid for role, ring in self.formation.items()},
            hold_seconds=self.hold_steps * self.dt,
            required_hold_seconds=self.required_hold_steps * self.dt, terminal_reason=self.terminal_reason,
            time_seconds=self.step_count * self.dt,
        )

    def render(self):
        from .rendering import Renderer
        if self._renderer is None:
            self._renderer = Renderer(self.world_size, **self.config['visual'])
        self._renderer.render(self.render_frame())

    def close(self):
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
