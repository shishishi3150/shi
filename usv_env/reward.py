"""Shared scheme-3 AUV rewards for both cooperative formation rings."""
import math
from dataclasses import dataclass

import numpy as np

from .task import interleaving_diagnostics, ring_deficits


SCHEME = "shared_auv_v2"
TEAM_SCHEME = "shared_auv_local_v3"
PAID_COMPONENTS = ("distance", "angle", "velocity", "safety", "terminal")
_PREVIOUS_COMPONENTS = ("individual_distance", "ring_geometry", "safety", "terminal")
_SAFETY_FAILURES = ("collision", "reef_collision", "out_of_bounds")


def paid_components(settings):
    return PAID_COMPONENTS if settings.get("scheme") in (SCHEME, TEAM_SCHEME) else _PREVIOUS_COMPONENTS


def validate_settings(settings):
    scheme = settings.get("scheme")
    if scheme in (SCHEME, TEAM_SCHEME):
        weights = settings["weights"]
        for name in ("distance", "angle", "velocity", "safety"):
            if weights[name] < 0:
                raise ValueError(f"reward.weights.{name} must be nonnegative")
        auv = settings["auv"]
        for name in ("too_close_scale_m", "far_scale_m", "own_progress_scale_m", "velocity_scale_mps",
                     "close_scale_m", "angle_gap_scale_deg", "close_midpoint_offset_m"):
            if auv[name] <= 0:
                raise ValueError(f"reward.auv.{name} must be positive")
        if not 0 < auv["information_ramp_per_step"] <= 1:
            raise ValueError("reward.auv.information_ramp_per_step must be in (0, 1]")
        if scheme == TEAM_SCHEME:
            correction = settings["correction"]
            if not (0. <= correction["invalid_scale"] <= 1. and correction["deficit_weight"] >= 0.
                    and correction["smooth_weight"] >= 0.
                    and correction["invalid_navigation_budget"] == "discounted_failure"):
                raise ValueError("invalid reward correction coefficients")
    elif scheme is None:
        for name in ("individual_distance_weight", "ring_geometry_weight", "safety_weight"):
            if settings[name] < 0:
                raise ValueError(f"reward.{name} must be nonnegative")
        if settings["individual_distance_scale_m"] <= 0:
            raise ValueError("reward.individual_distance_scale_m must be positive")
    else:
        raise ValueError("unsupported reward scheme")
    if settings["outcome_magnitude"] <= 0:
        raise ValueError("reward.outcome_magnitude must be positive")
    geometry = settings["geometry"]
    if any(geometry[key] <= 0 for key in ("distance_scale_m", "angle_scale_deg", "hull_scale_m")):
        raise ValueError("reward geometry scales must be positive")
    safety = settings["safety"]
    if any(safety[key] <= 0 for key in ("warning_clearance_m", "reef_warning_clearance_m",
                                      "peer_spacing_scale_m")):
        raise ValueError("reward safety scales must be positive")
    if min(safety["peer_spacing_m"], safety["peer_spacing_max_penalty"]) < 0:
        raise ValueError("reward peer spacing settings must be nonnegative")


def _saved_run_potential(env):
    """Preserve scoring when evaluating a checkpoint saved with its earlier settings."""
    settings = env.config["reward"]
    scale = settings["individual_distance_scale_m"]
    individual, shared = np.zeros((2, env.num_friendly), dtype=np.float64)
    for role, group in env.role_slices.items():
        ring = env.formation[role]
        individual[group] = settings["individual_distance_weight"] / (1. + ring.radius_errors / scale)
        shared[group] = settings["ring_geometry_weight"] * ring.quality
    return np.stack((individual, shared)) * env.agent_active_mask()


@dataclass(frozen=True)
class RewardSnapshot:
    positions: np.ndarray
    reference: np.ndarray
    executed: np.ndarray
    nominal: np.ndarray
    execution_valid: bool


def snapshot(env):
    if env.config["reward"].get("scheme") == TEAM_SCHEME:
        return RewardSnapshot(np.asarray([ship.pos for ship in env.friendly_states()], dtype=np.float64),
                              env.reference_position.copy(), env.last_executed_actions.copy(),
                              env.last_nominal_actions.copy(), env.previous_execution_valid)
    if env.config["reward"].get("scheme") == SCHEME:
        return np.asarray([ship.pos for ship in env.friendly_states()], dtype=np.float64)
    return _saved_run_potential(env)


def safety_risk(clearance, warning):
    if clearance <= 0:
        return 1.
    if clearance >= warning:
        return 0.
    ratio = clearance / warning
    return float(1. - 3. * ratio**2 + 2. * ratio**3)


def navigation_cost(clearances, settings):
    obstacle_clearance, reefs, peers = clearances
    warning = settings["warning_clearance_m"]
    obstacle_risk = max(
        safety_risk(obstacle_clearance, warning),
        safety_risk(min(reefs, default=math.inf), settings["reef_warning_clearance_m"]),
    )
    peer_costs = []
    for clearance, distance in peers:
        shortfall = max(0., settings["peer_spacing_m"] - distance)
        spacing_cost = min((shortfall / settings["peer_spacing_scale_m"])**2,
                           settings["peer_spacing_max_penalty"])
        peer_costs.append(max(safety_risk(clearance, warning), spacing_cost))
    return obstacle_risk + sum(peer_costs) / max(1, len(peer_costs))


def _band_error(distance, low, high):
    return np.maximum(np.maximum(low - distance, distance - high), 0.)


def _harmonic(values):
    return len(values) / np.sum(1. / np.maximum(values, 1e-12))


def _auv_ring_reward(offsets, old_offsets, velocity_error, active, radius, tolerance, auv, weights, coefficient):
    low, high = radius - tolerance, radius + tolerance
    distances = np.linalg.norm(offsets, axis=1)
    error = _band_error(distances, low, high)
    scale = np.where(distances < low, auv["too_close_scale_m"], auv["far_scale_m"])
    distance_quality = 1. / (1. + (error / scale)**2)
    old_error = _band_error(np.linalg.norm(old_offsets, axis=1), low, high)
    progress = np.clip((old_error - error) / auv["own_progress_scale_m"], -1., 1.)
    progress_reward = .2 * weights["distance"] * progress
    distance_reward = weights["distance"] * (.8 * coefficient * distance_quality + .2 * progress)
    velocity_reward = weights["velocity"] * distance_quality * np.exp(
        -(velocity_error / auv["velocity_scale_mps"])**2
    )

    angle_reward = 0.
    if active.all():
        bearings = np.sort(np.arctan2(offsets[:, 1], offsets[:, 0]))
        gaps = np.degrees(np.diff(np.r_[bearings, bearings[0] + 2 * math.pi]))
        angle_quality = math.exp(-np.mean(((gaps - 120.) / auv["angle_gap_scale_deg"])**2))
        midpoint = radius + auv["close_midpoint_offset_m"]
        close = 1. / (1. + np.exp(np.clip((distances - midpoint) / auv["close_scale_m"], -60., 60.)))
        angle_reward = weights["angle"] * _harmonic(distance_quality) * _harmonic(close) * angle_quality
    return distance_reward, coefficient * angle_reward, coefficient * velocity_reward, progress_reward


def _shared_auv_process(previous_positions, env, active, reason, *, previous_reference=None,
                        coefficient=1., deficit_cost=0.):
    settings = env.config["reward"]
    weights, auv = settings["weights"], settings["auv"]
    process = np.zeros((3, env.num_friendly), dtype=np.float64)
    progress = np.zeros(env.num_friendly)
    if reason in _SAFETY_FAILURES:
        return process, 0.

    positions = np.asarray([ship.pos for ship in env.friendly_states()], dtype=np.float64)
    velocities = np.asarray([ship.velocity for ship in env.friendly_states()], dtype=np.float64)
    reference = env.reference_position
    previous_reference = reference if previous_reference is None else previous_reference
    velocity_error = np.linalg.norm(velocities - env.reference_state.velocity, axis=1)
    for role, group in env.role_slices.items():
        process[0, group], process[1, group], process[2, group], progress[group] = _auv_ring_reward(
            positions[group] - reference, previous_positions[group] - previous_reference,
            velocity_error[group], active[group], env.ring_radii[role], env.ring_tolerances[role], auv, weights, coefficient,
        )

    # The lead position is directly visible at every step, with no age or covariance penalty.
    information_weight = min(1., env.step_count * auv["information_ramp_per_step"])
    process[1] += deficit_cost
    scale = information_weight * active * env.dt
    process *= scale
    static_team_process = float((process.sum(axis=0) - progress * scale).mean())
    if reason and reason != "success":
        process = np.minimum(process, 0.)
    return process, static_team_process


def _deficit(env, active, positions):
    if not active.all():
        return 1.
    violations = []
    for role, group in env.role_slices.items():
        first, second = positions[group][1:] - positions[group][0]
        if abs(first[0] * second[1] - first[1] * second[0]) <= 1.e-8:
            return 1.
        violations.extend(ring_deficits(env.formation[role], role, env.config["task"]))
    return float(max(violations))


def _corrected_process(previous, env, active, reason):
    settings = env.config["reward"]
    correction, weights = settings["correction"], settings["weights"]
    positions = np.array([ship.pos for ship in env.friendly_states()])
    valid = env.formation_safe(reason) and all(ring.valid for ring in env.formation.values())
    deficit = _deficit(env, active, positions)
    coefficient = 1. if valid else correction["invalid_scale"]
    upper = .8 * weights["distance"] + weights["angle"] + weights["velocity"]
    deficit_cost = 0. if valid else -(coefficient * upper + correction["deficit_weight"] * deficit)
    shaping, static_team_process = _shared_auv_process(
        previous.positions, env, active, reason, previous_reference=previous.reference,
        coefficient=coefficient, deficit_cost=deficit_cost,
    )
    beta = min(1., env.step_count * settings["auv"]["information_ramp_per_step"])
    deficit_paid = np.zeros(env.num_friendly) if reason in _SAFETY_FAILURES else deficit_cost * beta * active * env.dt
    changes = np.zeros((3, env.num_friendly))
    smooth = np.zeros(env.num_friendly)
    if previous.execution_valid and env.previous_execution_valid:
        raw = (env.last_nominal_actions - previous.nominal) / env.agent_action_limits
        executed = (env.last_executed_actions - previous.executed) / env.agent_action_limits
        changes = np.linalg.norm(np.stack((raw, executed, executed - raw)), axis=-1) * active
        smooth = -env.dt * correction["smooth_weight"] * np.mean((executed / 2.)**2, axis=-1) * active
    angle_error, alternation = (interleaving_diagnostics(env.reference_position, positions, env.num_surface_blue)
                                if active.all() else (None, None))
    audit = dict(
        formation_valid=bool(valid), formation_deficit=deficit, static_team_process=static_team_process,
        subcomponents=dict(angle_geometry=shaping[1] - deficit_paid,
                           formation_deficit_cost=deficit_paid, smooth_cost=smooth),
        raw_action_change=changes[0], executed_action_change=changes[1], projection_action_change=changes[2],
        interleaved_gap_rmse_degrees=angle_error, alternating_type_fraction=alternation,
    )
    return shaping, smooth, audit


def evaluate(previous, env, terminal_reason):
    settings = env.config["reward"]
    active = env.agent_active_mask().astype(bool)
    done = bool(terminal_reason)
    scheme = settings.get("scheme")
    audit, smooth = {}, 0.
    if scheme == TEAM_SCHEME:
        shaping, smooth, audit = _corrected_process(previous, env, active, terminal_reason)
        safety_weight = settings["weights"]["safety"]
    elif scheme == SCHEME:
        shaping, _ = _shared_auv_process(previous, env, active, terminal_reason)
        safety_weight = settings["weights"]["safety"]
    else:
        next_potential = 0. if done else _saved_run_potential(env)
        shaping = env.config["training"]["gamma"] * next_potential - previous
        safety_weight = settings["safety_weight"]

    safety = np.asarray([navigation_cost(values, settings["safety"]) for values in env.clearances])
    navigation = -safety_weight * env.dt * safety * active
    if audit:
        raw_navigation = navigation
        scale = 1.
        if not done and not audit["formation_valid"]:
            # An indefinitely held wrong geometry should not prefer immediate failure
            # purely because the original navigation penalty accumulates near a reef.
            cap = (1. - env.config["training"]["gamma"]) * settings["outcome_magnitude"]
            available = max(0., cap + audit["static_team_process"])
            cost = -float(navigation.mean())
            if cost > available:
                scale = available / cost
                navigation = navigation * scale
        audit["navigation_budget_scale"] = scale
        audit["navigation_safety_uncapped"] = raw_navigation
        audit["subcomponents"]["navigation_safety"] = navigation
    penalty = navigation + smooth
    sign = 0 if not done else (1 if terminal_reason == "success" else -1)
    terminal = settings["outcome_magnitude"] * sign * active
    components = dict(zip(paid_components(settings), (*shaping, penalty, terminal)))
    dense = shaping.sum(axis=0) + penalty
    reward = (dense + terminal).astype(np.float32)
    return reward, {
        "components": components,
        "terminal_reward": terminal,
        "team_terminal_reward": float(terminal.mean()),
        "canonical_team_dense_reward": float(dense.mean()),
        "process_abs_sum": float(np.abs(dense).mean()),
        **audit,
    }
