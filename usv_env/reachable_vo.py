"""Reachable VO over a finite force grid and synchronized swept-disc forecasts.

Only current broadcasts, this step's commands and static charts enter the solver.
It certifies the modeled finite horizon, with no future wave or policy information.
"""

from dataclasses import dataclass
from functools import lru_cache
import json
import math
import time

import numpy as np
from numba import get_num_threads, njit, prange, set_num_threads

from .dynamics_kernel import _step_state_into, model_arrays, step_state
from .safety_kernel import _point_distance
from .vo_guidance import depth_separated, dimensions, make_model


METHOD = "reachable_vo_joint_v1"

# Disc centers are stored at each integration substep. The small padding
# also covers float32 control-boundary rounding in the physical simulator.
ROUNDING_MARGIN = 1.e-5


@njit(cache=True)
def _rollout(state, action, damping, mass, inverse, limits, dt, substeps, steps):
    q = state.copy()
    scratch = np.empty((substeps + 1, 3))
    poses = np.empty((steps * substeps + 1, 2))
    poses[0] = state[:2]
    for step in range(steps):
        _step_state_into(q, action, damping, mass, inverse, limits, dt, substeps, q, scratch)
        start = step * substeps
        poses[start + 1:start + substeps + 1] = scratch[1:, :2]
        poses[start + substeps] = q[:2]
    return poses


@njit(cache=True)
def _ttc(px, py, vx, vy, radius):
    c = px * px + py * py - radius * radius
    if c <= 0.:
        return 0.
    speed_sq = vx * vx + vy * vy
    approach = px * vx + py * vy
    discriminant = approach * approach - speed_sq * c
    if speed_sq <= 1.e-12 or approach <= 0. or discriminant < 0.:
        return np.inf
    return c / (approach + math.sqrt(discriminant))


@njit(cache=True)
def _moving_clearance(own, other, distance, current_min, first, expansion_per_substep=0.):
    for k in range(len(own) - 1):
        x0, y0 = own[k, 0] - other[k, 0], own[k, 1] - other[k, 1]
        x1, y1 = own[k+1, 0] - other[k+1, 0], own[k+1, 1] - other[k+1, 1]
        clearance = _point_distance(0., 0., x0, y0, x1, y1) - distance - (k + 1) * expansion_per_substep
        current_min = min(current_min, clearance)
        if clearance <= 0.:
            first = min(first, k)
    return current_min, first


@njit(cache=True)
def _vessel_clearance(index, trajectory, poses, active, roles, radii, reefs, world, lead,
                      lead_uncertainty, separated, unknown_expansion):
    role = roles[index]
    radius = radii[role]
    current_min, first = np.inf, len(trajectory)
    for k in range(len(trajectory)):
        x, y = trajectory[k, 0], trajectory[k, 1]
        gap = min(x, y, world[0] - x, world[1] - y) - radius - world[2] - k * unknown_expansion[index]
        current_min = min(current_min, gap)
        if gap <= 0.:
            first = min(first, k)

    for reef in reefs:
        for k in range(len(trajectory) - 1):
            gap = _point_distance(reef[0], reef[1], trajectory[k, 0], trajectory[k, 1],
                                  trajectory[k+1, 0], trajectory[k+1, 1]) - radius - reef[2]
            gap -= (k + 1) * unknown_expansion[index]
            current_min = min(current_min, gap)
            if gap <= 0.:
                first = min(first, k)

    if role == 0 or not separated:
        current_min, first = _moving_clearance(trajectory, lead, radius + radii[0] + lead_uncertainty,
                                               current_min, first, unknown_expansion[index])
    for other in range(len(active)):
        if other != index and active[other] and (roles[other] == role or not separated):
            current_min, first = _moving_clearance(trajectory, poses[other], radius + radii[roles[other]],
                                                   current_min, first, unknown_expansion[index] + unknown_expansion[other])
    return current_min, first


@njit(cache=True)
def _joint_clearance(poses, active, roles, radii, reefs, world, lead, lead_uncertainty, separated, unknown_expansion):
    gaps = np.empty(len(active))
    first = np.empty(len(active), dtype=np.int64)
    for index in range(len(active)):
        gaps[index], first[index] = np.inf, poses.shape[1]
        if active[index]:
            gaps[index], first[index] = _vessel_clearance(
                index, poses[index], poses, active, roles, radii, reefs, world, lead, lead_uncertainty, separated,
                unknown_expansion,
            )
    return gaps, first


@njit(cache=True)
def _vo_risk(index, vx, vy, vessels, active, roles, radii, reefs, world, lead,
             lead_v, lead_uncertainty, separated, horizon):
    x, y = vessels[index, 1], vessels[index, 2]
    role = roles[index]
    radius = radii[role]
    hit = np.inf
    wall_radius = radius + world[2]
    if vx < -1.e-8:
        hit = min(hit, max(0., x - wall_radius) / -vx)
    elif vx > 1.e-8:
        hit = min(hit, max(0., world[0] - x - wall_radius) / vx)
    if vy < -1.e-8:
        hit = min(hit, max(0., y - wall_radius) / -vy)
    elif vy > 1.e-8:
        hit = min(hit, max(0., world[1] - y - wall_radius) / vy)
    for reef in reefs:
        hit = min(hit, _ttc(reef[0] - x, reef[1] - y, vx, vy, reef[2] + radius))
    if role == 0 or not separated:
        hit = min(hit, _ttc(lead[0] - x, lead[1] - y, vx - lead_v[0], vy - lead_v[1],
                            radius + radii[0] + lead_uncertainty))
    for other in range(len(active)):
        if other == index or not active[other] or (separated and roles[other] != role):
            continue
        _, ox, oy, ou, ov, _, heading = vessels[other]
        cvx = ou * math.cos(heading) - ov * math.sin(heading)
        cvy = ou * math.sin(heading) + ov * math.cos(heading)
        hit = min(hit, _ttc(ox - x, oy - y, vx - cvx, vy - cvy, radius + radii[roles[other]]))
    return 1. - min(horizon, hit) / horizon


@njit(cache=True)
def _candidate_order(index, raw, grid, vessels, active, roles, radii, reefs, world, lead, lead_v,
                     lead_uncertainty, separated, damping, mass, inverse, limits, dt, substeps, steps):
    candidates = np.empty((len(grid) + 4, 2))
    candidates[:len(grid)] = grid
    candidates[-4, 0], candidates[-4, 1] = raw[0], -1.
    candidates[-3, 0], candidates[-3, 1] = raw[0], 1.
    candidates[-2, 0], candidates[-2, 1] = -1., raw[1]
    candidates[-1, 0], candidates[-1, 1] = 0., raw[1]
    priority = np.full(len(candidates), np.inf)
    role = roles[index]
    following, scratch = np.empty(6), np.empty((substeps + 1, 3))
    starting = vessels[index, 1:]
    for k in range(len(candidates)):
        candidate = candidates[k]
        square = (candidate[0] - raw[0])**2 + (candidate[1] - raw[1])**2
        if square <= 1.e-14:
            continue
        duplicate = False
        if k >= len(grid):
            for prior in range(k):
                if (candidate[0] - candidates[prior, 0])**2 + (candidate[1] - candidates[prior, 1])**2 <= 1.e-14:
                    duplicate = True
                    break
        if duplicate:
            continue
        _step_state_into(starting, candidate * limits[role, 4:], damping[role], mass[role], inverse[role],
                         limits[role], dt, substeps, following, scratch)
        vx, vy = (following[0] - starting[0]) / dt, (following[1] - starting[1]) / dt
        risk = _vo_risk(index, vx, vy, vessels, active, roles, radii, reefs, world, lead,
                        lead_v, lead_uncertainty, separated, dt * steps)
        # A small VO priority only affects near-ties. No candidate is discarded by VO.
        priority[k] = square + .001 * risk
    return candidates, priority, np.argsort(priority, kind="mergesort")


@njit(cache=True)
def _solve(context, actions, available, roles, radii, reefs, world, separated, grid, damping, mass, inverse,
           limits, dt, substeps, steps, passes, budget, unknown_lead_margin):
    count = len(roles)
    vessels = context[:7 * count].reshape(count, 7)
    active = vessels[:, 0] > .5
    controlled = active & available
    target = context[7 * count:]
    lead_v = target[2:4].copy()
    if target[4] < .5:
        lead_v.fill(0.)
    lead_uncertainty = unknown_lead_margin if target[4] < .5 else 0.
    lead = np.empty((substeps * steps + 1, 2))
    for k in range(len(lead)):
        lead[k] = target[:2] + (k * dt / substeps) * lead_v

    poses = np.empty((count, len(lead), 2))
    raw = np.empty((count, 2))
    command = np.empty_like(actions, dtype=np.float64)
    unknown_expansion = np.zeros(count)
    for i in range(count):
        role = roles[i]
        raw[i] = np.minimum(1., np.maximum(-1., actions[i] / limits[role, 4:]))
        command[i] = raw[i] * limits[role, 4:] * controlled[i]
        if controlled[i]:
            poses[i] = _rollout(vessels[i, 1:], command[i], damping[role], mass[role], inverse[role],
                                limits[role], dt, substeps, steps)
        else:
            poses[i, :, 0], poses[i, :, 1] = vessels[i, 1], vessels[i, 2]
            if active[i]:
                u_bound = max(abs(limits[role, 0]), limits[role, 1])
                unknown_expansion[i] = math.hypot(u_bound, limits[role, 2]) * dt / substeps

    gaps, first = _joint_clearance(poses, active, roles, radii, reefs, world, lead, lead_uncertainty,
                                   separated, unknown_expansion)
    triggered = gaps <= 0.
    evaluated = 0
    for _ in range(passes):
        visited = np.zeros(count, dtype=np.bool_)
        if np.min(gaps) > 0.:
            break
        improved = False
        for _ in range(count):
            index, priority = -1, np.inf
            for i in range(count):
                if not controlled[i] or gaps[i] > 0. or visited[i]:
                    continue
                vx, vy = (poses[i, substeps] - poses[i, 0]) / dt
                risk = _vo_risk(i, vx, vy, vessels, active, roles, radii, reefs, world, lead[0],
                                lead_v, lead_uncertainty, separated, dt * steps)
                score = first[i] - .25 * risk
                if score < priority:
                    index, priority = i, score
            if index < 0 or evaluated >= budget:
                break
            visited[index] = True
            candidates, costs, order = _candidate_order(
                index, raw[index], grid, vessels, active, roles, radii, reefs, world, lead[0], lead_v,
                lead_uncertainty, separated, damping, mass, inverse, limits, dt, substeps, steps,
            )
            role = roles[index]
            best_gap, best_first = gaps[index], first[index]
            best_command = command[index].copy()
            best_pose = poses[index].copy()
            changed = False
            for k in order:
                if not np.isfinite(costs[k]) or evaluated >= budget:
                    break
                proposal = (candidates[k] * limits[role, 4:]).astype(np.float32).astype(np.float64)
                trial = _rollout(vessels[index, 1:], proposal, damping[role], mass[role], inverse[role],
                                 limits[role], dt, substeps, steps)
                gap, first_hit = _vessel_clearance(index, trial, poses, active, roles, radii, reefs,
                                                    world, lead, lead_uncertainty, separated, unknown_expansion)
                evaluated += 1
                if gap > best_gap + 1.e-8 or (gap >= best_gap - 1.e-8 and first_hit > best_first):
                    best_gap, best_first, best_command, best_pose = gap, first_hit, proposal, trial
                    changed = True
                if gap > 0.:
                    break
            if changed:
                improved = True
                command[index], poses[index] = best_command, best_pose
                gaps, first = _joint_clearance(poses, active, roles, radii, reefs, world, lead,
                                               lead_uncertainty, separated, unknown_expansion)
        if not improved or evaluated >= budget:
            break

    fallback = np.min(gaps) <= 0.
    if fallback:
        # Emergency stop with yaw damping is an explicit, bounded fallback.
        # It only becomes a feasible label if the same joint check approves it.
        for i in range(count):
            if not controlled[i]:
                continue
            role = roles[i]
            surge = vessels[i, 3]
            command[i, 0] = -math.copysign(limits[role, 4], surge) if abs(surge) > .02 else 0.
            command[i, 1] = min(limits[role, 5], max(-limits[role, 5], -vessels[i, 5] * mass[role, 2, 2] / dt))
            command[i] = command[i].astype(np.float32).astype(np.float64)
            poses[i] = _rollout(vessels[i, 1:], command[i], damping[role], mass[role], inverse[role],
                                limits[role], dt, substeps, steps)
        gaps, _ = _joint_clearance(poses, active, roles, radii, reefs, world, lead, lead_uncertainty,
                                   separated, unknown_expansion)
        fallback = np.min(gaps) <= 0.

    changes = np.zeros(count)
    for i in range(count):
        if controlled[i]:
            difference = command[i] / limits[roles[i], 4:] - raw[i]
            changes[i] = math.hypot(difference[0], difference[1])
    minimum = np.min(gaps) if active.any() else max(world[0], world[1])
    return command.astype(np.float32), changes, triggered, fallback, evaluated, minimum, poses[:, substeps, :].copy()


@njit(cache=True, parallel=True)
def _batch(context, actions, available, roles, radii, reefs, world, separated, grid, damping, mass, inverse,
           limits, dt, substeps, steps, passes, budget, unknown_lead_margin):
    commands, changes = np.empty_like(actions), np.empty(actions.shape[:2])
    triggered = np.empty(actions.shape[:2], dtype=np.bool_)
    fallback, evaluated, minimum = (np.empty(len(actions), dtype=np.bool_), np.empty(len(actions), dtype=np.int64),
                                    np.empty(len(actions)))
    for row in prange(len(actions)):
        result = _solve(context[row], actions[row], available[row], roles, radii, reefs, world, separated, grid, damping,
                        mass, inverse, limits, dt, substeps, steps, passes, budget, unknown_lead_margin)
        commands[row], changes[row], triggered[row], fallback[row], evaluated[row], minimum[row], _ = result
    return commands, changes, triggered, fallback, evaluated, minimum


@dataclass(frozen=True)
class JointProjection:
    actions: np.ndarray
    changes: np.ndarray
    triggered: np.ndarray
    fallback: np.ndarray
    candidates: np.ndarray
    minimum: np.ndarray
    seconds: float

    @property
    def feasible(self):
        return ~self.fallback


class ReachableVO:
    """One CPU operator used for execution, target actions and Actor supervision."""

    def __init__(self, config):
        self.settings = config["i1"]
        if self.settings["method"] != METHOD:
            raise ValueError("incompatible reachable VO contract")
        self.dt = config["env"]["dt"]
        self.steps = round(self.settings["horizon_seconds"] / self.dt)
        self.models = (make_model(config, False), make_model(config, True))
        self.substeps = self.models[0].internal_substeps
        self.models_data = tuple(np.stack(data) for data in zip(*(model_arrays(model) for model in self.models)))
        self.roles = np.repeat([0, 1], [config["env"]["num_surface_blue"], config["env"]["num_submarines"]])
        self.world = np.asarray(config["env"]["world_size"], dtype=float)
        self.separated = depth_separated(config)
        # Split pair padding across both hulls. Apply the full static padding to the obstacle as well.
        margin = self.settings["physical_margin_m"] + self.settings["measurement_margin_m"] + ROUNDING_MARGIN
        radii = [.5 * math.hypot(*dimensions(config, surface)) for surface in (True, False)]
        self.radii = np.asarray(radii) + margin / 2. + np.array([self.settings["wave_margin_m"], 0.])
        self.world_limits = np.r_[self.world, margin / 2.]
        self.reefs = np.asarray([[*r["center"],
                                  r["radius"] + config["depth"]["reef_shallow_buffer_m"] + margin / 2.]
                                 for r in config["reefs"]], dtype=float).reshape(-1, 3)
        levels = np.linspace(-1., 1., self.settings["grid_levels"])
        self.grid = np.array([(force, yaw) for force in levels for yaw in levels])
        self.threshold = self.settings["intervention_threshold"]
        self.context_dim = 7 * len(self.roles) + 5

    def _arguments(self):
        return (self.roles, self.radii, self.reefs, self.world_limits, self.separated,
                self.grid, *self.models_data, self.dt, self.substeps, self.steps,
                self.settings["coordination_passes"], self.settings["max_candidate_evaluations"],
                self.settings["lead_unmeasured_margin_m"])

    def _inputs(self, context, actions, command_available):
        values = np.asarray(context, dtype=float)
        commands = np.asarray(actions, dtype=np.float32)
        command_shape = (*values.shape[:-1], len(self.roles))
        available = (np.ones(command_shape, dtype=bool) if command_available is None else
                     np.asarray(command_available, dtype=bool))
        if (values.ndim not in (1, 2) or values.shape[-1] != self.context_dim
                or commands.shape != (*command_shape, 2) or available.shape != command_shape
                or not np.isfinite(values).all() or not np.isfinite(commands[available]).all()):
            raise ValueError("reachable VO requires finite and aligned broadcast/action dimensions")
        if not available.all():
            commands = np.where(available[..., None], commands, 0.)
        return tuple(np.ascontiguousarray(x) for x in (values, commands, available))

    def project(self, context, actions, *, command_available=None):
        started = time.perf_counter()
        state, commands, available = self._inputs(context, actions, command_available)
        if state.ndim != 1:
            raise ValueError("unbatched reachable VO requires exactly one joint row")
        out, changes, triggered, fallback, count, clearance, positions = _solve(
            state, commands, available, *self._arguments())
        active = state[:7 * len(self.roles):7] > .5
        return out, dict(
            enabled=True, method=METHOD, intervention=changes > self.threshold, projection_norm=changes,
            triggered=triggered, infeasible=triggered if fallback else np.zeros_like(triggered),
            final_feasible=not fallback, predicted_safe=not fallback, fallback=bool(fallback),
            candidate_evaluations=int(count), minimum_predicted_clearance_m=float(clearance),
            controlled=active & available, missing_commands=active & ~available,
            predicted_positions=positions, vo_time_s=time.perf_counter() - started,
        )

    def project_batch(self, context, actions, *, command_available=None):
        started = time.perf_counter()
        values, commands, available = self._inputs(context, actions, command_available)
        if values.ndim != 2 or not len(commands):
            raise ValueError("reachable VO batch requires at least one joint row")
        thread_count = get_num_threads()
        try:
            set_num_threads(min(3, len(commands), thread_count))
            result = _batch(values, commands, available, *self._arguments())
        finally:
            set_num_threads(thread_count)
        return JointProjection(*result, time.perf_counter() - started)

    def predict_step(self, role, state, action, measured_water=None):
        """One-step oracle with optional known current flow for parity checks."""
        return step_state(np.asarray(state, dtype=float), np.asarray(action, dtype=float),
                          *(data[role] for data in self.models_data), self.dt, self.substeps,
                          None if measured_water is None else np.asarray(measured_water, dtype=float))


@lru_cache(maxsize=8)
def _cached_projector(settings):
    return ReachableVO(json.loads(settings))


def get_projector(config):
    return _cached_projector(json.dumps({key: config[key] for key in ("env", "ship", "reefs", "depth", "i1")},
                                        sort_keys=True))
