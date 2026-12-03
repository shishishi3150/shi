"""Receiver-local Actor observations and centralized training state."""
import math

import numpy as np

from .geometry import to_local


def critic_state_dim(num_agents, num_reefs, arrival_window_steps):
    return num_agents * 9 + 7 + num_reefs * 3 + 2 + arrival_window_steps


def build_actor_observation(env, receiver):
    ship = env.friendly_states()[receiver]
    scale = float(max(env.world_size))
    vmax = env.max_speed_by_type[ship.unit_type]
    relative = to_local(env.reference_position - ship.pos, ship.heading) / scale
    values = [
        float(env.agent_active_mask()[receiver]), float(ship.unit_type == "surface"),
        float(ship.unit_type == "submarine"), ship.speed / vmax, ship.sway_speed / env.max_sway_speed,
        ship.yaw_rate / env.max_yaw_rate, math.sin(ship.heading), math.cos(ship.heading), *relative,
    ]
    compensate_delay = env.config["mechanisms"].get("peer_delay_compensation", False)
    prediction_limit = env.config["i2"]["max_prediction_seconds"] if compensate_delay else 0.
    for sender in range(env.num_friendly):
        if sender == receiver:
            continue
        packet = env.communication.cache.get((receiver, sender))
        if packet is None:
            values.extend([0.] * len(env.observation_schema.peer_fields))
            continue
        age = max(0, env.step_count - packet.send_step) * env.dt
        position = packet.position
        if compensate_delay and age > 0.:
            position = position + packet.velocity * min(age, prediction_limit)
        relative = to_local(position - ship.pos, ship.heading) / scale
        velocity = to_local(packet.velocity - ship.velocity, ship.heading) / 1.5
        values.extend([1., float(sender < env.num_surface_blue), float(packet.surfaced),
                       *relative, *velocity, float(env.communication.fresh[receiver, sender]), age])
    values.extend([ship.pos[0] / scale, (env.world_size[0] - ship.pos[0]) / scale,
                   ship.pos[1] / scale, (env.world_size[1] - ship.pos[1]) / scale])
    for reef in env.reefs:
        offset = np.asarray(reef["center"]) - ship.pos
        values.extend([*to_local(offset, ship.heading) / scale, (np.linalg.norm(offset) - reef["radius"]) / scale])
    values.extend(env.last_executed_actions[receiver] / env.agent_action_limits[receiver])
    values.append(max(0., 1. - env.step_count / env.max_steps))
    result = np.asarray(values, dtype=np.float32)
    if result.shape != (env.observation_schema.sensor_dim,) or not np.isfinite(result).all():
        raise ValueError("invalid formation observation")
    return result


def build_critic_state(env):
    """Current vessel states and shared hold progress for centralized training."""
    scale = float(max(env.world_size))
    values = []
    for ship, active in zip(env.friendly_states(), env.agent_active_mask()):
        values.extend([active, float(ship.unit_type == "surface"), *ship.pos / scale, *ship.velocity / 1.5,
                       math.sin(ship.heading), math.cos(ship.heading), ship.yaw_rate / env.max_yaw_rate])
    values.extend(env.reference_position / scale)
    lead = env.reference_state
    values.extend([lead.speed / env.reference_dynamics.max_speed,
                   lead.sway_speed / env.max_sway_speed, lead.yaw_rate / env.max_yaw_rate,
                   math.sin(lead.heading), math.cos(lead.heading)])
    for reef in env.reefs:
        values.extend([*np.asarray(reef["center"]) / scale, reef["radius"] / scale])
    values.extend([env.step_count / env.max_steps, min(1., env.hold_steps / env.required_hold_steps)])
    # Oldest first so the next update can drop exactly the expired sample.
    values.extend(env.recent_formation)
    if env.team_layout is not None:
        from .team_observation import bottleneck
        values.extend((env.last_executed_actions / env.agent_action_limits).ravel())
        values.extend(env.agent_active_mask() * env.previous_execution_valid)
        values.extend(bottleneck(env))
    result = np.asarray(values, dtype=np.float32)
    if result.shape != (env.critic_state_dim,) or not np.isfinite(result).all():
        raise ValueError("invalid formation Critic state")
    return result
