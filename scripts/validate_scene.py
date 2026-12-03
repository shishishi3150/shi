"""Verify the default scene and plot the initial layout and integrated reference track."""
import argparse
import json
from itertools import combinations
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Ellipse, Wedge
import numpy as np

from usv_env.config import ROOT, assemble_team
from usv_env.environment import FormationEnv
from usv_env.geometry import capsule_clearance, capsule_segment, point_segment_distance, wrap_angle
from usv_env.task import encirclement_geometry


COLORS = {"usv": "#225ea8", "auv": "#128276", "reference": "#c13e3c"}
PAIR_INDICES = np.array(list(combinations(range(3), 2)))


def labels(env):
    return [f"X{i + 1}" for i in range(env.num_surface_blue)] + [
        f"Y{i + 1}" for i in range(env.num_submarines)
    ]


def spawn_clearances(env):
    settings = env.config
    names = labels(env)
    friends = env.friendly_states()
    hulls = [env._capsule(ship) for ship in friends]
    reference_hull = env._capsule(env.reference_state)
    depth = settings["depth"]
    result = {}
    for i, (name, ship, hull) in enumerate(zip(names, friends, hulls)):
        surface = ship.unit_type == "surface"
        boundary, reefs = env._static_clearances(hull)
        peer_clearance, peer = min(
            (capsule_clearance(hull, hulls[j]), names[j])
            for j, other in enumerate(friends) if j != i and other.unit_type == ship.unit_type
        )
        reef = int(np.argmin(reefs))
        length, width = ((env.surface_length, env.surface_collision_width) if surface
                         else (env.submarine_length, env.submarine_collision_width))
        radius = .5 * np.hypot(length, width)
        ref_clearance = capsule_clearance(hull, reference_hull)
        conservative = min(np.linalg.norm(ship.pos - center) - r - radius for center, r in env._reef_circles)
        result[name] = dict(
            position_m=ship.pos.tolist(), nearest_reef=env.reefs[reef]["name"], reef_clearance_m=reefs[reef],
            reef_conservative_m=conservative, reef_conservative_safety_slack_m=conservative - env._safety_margin,
            nearest_same_layer_peer=peer, same_layer_clearance_m=peer_clearance,
            boundary_clearance_m=boundary, reference_center_distance_m=float(np.linalg.norm(ship.pos - env.reference_position)),
            reference_horizontal_hull_clearance_m=ref_clearance,
            reference_vertical_safety_slack_m=None if surface else (
                depth["auv_depth_m"] - depth["surface_keel_depth_m"]
                - depth["auv_vertical_radius_m"] - depth["vertical_safety_margin_m"]
            ),
            collision_at_spawn=bool(min(*env._clearances(i), boundary) <= 0.),
        )
    return result


def spawn_sweep(env, count=128):
    clearances, spans = [], []
    names = labels(env)
    left, right = set(), set()
    for seed in range(count):
        env.reset(seed=seed)
        clearances.append(env._minimum_clearance())
        x = [ship.pos[0] for ship in env.friendly_states()]
        spans.append(float(np.ptp(x)))
        left.add(names[int(np.argmin(x))])
        right.add(names[int(np.argmax(x))])
    seed = int(np.argmin(clearances))
    return dict(seeds=count, minimum_actual_clearance_m=clearances[seed], minimum_clearance_seed=seed,
                minimum_horizontal_span_m=min(spans), maximum_horizontal_span_m=max(spans),
                leftmost_vessels=sorted(left), rightmost_vessels=sorted(right))


def passage_midpoint(env):
    centers = {reef["name"]: np.asarray(reef["center"]) for reef in env.reefs}
    return (centers["R3"] + centers["R4"]) / 2


def reference_rollout(config, seed):
    env = FormationEnv(config, seed)
    env.set_active_agents(np.zeros(env.num_friendly))
    env.reset(seed=seed)
    lead = env.reference_state
    points = [lead.pos.copy()]
    headings = [lead.heading]
    velocities = [lead.body_velocity]
    min_boundary_clearance, reefs = env._static_clearances(env._capsule(lead))
    min_reef_clearance = min(reefs)
    zero = np.zeros_like(env.agent_action_limits)
    done = False
    while not done:
        obs, state, rewards, done, info = env.step(zero)
        assert all(np.isfinite(value).all() for value in (obs, state, rewards))
        lead = env.reference_state
        velocities.append(lead.body_velocity)
        for position, heading in lead.integration_trace[1:]:
            points.append(position.copy())
            headings.append(heading)
            hull = capsule_segment(position, heading, env.surface_length, env.surface_collision_width)
            boundary, reefs = env._static_clearances(hull)
            min_boundary_clearance = min(min_boundary_clearance, boundary)
            min_reef_clearance = min(min_reef_clearance, *reefs)

    points, headings, velocities = np.asarray(points), np.asarray(headings), np.asarray(velocities)
    track = np.array([env.reference_path.project(point) for point in points])
    errors = np.abs(track[:, 2])
    distances = np.linalg.norm(np.diff(points, axis=0), axis=1)
    midpoint = passage_midpoint(env)
    passage_error = min(point_segment_distance(midpoint, a, b) for a, b in zip(points, points[1:]))
    step_dt = env.dt / env.reference_dynamics.internal_substeps
    yaw_rates = wrap_angle(np.diff(headings)) / step_dt
    sustained_sign = np.sign(yaw_rates[np.abs(yaw_rates) >= .02])
    summary = dict(
        seed=seed, arrival=bool(info.reference_arrived), terminal_reason=info.terminal_reason,
        collision=info.collision, out_of_bounds=info.boundary_violation,
        duration_s=info.step * env.dt, steps=info.step,
        distance_m=float(distances.sum()), mean_abs_cross_track_m=float(errors.mean()),
        max_abs_cross_track_m=float(errors.max()), max_ground_speed_mps=float((distances / step_dt).max()),
        max_surge_mps=float(velocities[:, 0].max()), max_abs_yaw_rate_rad_s=float(np.abs(yaw_rates).max()),
        minimum_distance_to_reef_midpoint_m=passage_error,
        minimum_reef_clearance_m=min_reef_clearance, minimum_boundary_clearance_m=min_boundary_clearance,
        final_position_m=points[-1].tolist(), final_goal_distance_m=float(np.linalg.norm(points[-1] - env.reference_goal)),
        final_ground_speed_mps=env.reference_state.ground_speed,
        reverse_progress_m=float(-np.minimum(0., np.diff(track[:, 0])).sum()),
        yaw_direction_changes_above_0_02_rad_s=int(np.count_nonzero(np.diff(sustained_sign))),
    )
    env.close()
    return summary, points, np.arange(len(points)) * step_dt, track[:, 2]


def orientation_scan(env, role, stations, centers, radius, gaps):
    # A hull's circumscribed rectangle radius certifies clearance for any heading.
    size = ((env.surface_length, env.surface_collision_width) if role == "usv"
            else (env.submarine_length, env.submarine_collision_width))
    hull_radius = .5 * np.hypot(*size)
    phase_period = 120 if gaps == (120, 120, 120) else 360
    phases = np.arange(phase_period)
    bearings = np.deg2rad(phases[:, None] + np.r_[0, np.cumsum(gaps)[:2]])
    offsets = radius * np.stack((np.cos(bearings), np.sin(bearings)), axis=-1)
    geometry = encirclement_geometry(np.zeros(2), offsets[0])
    gap = float(np.rad2deg(geometry["maximum_angle_gap_rad"]))
    criteria = env.config["task"]
    geometry_valid = (gap <= criteria["maximum_angle_gap_degrees"] + 1.e-8
                      and geometry["hull_margin_m"] >= criteria["minimum_hull_margin_m"])
    peer = float((np.linalg.norm(offsets[0, PAIR_INDICES[:, 0]] - offsets[0, PAIR_INDICES[:, 1]], axis=1)
                 - 2 * hull_radius).min())
    ref_clearance = radius - hull_radius - env._reference_hull_radius if role == "usv" else float("inf")
    reef_centers = np.array([c for c, _ in env._reef_circles])
    reef_radii = np.array([r for _, r in env._reef_circles])
    points = centers[:, None, None, :] + offsets[None, :, :, :]
    center_clearance = np.linalg.norm(points[..., None, :] - reef_centers, axis=-1) - reef_radii
    reef = center_clearance.min(axis=(2, 3)) - hull_radius
    boundary = np.minimum(points, env.world_size - points).min(axis=(2, 3)) - hull_radius
    clearance = np.minimum(np.minimum(reef, boundary), min(peer, ref_clearance))
    feasible = (clearance >= env._safety_margin) & geometry_valid
    rate = feasible.mean(axis=1)
    weakest = int(np.argmin(rate))
    best = clearance.max(axis=1)
    bottleneck = int(np.argmin(best))
    warning = env.config["reward"]["safety"]["reef_warning_clearance_m"]
    has_warning_free_orientation = (feasible & (reef >= warning)).any(axis=1)
    # Even point hulls cannot avoid the warning here at this radius and gap pattern.
    unavoidable_warning = center_clearance.min(axis=(2, 3)).max(axis=1) < warning
    worst = {}
    for i, chart in enumerate(env.reefs):
        clearances = center_clearance[..., i].min(axis=2) - hull_radius
        station, phase = np.unravel_index(clearances.argmin(), clearances.shape)
        worst[chart["name"]] = dict(clearance_m=float(clearances[station, phase]),
                                   arc_m=float(stations[station]), xy_m=centers[station].tolist(),
                                   phase_degrees=int(phases[phase]))
    return dict(
        radius_m=radius, angle_gaps_degrees=list(gaps), max_angle_gap_degrees=gap,
        hull_margin_m=geometry["hull_margin_m"], geometry_valid=bool(geometry_valid),
        orientations_per_station=len(phases), all_stations_feasible=bool(feasible.any(axis=1).all()),
        overall_feasible_orientation_fraction=float(feasible.mean()), worst_station_feasible_fraction=float(rate[weakest]),
        lowest_rate_arc_m=float(stations[weakest]), lowest_rate_reference_xy=centers[weakest].tolist(),
        global_min_clearance_m=float(clearance.min()),
        worst_station_best_clearance_m=float(best[bottleneck]),
        bottleneck_arc_m=float(stations[bottleneck]), bottleneck_reference_xy=centers[bottleneck].tolist(),
        minimum_boundary_clearance_m=float(boundary.min()), minimum_same_layer_clearance_m=peer,
        warning_free_station_fraction=float(has_warning_free_orientation.mean()),
        unavoidable_warning_point_hull_station_fraction=float(unavoidable_warning.mean()),
        worst_pose_by_reef=worst,
        no_feasible_station_arc_m=stations[~feasible.any(axis=1)].tolist(),
    )


def formation_scan(env):
    path = env.reference_path
    stations = np.linspace(0., path.length, int(np.ceil(path.length / .05)) + 1)
    centers = path.at_distance(stations)
    cases = {}
    for role, radius in env.ring_radii.items():
        tolerance = env.ring_tolerances[role]
        cases[role] = [
            orientation_scan(env, role, stations, centers, r, (120, 120, 120))
            for r in (radius - tolerance, radius, radius + tolerance)
        ]
        cases[role] += [
            orientation_scan(env, role, stations, centers, radius, gaps)
            for gaps in ((100, 120, 140), (140, 120, 100), (85, 115, 160), (160, 115, 85))
        ]
    return dict(stations=len(stations), spacing_m=float(stations[1]),
                horizontal_safety_margin_m=env._safety_margin, cases=cases)


def prepare_map(ax, env, *, zoom=False):
    ax.set_aspect("equal")
    ax.set(xlim=(11, 52) if zoom else (0, env.world_size[0]),
           ylim=(17, 46) if zoom else (0, env.world_size[1]), xlabel="X (m)", ylabel="Y (m)")
    ax.set_axisbelow(True)
    ax.grid(color="#e3e8eb", linewidth=.65)
    for reef, (_, shallow) in zip(env.reefs, env._reef_circles):
        center = reef["center"]
        ax.add_patch(Circle(center, shallow, fill=False, color="#8f9aa3", linewidth=.8, linestyle=":"))
        ax.add_patch(Circle(center, reef["radius"], facecolor="#cdd4d9", edgecolor="#586975", linewidth=1))
        ax.text(*center, reef["name"], color="#283d4b", ha="center", va="center", fontsize=8, weight="bold")
    for text, point, offset in (("Start", env.reference_start, (-10, -13)), ("Goal", env.reference_goal, (6, 5))):
        ax.scatter(*point, marker="x", color="#654748", s=45, zorder=5)
        ax.annotate(text, point, xytext=offset, textcoords="offset points", fontsize=9)
    return env.reference_path.at_distance(np.linspace(0., env.reference_path.length, 400))


def plot_layout(env, destination):
    figure, ax = plt.subplots(figsize=(8.4, 7.1), layout="constrained")
    route = prepare_map(ax, env)
    ax.plot(*route.T, "--", color="#86575b", linewidth=1.5, label="Reference route")
    spawn = env.config["scenario"]
    ax.add_patch(Ellipse(spawn["spawn_center"], *(2 * axis for axis in spawn["spawn_half_axes_m"]),
                         fill=False, edgecolor="#657381", linestyle=":", linewidth=1, label="Random spawn area"))
    for role, radius in env.ring_radii.items():
        tolerance = env.ring_tolerances[role]
        color = COLORS[role]
        ax.add_patch(Wedge(env.reference_start, radius + tolerance, 0, 360, width=2 * tolerance,
                           facecolor=color, alpha=.16))
        ax.add_patch(Circle(env.reference_start, radius, fill=False, linewidth=1.3, edgecolor=color,
                            label=f"{role.upper()} {radius:.1f} ± {tolerance:.2f} m"))
    for i, (name, ship) in enumerate(zip(labels(env), env.friendly_states())):
        color = COLORS["usv" if i < env.num_surface_blue else "auv"]
        ax.scatter(*ship.pos, color=color, s=31, zorder=4)
        direction = np.array([np.cos(ship.heading), np.sin(ship.heading)])
        ax.annotate("", ship.pos + direction, ship.pos, arrowprops=dict(arrowstyle="-|>", color=color, lw=1.2))
        ax.annotate(name, ship.pos, xytext=(5, -11), textcoords="offset points", color=color, weight="bold")
    ax.legend(loc="upper left", frameon=False)
    width, height = env.world_size
    ax.set_title(f"USV–AUV initial layout  |  Seed {env.seed}  ·  {width:g} × {height:g} m",
                 loc="left", fontsize=15, weight="bold")
    figure.savefig(destination, dpi=160)
    plt.close(figure)


def plot_track(env, rollout, destination):
    summary, points, time, cross_track = rollout
    figure, (ax, error_ax) = plt.subplots(2, 1, figsize=(9, 8), height_ratios=(3, 1), layout="constrained")
    route = prepare_map(ax, env, zoom=True)
    ax.plot(*points.T, color=COLORS["reference"], linewidth=3, label="Integrated USV track")
    ax.plot(*route.T, "--", color="#343539", linewidth=1.1, alpha=.9, label="Reference route")
    ax.scatter(*points[-1], color=COLORS["reference"], facecolors="white", s=65, zorder=6, label="Actual final position")
    ax.scatter(*passage_midpoint(env), marker="+", color="#4d606c", s=55, zorder=6, label="R3–R4 midpoint")
    ax.legend(loc="lower right", frameon=False)
    ax.set_title(f"Independent reference rollout  |  Seed {summary['seed']}  ·  {summary['duration_s']:.1f} s",
                 loc="left", fontsize=15, weight="bold")
    error_ax.plot(time, cross_track, color=COLORS["reference"], linewidth=1)
    error_ax.axhline(0., color="#818d95", linewidth=.7)
    error_ax.set(xlabel="Simulation time (s)", ylabel="Signed cross-track error (m)")
    error_ax.grid(color="#e3e8eb", linewidth=.65)
    figure.savefig(destination, dpi=160)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "validation" / "default_scene")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    config = assemble_team(device="cpu")
    env = FormationEnv(config)
    spawn = spawn_clearances(env)
    layout = args.output / "initial_layout.png"
    plot_layout(env, layout)
    rollout = reference_rollout(config, 0)
    plot_track(env, rollout, args.output / "reference_track.png")
    rollouts = [rollout[0], *(reference_rollout(config, seed)[0] for seed in (1, 2))]
    u = np.linspace(0., 1., 100001)
    path = env.reference_path
    speeds = np.hypot(path.offset[0], path.slope(u))
    integration = (speeds[0] / 2 + speeds[1:-1].sum() + speeds[-1] / 2) / (len(u) - 1)
    midpoint = passage_midpoint(env)
    passage_u = (midpoint[0] - path.start[0]) / path.offset[0]
    result = dict(task_hash=config["hashes"]["task"], reference_length_m=path.length,
                  independent_arc_length_m=float(integration), reference_waypoints_m=path.position(np.linspace(0., 1., 5)).tolist(),
                  reef_passage_midpoint_m=midpoint.tolist(), reference_at_midpoint_x_m=path.position(passage_u).tolist(),
                  spawn_seed=0, spawn=spawn, spawn_sweep=spawn_sweep(env), reference_rollouts=rollouts,
                  static_formation=formation_scan(env))
    report = args.output / "validation.json"
    report.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(report.resolve())
    print(json.dumps(dict(spawn_sweep=result["spawn_sweep"], reference_rollouts=rollouts), indent=2))
    sweep = result["spawn_sweep"]
    width = 2 * config["scenario"]["spawn_half_axes_m"][0]
    if not np.allclose([sweep["minimum_horizontal_span_m"], sweep["maximum_horizontal_span_m"]], width):
        raise SystemExit("sampled deployment did not fill the configured horizontal span")
    if any(set(sweep[key]) != set(labels(env)) for key in ("leftmost_vessels", "rightmost_vessels")):
        raise SystemExit("sampled deployment did not assign both ends across all vessel labels")
    if any(item["collision_at_spawn"] for item in spawn.values()) or not all(
        item["arrival"] and not item["collision"] and not item["out_of_bounds"] for item in rollouts
    ):
        raise SystemExit("scene validation found a spawn collision or an unsafe or incomplete reference rollout")


if __name__ == "__main__":
    main()
