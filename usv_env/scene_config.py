"""Geometry checks in metres for the configured starting scene."""
import numpy as np

from .geometry import capsule_circle_clearance, capsule_inside_rectangle, capsule_segment
from .reference_navigation import ReferencePath
from .vo_guidance import depth_separated, dimensions


def _spawn_hull_radius(config):
    return max(.5 * np.hypot(*dimensions(config, surface)) for surface in (True, False))


def sample_friendly_positions(config, rng):
    """Fill both horizontal ends, then sample the remaining vessels inside the ellipse."""
    scene = config["scenario"]
    center = np.asarray(scene["spawn_center"], dtype=float)
    half_axes = np.asarray(scene["spawn_half_axes_m"], dtype=float)
    spacing = 2 * _spawn_hull_radius(config) + config["depth"]["horizontal_safety_margin_m"]
    count = config["env"]["num_surface_blue"] + config["env"]["num_submarines"]
    edge_offset = np.array([half_axes[0], 0.])
    for _ in range(8):
        positions = [center - edge_offset, center + edge_offset]
        for _ in range(256):
            bearing = rng.uniform(0., 2 * np.pi)
            distance = np.sqrt(rng.random())
            direction = np.array([np.cos(bearing), np.sin(bearing)])
            candidate = center + distance * half_axes * direction
            if all(np.linalg.norm(candidate - other) >= spacing for other in positions):
                positions.append(candidate)
                if len(positions) == count:
                    # Assign both ends and the interior positions to random vessel labels.
                    return np.asarray(positions)[rng.permutation(count)]
    raise ValueError("spawn ellipse is too small to sample a safe friendly deployment")


def validate_scene(config):
    world = np.asarray(config["env"]["world_size"], dtype=float)
    reefs, depth, ship = (config[key] for key in ("reefs", "depth", "ship"))
    scene, reference = (config[key] for key in ("scenario", "reference"))
    if world.shape != (2,) or not np.isfinite(world).all() or np.any(world <= 0):
        raise ValueError("invalid world size")

    circles = [(np.asarray(reef["center"], dtype=float),
                reef["radius"] + depth["reef_shallow_buffer_m"]) for reef in reefs]
    for i, (center, radius) in enumerate(circles):
        if (center.shape != (2,) or not np.isfinite(center).all() or radius <= 0
                or np.any(center - radius < 0) or np.any(center + radius > world)):
            raise ValueError("reef exclusion contour outside world")
        if any(np.linalg.norm(center - other) <= radius + other_radius
               for other, other_radius in circles[:i]):
            raise ValueError("reef exclusion contours overlap")

    start, goal = (np.asarray(reference[key], dtype=float) for key in ("start", "goal"))
    for point in (start, goal):
        if point.shape != (2,) or not np.isfinite(point).all() or np.any(point < 0) or np.any(point > world):
            raise ValueError("reference route endpoint outside world")
    if start[0] >= goal[0] or not np.isfinite(
        [reference["curve_amplitude_m"], reference.get("channel_bend_m", 0.)]
    ).all():
        raise ValueError("reference curve requires increasing x and finite bend amplitudes")
    if (not 0 < reference["initial_speed_mps"] <= reference["cruise_speed_mps"]
            <= reference["max_speed_mps"] <= ship["max_speed_blue"]
            or reference["speed_ramp_seconds"] <= 0):
        raise ValueError("invalid reference speed profile")
    los = reference["los"]
    if (los["lookahead_m"] <= 0 or not 0 < los["arrival_radius_m"] < los["slowdown_distance_m"]
            or not 0 < los["arrival_speed_mps"] < reference["cruise_speed_mps"]):
        raise ValueError("invalid LOS lookahead or arrival criteria")
    path = ReferencePath(reference)
    surface_size = dimensions(config, True)
    goal_capsule = capsule_segment(goal, path.heading(1.), *surface_size)
    if not capsule_inside_rectangle(goal_capsule, world):
        raise ValueError("reference goal lacks hull clearance from the boundary")
    if any(capsule_circle_clearance(goal_capsule, center, radius) <= 0 for center, radius in circles):
        raise ValueError("reference goal lacks hull clearance from a reef")

    lead = capsule_segment(start, path.heading(0.), *surface_size)
    if not capsule_inside_rectangle(lead, world):
        raise ValueError("reference start lacks hull clearance from the boundary")
    if any(capsule_circle_clearance(lead, center, radius) <= 0 for center, radius in circles):
        raise ValueError("reference start lacks hull clearance from a reef")

    center = np.asarray(scene["spawn_center"], dtype=float)
    half_axes = np.asarray(scene["spawn_half_axes_m"], dtype=float)
    if (center.shape != (2,) or not np.isfinite(center).all()
            or half_axes.shape != (2,) or not np.isfinite(half_axes).all() or np.any(half_axes <= 0.)):
        raise ValueError("invalid friendly spawn ellipse")
    hull_radius = _spawn_hull_radius(config)
    margin = depth["horizontal_safety_margin_m"]
    if 2 * half_axes[0] < 2 * hull_radius + margin:
        raise ValueError("friendly spawn ellipse cannot safely separate the two ends")
    padding = hull_radius + margin
    extent = half_axes + padding
    if np.any(center - extent < 0.) or np.any(center + extent > world):
        raise ValueError("friendly spawn ellipse lacks boundary clearance")

    def clearance_to_spawn_bounds(point):
        offset = point - center
        box_clearance = np.linalg.norm(np.maximum(np.abs(offset) - half_axes, 0.))
        normal = offset / half_axes**2
        normal_length = np.linalg.norm(normal)
        if normal_length == 0.:
            return 0.
        # The tangent line bounds the ellipse where the enclosing box is too loose.
        normal /= normal_length
        tangent_clearance = offset @ normal - np.linalg.norm(half_axes * normal)
        return max(box_clearance, tangent_clearance)

    if any(clearance_to_spawn_bounds(reef_center) < padding + radius for reef_center, radius in circles):
        raise ValueError("friendly spawn ellipse lacks reef clearance")
    if clearance_to_spawn_bounds(start) < padding + .5 * np.hypot(*surface_size):
        raise ValueError("friendly spawn ellipse lacks clearance from the reference start")

    initial_hulls = 1 + config["env"]["num_surface_blue"] + config["env"]["num_submarines"]
    return {"initial_hulls": initial_hulls, "reefs": len(circles),
            "cross_depth_separated": depth_separated(config)}
