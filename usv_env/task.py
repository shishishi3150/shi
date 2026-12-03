"""Geometry and simultaneous hold criteria for the two formation rings."""
from dataclasses import dataclass
import math

import numpy as np


def encirclement_geometry(target, positions):
    """Measure actual enclosure, without assigned vertices or desired points."""
    offsets = np.asarray(positions, dtype=float).reshape(-1, 2) - np.asarray(target, dtype=float)
    radii = np.linalg.norm(offsets, axis=1)
    if len(offsets) < 3:
        return dict(radii_m=radii.tolist(), maximum_angle_gap_rad=2 * math.pi, hull_margin_m=0.)
    angles = np.arctan2(offsets[:, 1], offsets[:, 0])
    order = np.argsort(angles)
    angles = angles[order]
    vertices = offsets[order]
    edges = np.roll(vertices, -1, axis=0) - vertices
    lengths = np.linalg.norm(edges, axis=1)
    gap = float(np.max(np.diff(np.r_[angles, angles[0] + 2 * math.pi])))
    # Sorted bearings put an enclosing polygon counterclockwise. A target
    # outside it has a negative signed distance to at least one edge.
    margins = (edges[:, 1] * vertices[:, 0] - edges[:, 0] * vertices[:, 1]) / np.maximum(lengths, 1e-8)
    margin = float(np.min(margins)) if np.all(lengths > 1e-8) else 0.
    return dict(radii_m=radii.tolist(), maximum_angle_gap_rad=gap, hull_margin_m=margin)


def formation_quality(reference, points, errors, hull_margin, settings):
    if len(points) != 3:
        return 0.
    offsets = points - reference
    angles = np.sort(np.arctan2(offsets[:, 1], offsets[:, 0]))
    gaps = np.degrees(np.diff(np.r_[angles, angles[0] + 2 * math.pi]))
    angular_error = np.sqrt(np.mean((gaps - 120.)**2))
    distance_score = math.exp(-errors.max() / settings["distance_scale_m"])
    angle_score = math.exp(-(angular_error / settings["angle_scale_deg"])**2)
    area_twice = abs(float(np.linalg.det(np.stack((points[1] - points[0], points[2] - points[0])))))
    hull_score = 0.
    if area_twice > 1e-8:
        hull_score = float(np.clip(
            (hull_margin + settings["hull_offset_m"]) / settings["hull_scale_m"], 0., 1.
        ))
    return distance_score * (.5 * angle_score + .5 * hull_score)


def ring_radii(config):
    return {role: config[f"{role}_radius_m"] for role in ("usv", "auv")}


@dataclass(frozen=True)
class RingAssessment:
    radii: np.ndarray
    radius_errors: np.ndarray
    angle_gap_degrees: float
    hull_margin_m: float
    quality: float
    valid: bool


def assess_ring(reference, positions, active, role, criteria, settings):
    radius = criteria[f"{role}_radius_m"]
    tolerance = criteria[f"{role}_radius_tolerance_m"]
    active_points = positions[active]
    geometry = encirclement_geometry(reference, active_points)
    radii = np.linalg.norm(positions - reference, axis=1)
    errors = np.maximum(np.abs(radii - radius) - tolerance, 0.)
    gap = math.degrees(geometry["maximum_angle_gap_rad"])
    margin = geometry["hull_margin_m"]
    quality = formation_quality(reference, active_points, errors[active], margin, settings)
    valid = bool(
        active.all() and np.all(errors <= 1e-6)
        and gap <= criteria["maximum_angle_gap_degrees"] + 1e-6
        and margin >= criteria["minimum_hull_margin_m"] - 1e-6
    )
    return RingAssessment(radii, errors, gap, margin, quality, valid)

def ring_deficits(ring, role, criteria):
    """Bounded nonnegative violations of the actual per-layer task thresholds."""
    excess = np.array([
        np.max(ring.radius_errors),
        max(0., ring.angle_gap_degrees - criteria["maximum_angle_gap_degrees"]),
        max(0., criteria["minimum_hull_margin_m"] - ring.hull_margin_m),
    ])
    scale = np.array([criteria[f"{role}_radius_tolerance_m"], 40., criteria["minimum_hull_margin_m"]])
    return excess / (scale + excess)


def interleaving_diagnostics(reference, positions, surface_count):
    offsets = np.asarray(positions) - reference
    angles = np.arctan2(offsets[:, 1], offsets[:, 0])
    order = np.argsort(angles)
    types = order < surface_count
    gaps = np.degrees(np.diff(np.r_[angles[order], angles[order[0]] + 2 * math.pi]))
    return float(np.sqrt(np.mean((gaps - 60.)**2))), float(np.mean(types != np.roll(types, 1)))
