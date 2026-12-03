"""Arc-length LOS guidance for the physical surface reference vessel."""

import math

import numpy as np

from .geometry import wrap_angle


class ReferencePath:
    def __init__(self, settings):
        self.start = np.asarray(settings["start"], dtype=float)
        self.goal = np.asarray(settings["goal"], dtype=float)
        self.offset = self.goal - self.start
        self.amplitude = float(settings["curve_amplitude_m"])
        self.channel_bend = float(settings.get("channel_bend_m", 0.))
        self.parameters = np.linspace(0., 1., 1025)
        speeds = np.hypot(self.offset[0], self.slope(self.parameters))
        self.arc_lengths = np.r_[0., np.cumsum((speeds[:-1] + speeds[1:]) / (2 * 1024))]
        self.length = float(self.arc_lengths[-1])
        self.settings = settings

    def _lateral_offset(self, phase, sine):
        # sin²(phase) sin(2 phase) fades the channel bend at both endpoints.
        return self.amplitude * sine(phase) + self.channel_bend * (
            .5 * sine(2 * phase) - .25 * sine(4 * phase))

    def position(self, u):
        u = np.asarray(u)
        return self.start + u[..., None] * self.offset + np.stack(
            (np.zeros_like(u), self._lateral_offset(math.pi * u, np.sin)), axis=-1
        )

    def slope(self, u):
        phase = math.pi * u
        return (self.offset[1] + self.amplitude * math.pi * np.cos(phase)
                + self.channel_bend * math.pi * (np.cos(2 * phase) - np.cos(4 * phase)))

    def at_distance(self, distance):
        return self.position(np.interp(distance, self.arc_lengths, self.parameters))

    def heading(self, u):
        return math.atan2(self.slope(u), self.offset[0])

    def project(self, position):
        """Find the closest route point and signed port-side tracking error."""
        x, y = position - self.start
        dx, dy = self.offset
        u = min(1., max(0., x / dx))
        for _ in range(8):
            phase = math.pi * u
            residual_y = dy * u + self._lateral_offset(phase, math.sin) - y
            slope = self.slope(u)
            slope_derivative = math.pi**2 * (
                -self.amplitude * math.sin(phase)
                + self.channel_bend * (-2 * math.sin(2 * phase) + 4 * math.sin(4 * phase)))
            gradient = dx * (dx * u - x) + slope * residual_y
            curvature = dx**2 + slope**2 + residual_y * slope_derivative
            next_u = min(1., max(0., u - gradient / max(curvature, dx**2 / 2.)))
            if abs(next_u - u) < 1.e-10:
                break
            u = next_u
        heading = self.heading(u)
        error = position - self.position(u)
        cross_track = -math.sin(heading) * error[0] + math.cos(heading) * error[1]
        return float(np.interp(u, self.parameters, self.arc_lengths)), heading, float(cross_track)

    def speed_at_time(self, now):
        initial, cruise = (self.settings[key] for key in ("initial_speed_mps", "cruise_speed_mps"))
        fraction = min(now / self.settings["speed_ramp_seconds"], 1.)
        return initial + (cruise - initial) * fraction

    def arrived(self, state):
        los = self.settings["los"]
        return (np.linalg.norm(state.pos - self.goal) <= los["arrival_radius_m"]
                and state.ground_speed <= los["arrival_speed_mps"])


def _safe_course(state, course, speed, reefs, peers, world, hull_radius, margin, lookahead):
    """Choose the nearest clear course over a local lookahead, or brake in place."""
    horizon = lookahead / max(speed, state.ground_speed, .1)
    offsets = np.asarray([center - state.pos for center, _ in reefs] +
                         [peer.pos - state.pos for peer in peers], dtype=float).reshape(-1, 2)
    velocities = np.asarray([(0., 0.) for _ in reefs] + [peer.velocity for peer in peers],
                            dtype=float).reshape(-1, 2)
    radii = hull_radius + margin + np.asarray([radius for _, radius in reefs] + [hull_radius] * len(peers))
    edge = hull_radius + margin

    def is_clear(candidate):
        travel = np.array([math.cos(candidate), math.sin(candidate)]) * max(speed, state.ground_speed) * horizon
        endpoint = state.pos + travel
        if np.any(endpoint < edge) or np.any(endpoint > world - edge):
            return False
        relative_travel = travel - velocities * horizon
        fraction = np.clip(np.sum(offsets * relative_travel, axis=1)
                           / np.maximum(np.sum(relative_travel**2, axis=1), 1.e-12), 0., 1.)
        return bool(np.all(np.linalg.norm(offsets - fraction[:, None] * relative_travel, axis=1) > radii))

    if is_clear(course):
        return course, speed
    for angle in (15, 30, 45, 60, 75, 90):
        offset = math.radians(angle)
        candidates = sorted((course - offset, course + offset),
                            key=lambda candidate: abs(wrap_angle(candidate - state.heading)))
        for candidate in candidates:
            if is_clear(candidate):
                return candidate, speed
    return state.heading, 0.


def reference_action(state, path, now, reefs, peers, world, hull_radius, margin, dynamics):
    settings = path.settings["los"]
    progress, tangent, cross_track = path.project(state.pos)
    course = tangent - math.atan2(cross_track, settings["lookahead_m"])
    remaining = path.length - progress
    # Keep the path tangent at the end. Steering directly at the endpoint
    # makes small lateral errors turn into abrupt changes of course as it nears.
    speed = path.speed_at_time(now) * min(1., remaining / settings["slowdown_distance_m"])
    course, speed = _safe_course(
        state, course, speed, reefs, peers, world, hull_radius, margin, settings["lookahead_m"],
    )
    sideslip = math.atan2(state.sway_speed, max(state.speed, .10))
    heading_error = float(wrap_angle(course - sideslip - state.heading))
    cruise = speed * max(0., math.cos(heading_error))
    return dynamics.reference_action(
        state,
        desired_yaw_rate=1.2 * heading_error,
        desired_surge_acceleration=1.5 * (cruise - state.speed),
    )
