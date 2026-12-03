"""Shared exact 3-DOF force arithmetic; no safety prediction or planning."""
import math
import numpy as np
from numba import njit

def model_arrays(model):
    """Read the actual model parameters once, never hard-code a second model."""
    p = model.parameters
    if 'm11' in p:
        damping = [p['d11'], p['d11_quad'], 0., p['d22'], p['d22_quad'], 0.,
                   0., 0., 0., 0., 0., 0., p['d33'], 0., p['d33_quad']]
    else:
        damping = [-p[k] for k in ('x_u', 'x_abs_u_u', 'x_uuu',
            'y_v', 'y_abs_v_v', 'y_abs_r_v', 'y_r', 'y_abs_v_r', 'y_abs_r_r',
            'n_v', 'n_abs_v_v', 'n_abs_r_v', 'n_r', 'n_abs_v_r', 'n_abs_r_r')]
    limits = np.array([model.min_speed, model.max_speed, model.max_sway_speed,
        model.max_yaw_rate, model.max_surge_force, model.max_yaw_moment])
    return np.asarray(damping), model.mass_matrix, model.inverse_mass_matrix, limits


@njit(cache=True)
def _loads(u, v, r, damping, mass):
    c13 = -(mass[1, 1]*v + mass[1, 2]*r)
    c23 = mass[0, 0]*u
    d11 = damping[0] + damping[1]*abs(u) + damping[2]*u*u
    d22 = damping[3] + damping[4]*abs(v) + damping[5]*abs(r)
    d23 = damping[6] + damping[7]*abs(v) + damping[8]*abs(r)
    d32 = damping[9] + damping[10]*abs(v) + damping[11]*abs(r)
    d33 = damping[12] + damping[13]*abs(v) + damping[14]*abs(r)
    return (c13*r + d11*u, c23*r + (d22*v + d23*r),
            (-c13*u - c23*v) + (d32*v + d33*r))


@njit(cache=True)
def step_state(q, action, damping, mass, inverse, limits, dt, substeps, water=None, clamps=None):
    """Return boundary-rounded state and the unrounded integration trace."""
    following = np.empty(6, np.float64)
    trace = np.empty((substeps+1, 3))
    _step_state_into(q, action, damping, mass, inverse, limits, dt, substeps, following, trace, water, clamps)
    return following, trace


@njit(cache=True)
def _step_state_into(q, action, damping, mass, inverse, limits, dt, substeps, following, trace, water=None, clamps=None):
    """The same arithmetic into caller-owned state/trace buffers.

    Read every starting scalar before writing, so q and following may alias.
    No integration, rounding, safety or braking step is removed.
    """
    x, y, u, v, r, heading = q
    trace[0, 0], trace[0, 1], trace[0, 2] = x, y, heading
    force = min(limits[4], max(-limits[4], action[0]))
    moment = min(limits[5], max(-limits[5], action[1]))
    h = dt/substeps
    for k in range(substeps):
        relative_u, relative_v = u, v
        if water is not None:
            c, s = math.cos(heading), math.sin(heading)
            relative_u -= c * water[0] + s * water[1]
            relative_v -= -s * water[0] + c * water[1]
        l0, l1, l2 = _loads(relative_u, relative_v, r, damping, mass)
        f0, f1, f2 = force-l0, -l1, moment-l2
        du = inverse[0, 0]*f0 + inverse[0, 1]*f1 + inverse[0, 2]*f2
        dv = inverse[1, 0]*f0 + inverse[1, 1]*f1 + inverse[1, 2]*f2
        dr = inverse[2, 0]*f0 + inverse[2, 1]*f1 + inverse[2, 2]*f2
        next_u, next_v, next_r = u + du*h, v + dv*h, r + dr*h
        if clamps is not None:
            clamps[0] += int(not limits[0] <= next_u <= limits[1])
            clamps[1] += int(abs(next_v) > limits[2])
            clamps[2] += int(abs(next_r) > limits[3])
        u = min(limits[1], max(limits[0], next_u))
        v = min(limits[2], max(-limits[2], next_v))
        r = min(limits[3], max(-limits[3], next_r))
        heading = (heading+r*h+math.pi) % (2.*math.pi)-math.pi
        cosine, sine = math.cos(heading), math.sin(heading)
        x += (cosine*u-sine*v)*h
        y += (sine*u+cosine*v)*h
        trace[k+1, 0], trace[k+1, 1], trace[k+1, 2] = x, y, heading
    following[0], following[1] = float(np.float32(x)), float(np.float32(y))
    following[2], following[3], following[4], following[5] = u, v, r, heading


