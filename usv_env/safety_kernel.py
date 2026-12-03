"""Unchanged continuous swept-capsule collision kernel for REAL physics.

No action prediction, candidate search or backup trajectory certification.
All integration segments and the original 1e-8 m contact tolerance remain.
"""
import math
import numpy as np
from numba import njit


@njit(cache=True)
def _point_distance(px, py, ax, ay, bx, by):
    dx, dy = bx-ax, by-ay
    denom = dx*dx+dy*dy
    alpha = min(1., max(0., ((px-ax)*dx+(py-ay)*dy)/denom)) if denom > 1.e-16 else 0.
    return math.hypot(px-ax-alpha*dx, py-ay-alpha*dy)


@njit(cache=True)
def _segment_distance(ax, ay, bx, by, cx, cy, dx, dy):
    rx, ry, sx, sy = bx-ax, by-ay, dx-cx, dy-cy
    denominator = rx*sy-ry*sx
    if abs(denominator) > 1.e-12:
        qx, qy = cx-ax, cy-ay
        t, u = (qx*sy-qy*sx)/denominator, (qx*ry-qy*rx)/denominator
        if 0. <= t <= 1. and 0. <= u <= 1.:
            return 0.
    return min(_point_distance(ax, ay, cx, cy, dx, dy),
        _point_distance(bx, by, cx, cy, dx, dy),
        _point_distance(cx, cy, ax, ay, bx, by),
        _point_distance(dx, dy, ax, ay, bx, by))


@njit(cache=True)
def _trace_pose(points, t):
    value = t*(len(points)-1)
    index = min(int(value), len(points)-2)
    fraction = value-index
    first, following = points[index], points[index+1]
    angle = (following[2]-first[2]+math.pi) % (2.*math.pi)-math.pi
    return ((1.-fraction)*first[0]+fraction*following[0],
            (1.-fraction)*first[1]+fraction*following[1], first[2]+fraction*angle)


@njit(cache=True)
def _path_clearance(a, b, t, dimensions, world, kind, circle):
    x, y, heading = _trace_pose(a, t)
    length, width, length_b, width_b = dimensions
    radius = .5*width
    half = max(.5*length-radius, 0.)
    dx, dy = half*math.cos(heading), half*math.sin(heading)
    ax, ay, bx, by = x-dx, y-dy, x+dx, y+dy
    if kind == 0:
        return min(ax-radius, ay-radius, bx-radius, by-radius,
            world[0]-ax-radius, world[1]-ay-radius,
            world[0]-bx-radius, world[1]-by-radius)
    if kind == 1:
        return _point_distance(circle[0], circle[1], ax, ay, bx, by)-radius-circle[2]
    x, y, heading = _trace_pose(b, t)
    radius_b = .5*width_b
    half_b = max(.5*length_b-radius_b, 0.)
    dx, dy = half_b*math.cos(heading), half_b*math.sin(heading)
    return _segment_distance(ax, ay, bx, by, x-dx, y-dy, x+dx, y+dy)-radius-radius_b


@njit(cache=True)
def _swept_interval(a, b, dimensions, world, kind, circle,
                    start, span, motion_bound, left, right, fa, fb, tolerance):
    bound = motion_bound*(right-left)
    if (fa+fb-bound)/2. > tolerance:
        return False
    middle = (left+right)/2.
    fm = _path_clearance(a, b, start+middle*span, dimensions, world, kind, circle)
    if fm <= tolerance:
        return True
    if bound <= tolerance:
        return False
    return (_swept_interval(a, b, dimensions, world, kind, circle, start, span,
            motion_bound, left, middle, fa, fm, tolerance) or
        _swept_interval(a, b, dimensions, world, kind, circle, start, span,
            motion_bound, middle, right, fm, fb, tolerance))


@njit(cache=True)
def path_contact_kernel(a, b, times, dimensions, world, kind, circle, tolerance=1.e-8):
    """Original continuous capsule test, including adaptive interval bisection.

    All original integration segments and the 1e-8 contact tolerance remain.
    This kernel only removes Python closures and temporary geometry arrays.
    """
    for index in range(len(times)-1):
        start, end = times[index], times[index+1]
        x0, y0, h0 = _trace_pose(a, start)
        x1, y1, h1 = _trace_pose(a, end)
        angle = (h1-h0+math.pi) % (2.*math.pi)-math.pi
        bound = math.hypot(x1-x0, y1-y0)+.5*dimensions[0]*abs(angle)
        if kind == 2:
            x0, y0, h0 = _trace_pose(b, start)
            x1, y1, h1 = _trace_pose(b, end)
            angle = (h1-h0+math.pi) % (2.*math.pi)-math.pi
            bound += math.hypot(x1-x0, y1-y0)+.5*dimensions[2]*abs(angle)
        fa = _path_clearance(a, b, start, dimensions, world, kind, circle)
        fb = _path_clearance(a, b, end, dimensions, world, kind, circle)
        if min(fa, fb) <= 0.:
            return True
        if _swept_interval(a, b, dimensions, world, kind, circle, start, end-start,
                bound, 0., 1., fa, fb, tolerance):
            return True
    return False


