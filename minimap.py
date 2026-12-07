"""Project the intersection of a camera frustum and tile bounds onto XY."""
import numpy as np


def clip_polygon(polygon, x_coefficient, y_coefficient, limit):
    """Clip a convex polygon by a*x + b*y <= limit."""
    if not polygon:
        return []
    result = []
    previous = polygon[-1]
    previous_distance = x_coefficient * previous[0] + y_coefficient * previous[1] - limit
    for current in polygon:
        distance = x_coefficient * current[0] + y_coefficient * current[1] - limit
        if (previous_distance <= 0) != (distance <= 0):
            fraction = previous_distance / (previous_distance - distance)
            result.append(tuple(a + fraction * (b - a) for a, b in zip(previous, current)))
        if distance <= 0:
            result.append(current)
        previous, previous_distance = current, distance
    return result


def clip_planes(matrix):
    """Return the six homogeneous clip inequalities in tile coordinates."""
    matrix = matrix.astype(float)
    return np.concatenate((matrix[:, :3], -matrix[:, :3]), axis=1) - matrix[:, 3:4]


def view_footprint(matrix, extents):
    """Return the visible footprint in tile-local XY coordinates.

    For each XY location there must be some Z inside both the tile's elevation
    range and the camera volume. Pair lower and upper Z constraints to eliminate
    Z, then clip the tile rectangle to the resulting XY half-planes.
    """
    x, y, z = np.asarray(extents, dtype=float) / 2
    polygon = [(-x, -y), (x, -y), (x, y), (-x, y)]
    upper = [(0., 0., 1., z)]
    lower = [(0., 0., -1., z)]
    for a, b, c, offset in clip_planes(matrix).T:
        plane = (a, b, c, -offset)
        if c > 0:
            upper.append(plane)
        elif c < 0:
            lower.append(plane)
        else:
            polygon = clip_polygon(polygon, a, b, -offset)
    for a, b, c, limit in upper:
        for la, lb, lc, llimit in lower:
            polygon = clip_polygon(polygon, c*la - lc*a, c*lb - lc*b, c*llimit - lc*limit)
            if not polygon:
                return []
    return polygon


def overview_frame(extents, vantage_xy, size):
    """Fit the tile and projected vantage point with a uniform scale and padding."""
    half = np.asarray(extents[:2], dtype=float) / 2
    low = np.minimum(-half, vantage_xy)
    high = np.maximum(half, vantage_xy)
    center = (low + high) / 2
    scale = 2 * (1 - 12 / size) / max(float(np.max(high - low)), 1e-9)
    return center, scale
