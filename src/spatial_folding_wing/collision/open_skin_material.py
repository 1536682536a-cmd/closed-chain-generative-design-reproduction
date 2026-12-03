"""Finite material decomposition for polygonal wings with an empty cut interface.

Each non-interface boundary generates an inward band clipped to the wing.
The material is the UNION of these bands, never the filled wing polygon.
Corners may belong to two bands; this is not two independent material layers.
The interface itself generates no band. Neighboring physical skin ends are
not removed with the interface. This is a floating-point geometry kernel,
not a motion/collision certificate.
"""
from __future__ import annotations

from collections.abc import Sequence
from math import hypot, isfinite

from .envelope2d import PolygonObstacle


def convex_open_skin_strips(
    polygon: Sequence[Sequence[float]], *, passage_index: int, thickness: float, prefix: str
) -> tuple[PolygonObstacle, ...]:
    """Return inward skin pieces without filling the empty cut interface.

    The closed outline only clips material. It is not itself an obstacle.
    No installation-domain approximation or zero-width edge replaces skin.
    """
    if isinstance(thickness, bool) or not isfinite(thickness) or thickness <= 0:
        raise ValueError("skin thickness must be finite and positive")
    points = tuple(tuple(map(float, point)) for point in polygon)
    if len(points) < 3 or any(len(point) != 2 or not all(map(isfinite, point)) for point in points):
        raise ValueError("polygon must contain finite two-dimensional vertices")
    if type(passage_index) is not int or not 0 <= passage_index < len(points):
        raise ValueError("passage index must identify exactly one boundary edge")
    if not isinstance(prefix, str) or not prefix:
        raise ValueError("material prefix must be a nonempty string")
    edges = tuple(zip(points, points[1:] + points[:1], strict=True))
    area2 = sum(a[0]*b[1]-a[1]*b[0] for a, b in edges)
    if not isfinite(area2) or area2 == 0:
        raise ValueError("polygon must be convex and nondegenerate")
    sign = 1. if area2 > 0 else -1.
    normals = []
    convex = True
    for a, b in edges:
        dx, dy = b[0]-a[0], b[1]-a[1]
        length = hypot(dx, dy)
        if length == 0:
            raise ValueError("polygon must have nonzero edges")
        nx, ny = -sign*dy/length, sign*dx/length
        if any(nx*(p[0]-a[0])+ny*(p[1]-a[1]) < -1e-12 for p in points):
            convex = False
        normals.append((nx, ny))
    if not convex:
        return _nonconvex_open_skin_strips(
            points, edges, normals, passage_index, thickness, prefix, sign
        )
    strips = []
    for index, ((origin, _), (nx, ny)) in enumerate(zip(edges, normals, strict=True)):
        if index == passage_index:
            continue
        clipped = []
        for a, b in edges:
            da = nx*(a[0]-origin[0])+ny*(a[1]-origin[1])-thickness
            db = nx*(b[0]-origin[0])+ny*(b[1]-origin[1])-thickness
            if da <= 0:
                clipped.append(a)
            if (da < 0 < db) or (db < 0 < da):
                t = da/(da-db)
                clipped.append((a[0]+t*(b[0]-a[0]), a[1]+t*(b[1]-a[1])))
        # Boundary coincidences can repeat points; never emit degenerate solids.
        unique = tuple(dict.fromkeys(clipped))
        if len(unique) < 3:
            raise ValueError("skin band is numerically degenerate")
        strips.append(PolygonObstacle(f"{prefix}:{index}", unique))
    return tuple(strips)


def _nonconvex_open_skin_strips(
    points, edges, normals, passage_index, thickness, prefix, sign
):
    """Intersect each inward edge band with an ear-clipped polygon."""

    triangles = _ear_clip(points, sign)
    strips = []
    for edge_index, ((a, b), (nx, ny)) in enumerate(zip(edges, normals, strict=True)):
        if edge_index == passage_index:
            continue
        band = (a, b, (b[0] + nx * thickness, b[1] + ny * thickness),
                (a[0] + nx * thickness, a[1] + ny * thickness))
        piece_index = 0
        for triangle in triangles:
            clipped = _clip_convex(triangle, band)
            if len(clipped) < 3 or abs(_signed_area2(clipped)) <= 1e-12:
                continue
            strips.append(PolygonObstacle(f"{prefix}:{edge_index}:{piece_index}", clipped))
            piece_index += 1
    if not strips:
        raise ValueError("nonconvex skin decomposition produced no material")
    return tuple(strips)


def _ear_clip(points, sign):
    indices = list(range(len(points)))
    triangles = []
    while len(indices) > 3:
        ear = None
        for position, current in enumerate(indices):
            previous = indices[position - 1]
            following = indices[(position + 1) % len(indices)]
            triangle = (points[previous], points[current], points[following])
            if sign * _cross(triangle[0], triangle[1], triangle[2]) <= 1e-12:
                continue
            others = (index for index in indices if index not in (previous, current, following))
            if any(_point_in_triangle(points[index], triangle, sign) for index in others):
                continue
            ear = position
            triangles.append(triangle)
            break
        if ear is None:
            raise ValueError("polygon must be simple and nondegenerate")
        indices.pop(ear)
    triangles.append(tuple(points[index] for index in indices))
    return tuple(triangles)


def _point_in_triangle(point, triangle, sign):
    return all(
        sign * _cross(a, b, point) >= -1e-12
        for a, b in zip(triangle, triangle[1:] + triangle[:1], strict=True)
    )


def _clip_convex(subject, clip_polygon):
    output = list(subject)
    clip_sign = 1. if _signed_area2(clip_polygon) > 0 else -1.
    for a, b in zip(clip_polygon, clip_polygon[1:] + clip_polygon[:1], strict=True):
        source, output = output, []
        if not source:
            break
        for first, second in zip(source, source[1:] + source[:1], strict=True):
            first_side = clip_sign * _cross(a, b, first)
            second_side = clip_sign * _cross(a, b, second)
            first_inside, second_inside = first_side >= -1e-12, second_side >= -1e-12
            if first_inside:
                output.append(first)
            if first_inside != second_inside:
                denominator = first_side - second_side
                ratio = first_side / denominator
                output.append((first[0] + ratio * (second[0] - first[0]),
                               first[1] + ratio * (second[1] - first[1])))
    unique = []
    for point in output:
        if not unique or hypot(point[0] - unique[-1][0], point[1] - unique[-1][1]) > 1e-12:
            unique.append(point)
    if len(unique) > 1 and hypot(unique[0][0] - unique[-1][0],
                                 unique[0][1] - unique[-1][1]) <= 1e-12:
        unique.pop()
    return tuple(unique)


def _cross(a, b, c):
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def _signed_area2(points):
    return sum(
        a[0] * b[1] - a[1] * b[0]
        for a, b in zip(points, points[1:] + points[:1], strict=True)
    )
