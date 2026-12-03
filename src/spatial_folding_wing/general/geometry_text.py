"""Bounded compilation of user-entered 2D region text to polygons.

The general task contract intentionally accepts only polygons.  This module is
the explicit boundary between convenient text input and that contract.  It
does not execute user text: expressions are parsed with a small AST whitelist
and evaluated by this module only.

Analytic profiles are conservative only under the explicit, user-supplied
``error`` bound.  The bound means that each function differs from its linear
interpolation on every sampling interval by at most ``error``.  The compiler
then expands the lower/upper sampled boundaries outward by that amount.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass
from math import acos, asin, atan, cos, exp, isfinite, log, pi, sin, sqrt, tan
from typing import Any

Point = tuple[float, float]

_MAX_SOURCE_LENGTH = 4_096
_MAX_EXPRESSION_LENGTH = 512
_MAX_AST_NODES = 128
_MAX_VERTEX_COUNT = 2_048
_CIRCLE_SAMPLE_COUNT = 64
_MAX_ABSOLUTE_VALUE = 1_000_000_000.0
_EPSILON = 1e-9
_FUNCTIONS = {
    "abs": abs,
    "acos": acos,
    "asin": asin,
    "atan": atan,
    "cos": cos,
    "exp": exp,
    "log": log,
    "sin": sin,
    "sqrt": sqrt,
    "tan": tan,
}


class GeometryTextCompileError(ValueError):
    """Raised for invalid, unbounded, or unsupported geometry text."""


@dataclass(frozen=True, slots=True)
class CompiledTextGeometry:
    """A deterministic polygon and the representation used to derive it."""

    vertices: tuple[Point, ...]
    source_representation: str
    conservative_under_declared_error_bound: bool
    sample_count: int | None
    declared_error_bound: float | None = None

    def as_geometry(self) -> dict[str, Any]:
        """Return the public general-task polygon representation."""

        return {
            "type": "POLYGON",
            "source_representation": self.source_representation,
            "vertices": [[x, y] for x, y in self.vertices],
        }

    def metadata(self) -> dict[str, Any]:
        """Return UI metadata without extending the versioned task contract."""

        return {
            "conservative_under_declared_error_bound": (
                self.conservative_under_declared_error_bound
            ),
            "sample_count": self.sample_count,
            "declared_error_bound": self.declared_error_bound,
        }


def compile_text_geometry(source: str) -> CompiledTextGeometry:
    """Compile bounded closed-region text into a general-task polygon.

    Supported examples::

        poly((0,0),(4,0),(4,2),(0,2))
        circle(2, 1, 1)
        profile(0, 4; lower=0; upper=2+0.1*sin(x); samples=33; error=0.002)
        sampled_profile(lower=(0,0),(2,0),(4,0); upper=(0,2),(2,3),(4,2))
        parametric(0, 2*pi; x=2*cos(t); y=sin(t); samples=65; error=0.002)
        spline(points=(0,0),(2,0),(2,2),(0,2); samples=64; error=0.002)

    A standalone ``y=f(x)`` is deliberately not accepted because synthesis
    geometry must be a closed region.  Use it as ``lower`` or ``upper`` in a
    ``profile`` declaration instead.
    """

    if not isinstance(source, str):
        raise GeometryTextCompileError("geometry text must be a string")
    text = source.strip()
    if not text or len(text) > _MAX_SOURCE_LENGTH:
        raise GeometryTextCompileError("geometry text must contain 1 to 4096 characters")
    name, argument_text = _parse_call(text)
    if name == "rect":
        values = [_constant_value(value) for value in _split_top_level(argument_text, ",")]
        if len(values) != 4:
            raise GeometryTextCompileError("rect requires xmin, ymin, xmax, ymax")
        xmin, ymin, xmax, ymax = values
        if not xmin < xmax or not ymin < ymax:
            raise GeometryTextCompileError("rect must have positive area")
        return _polygon_result(
            ((xmin, ymin), (xmax, ymin), (xmax, ymax), (xmin, ymax)), "POLYGON"
        )
    if name == "circle":
        values = [_constant_value(value) for value in _split_top_level(argument_text, ",")]
        if len(values) != 3:
            raise GeometryTextCompileError("circle requires cx, cy, radius")
        center_x, center_y, radius = values
        if radius <= 0:
            raise GeometryTextCompileError("circle radius must be positive")
        # Circumscribe the disk so a polygonal keep-out never understates the
        # forbidden region. The fixed count keeps compilation deterministic.
        vertex_radius = radius / cos(pi / _CIRCLE_SAMPLE_COUNT)
        points = tuple(
            (
                center_x + vertex_radius * cos(2 * pi * index / _CIRCLE_SAMPLE_COUNT),
                center_y + vertex_radius * sin(2 * pi * index / _CIRCLE_SAMPLE_COUNT),
            )
            for index in range(_CIRCLE_SAMPLE_COUNT)
        )
        return _polygon_result(
            points,
            "CIRCLE_DISK",
            conservative_under_declared_error_bound=True,
            sample_count=_CIRCLE_SAMPLE_COUNT,
            declared_error_bound=0.0,
        )
    if name in {"poly", "polygon"}:
        return _polygon_result(_parse_points(argument_text), "POLYGON")
    if name == "profile":
        return _compile_function_profile(argument_text)
    if name in {"sampled", "sampled_profile"}:
        return _compile_sampled_profile(argument_text)
    if name in {"parametric", "parametric_region"}:
        return _compile_parametric_region(argument_text)
    if name in {"spline", "closed_spline"}:
        return _compile_closed_catmull_rom_spline(argument_text)
    raise GeometryTextCompileError(
        "supported geometry forms are rect(...), circle(...), poly(...), profile(...), "
        "sampled_profile(...), parametric(...), and spline(...)"
    )


def _compile_function_profile(argument_text: str) -> CompiledTextGeometry:
    parts = _split_top_level(argument_text, ";")
    if len(parts) < 3:
        raise GeometryTextCompileError("profile requires x-range, lower, upper, and error")
    x_values = [_constant_value(value) for value in _split_top_level(parts[0], ",")]
    if len(x_values) != 2 or not x_values[0] < x_values[1]:
        raise GeometryTextCompileError("profile x-range must be xmin, xmax with xmin < xmax")
    fields = _named_fields(parts[1:])
    if set(fields) - {"lower", "upper", "samples", "error", "max_error"}:
        raise GeometryTextCompileError("profile has an unsupported field")
    if "lower" not in fields or "upper" not in fields:
        raise GeometryTextCompileError("profile requires lower=... and upper=...")
    if "error" in fields and "max_error" in fields:
        raise GeometryTextCompileError("profile may specify error only once")
    error_text = fields.get("error", fields.get("max_error"))
    if error_text is None:
        raise GeometryTextCompileError(
            "profile requires error=... as a declared interpolation-error bound"
        )
    error_bound = _constant_value(error_text)
    if error_bound < 0:
        raise GeometryTextCompileError("profile error must be non-negative")
    sample_count = (
        65 if "samples" not in fields else _integer_value(fields["samples"], "samples")
    )
    if not 3 <= sample_count <= _MAX_VERTEX_COUNT // 2:
        raise GeometryTextCompileError("profile samples must be between 3 and 1024")
    lower_expression = _strip_y_equals(fields["lower"])
    upper_expression = _strip_y_equals(fields["upper"])
    xmin, xmax = x_values
    step = (xmax - xmin) / (sample_count - 1)
    lower: list[Point] = []
    upper: list[Point] = []
    for index in range(sample_count):
        x = xmin + index * step
        lower_value = _expression_value(lower_expression, x) - error_bound
        upper_value = _expression_value(upper_expression, x) + error_bound
        if not lower_value < upper_value:
            raise GeometryTextCompileError(
                "profile lower boundary must stay below upper boundary"
            )
        lower.append((x, lower_value))
        upper.append((x, upper_value))
    return _polygon_result(
        tuple(lower + list(reversed(upper))),
        "ANALYTIC_FUNCTION",
        conservative_under_declared_error_bound=True,
        sample_count=sample_count,
        declared_error_bound=error_bound,
    )


def _compile_sampled_profile(argument_text: str) -> CompiledTextGeometry:
    fields = _named_fields(_split_top_level(argument_text, ";"))
    if set(fields) != {"lower", "upper"}:
        raise GeometryTextCompileError("sampled_profile requires only lower=... and upper=...")
    lower = _parse_points(fields["lower"])
    upper = _parse_points(fields["upper"])
    if len(lower) != len(upper):
        raise GeometryTextCompileError(
            "sampled_profile lower and upper need the same sample count"
        )
    if len(lower) < 2:
        raise GeometryTextCompileError("sampled_profile requires at least two samples")
    for index, ((lower_x, lower_y), (upper_x, upper_y)) in enumerate(
        zip(lower, upper, strict=True)
    ):
        if abs(lower_x - upper_x) > _EPSILON:
            raise GeometryTextCompileError(
                "sampled_profile lower and upper x samples must match"
            )
        if not lower_y < upper_y:
            raise GeometryTextCompileError(
                "sampled_profile lower samples must be below upper samples"
            )
        if index and not lower[index - 1][0] < lower_x:
            raise GeometryTextCompileError(
                "sampled_profile x samples must be strictly increasing"
            )
    return _polygon_result(
        tuple(lower + list(reversed(upper))),
        "POLYLINE",
        conservative_under_declared_error_bound=True,
        sample_count=len(lower),
    )


def _compile_parametric_region(argument_text: str) -> CompiledTextGeometry:
    """Sample an explicitly closed parametric boundary without executing it.

    ``error`` records the user-declared maximum distance from the source curve
    to its chordal approximation.  It is intentionally not treated as a
    conservative polygon offset: offsetting arbitrary non-convex curves needs
    a separate, certified geometric operation.
    """

    parts = _split_top_level(argument_text, ";")
    if len(parts) < 4:
        raise GeometryTextCompileError(
            "parametric requires t-range, x=..., y=..., samples=..., and error=..."
        )
    t_values = [_constant_value(value) for value in _split_top_level(parts[0], ",")]
    if len(t_values) != 2 or not t_values[0] < t_values[1]:
        raise GeometryTextCompileError("parametric t-range must be tmin, tmax with tmin < tmax")
    fields = _named_fields(parts[1:])
    allowed_fields = {"x", "y", "samples", "error", "max_error"}
    if set(fields) - allowed_fields:
        raise GeometryTextCompileError("parametric has an unsupported field")
    if "x" not in fields or "y" not in fields:
        raise GeometryTextCompileError("parametric requires x=... and y=...")
    error_bound = _declared_error_bound(fields, "parametric")
    sample_count = (
        65 if "samples" not in fields else _integer_value(fields["samples"], "samples")
    )
    if not 3 <= sample_count <= _MAX_VERTEX_COUNT:
        raise GeometryTextCompileError("parametric samples must be between 3 and 2048")
    tmin, tmax = t_values
    start = _parametric_point(fields["x"], fields["y"], tmin)
    end = _parametric_point(fields["x"], fields["y"], tmax)
    if _distance(start, end) > _EPSILON:
        raise GeometryTextCompileError(
            "parametric boundary is not closed within numeric tolerance"
        )
    span = tmax - tmin
    points = tuple(
        _parametric_point(fields["x"], fields["y"], tmin + span * index / sample_count)
        for index in range(sample_count)
    )
    return _polygon_result(
        points,
        "PARAMETRIC_CURVE",
        conservative_under_declared_error_bound=False,
        sample_count=sample_count,
        declared_error_bound=error_bound,
    )


def _compile_closed_catmull_rom_spline(argument_text: str) -> CompiledTextGeometry:
    """Sample a periodic, interpolating Catmull-Rom spline into a polygon."""

    fields = _named_fields(_split_top_level(argument_text, ";"))
    if set(fields) - {"points", "samples", "error", "max_error"}:
        raise GeometryTextCompileError("spline has an unsupported field")
    if "points" not in fields:
        raise GeometryTextCompileError("spline requires points=(x,y),...")
    controls = _parse_points(fields["points"])
    if not 3 <= len(controls) <= _MAX_VERTEX_COUNT:
        raise GeometryTextCompileError("spline requires between 3 and 2048 control points")
    if len(set(controls)) != len(controls):
        raise GeometryTextCompileError("spline control points must be distinct")
    error_bound = _declared_error_bound(fields, "spline")
    sample_count = (
        max(32, len(controls) * 8)
        if "samples" not in fields
        else _integer_value(fields["samples"], "samples")
    )
    if not len(controls) * 2 <= sample_count <= _MAX_VERTEX_COUNT:
        raise GeometryTextCompileError(
            "spline samples must be at least twice the control-point count and at most 2048"
        )
    points = tuple(
        _catmull_rom_periodic_point(controls, len(controls) * index / sample_count)
        for index in range(sample_count)
    )
    return _polygon_result(
        points,
        "SPLINE",
        conservative_under_declared_error_bound=False,
        sample_count=sample_count,
        declared_error_bound=error_bound,
    )


def _declared_error_bound(fields: dict[str, str], form: str) -> float:
    if "error" in fields and "max_error" in fields:
        raise GeometryTextCompileError(f"{form} may specify error only once")
    error_text = fields.get("error", fields.get("max_error"))
    if error_text is None:
        raise GeometryTextCompileError(
            f"{form} requires error=... as a declared sampling-error bound"
        )
    error_bound = _constant_value(error_text)
    if error_bound < 0:
        raise GeometryTextCompileError(f"{form} error must be non-negative")
    return error_bound


def _parametric_point(x_expression: str, y_expression: str, t: float) -> Point:
    return (
        _evaluate_expression(x_expression, t, variable_name="t"),
        _evaluate_expression(y_expression, t, variable_name="t"),
    )


def _catmull_rom_periodic_point(controls: list[Point], parameter: float) -> Point:
    """Evaluate the fixed-tension periodic Catmull-Rom definition (tension 0.5)."""

    segment_count = len(controls)
    segment = int(parameter) % segment_count
    local = parameter - int(parameter)
    previous = controls[(segment - 1) % segment_count]
    start = controls[segment]
    end = controls[(segment + 1) % segment_count]
    following = controls[(segment + 2) % segment_count]
    local_squared = local * local
    local_cubed = local_squared * local

    def coordinate(index: int) -> float:
        value = 0.5 * (
            2 * start[index]
            + (-previous[index] + end[index]) * local
            + (2 * previous[index] - 5 * start[index] + 4 * end[index] - following[index])
            * local_squared
            + (-previous[index] + 3 * start[index] - 3 * end[index] + following[index])
            * local_cubed
        )
        return _bounded_float(value)

    return coordinate(0), coordinate(1)


def _polygon_result(
    points: tuple[Point, ...] | list[Point],
    source_representation: str,
    *,
    conservative_under_declared_error_bound: bool = True,
    sample_count: int | None = None,
    declared_error_bound: float | None = None,
) -> CompiledTextGeometry:
    vertices = tuple(points)
    if not 3 <= len(vertices) <= _MAX_VERTEX_COUNT:
        raise GeometryTextCompileError("polygon must contain between 3 and 2048 vertices")
    if not _is_simple_polygon(vertices):
        raise GeometryTextCompileError("polygon must be simple and have non-zero area")
    return CompiledTextGeometry(
        vertices=vertices,
        source_representation=source_representation,
        conservative_under_declared_error_bound=conservative_under_declared_error_bound,
        sample_count=sample_count,
        declared_error_bound=declared_error_bound,
    )


def _parse_call(text: str) -> tuple[str, str]:
    open_index = text.find("(")
    if open_index <= 0 or not text.endswith(")"):
        raise GeometryTextCompileError("geometry must use a named form ending in (...)")
    name = text[:open_index].strip().lower()
    if not name.isidentifier() or not _balanced_parentheses(text[open_index:]):
        raise GeometryTextCompileError("geometry form has unbalanced parentheses")
    return name, text[open_index + 1 : -1]


def _parse_points(text: str) -> list[Point]:
    points: list[Point] = []
    cursor = 0
    while cursor < len(text):
        while cursor < len(text) and text[cursor].isspace():
            cursor += 1
        if cursor >= len(text):
            break
        if text[cursor] == ",":
            cursor += 1
            continue
        if text[cursor] != "(":
            raise GeometryTextCompileError("points must use (x,y) notation")
        end = _matching_parenthesis(text, cursor)
        coordinate_text = text[cursor + 1 : end]
        coordinates = _split_top_level(coordinate_text, ",")
        if len(coordinates) != 2:
            raise GeometryTextCompileError("each point requires x,y")
        points.append((_constant_value(coordinates[0]), _constant_value(coordinates[1])))
        cursor = end + 1
    if not points:
        raise GeometryTextCompileError("at least one point is required")
    return points


def _named_fields(parts: list[str]) -> dict[str, str]:
    fields: dict[str, str] = {}
    for part in parts:
        name, separator, value = part.partition("=")
        name = name.strip().lower()
        if not separator or not name or not name.isidentifier() or not value.strip():
            raise GeometryTextCompileError("profile fields must use name=value")
        if name in fields:
            raise GeometryTextCompileError(f"duplicate profile field: {name}")
        fields[name] = value.strip()
    return fields


def _strip_y_equals(expression: str) -> str:
    compact = expression.strip()
    if compact.lower().startswith("y="):
        compact = compact[2:].strip()
    if not compact:
        raise GeometryTextCompileError("profile expression cannot be empty")
    return compact


def _integer_value(text: str, label: str) -> int:
    value = _constant_value(text)
    if value != int(value):
        raise GeometryTextCompileError(f"{label} must be an integer")
    return int(value)


def _constant_value(expression: str) -> float:
    return _evaluate_expression(expression, None)


def _expression_value(expression: str, x: float) -> float:
    return _evaluate_expression(expression, x)


def _evaluate_expression(
    expression: str,
    variable_value: float | None,
    *,
    variable_name: str = "x",
) -> float:
    if not expression or len(expression) > _MAX_EXPRESSION_LENGTH:
        raise GeometryTextCompileError("expression must contain 1 to 512 characters")
    try:
        node = ast.parse(expression, mode="eval")
    except SyntaxError as error:
        raise GeometryTextCompileError("expression syntax is invalid") from error
    if sum(1 for _ in ast.walk(node)) > _MAX_AST_NODES:
        raise GeometryTextCompileError("expression is too complex")

    def visit(current: ast.AST) -> float:
        if isinstance(current, ast.Expression):
            return visit(current.body)
        if isinstance(current, ast.Constant) and isinstance(current.value, (int, float)):
            return _bounded_float(float(current.value))
        if isinstance(current, ast.Name):
            if current.id == variable_name and variable_value is not None:
                return _bounded_float(variable_value)
            if current.id == "pi":
                return pi
            raise GeometryTextCompileError(
                f"only variable {variable_name} and constant pi are allowed in expressions"
            )
        if isinstance(current, ast.UnaryOp) and isinstance(current.op, (ast.UAdd, ast.USub)):
            value = visit(current.operand)
            return _bounded_float(value if isinstance(current.op, ast.UAdd) else -value)
        if isinstance(current, ast.BinOp) and isinstance(
            current.op, (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow)
        ):
            left, right = visit(current.left), visit(current.right)
            if isinstance(current.op, ast.Add):
                return _bounded_float(left + right)
            if isinstance(current.op, ast.Sub):
                return _bounded_float(left - right)
            if isinstance(current.op, ast.Mult):
                return _bounded_float(left * right)
            if isinstance(current.op, ast.Div):
                if abs(right) <= _EPSILON:
                    raise GeometryTextCompileError("division by zero in expression")
                return _bounded_float(left / right)
            if abs(right) > 12 or (left < 0 and abs(right - round(right)) > _EPSILON):
                raise GeometryTextCompileError(
                    "power expression is outside the supported real range"
                )
            try:
                return _bounded_float(left**right)
            except ArithmeticError as error:
                raise GeometryTextCompileError(
                    "power expression is undefined or outside coordinate bounds"
                ) from error
        if isinstance(current, ast.Call) and isinstance(current.func, ast.Name):
            function = _FUNCTIONS.get(current.func.id)
            if function is None or len(current.args) != 1 or current.keywords:
                raise GeometryTextCompileError("unsupported function call in expression")
            try:
                return _bounded_float(function(visit(current.args[0])))
            except (ArithmeticError, ValueError) as error:
                raise GeometryTextCompileError(
                    "function is undefined for this expression value"
                ) from error
        raise GeometryTextCompileError("unsupported expression syntax")

    return visit(node)


def _bounded_float(value: float) -> float:
    if not isfinite(value) or abs(value) > _MAX_ABSOLUTE_VALUE:
        raise GeometryTextCompileError(
            "expression result must be finite and within coordinate bounds"
        )
    return value


def _split_top_level(text: str, separator: str) -> list[str]:
    parts: list[str] = []
    start = 0
    depth = 0
    for index, character in enumerate(text):
        if character == "(":
            depth += 1
        elif character == ")":
            depth -= 1
            if depth < 0:
                raise GeometryTextCompileError("unbalanced parentheses")
        elif character == separator and depth == 0:
            parts.append(text[start:index].strip())
            start = index + 1
    if depth != 0:
        raise GeometryTextCompileError("unbalanced parentheses")
    parts.append(text[start:].strip())
    if any(not part for part in parts):
        raise GeometryTextCompileError("geometry contains an empty field")
    return parts


def _balanced_parentheses(text: str) -> bool:
    try:
        return _matching_parenthesis(text, 0) == len(text) - 1
    except GeometryTextCompileError:
        return False


def _matching_parenthesis(text: str, start: int) -> int:
    if start >= len(text) or text[start] != "(":
        raise GeometryTextCompileError("expected opening parenthesis")
    depth = 0
    for index in range(start, len(text)):
        if text[index] == "(":
            depth += 1
        elif text[index] == ")":
            depth -= 1
            if depth == 0:
                return index
            if depth < 0:
                break
    raise GeometryTextCompileError("unbalanced parentheses")


def _is_simple_polygon(points: tuple[Point, ...]) -> bool:
    if abs(_signed_area(points)) <= _EPSILON:
        return False
    if any(not isfinite(value) for point in points for value in point):
        return False
    edges = _edges(points)
    if any(_distance(start, end) <= _EPSILON for start, end in edges):
        return False
    for first_index, first in enumerate(edges):
        for second_index, second in enumerate(edges[first_index + 1 :], start=first_index + 1):
            if second_index in {first_index + 1, (first_index + len(edges) - 1) % len(edges)}:
                continue
            if _segments_intersect(first, second):
                return False
    return True


def _signed_area(points: tuple[Point, ...]) -> float:
    return (
        sum(
            point[0] * points[(index + 1) % len(points)][1]
            - point[1] * points[(index + 1) % len(points)][0]
            for index, point in enumerate(points)
        )
        / 2
    )


def _edges(points: tuple[Point, ...]) -> list[tuple[Point, Point]]:
    return list(zip(points, points[1:] + points[:1], strict=True))


def _distance(first: Point, second: Point) -> float:
    return ((first[0] - second[0]) ** 2 + (first[1] - second[1]) ** 2) ** 0.5


def _cross(start: Point, end: Point, point: Point) -> float:
    return (end[0] - start[0]) * (point[1] - start[1]) - (end[1] - start[1]) * (
        point[0] - start[0]
    )


def _on_segment(point: Point, segment: tuple[Point, Point]) -> bool:
    start, end = segment
    return abs(_cross(start, end, point)) <= _EPSILON and (
        min(start[0], end[0]) - _EPSILON <= point[0] <= max(start[0], end[0]) + _EPSILON
        and min(start[1], end[1]) - _EPSILON <= point[1] <= max(start[1], end[1]) + _EPSILON
    )


def _segments_intersect(first: tuple[Point, Point], second: tuple[Point, Point]) -> bool:
    start_a, end_a = first
    start_b, end_b = second
    first_a = _cross(start_a, end_a, start_b)
    first_b = _cross(start_a, end_a, end_b)
    second_a = _cross(start_b, end_b, start_a)
    second_b = _cross(start_b, end_b, end_a)
    if (
        first_a > _EPSILON and first_b < -_EPSILON or first_a < -_EPSILON and first_b > _EPSILON
    ) and (
        second_a > _EPSILON
        and second_b < -_EPSILON
        or second_a < -_EPSILON
        and second_b > _EPSILON
    ):
        return True
    return any(
        _on_segment(point, segment)
        for point, segment in (
            (start_a, second),
            (end_a, second),
            (start_b, first),
            (end_b, first),
        )
    )
