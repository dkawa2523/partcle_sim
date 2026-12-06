"""Finite float64 conditioning, field failure statuses and accuracy policies."""

from __future__ import annotations

import math

import numpy as np
from numba import njit

from .binding import FloatArray

_FIELD_KERNEL_ERRORS = (
    "ok",
    "field geometry exceeds the finite float64 range",
    "field cell is unresolved at float64 coordinate precision",
    "layout has no supported field cells",
    "field inverse mapping failed",
    "field interpolation produced a non-finite sampled value",
    "stage time lies outside the field snapshot range",
)


class FieldLocationError(RuntimeError):
    """A field location could not be computed from a numerically valid basis."""


FIELD_KERNEL_OK = 0


FIELD_KERNEL_NONFINITE_GEOMETRY = 1


FIELD_KERNEL_UNRESOLVED_CELL = 2


FIELD_KERNEL_NO_SUPPORTED_CELL = 3


FIELD_KERNEL_INVERSE_MAPPING = 4


FIELD_KERNEL_NONFINITE_SAMPLE = 5


FIELD_KERNEL_TIME_OUTSIDE = 6


FIELD_LOCATION_ULPS = 64.0


FIELD_FLOAT_EPS = np.finfo(np.float64).eps


FIELD_MAX_JACOBIAN_CONDITION = 1.0 / np.sqrt(FIELD_FLOAT_EPS)


FIELD_MAX_REFERENCE_UNCERTAINTY = 8.0 * np.sqrt(FIELD_FLOAT_EPS)


@njit(cache=True, fastmath=False, parallel=False)
def _field_two_term_sum(first: float, second: float) -> float:
    """Return a compensated two-term sum without enabling reassociation."""

    total = first + second
    second_virtual = total - first
    error = (first - (total - second_virtual)) + (second - second_virtual)
    return total + error


@njit(cache=True, fastmath=False, parallel=False)
def _field_cell_resolution_scale(
    nodes_m: np.ndarray,
    connectivity: np.ndarray,
    cell_id: int,
    node_count: int,
) -> tuple[int, float, float]:
    node_spacing = 0.0
    diameter = 0.0
    for first in range(node_count):
        first_id = connectivity[cell_id, first]
        node_spacing = max(
            node_spacing,
            abs(float(np.spacing(nodes_m[first_id, 0]))),
            abs(float(np.spacing(nodes_m[first_id, 1]))),
        )
        for second in range(first + 1, node_count):
            second_id = connectivity[cell_id, second]
            difference0 = nodes_m[first_id, 0] - nodes_m[second_id, 0]
            difference1 = nodes_m[first_id, 1] - nodes_m[second_id, 1]
            if not np.isfinite(difference0) or not np.isfinite(difference1):
                return FIELD_KERNEL_NONFINITE_GEOMETRY, 0.0, 0.0
            distance = np.hypot(difference0, difference1)
            if not np.isfinite(distance):
                return FIELD_KERNEL_NONFINITE_GEOMETRY, 0.0, 0.0
            diameter = max(diameter, distance)
    return FIELD_KERNEL_OK, node_spacing, diameter


@njit(cache=True, fastmath=False, parallel=False)
def _field_physical_tolerance(
    cell_metrics: np.ndarray,
    cell_id: int,
    point0: float,
    point1: float,
) -> tuple[int, float]:
    coordinate_spacing = max(
        cell_metrics[cell_id, 7],
        abs(float(np.spacing(np.float64(point0)))),
        abs(float(np.spacing(np.float64(point1)))),
    )
    tolerance = FIELD_LOCATION_ULPS * max(
        coordinate_spacing, FIELD_FLOAT_EPS * cell_metrics[cell_id, 8]
    )
    if not np.isfinite(tolerance) or tolerance <= 0.0:
        return FIELD_KERNEL_UNRESOLVED_CELL, 0.0
    return FIELD_KERNEL_OK, tolerance


@njit(cache=True, fastmath=False, parallel=False)
def _field_polygon_contains(
    nodes_m: np.ndarray,
    connectivity: np.ndarray,
    cell_metrics: np.ndarray,
    cell_id: int,
    node_count: int,
    point0: float,
    point1: float,
) -> tuple[int, bool, bool]:
    status, tolerance = _field_physical_tolerance(cell_metrics, cell_id, point0, point1)
    if status != FIELD_KERNEL_OK:
        return status, False, False
    strict_interior = True
    for start in range(node_count):
        end = (start + 1) % node_count
        start_id = connectivity[cell_id, start]
        end_id = connectivity[cell_id, end]
        edge0 = nodes_m[end_id, 0] - nodes_m[start_id, 0]
        edge1 = nodes_m[end_id, 1] - nodes_m[start_id, 1]
        length = np.hypot(edge0, edge1)
        if not np.isfinite(length) or length == 0.0:
            return FIELD_KERNEL_NONFINITE_GEOMETRY, False, False
        offset0 = point0 - nodes_m[start_id, 0]
        offset1 = point1 - nodes_m[start_id, 1]
        if not np.isfinite(offset0) or not np.isfinite(offset1):
            return FIELD_KERNEL_NONFINITE_GEOMETRY, False, False
        scale = max(abs(offset0), abs(offset1))
        if scale == 0.0:
            strict_interior = False
            continue
        signed_factor = _field_two_term_sum(
            offset0 / scale * (-edge1 / length),
            offset1 / scale * (edge0 / length),
        )
        if signed_factor < 0.0 and -signed_factor > tolerance / scale:
            return FIELD_KERNEL_OK, False, False
        if signed_factor <= tolerance / scale:
            strict_interior = False
    return FIELD_KERNEL_OK, True, strict_interior


@njit(cache=True, fastmath=False, parallel=False)
def _field_jacobian_metrics(
    jacobian00: float,
    jacobian01: float,
    jacobian10: float,
    jacobian11: float,
) -> tuple[int, float, float]:
    if not (
        np.isfinite(jacobian00)
        and np.isfinite(jacobian01)
        and np.isfinite(jacobian10)
        and np.isfinite(jacobian11)
    ):
        return FIELD_KERNEL_NONFINITE_GEOMETRY, 0.0, 0.0
    determinant = jacobian00 * jacobian11 - jacobian01 * jacobian10
    if not np.isfinite(determinant) or determinant <= 0.0:
        return FIELD_KERNEL_UNRESOLVED_CELL, 0.0, 0.0
    inverse_norm = max(
        (abs(jacobian11) + abs(jacobian01)) / determinant,
        (abs(jacobian10) + abs(jacobian00)) / determinant,
    )
    jacobian_norm = max(
        abs(jacobian00) + abs(jacobian01),
        abs(jacobian10) + abs(jacobian11),
    )
    condition = jacobian_norm * inverse_norm
    if not np.isfinite(condition) or condition > FIELD_MAX_JACOBIAN_CONDITION:
        return FIELD_KERNEL_UNRESOLVED_CELL, 0.0, 0.0
    return FIELD_KERNEL_OK, inverse_norm, condition


@njit(cache=True, fastmath=False, parallel=False)
def _field_validate_jacobian(
    nodes_m: np.ndarray,
    connectivity: np.ndarray,
    cell_id: int,
    node_count: int,
    jacobian00: float,
    jacobian01: float,
    jacobian10: float,
    jacobian11: float,
) -> int:
    status, inverse_norm, condition = _field_jacobian_metrics(
        jacobian00, jacobian01, jacobian10, jacobian11
    )
    if status != FIELD_KERNEL_OK:
        return status
    status, node_spacing, diameter = _field_cell_resolution_scale(
        nodes_m, connectivity, cell_id, node_count
    )
    if status != FIELD_KERNEL_OK:
        return status
    physical_uncertainty = FIELD_LOCATION_ULPS * max(node_spacing, FIELD_FLOAT_EPS * diameter)
    reference_uncertainty = physical_uncertainty * inverse_norm + (
        FIELD_LOCATION_ULPS * FIELD_FLOAT_EPS * condition
    )
    if (
        not np.isfinite(reference_uncertainty)
        or reference_uncertainty > FIELD_MAX_REFERENCE_UNCERTAINTY
    ):
        return FIELD_KERNEL_UNRESOLVED_CELL
    return FIELD_KERNEL_OK


@njit(cache=True, fastmath=False, parallel=False)
def _field_certify_reference(
    cell_metrics: np.ndarray,
    cell_id: int,
    point0: float,
    point1: float,
    reference0: float,
    reference1: float,
    residual0: float,
    residual1: float,
    inverse_norm: float,
    condition: float,
) -> tuple[int, float]:
    status, physical_tolerance = _field_physical_tolerance(cell_metrics, cell_id, point0, point1)
    if status != FIELD_KERNEL_OK:
        return status, 0.0
    reference_scale = max(1.0, abs(reference0), abs(reference1))
    tolerance = physical_tolerance * inverse_norm + (
        FIELD_LOCATION_ULPS * FIELD_FLOAT_EPS * condition * reference_scale
    )
    if not np.isfinite(tolerance) or tolerance > FIELD_MAX_REFERENCE_UNCERTAINTY:
        return FIELD_KERNEL_UNRESOLVED_CELL, 0.0
    if not np.isfinite(residual0) or not np.isfinite(residual1):
        return FIELD_KERNEL_NONFINITE_GEOMETRY, 0.0
    if max(abs(residual0), abs(residual1)) > physical_tolerance:
        return FIELD_KERNEL_UNRESOLVED_CELL, 0.0
    return FIELD_KERNEL_OK, tolerance


def _jacobian_metrics(jacobian: FloatArray, label: str) -> tuple[float, float]:
    if not bool(np.isfinite(jacobian).all()):
        raise FieldLocationError(f"{label} has a non-finite Jacobian")
    determinant = float(np.linalg.det(jacobian))
    if not math.isfinite(determinant) or determinant <= 0.0:
        raise FieldLocationError(f"{label} has a non-positive Jacobian")
    try:
        inverse = np.linalg.solve(jacobian, np.eye(2, dtype=np.float64))
    except np.linalg.LinAlgError as error:
        raise FieldLocationError(f"{label} has a singular Jacobian") from error
    inverse_norm = float(np.linalg.norm(inverse, ord=np.inf))
    condition = float(np.linalg.norm(jacobian, ord=np.inf)) * inverse_norm
    if not math.isfinite(condition) or condition > FIELD_MAX_JACOBIAN_CONDITION:
        raise FieldLocationError(f"{label} exceeds the field-location Jacobian conditioning limit")
    return inverse_norm, condition


def validate_field_cell_jacobian(nodes: FloatArray, jacobian: FloatArray, label: str) -> None:
    inverse_norm, condition = _jacobian_metrics(jacobian, label)
    node_spacing = float(np.max(np.abs(np.spacing(nodes))))
    diameter = 0.0
    for first in range(int(nodes.shape[0])):
        for second in range(first + 1, int(nodes.shape[0])):
            delta = _finite_difference(nodes[first], nodes[second], f"{label} diameter")
            diameter = max(diameter, math.hypot(float(delta[0]), float(delta[1])))
    physical_uncertainty = FIELD_LOCATION_ULPS * max(node_spacing, FIELD_FLOAT_EPS * diameter)
    reference_uncertainty = physical_uncertainty * inverse_norm + (
        FIELD_LOCATION_ULPS * FIELD_FLOAT_EPS * condition
    )
    if not math.isfinite(reference_uncertainty) or (
        reference_uncertainty > FIELD_MAX_REFERENCE_UNCERTAINTY
    ):
        raise FieldLocationError(f"{label} is unresolved at float64 coordinate precision")


def _finite_difference(first: FloatArray, second: FloatArray, label: str) -> FloatArray:
    with np.errstate(over="ignore", invalid="ignore"):
        difference = first - second
    if not bool(np.isfinite(difference).all()):
        raise FieldLocationError(f"{label} exceeds the finite float64 range")
    return difference
