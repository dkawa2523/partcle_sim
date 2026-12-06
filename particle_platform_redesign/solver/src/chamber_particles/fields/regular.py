"""Regular-grid location and interpolation with certified coordinate uncertainty."""

from __future__ import annotations

import numpy as np
from numba import njit

from ..case_format import RegularLayout
from .binding import FloatArray
from .conditioning import (
    FIELD_FLOAT_EPS,
    FIELD_KERNEL_NO_SUPPORTED_CELL,
    FIELD_KERNEL_NONFINITE_GEOMETRY,
    FIELD_KERNEL_NONFINITE_SAMPLE,
    FIELD_KERNEL_OK,
    FIELD_KERNEL_UNRESOLVED_CELL,
    FIELD_LOCATION_ULPS,
    FIELD_MAX_REFERENCE_UNCERTAINTY,
    FieldLocationError,
)


def _regular_projected_uncertainty_is_certified(
    layout: RegularLayout,
    axis_metrics: tuple[float, float, float, float],
) -> bool:
    """Prove resolved uncertainty throughout the canonical regular axis box.

    An uncertified layout keeps each candidate's original error check.  The
    proof covers containing points and nearest projections, but not tolerance
    extensions.  Every nearest distance is still evaluated.
    """

    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        for dimension, axis in enumerate((layout.axis0_m, layout.axis1_m)):
            maximum_coordinate = max(abs(float(axis[0])), abs(float(axis[-1])))
            tolerance = float(
                _field_axis_tolerance(
                    axis_metrics[dimension], axis_metrics[dimension + 2], maximum_coordinate
                )
            )
            if not np.isfinite(tolerance):
                return False
            for index in range(axis.size - 1):
                width = float(axis[index + 1] - axis[index])
                if not np.isfinite(width) or width <= 0.0:
                    return False
                uncertainty = tolerance / width
                if not np.isfinite(uncertainty) or uncertainty > FIELD_MAX_REFERENCE_UNCERTAINTY:
                    return False
    return True


def _certify_regular_axis_numerics(axis: FloatArray, name: str) -> None:
    """Certify every regular cell against the locator's reference uncertainty."""

    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        widths = np.diff(axis)
        span = float(axis[-1] - axis[0])
        coordinate_spacing = max(
            float(np.max(np.abs(np.spacing(axis)))),
            FIELD_FLOAT_EPS * span,
        )
        uncertainty = FIELD_LOCATION_ULPS * coordinate_spacing / widths
    if not bool(
        np.isfinite(widths).all()
        and (widths > 0.0).all()
        and np.isfinite(uncertainty).all()
        and (uncertainty <= FIELD_MAX_REFERENCE_UNCERTAINTY).all()
    ):
        raise FieldLocationError(
            f"regular {name} contains a cell unresolved at float64 coordinate precision"
        )


@njit(cache=True, fastmath=False, parallel=False)
def field_axis_spacing(axis: np.ndarray) -> float:
    spacing = 0.0
    for index in range(axis.size):
        spacing = max(spacing, abs(float(np.spacing(axis[index]))))
    return spacing


@njit(cache=True, fastmath=False, parallel=False)
def _field_axis_tolerance(axis_spacing: float, span: float, coordinate: float) -> float:
    spacing = max(
        axis_spacing,
        abs(float(np.spacing(np.float64(coordinate)))),
        FIELD_FLOAT_EPS * span,
    )
    return FIELD_LOCATION_ULPS * spacing


@njit(cache=True, fastmath=False, parallel=False)
def _field_interval_index(axis: np.ndarray, coordinate: float) -> int:
    lower = 0
    upper = axis.size
    while lower < upper:
        middle = (lower + upper) // 2
        if coordinate < axis[middle]:
            upper = middle
        else:
            lower = middle + 1
    return min(max(lower - 1, 0), axis.size - 2)


@njit(cache=True, fastmath=False, parallel=False)
def _field_regular_axis_candidate_range(
    axis: np.ndarray,
    coordinate: float,
    interval: int,
    tolerance: float,
) -> tuple[int, int]:
    first = interval
    last = interval
    for node_index in (interval, interval + 1):
        if 0 < node_index < axis.size - 1:
            if abs(coordinate - axis[node_index]) <= tolerance:
                first = min(first, node_index - 1)
                last = max(last, node_index)
    return first, last


@njit(cache=True, fastmath=False, parallel=False)
def _field_regular_candidate(
    axis0: np.ndarray,
    axis1: np.ndarray,
    point0: float,
    point1: float,
    index0: int,
    index1: int,
    spacing0: float,
    spacing1: float,
    span0: float,
    span1: float,
    certified_uncertainty: bool,
) -> tuple[int, int, float, float, float, float]:
    width0 = axis0[index0 + 1] - axis0[index0]
    width1 = axis1[index1 + 1] - axis1[index1]
    coordinate0 = (point0 - axis0[index0]) / width0
    coordinate1 = (point1 - axis1[index1]) / width1
    if not certified_uncertainty:
        uncertainty = max(
            _field_axis_tolerance(spacing0, span0, point0) / width0,
            _field_axis_tolerance(spacing1, span1, point1) / width1,
        )
        if not np.isfinite(uncertainty) or uncertainty > FIELD_MAX_REFERENCE_UNCERTAINTY:
            return FIELD_KERNEL_UNRESOLVED_CELL, -1, 0.0, 0.0, 0.0, 0.0
    bounded0 = min(max(coordinate0, 0.0), 1.0)
    bounded1 = min(max(coordinate1, 0.0), 1.0)
    cell_id = index0 * (axis1.size - 1) + index1
    return (
        FIELD_KERNEL_OK,
        cell_id,
        (1.0 - bounded0) * (1.0 - bounded1),
        bounded0 * (1.0 - bounded1),
        bounded0 * bounded1,
        (1.0 - bounded0) * bounded1,
    )


@njit(cache=True, fastmath=False, parallel=False)
def _field_regular_containing(
    axis0: np.ndarray,
    axis1: np.ndarray,
    cell_support: np.ndarray,
    point0: float,
    point1: float,
    spacing0: float,
    spacing1: float,
    span0: float,
    span1: float,
    tolerance0: float,
    tolerance1: float,
    certified_projected_uncertainty: bool,
) -> tuple[int, int, float, float, float, float]:
    interval0 = _field_interval_index(axis0, point0)
    interval1 = _field_interval_index(axis1, point1)
    first0, last0 = _field_regular_axis_candidate_range(axis0, point0, interval0, tolerance0)
    first1, last1 = _field_regular_axis_candidate_range(axis1, point1, interval1, tolerance1)
    certified_uncertainty = (
        certified_projected_uncertainty
        and axis0[0] <= point0 <= axis0[-1]
        and axis1[0] <= point1 <= axis1[-1]
    )
    best_cell = -1
    best0 = 0.0
    best1 = 0.0
    best2 = 0.0
    best3 = 0.0
    for index0 in range(first0, last0 + 1):
        for index1 in range(first1, last1 + 1):
            status, cell_id, weight0, weight1, weight2, weight3 = _field_regular_candidate(
                axis0,
                axis1,
                point0,
                point1,
                index0,
                index1,
                spacing0,
                spacing1,
                span0,
                span1,
                certified_uncertainty,
            )
            if status != FIELD_KERNEL_OK:
                return status, -1, 0.0, 0.0, 0.0, 0.0
            if cell_support[index0, index1] != 0 and (best_cell < 0 or cell_id < best_cell):
                best_cell = cell_id
                best0 = weight0
                best1 = weight1
                best2 = weight2
                best3 = weight3
    return FIELD_KERNEL_OK, best_cell, best0, best1, best2, best3


@njit(cache=True, fastmath=False, parallel=False)
def _field_regular_nearest(
    axis0: np.ndarray,
    axis1: np.ndarray,
    cell_support: np.ndarray,
    point0: float,
    point1: float,
    spacing0: float,
    spacing1: float,
    span0: float,
    span1: float,
    certified_projected_uncertainty: bool,
) -> tuple[int, int, float, float, float, float]:
    best_distance = np.inf
    best_cell = -1
    best_projected0 = 0.0
    best_projected1 = 0.0
    best_index0 = 0
    best_index1 = 0
    for index0 in range(axis0.size - 1):
        projected0 = min(max(point0, axis0[index0]), axis0[index0 + 1])
        difference0 = point0 - projected0
        for index1 in range(axis1.size - 1):
            if cell_support[index0, index1] == 0:
                continue
            projected1 = min(max(point1, axis1[index1]), axis1[index1 + 1])
            difference1 = point1 - projected1
            if not np.isfinite(difference0) or not np.isfinite(difference1):
                return FIELD_KERNEL_NONFINITE_GEOMETRY, -1, 0.0, 0.0, 0.0, 0.0
            distance = np.hypot(difference0, difference1)
            if not np.isfinite(distance):
                return FIELD_KERNEL_NONFINITE_GEOMETRY, -1, 0.0, 0.0, 0.0, 0.0
            cell_id = index0 * (axis1.size - 1) + index1
            if not certified_projected_uncertainty:
                status, cell_id, _, _, _, _ = _field_regular_candidate(
                    axis0,
                    axis1,
                    projected0,
                    projected1,
                    index0,
                    index1,
                    spacing0,
                    spacing1,
                    span0,
                    span1,
                    False,
                )
                if status != FIELD_KERNEL_OK:
                    return status, -1, 0.0, 0.0, 0.0, 0.0
            if distance < best_distance or (distance == best_distance and cell_id < best_cell):
                best_distance = distance
                best_cell = cell_id
                best_projected0 = projected0
                best_projected1 = projected1
                best_index0 = index0
                best_index1 = index1
    if best_cell < 0:
        return FIELD_KERNEL_NO_SUPPORTED_CELL, -1, 0.0, 0.0, 0.0, 0.0
    return _field_regular_candidate(
        axis0,
        axis1,
        best_projected0,
        best_projected1,
        best_index0,
        best_index1,
        spacing0,
        spacing1,
        span0,
        span1,
        certified_projected_uncertainty,
    )


@njit(cache=True, fastmath=False, parallel=False)
def _field_locate_regular_point(
    axis0: np.ndarray,
    axis1: np.ndarray,
    cell_support: np.ndarray,
    point0: float,
    point1: float,
    spacing0: float,
    spacing1: float,
    span0: float,
    span1: float,
    certified_projected_uncertainty: bool,
) -> tuple[int, bool, int, float, float, float, float]:
    tolerance0 = _field_axis_tolerance(spacing0, span0, point0)
    tolerance1 = _field_axis_tolerance(spacing1, span1, point1)
    inside = (
        axis0[0] - tolerance0 <= point0 <= axis0[-1] + tolerance0
        and axis1[0] - tolerance1 <= point1 <= axis1[-1] + tolerance1
    )
    if inside:
        status, cell_id, weight0, weight1, weight2, weight3 = _field_regular_containing(
            axis0,
            axis1,
            cell_support,
            point0,
            point1,
            spacing0,
            spacing1,
            span0,
            span1,
            tolerance0,
            tolerance1,
            certified_projected_uncertainty,
        )
        if status != FIELD_KERNEL_OK or cell_id >= 0:
            return status, cell_id >= 0, cell_id, weight0, weight1, weight2, weight3
    status, cell_id, weight0, weight1, weight2, weight3 = _field_regular_nearest(
        axis0,
        axis1,
        cell_support,
        point0,
        point1,
        spacing0,
        spacing1,
        span0,
        span1,
        certified_projected_uncertainty,
    )
    return status, False, cell_id, weight0, weight1, weight2, weight3


@njit(cache=True, fastmath=False, parallel=False, nogil=True)
def sample_regular_nodal_gradient(
    axis0_m: np.ndarray,
    axis1_m: np.ndarray,
    cell_id: np.ndarray,
    weights: np.ndarray,
    canonical_values: np.ndarray,
    sampled_gradient: np.ndarray,
    row_status: np.ndarray,
) -> None:
    """Differentiate the bilinear basis using the sampled stage weights."""

    axis1_size = axis1_m.size
    for row in range(cell_id.size):
        if row_status[row] != FIELD_KERNEL_OK:
            sampled_gradient[row, :, :] = 0.0
            continue
        index0 = cell_id[row] // (axis1_size - 1)
        index1 = cell_id[row] - index0 * (axis1_size - 1)
        node0 = index0 * axis1_size + index1
        node1 = node0 + axis1_size
        node2 = node1 + 1
        node3 = node0 + 1
        fraction0 = weights[row, 1] + weights[row, 2]
        fraction1 = weights[row, 2] + weights[row, 3]
        width0 = axis0_m[index0 + 1] - axis0_m[index0]
        width1 = axis1_m[index1 + 1] - axis1_m[index1]
        for component in range(canonical_values.shape[1]):
            value0 = canonical_values[node0, component]
            value1 = canonical_values[node1, component]
            value2 = canonical_values[node2, component]
            value3 = canonical_values[node3, component]
            gradient0 = (
                (1.0 - fraction1) * (value1 - value0) + fraction1 * (value2 - value3)
            ) / width0
            gradient1 = (
                (1.0 - fraction0) * (value3 - value0) + fraction0 * (value2 - value1)
            ) / width1
            sampled_gradient[row, component, 0] = gradient0
            sampled_gradient[row, component, 1] = gradient1
            if not np.isfinite(gradient0) or not np.isfinite(gradient1):
                row_status[row] = FIELD_KERNEL_NONFINITE_SAMPLE
