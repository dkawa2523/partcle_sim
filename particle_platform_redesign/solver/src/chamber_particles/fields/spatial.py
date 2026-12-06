"""Concrete spatial locator dispatch, cell search and basis evaluation."""

from __future__ import annotations

import numpy as np
from numba import njit

from ..case_format import Layout, P1TriLayout, RegularLayout
from .conditioning import (
    FIELD_KERNEL_NO_SUPPORTED_CELL,
    FIELD_KERNEL_NONFINITE_GEOMETRY,
    FIELD_KERNEL_OK,
    FIELD_LOCATION_ULPS,
    _field_cell_resolution_scale,
    _field_jacobian_metrics,
    _field_polygon_contains,
    _field_two_term_sum,
    validate_field_cell_jacobian,
)
from .quadrilateral import _field_q1_weights, _field_validate_q1_cell, validate_q1_cell
from .regular import _certify_regular_axis_numerics, _field_locate_regular_point
from .simplex import _field_p1_weights, _field_validate_p1_cell

FIELD_LOCATION_REVISION = "field_location_v5"


FIELD_SPATIAL_GRADIENT_REVISION = "static_nodal_p1_regular_q1_gradient_v2"


def _certify_layout_numerics(layout: Layout) -> None:
    """Reject a shared interpolation basis that particle queries cannot resolve."""

    if isinstance(layout, RegularLayout):
        _certify_regular_axis_numerics(layout.axis0_m, "axis0")
        _certify_regular_axis_numerics(layout.axis1_m, "axis1")
        return
    for cell_id, node_ids in enumerate(layout.connectivity):
        nodes = layout.nodes_m[node_ids]
        if isinstance(layout, P1TriLayout):
            jacobian = np.column_stack((nodes[1] - nodes[0], nodes[2] - nodes[0]))
            validate_field_cell_jacobian(
                nodes,
                jacobian,
                f"P1 inverse mapping failed for cell {cell_id}",
            )
        else:
            validate_q1_cell(nodes, cell_id)


@njit(cache=True, fastmath=False, parallel=False, nogil=True)
def prepare_field_cell_metrics(
    layout_kind: int,
    nodes_m: np.ndarray,
    connectivity: np.ndarray,
    cell_metrics: np.ndarray,
    cell_status: np.ndarray,
) -> None:
    """Certify static cells once, retaining the locator's exact arithmetic.

    Columns contain J00/J01/J10/J11, determinant, inverse infinity norm,
    condition, coordinate spacing, and diameter.  Q1 queries retain their
    point-dependent Jacobian; only their cell certificate and scale are reused.
    """

    cell_metrics.fill(0.0)
    for cell in range(connectivity.shape[0]):
        status = (
            _field_validate_p1_cell(nodes_m, connectivity, cell)
            if layout_kind == 3
            else _field_validate_q1_cell(nodes_m, connectivity, cell)
        )
        cell_status[cell] = status
        if status != FIELD_KERNEL_OK:
            continue
        _, spacing, diameter = _field_cell_resolution_scale(
            nodes_m, connectivity, cell, connectivity.shape[1]
        )
        cell_metrics[cell, 7] = spacing
        cell_metrics[cell, 8] = diameter
        if layout_kind == 3:
            node0, node1, node2 = connectivity[cell]
            j00 = nodes_m[node1, 0] - nodes_m[node0, 0]
            j01 = nodes_m[node2, 0] - nodes_m[node0, 0]
            j10 = nodes_m[node1, 1] - nodes_m[node0, 1]
            j11 = nodes_m[node2, 1] - nodes_m[node0, 1]
            _, inverse_norm, condition = _field_jacobian_metrics(j00, j01, j10, j11)
            cell_metrics[cell, 0] = j00
            cell_metrics[cell, 1] = j01
            cell_metrics[cell, 2] = j10
            cell_metrics[cell, 3] = j11
            cell_metrics[cell, 4] = j00 * j11 - j01 * j10
            cell_metrics[cell, 5] = inverse_norm
            cell_metrics[cell, 6] = condition


@njit(cache=True, fastmath=False, parallel=False)
def _field_inside_candidate(
    layout_kind: int,
    nodes_m: np.ndarray,
    connectivity: np.ndarray,
    cell_metrics: np.ndarray,
    cell_status: np.ndarray,
    cell_id: int,
    point0: float,
    point1: float,
) -> tuple[int, bool, bool, float, float, float, float]:
    status = cell_status[cell_id]
    if status != FIELD_KERNEL_OK:
        return status, False, False, 0.0, 0.0, 0.0, 0.0
    status, contained, strict_interior = _field_polygon_contains(
        nodes_m, connectivity, cell_metrics, cell_id, connectivity.shape[1], point0, point1
    )
    if status != FIELD_KERNEL_OK or not contained:
        return status, False, False, 0.0, 0.0, 0.0, 0.0
    if layout_kind == 3:
        status, weight0, weight1, weight2, weight3 = _field_p1_weights(
            nodes_m, connectivity, cell_metrics, cell_id, point0, point1
        )
    else:
        status, weight0, weight1, weight2, weight3 = _field_q1_weights(
            nodes_m, connectivity, cell_metrics, cell_id, point0, point1
        )
    return status, True, strict_interior, weight0, weight1, weight2, weight3


@njit(cache=True, fastmath=False, parallel=False)
def _field_closest_segment(
    nodes_m: np.ndarray,
    connectivity: np.ndarray,
    cell_id: int,
    start: int,
    end: int,
    point0: float,
    point1: float,
) -> tuple[int, float, float]:
    start_id = connectivity[cell_id, start]
    end_id = connectivity[cell_id, end]
    edge0 = nodes_m[end_id, 0] - nodes_m[start_id, 0]
    edge1 = nodes_m[end_id, 1] - nodes_m[start_id, 1]
    length = np.hypot(edge0, edge1)
    if not np.isfinite(length) or length == 0.0:
        return FIELD_KERNEL_NONFINITE_GEOMETRY, 0.0, 0.0
    offset0 = point0 - nodes_m[start_id, 0]
    offset1 = point1 - nodes_m[start_id, 1]
    if not np.isfinite(offset0) or not np.isfinite(offset1):
        return FIELD_KERNEL_NONFINITE_GEOMETRY, 0.0, 0.0
    scale = max(abs(offset0), abs(offset1))
    if scale == 0.0:
        parameter = 0.0
    else:
        along_factor = _field_two_term_sum(
            offset0 / scale * (edge0 / length),
            offset1 / scale * (edge1 / length),
        )
        if along_factor <= 0.0:
            parameter = 0.0
        elif scale > length / along_factor:
            parameter = 1.0
        else:
            parameter = scale * along_factor / length
    projected0 = nodes_m[start_id, 0] + parameter * edge0
    projected1 = nodes_m[start_id, 1] + parameter * edge1
    if not np.isfinite(projected0) or not np.isfinite(projected1):
        return FIELD_KERNEL_NONFINITE_GEOMETRY, 0.0, 0.0
    difference0 = point0 - projected0
    difference1 = point1 - projected1
    if not np.isfinite(difference0) or not np.isfinite(difference1):
        return FIELD_KERNEL_NONFINITE_GEOMETRY, 0.0, 0.0
    distance = np.hypot(difference0, difference1)
    if not np.isfinite(distance):
        return FIELD_KERNEL_NONFINITE_GEOMETRY, 0.0, 0.0
    return FIELD_KERNEL_OK, distance, parameter


@njit(cache=True, fastmath=False, parallel=False)
def _field_edge_weights(
    start: int, end: int, parameter: float
) -> tuple[float, float, float, float]:
    result0 = 0.0
    result1 = 0.0
    result2 = 0.0
    result3 = 0.0
    if start == 0:
        result0 = 1.0 - parameter
    elif start == 1:
        result1 = 1.0 - parameter
    elif start == 2:
        result2 = 1.0 - parameter
    else:
        result3 = 1.0 - parameter
    if end == 0:
        result0 = parameter
    elif end == 1:
        result1 = parameter
    elif end == 2:
        result2 = parameter
    else:
        result3 = parameter
    return result0, result1, result2, result3


@njit(cache=True, fastmath=False, parallel=False)
def _field_closest_cell_weights(
    nodes_m: np.ndarray,
    connectivity: np.ndarray,
    cell_id: int,
    node_count: int,
    point0: float,
    point1: float,
) -> tuple[int, float, float, float, float, float]:
    best_distance = np.inf
    best_start = 0
    best_end = 1
    best_parameter = 0.0
    for start in range(node_count):
        end = (start + 1) % node_count
        status, distance, parameter = _field_closest_segment(
            nodes_m, connectivity, cell_id, start, end, point0, point1
        )
        if status != FIELD_KERNEL_OK:
            return status, 0.0, 0.0, 0.0, 0.0, 0.0
        if distance < best_distance:
            best_distance = distance
            best_start = start
            best_end = end
            best_parameter = parameter
    weight0, weight1, weight2, weight3 = _field_edge_weights(best_start, best_end, best_parameter)
    return FIELD_KERNEL_OK, best_distance, weight0, weight1, weight2, weight3


@njit(cache=True, fastmath=False, parallel=False)
def _field_unstructured_full_search(
    layout_kind: int,
    nodes_m: np.ndarray,
    connectivity: np.ndarray,
    cell_metrics: np.ndarray,
    cell_status: np.ndarray,
    cell_support: np.ndarray,
    point0: float,
    point1: float,
) -> tuple[int, bool, int, float, float, float, float]:
    best_distance = np.inf
    best_cell = -1
    best0 = 0.0
    best1 = 0.0
    best2 = 0.0
    best3 = 0.0
    for candidate in range(connectivity.shape[0]):
        status, contained, _, weight0, weight1, weight2, weight3 = _field_inside_candidate(
            layout_kind,
            nodes_m,
            connectivity,
            cell_metrics,
            cell_status,
            candidate,
            point0,
            point1,
        )
        if status != FIELD_KERNEL_OK:
            return status, False, -1, 0.0, 0.0, 0.0, 0.0
        if contained and cell_support[candidate] != 0:
            return FIELD_KERNEL_OK, True, candidate, weight0, weight1, weight2, weight3
        if cell_support[candidate] == 0:
            continue
        status, distance, weight0, weight1, weight2, weight3 = _field_closest_cell_weights(
            nodes_m, connectivity, candidate, connectivity.shape[1], point0, point1
        )
        if status != FIELD_KERNEL_OK:
            return status, False, -1, 0.0, 0.0, 0.0, 0.0
        if distance < best_distance or (distance == best_distance and candidate < best_cell):
            best_distance = distance
            best_cell = candidate
            best0 = weight0
            best1 = weight1
            best2 = weight2
            best3 = weight3
    if best_cell < 0:
        return FIELD_KERNEL_NO_SUPPORTED_CELL, False, -1, 0.0, 0.0, 0.0, 0.0
    return FIELD_KERNEL_OK, False, best_cell, best0, best1, best2, best3


@njit(cache=True, fastmath=False, parallel=False)
def _field_unstructured_hint_location(
    layout_kind: int,
    nodes_m: np.ndarray,
    connectivity: np.ndarray,
    cell_metrics: np.ndarray,
    cell_status: np.ndarray,
    cell_support: np.ndarray,
    point0: float,
    point1: float,
    hint: int,
) -> tuple[int, bool, int, float, float, float, float]:
    (
        status,
        contained,
        strict_interior,
        weight0,
        weight1,
        weight2,
        weight3,
    ) = _field_inside_candidate(
        layout_kind, nodes_m, connectivity, cell_metrics, cell_status, hint, point0, point1
    )
    if status != FIELD_KERNEL_OK:
        return status, False, -1, 0.0, 0.0, 0.0, 0.0
    if not contained or cell_support[hint] == 0:
        return _field_unstructured_full_search(
            layout_kind,
            nodes_m,
            connectivity,
            cell_metrics,
            cell_status,
            cell_support,
            point0,
            point1,
        )
    if strict_interior:
        return FIELD_KERNEL_OK, True, hint, weight0, weight1, weight2, weight3
    for candidate in range(hint):
        (
            status,
            lower_contained,
            _,
            lower0,
            lower1,
            lower2,
            lower3,
        ) = _field_inside_candidate(
            layout_kind,
            nodes_m,
            connectivity,
            cell_metrics,
            cell_status,
            candidate,
            point0,
            point1,
        )
        if status != FIELD_KERNEL_OK:
            return status, False, -1, 0.0, 0.0, 0.0, 0.0
        if lower_contained and cell_support[candidate] != 0:
            return FIELD_KERNEL_OK, True, candidate, lower0, lower1, lower2, lower3
    return FIELD_KERNEL_OK, True, hint, weight0, weight1, weight2, weight3


@njit(cache=True, fastmath=False, parallel=False)
def _field_index_excludes_point(
    lower0: float,
    lower1: float,
    upper0: float,
    upper1: float,
    point0: float,
    point1: float,
    point_padding: float,
) -> bool:
    """Return true only when one tolerance-expanded node cannot contain the point."""

    return (
        (point0 < lower0 and np.nextafter(lower0 - point0, -np.inf) > point_padding)
        or (point0 > upper0 and np.nextafter(point0 - upper0, -np.inf) > point_padding)
        or (point1 < lower1 and np.nextafter(lower1 - point1, -np.inf) > point_padding)
        or (point1 > upper1 and np.nextafter(point1 - upper1, -np.inf) > point_padding)
    )


@njit(cache=True, fastmath=False, parallel=False)
def _field_index_containing_location(
    layout_kind: int,
    nodes_m: np.ndarray,
    connectivity: np.ndarray,
    cell_metrics: np.ndarray,
    cell_status: np.ndarray,
    cell_support: np.ndarray,
    index_cell_id: np.ndarray,
    index_lower_m: np.ndarray,
    index_upper_m: np.ndarray,
    index_begin: np.ndarray,
    index_end: np.ndarray,
    index_skip: np.ndarray,
    point0: float,
    point1: float,
) -> tuple[int, bool, int, float, float, float, float]:
    """Find the lowest-ID supported containing cell by stackless BVH traversal."""

    point_padding = np.nextafter(
        FIELD_LOCATION_ULPS
        * max(
            abs(float(np.spacing(np.float64(point0)))),
            abs(float(np.spacing(np.float64(point1)))),
        ),
        np.inf,
    )
    best_cell = connectivity.shape[0]
    best0 = 0.0
    best1 = 0.0
    best2 = 0.0
    best3 = 0.0
    node = 0
    while node < index_skip.size:
        if _field_index_excludes_point(
            index_lower_m[node, 0],
            index_lower_m[node, 1],
            index_upper_m[node, 0],
            index_upper_m[node, 1],
            point0,
            point1,
            point_padding,
        ):
            node = index_skip[node]
            continue
        begin = index_begin[node]
        if begin < 0:
            node += 1
            continue
        for offset in range(begin, index_end[node]):
            candidate = index_cell_id[offset]
            if candidate >= best_cell or cell_support[candidate] == 0:
                continue
            status, contained, _, weight0, weight1, weight2, weight3 = _field_inside_candidate(
                layout_kind,
                nodes_m,
                connectivity,
                cell_metrics,
                cell_status,
                candidate,
                point0,
                point1,
            )
            if status != FIELD_KERNEL_OK:
                return status, False, -1, 0.0, 0.0, 0.0, 0.0
            if contained:
                best_cell = candidate
                best0 = weight0
                best1 = weight1
                best2 = weight2
                best3 = weight3
        node = index_skip[node]
    if best_cell == connectivity.shape[0]:
        return FIELD_KERNEL_OK, False, -1, 0.0, 0.0, 0.0, 0.0
    return FIELD_KERNEL_OK, True, best_cell, best0, best1, best2, best3


@njit(cache=True, fastmath=False, parallel=False)
def _field_unstructured_index_location(
    layout_kind: int,
    nodes_m: np.ndarray,
    connectivity: np.ndarray,
    cell_metrics: np.ndarray,
    cell_status: np.ndarray,
    cell_support: np.ndarray,
    index_cell_id: np.ndarray,
    index_lower_m: np.ndarray,
    index_upper_m: np.ndarray,
    index_begin: np.ndarray,
    index_end: np.ndarray,
    index_skip: np.ndarray,
    point0: float,
    point1: float,
    hint: int,
) -> tuple[int, bool, int, float, float, float, float]:
    """Use a strict hint, indexed containment, then the exact provisional fallback."""

    if hint >= 0:
        status, contained, strict, weight0, weight1, weight2, weight3 = _field_inside_candidate(
            layout_kind,
            nodes_m,
            connectivity,
            cell_metrics,
            cell_status,
            hint,
            point0,
            point1,
        )
        if status != FIELD_KERNEL_OK:
            return status, False, -1, 0.0, 0.0, 0.0, 0.0
        if contained and strict and cell_support[hint] != 0:
            return FIELD_KERNEL_OK, True, hint, weight0, weight1, weight2, weight3
    result = _field_index_containing_location(
        layout_kind,
        nodes_m,
        connectivity,
        cell_metrics,
        cell_status,
        cell_support,
        index_cell_id,
        index_lower_m,
        index_upper_m,
        index_begin,
        index_end,
        index_skip,
        point0,
        point1,
    )
    if result[0] != FIELD_KERNEL_OK or result[1]:
        return result
    return _field_unstructured_full_search(
        layout_kind,
        nodes_m,
        connectivity,
        cell_metrics,
        cell_status,
        cell_support,
        point0,
        point1,
    )


@njit(cache=True, fastmath=False, parallel=False)
def _field_locate_prepared_point(
    layout_kind: int,
    axis0: np.ndarray,
    axis1: np.ndarray,
    axis_metrics: tuple[float, float, float, float, bool],
    nodes_m: np.ndarray,
    connectivity: np.ndarray,
    cell_support: np.ndarray,
    cell_metrics: np.ndarray,
    cell_status: np.ndarray,
    index_cell_id: np.ndarray,
    index_lower_m: np.ndarray,
    index_upper_m: np.ndarray,
    index_begin: np.ndarray,
    index_end: np.ndarray,
    index_skip: np.ndarray,
    point0: float,
    point1: float,
    hint: int,
) -> tuple[int, bool, int, float, float, float, float]:
    if layout_kind == 1:
        return _field_locate_regular_point(
            axis0,
            axis1,
            cell_support.reshape((axis0.size - 1, axis1.size - 1)),
            point0,
            point1,
            *axis_metrics,
        )
    if index_skip.size:
        return _field_unstructured_index_location(
            layout_kind,
            nodes_m,
            connectivity,
            cell_metrics,
            cell_status,
            cell_support,
            index_cell_id,
            index_lower_m,
            index_upper_m,
            index_begin,
            index_end,
            index_skip,
            point0,
            point1,
            hint,
        )
    if hint >= 0:
        return _field_unstructured_hint_location(
            layout_kind,
            nodes_m,
            connectivity,
            cell_metrics,
            cell_status,
            cell_support,
            point0,
            point1,
            hint,
        )
    return _field_unstructured_full_search(
        layout_kind,
        nodes_m,
        connectivity,
        cell_metrics,
        cell_status,
        cell_support,
        point0,
        point1,
    )


@njit(cache=True, fastmath=False, parallel=False, nogil=True)
def locate_prepared_field_batch(
    layout_kind: int,
    axis0: np.ndarray,
    axis1: np.ndarray,
    axis_metrics: tuple[float, float, float, float, bool],
    nodes_m: np.ndarray,
    connectivity: np.ndarray,
    cell_support: np.ndarray,
    cell_metrics: np.ndarray,
    cell_status: np.ndarray,
    index_cell_id: np.ndarray,
    index_lower_m: np.ndarray,
    index_upper_m: np.ndarray,
    index_begin: np.ndarray,
    index_end: np.ndarray,
    index_skip: np.ndarray,
    position_m: np.ndarray,
    cell_hint: np.ndarray | None,
    support_inside: np.ndarray,
    cell_id: np.ndarray,
    weights: np.ndarray,
    row_status: np.ndarray,
) -> None:
    """Locate each valid stage row without gathering or allocating temporary rows."""

    for row in range(position_m.shape[0]):
        row_status[row] = FIELD_KERNEL_OK
        support_inside[row] = layout_kind == 0
        cell_id[row] = -1
        weights[row, :] = 0.0
        point0 = position_m[row, 0]
        point1 = position_m[row, 1]
        if not np.isfinite(point0) or not np.isfinite(point1):
            row_status[row] = FIELD_KERNEL_NONFINITE_GEOMETRY
            continue
        if layout_kind == 0:
            continue
        hint = -1 if cell_hint is None else cell_hint[row]
        status, inside, owner, w0, w1, w2, w3 = _field_locate_prepared_point(
            layout_kind,
            axis0,
            axis1,
            axis_metrics,
            nodes_m,
            connectivity,
            cell_support,
            cell_metrics,
            cell_status,
            index_cell_id,
            index_lower_m,
            index_upper_m,
            index_begin,
            index_end,
            index_skip,
            point0,
            point1,
            hint,
        )
        row_status[row] = status
        support_inside[row] = inside
        cell_id[row] = owner
        weights[row, 0] = w0
        weights[row, 1] = w1
        weights[row, 2] = w2
        weights[row, 3] = w3


@njit(cache=True, fastmath=False, parallel=False)
def _field_spatial_value(
    layout_kind: int,
    local_node_count: int,
    axis1_size: int,
    connectivity: np.ndarray,
    association: int,
    owner: int,
    weights: np.ndarray,
    row: int,
    canonical_values: np.ndarray,
    snapshot: int,
    component: int,
) -> float:
    if association == 1:
        return canonical_values[snapshot, owner, component]
    if layout_kind == 1:
        index0 = owner // (axis1_size - 1)
        index1 = owner - index0 * (axis1_size - 1)
        node0 = index0 * axis1_size + index1
        node1 = (index0 + 1) * axis1_size + index1
        return (
            weights[row, 0] * canonical_values[snapshot, node0, component]
            + weights[row, 1] * canonical_values[snapshot, node1, component]
            + weights[row, 2] * canonical_values[snapshot, node1 + 1, component]
            + weights[row, 3] * canonical_values[snapshot, node0 + 1, component]
        )
    value = 0.0
    for local_node in range(local_node_count):
        value += (
            weights[row, local_node]
            * canonical_values[snapshot, connectivity[owner, local_node], component]
        )
    return value
