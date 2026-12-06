"""Two-dimensional volume containment and segment-capsule contact predicates."""

from __future__ import annotations

import math

import numpy as np
from numba import njit
from numpy.typing import NDArray

from .aabb_index import (
    _VOLUME_INDEX_ULPS,
    _aabb_candidate_count_kernel,
    _aabb_candidate_fill_kernel,
    _volume_index_excludes_point,
)
from .domain import (
    FloatArray,
    GeometryPreparationError,
    Int64Array,
    _finite_difference,
)


@njit(cache=True, fastmath=False, parallel=False, nogil=True)
def _volume_two_term_sum(first: float, second: float) -> float:
    """Match the scalar predicate's accurate sum of two rounded products."""

    total = first + second
    second_virtual = total - first
    error = (first - (total - second_virtual)) + (second - second_virtual)
    return total + error


@njit(cache=True, fastmath=False, parallel=False, nogil=True)
def _inside_volume_cell_kernel(
    nodes_m: FloatArray,
    connectivity: Int64Array,
    edge_length_m: FloatArray,
    cell_id: int,
    node_count: int,
    point0: float,
    point1: float,
) -> int:
    """Return -1 for invalid geometry, 0 outside, or 1 inside one convex cell."""

    for index in range(node_count):
        start_id = connectivity[cell_id, index]
        end_id = connectivity[cell_id, (index + 1) % node_count]
        edge0 = nodes_m[end_id, 0] - nodes_m[start_id, 0]
        edge1 = nodes_m[end_id, 1] - nodes_m[start_id, 1]
        length = edge_length_m[cell_id, index]
        offset0 = point0 - nodes_m[start_id, 0]
        offset1 = point1 - nodes_m[start_id, 1]
        if (
            not np.isfinite(edge0)
            or not np.isfinite(edge1)
            or not np.isfinite(length)
            or length <= 0.0
            or not np.isfinite(offset0)
            or not np.isfinite(offset1)
        ):
            return -1
        signed_inward_distance = _volume_two_term_sum(
            (-edge1 / length) * offset0,
            (edge0 / length) * offset1,
        )
        if not np.isfinite(signed_inward_distance):
            return -1
        if signed_inward_distance < 0.0:
            return 0
    return 1


@njit(cache=True, fastmath=False, parallel=False, nogil=True)
def _inside_volume_point_kernel(
    nodes_m: FloatArray,
    tri3: Int64Array,
    quad4: Int64Array,
    tri3_edge_length_m: FloatArray,
    quad4_edge_length_m: FloatArray,
    index_cell_id: Int64Array,
    index_lower_m: FloatArray,
    index_upper_m: FloatArray,
    index_begin: Int64Array,
    index_end: Int64Array,
    index_skip: Int64Array,
    point0: float,
    point1: float,
) -> int:
    """Return the containment status from one stackless volume-cell traversal."""

    point_padding = np.nextafter(
        _VOLUME_INDEX_ULPS
        * max(
            abs(float(np.spacing(np.float64(point0)))),
            abs(float(np.spacing(np.float64(point1)))),
        ),
        np.inf,
    )
    tri_count = tri3.shape[0]
    node = 0
    while node < index_skip.size:
        if _volume_index_excludes_point(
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
            cell_id = index_cell_id[offset]
            if cell_id < tri_count:
                status = _inside_volume_cell_kernel(
                    nodes_m,
                    tri3,
                    tri3_edge_length_m,
                    cell_id,
                    3,
                    point0,
                    point1,
                )
            else:
                status = _inside_volume_cell_kernel(
                    nodes_m,
                    quad4,
                    quad4_edge_length_m,
                    cell_id - tri_count,
                    4,
                    point0,
                    point1,
                )
            if status != 0:
                return status
        node = index_skip[node]
    return 0


@njit(cache=True, fastmath=False, parallel=False, nogil=True)
def _inside_volume_batch_kernel(
    nodes_m: FloatArray,
    tri3: Int64Array,
    quad4: Int64Array,
    tri3_edge_length_m: FloatArray,
    quad4_edge_length_m: FloatArray,
    index_cell_id: Int64Array,
    index_lower_m: FloatArray,
    index_upper_m: FloatArray,
    index_begin: Int64Array,
    index_end: Int64Array,
    index_skip: Int64Array,
    positions_m: FloatArray,
) -> tuple[NDArray[np.bool_], bool]:
    """Apply the point predicate to one contiguous table-source batch."""

    result = np.empty(positions_m.shape[0], dtype=np.bool_)
    invalid_geometry = False
    for index in range(positions_m.shape[0]):
        status = _inside_volume_point_kernel(
            nodes_m,
            tri3,
            quad4,
            tri3_edge_length_m,
            quad4_edge_length_m,
            index_cell_id,
            index_lower_m,
            index_upper_m,
            index_begin,
            index_end,
            index_skip,
            positions_m[index, 0],
            positions_m[index, 1],
        )
        if status < 0:
            invalid_geometry = True
        result[index] = status == 1
    return result, invalid_geometry


@njit(cache=True, fastmath=False, parallel=False, nogil=True)
def _closest_segment_point_kernel(
    point0: float,
    point1: float,
    start0: float,
    start1: float,
    end0: float,
    end1: float,
) -> tuple[float, float, float]:
    edge0 = end0 - start0
    edge1 = end1 - start1
    length_squared = edge0 * edge0 + edge1 * edge1
    parameter = ((point0 - start0) * edge0 + (point1 - start1) * edge1) / length_squared
    parameter = min(max(parameter, 0.0), 1.0)
    closest0 = start0 + parameter * edge0
    closest1 = start1 + parameter * edge1
    distance = math.hypot(point0 - closest0, point1 - closest1)
    return closest0, closest1, distance


@njit(cache=True, fastmath=False, parallel=False, nogil=True)
def _contact_normals_kernel(
    position_m: FloatArray,
    contact_radius_m: FloatArray,
    candidate_offsets: Int64Array,
    candidate_facet_ids: Int64Array,
    facet_start_m: FloatArray,
    facet_end_m: FloatArray,
    facet_normal: FloatArray,
    facet_contact_enabled: NDArray[np.bool_],
    normals: FloatArray,
) -> None:
    for row in range(position_m.shape[0]):
        for offset in range(candidate_offsets[row], candidate_offsets[row + 1]):
            facet_id = candidate_facet_ids[offset]
            if contact_radius_m[row] == 0.0 or not facet_contact_enabled[facet_id]:
                normals[offset, 0] = facet_normal[facet_id, 0]
                normals[offset, 1] = facet_normal[facet_id, 1]
                continue
            closest0, closest1, distance = _closest_segment_point_kernel(
                position_m[row, 0],
                position_m[row, 1],
                facet_start_m[facet_id, 0],
                facet_start_m[facet_id, 1],
                facet_end_m[facet_id, 0],
                facet_end_m[facet_id, 1],
            )
            if not math.isfinite(distance) or distance <= 0.0:
                normals[offset, 0] = np.nan
                normals[offset, 1] = np.nan
                continue
            normals[offset, 0] = (closest0 - position_m[row, 0]) / distance
            normals[offset, 1] = (closest1 - position_m[row, 1]) / distance


@njit(cache=True, fastmath=False, parallel=False, nogil=True)
def _contact_clearance_query_kernel(
    position_m: FloatArray,
    contact_radius_m: FloatArray,
    tolerance_m: float,
    bvh_facet_id: Int64Array,
    bvh_lower_m: FloatArray,
    bvh_upper_m: FloatArray,
    bvh_begin: Int64Array,
    bvh_end: Int64Array,
    bvh_skip: Int64Array,
    facet_start_m: FloatArray,
    facet_end_m: FloatArray,
    facet_contact_enabled: NDArray[np.bool_],
    allow_contact: bool,
    valid: NDArray[np.bool_],
) -> tuple[bool, bool]:
    """Preflight all query boxes, then reuse one sorted row candidate buffer."""

    counts = np.empty(position_m.shape[0], dtype=np.int64)
    lower = np.empty(2, dtype=np.float64)
    upper = np.empty(2, dtype=np.float64)
    maximum_candidates = 0
    for row in range(position_m.shape[0]):
        reach = contact_radius_m[row] + tolerance_m
        lower[0] = position_m[row, 0] - reach
        lower[1] = position_m[row, 1] - reach
        upper[0] = position_m[row, 0] + reach
        upper[1] = position_m[row, 1] + reach
        bounds_finite = (
            math.isfinite(lower[0])
            & math.isfinite(lower[1])
            & math.isfinite(upper[0])
            & math.isfinite(upper[1])
        )
        if not bounds_finite:
            return True, False
        counts[row] = _aabb_candidate_count_kernel(
            lower,
            upper,
            bvh_facet_id,
            bvh_lower_m,
            bvh_upper_m,
            bvh_begin,
            bvh_end,
            bvh_skip,
            facet_start_m,
            facet_end_m,
        )
        maximum_candidates = max(maximum_candidates, counts[row])
    candidates = np.empty(maximum_candidates, dtype=np.int64)
    offsets = np.empty(2, dtype=np.int64)
    offsets[0] = 0
    for row in range(position_m.shape[0]):
        reach = contact_radius_m[row] + tolerance_m
        lower[0] = position_m[row, 0] - reach
        lower[1] = position_m[row, 1] - reach
        upper[0] = position_m[row, 0] + reach
        upper[1] = position_m[row, 1] + reach
        count = counts[row]
        filled = _aabb_candidate_fill_kernel(
            lower,
            upper,
            bvh_facet_id,
            bvh_lower_m,
            bvh_upper_m,
            bvh_begin,
            bvh_end,
            bvh_skip,
            facet_start_m,
            facet_end_m,
            candidates,
            0,
            count,
        )
        if filled != count:
            return False, True
        candidates[:count].sort()
        offsets[1] = count
        _contact_clearance_kernel(
            position_m[row : row + 1],
            contact_radius_m[row : row + 1],
            tolerance_m,
            offsets,
            candidates,
            facet_start_m,
            facet_end_m,
            facet_contact_enabled,
            allow_contact,
            valid[row : row + 1],
        )
    return False, False


@njit(cache=True, fastmath=False, parallel=False, nogil=True)
def _contact_clearance_kernel(
    position_m: FloatArray,
    contact_radius_m: FloatArray,
    tolerance_m: float,
    candidate_offsets: Int64Array,
    candidate_facet_ids: Int64Array,
    facet_start_m: FloatArray,
    facet_end_m: FloatArray,
    facet_contact_enabled: NDArray[np.bool_],
    allow_contact: bool,
    valid: NDArray[np.bool_],
) -> None:
    for row in range(position_m.shape[0]):
        minimum_allowed = (
            max(0.0, contact_radius_m[row] - tolerance_m)
            if allow_contact
            else contact_radius_m[row] + tolerance_m
        )
        for offset in range(candidate_offsets[row], candidate_offsets[row + 1]):
            facet_id = candidate_facet_ids[offset]
            if not facet_contact_enabled[facet_id]:
                continue
            _, _, distance = _closest_segment_point_kernel(
                position_m[row, 0],
                position_m[row, 1],
                facet_start_m[facet_id, 0],
                facet_start_m[facet_id, 1],
                facet_end_m[facet_id, 0],
                facet_end_m[facet_id, 1],
            )
            invalid = distance < minimum_allowed if allow_contact else distance <= minimum_allowed
            if not math.isfinite(distance) or invalid:
                valid[row] = False
                break


def _point_segment_distance(point_m: FloatArray, start_m: FloatArray, end_m: FloatArray) -> float:
    edge = _finite_difference(end_m, start_m, "boundary distance")
    length = math.hypot(float(edge[0]), float(edge[1]))
    if not math.isfinite(length) or length <= 0.0:
        raise GeometryPreparationError("boundary contains an unresolved facet")
    offset = _finite_difference(point_m, start_m, "boundary distance")
    along = math.fsum(
        (
            float(offset[0]) * (float(edge[0]) / length),
            float(offset[1]) * (float(edge[1]) / length),
        )
    )
    parameter = min(max(along / length, 0.0), 1.0)
    projected = start_m + parameter * edge
    residual = _finite_difference(point_m, projected, "boundary distance")
    distance = math.hypot(float(residual[0]), float(residual[1]))
    if not math.isfinite(distance):
        raise GeometryPreparationError("boundary distance is not finite")
    return distance
