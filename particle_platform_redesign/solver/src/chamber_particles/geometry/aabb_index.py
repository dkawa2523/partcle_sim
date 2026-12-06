"""Deterministic boundary and volume AABB indices with bounded candidate queries."""

from __future__ import annotations

import math
from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np
from numba import njit
from numpy.typing import NDArray

from ..case_format import GeometryData
from .domain import (
    FloatArray,
    GeometryPreparationError,
    Int64Array,
    _read_only,
)

BVH_LEAF_SIZE = 8


_VOLUME_INDEX_ULPS = 64.0


_VOLUME_INDEX_BUILD_WORK_BYTES_PER_CELL = 1024


_FLOAT_EPS = np.finfo(np.float64).eps


@dataclass(slots=True)
class _BvhArrays:
    facet_id: list[int]
    lower_m: list[tuple[float, float]]
    upper_m: list[tuple[float, float]]
    left: list[int]
    right: list[int]
    begin: list[int]
    end: list[int]
    skip: list[int]


@dataclass(frozen=True, slots=True)
class _VolumeBvhArrays:
    """Exact-size stackless volume-cell index built during geometry preparation."""

    cell_id: Int64Array
    lower_m: FloatArray
    upper_m: FloatArray
    begin: Int64Array
    end: Int64Array
    skip: Int64Array
    tri3_edge_length_m: FloatArray
    quad4_edge_length_m: FloatArray
    build_transient_nbytes: int


@njit(cache=True, fastmath=False, parallel=False, nogil=True)
def _query_aabb_candidates_kernel(
    lower_m: FloatArray,
    upper_m: FloatArray,
    bvh_facet_id: Int64Array,
    bvh_lower_m: FloatArray,
    bvh_upper_m: FloatArray,
    bvh_left: Int64Array,
    bvh_right: Int64Array,
    bvh_begin: Int64Array,
    bvh_end: Int64Array,
    bvh_skip: Int64Array,
    facet_start_m: FloatArray,
    facet_end_m: FloatArray,
) -> Int64Array:
    """Traverse one read-only BVH without a per-query stack or full-size buffer."""

    if bvh_left.size == 0:
        return np.empty(0, dtype=np.int64)
    candidate_count = _aabb_candidate_count_kernel(
        lower_m,
        upper_m,
        bvh_facet_id,
        bvh_lower_m,
        bvh_upper_m,
        bvh_begin,
        bvh_end,
        bvh_skip,
        facet_start_m,
        facet_end_m,
    )
    candidates = np.empty(candidate_count, dtype=np.int64)
    _aabb_candidate_fill_kernel(
        lower_m,
        upper_m,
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
        candidate_count,
    )
    candidates.sort()
    return candidates


@njit(cache=True, fastmath=False, parallel=False, nogil=True)
def _aabb_candidate_count_kernel(
    lower_m: FloatArray,
    upper_m: FloatArray,
    bvh_facet_id: Int64Array,
    bvh_lower_m: FloatArray,
    bvh_upper_m: FloatArray,
    bvh_begin: Int64Array,
    bvh_end: Int64Array,
    bvh_skip: Int64Array,
    facet_start_m: FloatArray,
    facet_end_m: FloatArray,
) -> int:
    count = 0
    node = 0
    while node < bvh_skip.size:
        if (
            upper_m[0] < bvh_lower_m[node, 0]
            or upper_m[1] < bvh_lower_m[node, 1]
            or bvh_upper_m[node, 0] < lower_m[0]
            or bvh_upper_m[node, 1] < lower_m[1]
        ):
            node = bvh_skip[node]
            continue
        begin = bvh_begin[node]
        if begin >= 0:
            for offset in range(bvh_begin[node], bvh_end[node]):
                facet_id = bvh_facet_id[offset]
                start_x = facet_start_m[facet_id, 0]
                start_y = facet_start_m[facet_id, 1]
                end_x = facet_end_m[facet_id, 0]
                end_y = facet_end_m[facet_id, 1]
                facet_lower_x = min(start_x, end_x)
                facet_lower_y = min(start_y, end_y)
                facet_upper_x = max(start_x, end_x)
                facet_upper_y = max(start_y, end_y)
                if (
                    upper_m[0] >= facet_lower_x
                    and upper_m[1] >= facet_lower_y
                    and facet_upper_x >= lower_m[0]
                    and facet_upper_y >= lower_m[1]
                ):
                    count += 1
            node = bvh_skip[node]
            continue
        node += 1
    return count


@njit(cache=True, fastmath=False, parallel=False, nogil=True)
def _aabb_candidate_fill_kernel(
    lower_m: FloatArray,
    upper_m: FloatArray,
    bvh_facet_id: Int64Array,
    bvh_lower_m: FloatArray,
    bvh_upper_m: FloatArray,
    bvh_begin: Int64Array,
    bvh_end: Int64Array,
    bvh_skip: Int64Array,
    facet_start_m: FloatArray,
    facet_end_m: FloatArray,
    candidates: Int64Array,
    write_begin: int,
    write_end: int,
) -> int:
    write = write_begin
    node = 0
    while node < bvh_skip.size:
        if (
            upper_m[0] < bvh_lower_m[node, 0]
            or upper_m[1] < bvh_lower_m[node, 1]
            or bvh_upper_m[node, 0] < lower_m[0]
            or bvh_upper_m[node, 1] < lower_m[1]
        ):
            node = bvh_skip[node]
            continue
        begin = bvh_begin[node]
        if begin >= 0:
            for offset in range(begin, bvh_end[node]):
                facet_id = bvh_facet_id[offset]
                start_x = facet_start_m[facet_id, 0]
                start_y = facet_start_m[facet_id, 1]
                end_x = facet_end_m[facet_id, 0]
                end_y = facet_end_m[facet_id, 1]
                if (
                    upper_m[0] >= min(start_x, end_x)
                    and upper_m[1] >= min(start_y, end_y)
                    and max(start_x, end_x) >= lower_m[0]
                    and max(start_y, end_y) >= lower_m[1]
                ):
                    if write >= write_end:
                        return -1
                    candidates[write] = facet_id
                    write += 1
            node = bvh_skip[node]
            continue
        node += 1
    return write


@njit(cache=True, fastmath=False, parallel=False, nogil=True)
def _aabb_candidate_counts_batch_kernel(
    lower_m: FloatArray,
    upper_m: FloatArray,
    bvh_facet_id: Int64Array,
    bvh_lower_m: FloatArray,
    bvh_upper_m: FloatArray,
    bvh_begin: Int64Array,
    bvh_end: Int64Array,
    bvh_skip: Int64Array,
    facet_start_m: FloatArray,
    facet_end_m: FloatArray,
) -> Int64Array:
    counts = np.empty(lower_m.shape[0], dtype=np.int64)
    for row in range(lower_m.shape[0]):
        counts[row] = _aabb_candidate_count_kernel(
            lower_m[row],
            upper_m[row],
            bvh_facet_id,
            bvh_lower_m,
            bvh_upper_m,
            bvh_begin,
            bvh_end,
            bvh_skip,
            facet_start_m,
            facet_end_m,
        )
    return counts


@njit(cache=True, fastmath=False, parallel=False, nogil=True)
def _aabb_candidate_fill_batch_kernel(
    lower_m: FloatArray,
    upper_m: FloatArray,
    offsets: Int64Array,
    bvh_facet_id: Int64Array,
    bvh_lower_m: FloatArray,
    bvh_upper_m: FloatArray,
    bvh_begin: Int64Array,
    bvh_end: Int64Array,
    bvh_skip: Int64Array,
    facet_start_m: FloatArray,
    facet_end_m: FloatArray,
    candidates: Int64Array,
    fill_valid: NDArray[np.bool_],
) -> None:
    for row in range(lower_m.shape[0]):
        begin = offsets[row]
        end = _aabb_candidate_fill_kernel(
            lower_m[row],
            upper_m[row],
            bvh_facet_id,
            bvh_lower_m,
            bvh_upper_m,
            bvh_begin,
            bvh_end,
            bvh_skip,
            facet_start_m,
            facet_end_m,
            candidates,
            begin,
            offsets[row + 1],
        )
        fill_valid[row] = end == offsets[row + 1]
        if fill_valid[row]:
            candidates[begin:end].sort()


def _candidate_facet_pairs(
    start_m: FloatArray,
    end_m: FloatArray,
    bvh: _BvhArrays,
) -> Iterator[tuple[int, int]]:
    facet_lower = np.minimum(start_m, end_m)
    facet_upper = np.maximum(start_m, end_m)
    for first in range(start_m.shape[0]):
        stack = [0]
        while stack:
            node = stack.pop()
            if not _aabb_overlaps(
                facet_lower[first],
                facet_upper[first],
                np.asarray(bvh.lower_m[node]),
                np.asarray(bvh.upper_m[node]),
            ):
                continue
            left = bvh.left[node]
            if left < 0:
                for second in bvh.facet_id[bvh.begin[node] : bvh.end[node]]:
                    if second > first and _aabb_overlaps(
                        facet_lower[first],
                        facet_upper[first],
                        facet_lower[second],
                        facet_upper[second],
                    ):
                        yield first, second
                continue
            stack.append(bvh.right[node])
            stack.append(left)


def _build_bvh(start_m: FloatArray, end_m: FloatArray) -> _BvhArrays:
    result = _BvhArrays([], [], [], [], [], [], [], [])
    if start_m.shape[0] == 0:
        return result
    facet_lower = np.minimum(start_m, end_m)
    facet_upper = np.maximum(start_m, end_m)
    centroid = 0.5 * facet_lower + 0.5 * facet_upper
    if not bool(np.isfinite(centroid).all()):
        raise GeometryPreparationError("boundary centroid is not finite")

    def append_node(facet_ids: Int64Array) -> int:
        node_id = len(result.left)
        lower = np.min(facet_lower[facet_ids], axis=0)
        upper = np.max(facet_upper[facet_ids], axis=0)
        result.lower_m.append((float(lower[0]), float(lower[1])))
        result.upper_m.append((float(upper[0]), float(upper[1])))
        result.left.append(-1)
        result.right.append(-1)
        result.begin.append(-1)
        result.end.append(-1)
        result.skip.append(-1)
        if facet_ids.size <= BVH_LEAF_SIZE:
            begin = len(result.facet_id)
            result.facet_id.extend(int(item) for item in np.sort(facet_ids))
            result.begin[node_id] = begin
            result.end[node_id] = len(result.facet_id)
            result.skip[node_id] = len(result.left)
            return node_id

        centroid_span = np.ptp(centroid[facet_ids], axis=0)
        axis = 0 if float(centroid_span[0]) >= float(centroid_span[1]) else 1
        order = np.lexsort((facet_ids, centroid[facet_ids, axis]))
        ordered = facet_ids[order]
        middle = int(ordered.size) // 2
        result.left[node_id] = append_node(ordered[:middle])
        result.right[node_id] = append_node(ordered[middle:])
        result.skip[node_id] = len(result.left)
        return node_id

    append_node(np.arange(start_m.shape[0], dtype=np.int64))
    return result


def _build_volume_bvh(geometry: GeometryData) -> _VolumeBvhArrays:
    """Build a deterministic stackless AABB tree over all volume cells."""

    tri_count = 0 if geometry.tri3 is None else int(geometry.tri3.shape[0])
    quad_count = 0 if geometry.quad4 is None else int(geometry.quad4.shape[0])
    cell_count = tri_count + quad_count
    tri_edge_length = np.empty((tri_count, 3), dtype="<f8")
    quad_edge_length = np.empty((quad_count, 4), dtype="<f8")
    if cell_count == 0:
        return _VolumeBvhArrays(
            _read_only(np.empty(0, dtype="<i8")),
            _read_only(np.empty((0, 2), dtype="<f8")),
            _read_only(np.empty((0, 2), dtype="<f8")),
            _read_only(np.empty(0, dtype="<i8")),
            _read_only(np.empty(0, dtype="<i8")),
            _read_only(np.empty(0, dtype="<i8")),
            _read_only(tri_edge_length),
            _read_only(quad_edge_length),
            0,
        )
    raw_lower = np.empty((cell_count, 2), dtype="<f8")
    raw_upper = np.empty((cell_count, 2), dtype="<f8")
    node_spacing = np.empty(cell_count, dtype="<f8")
    cursor = 0
    for connectivity in (geometry.tri3, geometry.quad4):
        if connectivity is None:
            continue
        stop = cursor + int(connectivity.shape[0])
        cell_nodes = geometry.nodes_m[connectivity]
        edge = np.roll(cell_nodes, -1, axis=1) - cell_nodes
        length = _canonical_volume_edge_lengths(edge)
        if connectivity.shape[1] == 3:
            tri_edge_length[:] = length
        else:
            quad_edge_length[:] = length
        if not bool(np.isfinite(length).all()) or bool((length <= 0.0).any()):
            raise GeometryPreparationError("volume cell contains an unresolved edge")
        cell_lower = np.min(cell_nodes, axis=1)
        cell_upper = np.max(cell_nodes, axis=1)
        cell_spacing = np.max(np.abs(np.spacing(cell_nodes)), axis=(1, 2))
        cell_extent = cell_upper - cell_lower
        cell_diameter = np.hypot(cell_extent[:, 0], cell_extent[:, 1])
        _certify_volume_cell_resolution(cell_nodes, edge, length, cell_diameter)
        raw_lower[cursor:stop] = cell_lower
        raw_upper[cursor:stop] = cell_upper
        node_spacing[cursor:stop] = cell_spacing
        cursor = stop
    extent = raw_upper - raw_lower
    diameter_bound = np.hypot(extent[:, 0], extent[:, 1])
    base_padding = np.nextafter(
        _VOLUME_INDEX_ULPS * np.maximum(node_spacing, _FLOAT_EPS * diameter_bound),
        np.inf,
    )
    float_limit = np.finfo(np.float64).max
    with np.errstate(over="ignore", invalid="ignore"):
        lower = np.maximum(
            np.nextafter(raw_lower - base_padding[:, None], -np.inf),
            -float_limit,
        )
        upper = np.minimum(
            np.nextafter(raw_upper + base_padding[:, None], np.inf),
            float_limit,
        )
    if not bool(np.isfinite(lower).all() and np.isfinite(upper).all()):
        raise GeometryPreparationError("volume-cell index bounds are not finite")
    centroid = 0.5 * raw_lower + 0.5 * raw_upper
    node_count = _volume_bvh_node_count(cell_count)
    ordered_cell_id = np.empty(cell_count, dtype="<i8")
    node_lower = np.empty((node_count, 2), dtype="<f8")
    node_upper = np.empty((node_count, 2), dtype="<f8")
    node_begin = np.full(node_count, -1, dtype="<i8")
    node_end = np.full(node_count, -1, dtype="<i8")
    node_skip = np.empty(node_count, dtype="<i8")
    next_node = 0
    next_cell = 0
    del raw_lower, raw_upper, node_spacing, extent, diameter_bound, base_padding

    def append_node(cell_ids: Int64Array) -> None:
        nonlocal next_cell, next_node
        node_id = next_node
        next_node += 1
        node_lower[node_id] = np.min(lower[cell_ids], axis=0)
        node_upper[node_id] = np.max(upper[cell_ids], axis=0)
        if cell_ids.size <= BVH_LEAF_SIZE:
            ordered = np.sort(cell_ids)
            node_begin[node_id] = next_cell
            ordered_cell_id[next_cell : next_cell + ordered.size] = ordered
            next_cell += int(ordered.size)
            node_end[node_id] = next_cell
        else:
            span = np.ptp(centroid[cell_ids], axis=0)
            axis = 0 if float(span[0]) >= float(span[1]) else 1
            order = np.lexsort((cell_ids, centroid[cell_ids, axis]))
            sorted_ids = cell_ids[order]
            middle = int(sorted_ids.size) // 2
            append_node(sorted_ids[:middle])
            append_node(sorted_ids[middle:])
        node_skip[node_id] = next_node

    append_node(np.arange(cell_count, dtype=np.int64))
    if next_node != node_count or next_cell != cell_count:
        raise GeometryPreparationError("volume-cell index construction is incomplete")
    arrays = (
        ordered_cell_id,
        node_lower,
        node_upper,
        node_begin,
        node_end,
        node_skip,
        tri_edge_length,
        quad_edge_length,
    )
    for array in arrays:
        array.setflags(write=False)
    return _VolumeBvhArrays(
        *arrays,
        _VOLUME_INDEX_BUILD_WORK_BYTES_PER_CELL * cell_count,
    )


def _canonical_volume_edge_lengths(edge_m: FloatArray) -> FloatArray:
    """Evaluate edge lengths with the scalar predicate's CPython arithmetic."""

    result = np.empty(edge_m.shape[:2], dtype="<f8")
    for cell_index in range(edge_m.shape[0]):
        for edge_index in range(edge_m.shape[1]):
            result[cell_index, edge_index] = math.hypot(
                float(edge_m[cell_index, edge_index, 0]),
                float(edge_m[cell_index, edge_index, 1]),
            )
    return result


def _volume_bvh_node_count(cell_count: int) -> int:
    """Return the exact flat-tree size for deterministic half splits."""

    pending = [cell_count]
    result = 0
    while pending:
        size = pending.pop()
        result += 1
        if size > BVH_LEAF_SIZE:
            lower = size // 2
            pending.extend((lower, size - lower))
    return result


def _certify_volume_cell_resolution(
    cell_nodes_m: FloatArray,
    edge_m: FloatArray,
    edge_length_m: FloatArray,
    diameter_m: FloatArray,
) -> None:
    """Reject cells whose half-space signs are below float64 spatial resolution."""

    resolution_m = np.nextafter(
        _VOLUME_INDEX_ULPS
        * np.maximum(
            _FLOAT_EPS * diameter_m,
            np.abs(np.spacing(diameter_m)),
        ),
        np.inf,
    )
    minimum_edge_clearance_m = np.full(cell_nodes_m.shape[0], np.inf, dtype="<f8")
    node_count = int(cell_nodes_m.shape[1])
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        for edge_index in range(node_count):
            start = cell_nodes_m[:, edge_index]
            normal0 = -edge_m[:, edge_index, 1] / edge_length_m[:, edge_index]
            normal1 = edge_m[:, edge_index, 0] / edge_length_m[:, edge_index]
            edge_clearance_m = np.full(cell_nodes_m.shape[0], np.inf, dtype="<f8")
            for node_index in range(node_count):
                if node_index in (edge_index, (edge_index + 1) % node_count):
                    continue
                offset = cell_nodes_m[:, node_index] - start
                first = normal0 * offset[:, 0]
                second = normal1 * offset[:, 1]
                total = first + second
                second_virtual = total - first
                error = (first - (total - second_virtual)) + (second - second_virtual)
                clearance = total + error
                edge_clearance_m = np.minimum(edge_clearance_m, clearance)
            minimum_edge_clearance_m = np.minimum(
                minimum_edge_clearance_m,
                edge_clearance_m,
            )
    if bool(
        (
            ~np.isfinite(resolution_m)
            | ~np.isfinite(minimum_edge_clearance_m)
            | (np.min(edge_length_m, axis=1) <= resolution_m)
            | (minimum_edge_clearance_m <= resolution_m)
        ).any()
    ):
        raise GeometryPreparationError("volume cell is unresolved at float64 precision")


@njit(cache=True, fastmath=False, parallel=False, nogil=True)
def _volume_index_excludes_point(
    lower0: float,
    lower1: float,
    upper0: float,
    upper1: float,
    point0: float,
    point1: float,
    point_padding: float,
) -> bool:
    """Exclude only boxes separated beyond the query-coordinate roundoff budget."""

    return (
        (point0 < lower0 and np.nextafter(lower0 - point0, -np.inf) > point_padding)
        or (point0 > upper0 and np.nextafter(point0 - upper0, -np.inf) > point_padding)
        or (point1 < lower1 and np.nextafter(lower1 - point1, -np.inf) > point_padding)
        or (point1 > upper1 and np.nextafter(point1 - upper1, -np.inf) > point_padding)
    )


def _aabb_overlaps(
    first_lower: FloatArray,
    first_upper: FloatArray,
    second_lower: FloatArray,
    second_upper: FloatArray,
) -> bool:
    return bool(np.all(first_upper >= second_lower) and np.all(second_upper >= first_lower))
