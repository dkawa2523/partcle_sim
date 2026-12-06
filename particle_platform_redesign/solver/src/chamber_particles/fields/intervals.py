"""Bounded cell candidates and conservative field ranges over accepted-path intervals."""

from __future__ import annotations

import math

import numpy as np
from numba import njit

from ..case_format import Layout, RegularLayout
from .binding import (
    LOCAL_FIELD_RANGE_MAX_CELLS_PER_ROW,
    FloatArray,
    Int64Array,
    NumericFieldContext,
    NumericFieldRangeWorkspace,
    _FieldCellIndex,
)
from .conditioning import (
    FIELD_FLOAT_EPS,
    FIELD_KERNEL_NONFINITE_GEOMETRY,
    FIELD_KERNEL_NONFINITE_SAMPLE,
    FIELD_KERNEL_OK,
    FIELD_KERNEL_TIME_OUTSIDE,
    FIELD_LOCATION_ULPS,
    FieldLocationError,
)
from .temporal import _local_snapshot_range

FIELD_CELL_BVH_LEAF_SIZE = 8


# Per cell: the vectorized Q1 coordinate, spacing, bound, and scale arrays peak
# below 224 B; preorder partition work peaks below 128 B after those arrays are
# released. The remaining 32 B covers ufunc outputs. Final index arrays are
# excluded because prepared_nbytes accounts for them separately.
_FIELD_CELL_INDEX_BUILD_WORK_BYTES_PER_CELL = 256


def _validated_local_range_boxes(
    lower_m: FloatArray,
    upper_m: FloatArray,
) -> tuple[FloatArray, FloatArray]:
    lower = np.ascontiguousarray(np.asarray(lower_m, dtype=np.float64))
    upper = np.ascontiguousarray(np.asarray(upper_m, dtype=np.float64))
    if lower.ndim != 2 or lower.shape[1:] != (2,) or upper.shape != lower.shape:
        raise ValueError("position range bounds must have matching shape [N, 2]")
    if not bool(np.isfinite(lower).all() and np.isfinite(upper).all()):
        raise ValueError("position range bounds must contain only finite values")
    if bool((lower > upper).any()):
        raise ValueError("position range lower bounds exceed upper bounds")
    return lower, upper


def _validate_range_workspace(
    context: NumericFieldContext,
    workspace: NumericFieldRangeWorkspace,
    count: int,
) -> None:
    capacity = workspace.candidate_count.size
    components = int(context.component_offsets[-1])
    candidate_capacity = LOCAL_FIELD_RANGE_MAX_CELLS_PER_ROW if context.layout_kind != 0 else 0
    if count > capacity or (
        workspace.packed_lower.shape != (capacity, components)
        or workspace.packed_upper.shape != (capacity, components)
        or workspace.range_available.shape != (capacity,)
        or workspace.row_status.shape != (capacity,)
        or workspace.candidates.shape != (capacity, candidate_capacity)
    ):
        raise ValueError("field range workspace does not cover the prepared field rows")


@njit(cache=True, fastmath=False, parallel=False, nogil=True)
def local_prepared_field_ranges_into(
    context: NumericFieldContext,
    position_lower_m: FloatArray,
    position_upper_m: FloatArray,
    time_lower_s: FloatArray | None,
    time_upper_s: FloatArray | None,
    workspace: NumericFieldRangeWorkspace,
) -> None:
    """Reduce bounded spatial candidates into fixed primitive columns.

    Counts include every candidate; the first 64 slots are never used when the
    count is larger.  This query provides ranges over the in-support part of a
    box and deliberately does not certify complete spatial support.
    """

    has_time_interval = time_lower_s is not None
    if time_lower_s is None:
        if time_upper_s is not None:
            raise ValueError("local field bounds require both time interval arrays")
        lower_time = context.time_s[0]
        upper_time = lower_time
    else:
        if time_upper_s is None:
            raise ValueError("local field bounds require both time interval arrays")
        lower_time = time_lower_s
        upper_time = time_upper_s
    count = position_lower_m.shape[0]
    workspace.packed_lower[:count].fill(0.0)
    workspace.packed_upper[:count].fill(0.0)
    for row in range(count):
        workspace.row_status[row] = _local_range_row_status(
            position_lower_m[row],
            position_upper_m[row],
            lower_time,
            upper_time,
            has_time_interval,
            row,
        )
        candidates = 0
        if workspace.row_status[row] == FIELD_KERNEL_OK:
            if context.layout_kind == 1:
                candidates = _collect_local_regular_cells_into(
                    context, position_lower_m[row], position_upper_m[row], workspace.candidates[row]
                )
            elif context.layout_kind != 0:
                candidates = _collect_local_unstructured_cells_into(
                    context, position_lower_m[row], position_upper_m[row], workspace.candidates[row]
                )
        workspace.candidate_count[row] = candidates
        workspace.range_available[row] = 0 < candidates <= LOCAL_FIELD_RANGE_MAX_CELLS_PER_ROW
    for slot in range(context.field_count):
        if context.association[slot] != 0:
            raise ValueError("local bounds require node-associated fields")
        _local_field_snapshot_bounds_into(
            context, slot, lower_time, upper_time, has_time_interval, count, workspace
        )
    for row in range(count):
        if workspace.row_status[row] != FIELD_KERNEL_OK:
            workspace.range_available[row] = False


@njit(cache=True, fastmath=False, parallel=False, nogil=True)
def _local_range_row_status(
    lower_m: FloatArray,
    upper_m: FloatArray,
    lower_time_s: FloatArray,
    upper_time_s: FloatArray,
    has_time_interval: bool,
    row: int,
) -> int:
    for axis in range(2):
        if (
            not np.isfinite(lower_m[axis])
            or not np.isfinite(upper_m[axis])
            or lower_m[axis] > upper_m[axis]
        ):
            return FIELD_KERNEL_NONFINITE_GEOMETRY
    if has_time_interval and (
        not np.isfinite(lower_time_s[row])
        or not np.isfinite(upper_time_s[row])
        or lower_time_s[row] > upper_time_s[row]
    ):
        return FIELD_KERNEL_TIME_OUTSIDE
    return FIELD_KERNEL_OK


@njit(cache=True, fastmath=False, parallel=False, nogil=True)
def _collect_local_regular_cells_into(
    context: NumericFieldContext,
    lower_m: FloatArray,
    upper_m: FloatArray,
    candidates: Int64Array,
) -> int:
    pad0 = _regular_query_padding(
        context.axis_metrics[0], context.axis_metrics[2], lower_m[0], upper_m[0]
    )
    pad1 = _regular_query_padding(
        context.axis_metrics[1], context.axis_metrics[3], lower_m[1], upper_m[1]
    )
    first0, last0 = _overlapping_regular_intervals(
        context.axis0_m, lower_m[0] - pad0, upper_m[0] + pad0
    )
    first1, last1 = _overlapping_regular_intervals(
        context.axis1_m, lower_m[1] - pad1, upper_m[1] + pad1
    )
    if first0 < 0 or first1 < 0:
        return 0
    count = 0
    axis1_cells = context.axis1_m.size - 1
    for index0 in range(first0, last0 + 1):
        for index1 in range(first1, last1 + 1):
            cell = index0 * axis1_cells + index1
            if context.cell_support[cell] != 0:
                if count < LOCAL_FIELD_RANGE_MAX_CELLS_PER_ROW:
                    candidates[count] = cell
                count += 1
    return count


@njit(cache=True, fastmath=False, parallel=False, nogil=True)
def _regular_query_padding(
    axis_spacing: float, axis_span_m: float, lower_m: float, upper_m: float
) -> float:
    spacing = max(abs(float(np.spacing(lower_m))), abs(float(np.spacing(upper_m))), axis_spacing)
    spacing = max(spacing, FIELD_FLOAT_EPS * axis_span_m)
    return FIELD_LOCATION_ULPS * spacing


@njit(cache=True, fastmath=False, parallel=False, nogil=True)
def _overlapping_regular_intervals(
    axis_m: FloatArray, lower_m: float, upper_m: float
) -> tuple[int, int]:
    if upper_m < axis_m[0] or axis_m[-1] < lower_m:
        return -1, -1
    first = int(np.searchsorted(axis_m, lower_m, side="left")) - 1
    last = int(np.searchsorted(axis_m, upper_m, side="right")) - 1
    return max(first, 0), min(last, axis_m.size - 2)


@njit(cache=True, fastmath=False, parallel=False, nogil=True)
def _collect_local_cell_leaf_into(
    context: NumericFieldContext,
    begin: int,
    end: int,
    lower_m: FloatArray,
    upper_m: FloatArray,
    candidates: Int64Array,
    count: int,
) -> int:
    for offset in range(begin, end):
        cell = context.index_cell_id[offset] if context.index_cell_id.size else offset
        if context.cell_support[cell] == 0:
            continue
        if not _local_boxes_overlap(
            lower_m, upper_m, context.cell_bounds_m[cell, :2], context.cell_bounds_m[cell, 2:]
        ):
            continue
        if count < LOCAL_FIELD_RANGE_MAX_CELLS_PER_ROW:
            candidates[count] = cell
        count += 1
    return count


@njit(cache=True, fastmath=False, parallel=False, nogil=True)
def _collect_local_unstructured_cells_into(
    context: NumericFieldContext,
    lower_m: FloatArray,
    upper_m: FloatArray,
    candidates: Int64Array,
) -> int:
    if not context.index_skip.size:
        return _collect_local_cell_leaf_into(
            context, 0, context.connectivity.shape[0], lower_m, upper_m, candidates, 0
        )
    count = 0
    node = 0
    while node < context.index_skip.size:
        if not _local_boxes_overlap(
            lower_m, upper_m, context.index_lower_m[node], context.index_upper_m[node]
        ):
            node = context.index_skip[node]
            continue
        begin = context.index_begin[node]
        if begin < 0:
            node += 1
            continue
        count = _collect_local_cell_leaf_into(
            context, begin, context.index_end[node], lower_m, upper_m, candidates, count
        )
        node = context.index_skip[node]
    return count


@njit(cache=True, fastmath=False, parallel=False, nogil=True)
def _local_field_snapshot_bounds_into(
    context: NumericFieldContext,
    slot: int,
    lower_time_s: FloatArray,
    upper_time_s: FloatArray,
    has_time_interval: bool,
    count: int,
    workspace: NumericFieldRangeWorkspace,
) -> None:
    for row in range(count):
        if workspace.row_status[row] != FIELD_KERNEL_OK:
            continue
        lower_time = lower_time_s[row] if has_time_interval else 0.0
        upper_time = upper_time_s[row] if has_time_interval else 0.0
        status, begin, end = _local_snapshot_range(
            context.time_s[slot], lower_time, upper_time, has_time_interval
        )
        if status != FIELD_KERNEL_OK:
            workspace.row_status[row] = status
            continue
        if not workspace.range_available[row]:
            continue
        _reduce_local_row_nodes_into(context, slot, row, begin, end, workspace)
        _expand_local_range_row_into(context, slot, row, workspace)


@njit(cache=True, fastmath=False, parallel=False, nogil=True)
def _local_cell_node_id(context: NumericFieldContext, cell: int, local_node: int) -> int:
    if context.layout_kind != 1:
        return context.connectivity[cell, local_node]
    axis1_size = context.axis1_m.size
    index0 = cell // (axis1_size - 1)
    index1 = cell - index0 * (axis1_size - 1)
    node0 = index0 * axis1_size + index1
    if local_node == 0:
        return node0
    if local_node == 1:
        return node0 + axis1_size
    if local_node == 2:
        return node0 + axis1_size + 1
    return node0 + 1


@njit(cache=True, fastmath=False, parallel=False, nogil=True)
def _reduce_local_row_nodes_into(
    context: NumericFieldContext,
    slot: int,
    row: int,
    snapshot_begin: int,
    snapshot_end: int,
    workspace: NumericFieldRangeWorkspace,
) -> None:
    initialized = False
    components = context.values[slot].shape[2]
    output_begin = context.component_offsets[slot]
    node_count = context.local_node_count
    for offset in range(workspace.candidate_count[row]):
        cell = workspace.candidates[row, offset]
        for snapshot in range(snapshot_begin, snapshot_end):
            for local_node in range(node_count):
                node = _local_cell_node_id(context, cell, local_node)
                for component in range(components):
                    value = context.values[slot][snapshot, node, component]
                    output_column = output_begin + component
                    if not initialized:
                        workspace.packed_lower[row, output_column] = value
                        workspace.packed_upper[row, output_column] = value
                    else:
                        workspace.packed_lower[row, output_column] = min(
                            workspace.packed_lower[row, output_column], value
                        )
                        workspace.packed_upper[row, output_column] = max(
                            workspace.packed_upper[row, output_column], value
                        )
                initialized = True


@njit(cache=True, fastmath=False, parallel=False, nogil=True)
def _expand_local_range_row_into(
    context: NumericFieldContext, slot: int, row: int, workspace: NumericFieldRangeWorkspace
) -> None:
    for component in range(context.component_offsets[slot], context.component_offsets[slot + 1]):
        lower = workspace.packed_lower[row, component]
        upper = workspace.packed_upper[row, component]
        scale = max(abs(lower), abs(upper))
        expansion = FIELD_LOCATION_ULPS * FIELD_FLOAT_EPS * scale
        lower = np.nextafter(lower - expansion, -np.inf)
        upper = np.nextafter(upper + expansion, np.inf)
        if not np.isfinite(lower) or not np.isfinite(upper):
            workspace.row_status[row] = FIELD_KERNEL_NONFINITE_SAMPLE
            lower = 0.0
            upper = 0.0
        workspace.packed_lower[row, component] = lower
        workspace.packed_upper[row, component] = upper


@njit(cache=True, fastmath=False, parallel=False, nogil=True)
def _prepare_local_cell_bounds(
    nodes_m: FloatArray, connectivity: Int64Array, cell_bounds_m: FloatArray
) -> None:
    for cell in range(connectivity.shape[0]):
        lower, upper = _padded_unstructured_cell_box(nodes_m, connectivity[cell])
        cell_bounds_m[cell, :2] = lower
        cell_bounds_m[cell, 2:] = upper


@njit(cache=True, fastmath=False, parallel=False, nogil=True)
def _padded_unstructured_cell_box(
    nodes_m: FloatArray,
    node_ids: Int64Array,
) -> tuple[FloatArray, FloatArray]:
    lower = np.full(2, np.inf, dtype=np.float64)
    upper = np.full(2, -np.inf, dtype=np.float64)
    node_spacing = 0.0
    for node_id in node_ids:
        for axis in range(2):
            coordinate = nodes_m[node_id, axis]
            lower[axis] = min(lower[axis], coordinate)
            upper[axis] = max(upper[axis], coordinate)
            node_spacing = max(node_spacing, abs(float(np.spacing(coordinate))))
    extent0 = upper[0] - lower[0]
    extent1 = upper[1] - lower[1]
    diameter = math.hypot(extent0, extent1)
    padding = np.nextafter(
        FIELD_LOCATION_ULPS * max(node_spacing, FIELD_FLOAT_EPS * diameter),
        np.inf,
    )
    for axis in range(2):
        lower[axis] = np.nextafter(lower[axis] - padding, -np.inf)
        upper[axis] = np.nextafter(upper[axis] + padding, np.inf)
    return lower, upper


@njit(cache=True, fastmath=False, parallel=False, nogil=True)
def _local_boxes_overlap(
    first_lower: FloatArray,
    first_upper: FloatArray,
    second_lower: FloatArray,
    second_upper: FloatArray,
) -> bool:
    return not (
        first_upper[0] < second_lower[0]
        or first_upper[1] < second_lower[1]
        or second_upper[0] < first_lower[0]
        or second_upper[1] < first_lower[1]
    )


def _build_field_cell_index(layout: Layout) -> _FieldCellIndex | None:
    """Build one deterministic preorder BVH for P1/Q1 containment candidates."""

    if isinstance(layout, RegularLayout):
        return None
    cell_nodes = layout.nodes_m[layout.connectivity]
    raw_lower = np.min(cell_nodes, axis=1)
    raw_upper = np.max(cell_nodes, axis=1)
    node_spacing = np.max(np.abs(np.spacing(cell_nodes)), axis=(1, 2))
    extent = raw_upper - raw_lower
    diameter_bound = np.hypot(extent[:, 0], extent[:, 1])
    base_padding = np.nextafter(
        FIELD_LOCATION_ULPS * np.maximum(node_spacing, FIELD_FLOAT_EPS * diameter_bound),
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
        raise FieldLocationError("field cell index bounds are not finite")
    centroid = 0.5 * raw_lower + 0.5 * raw_upper
    cell_count = int(layout.connectivity.shape[0])
    node_count = _field_cell_index_node_count(cell_count)
    ordered_cell_id = np.empty(cell_count, dtype="<i8")
    node_lower = np.empty((node_count, 2), dtype="<f8")
    node_upper = np.empty((node_count, 2), dtype="<f8")
    node_begin = np.full(node_count, -1, dtype="<i8")
    node_end = np.full(node_count, -1, dtype="<i8")
    node_skip = np.empty(node_count, dtype="<i8")
    next_node = 0
    next_cell = 0
    del cell_nodes, raw_lower, raw_upper, node_spacing, extent, diameter_bound, base_padding

    def append_node(cell_ids: Int64Array) -> None:
        nonlocal next_cell, next_node
        node_id = next_node
        next_node += 1
        selected_lower = np.min(lower[cell_ids], axis=0)
        selected_upper = np.max(upper[cell_ids], axis=0)
        node_lower[node_id] = selected_lower
        node_upper[node_id] = selected_upper
        if cell_ids.size <= FIELD_CELL_BVH_LEAF_SIZE:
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
        raise FieldLocationError("field cell index construction is incomplete")
    arrays = (
        ordered_cell_id,
        node_lower,
        node_upper,
        node_begin,
        node_end,
        node_skip,
    )
    for array in arrays:
        array.setflags(write=False)
    build_transient_nbytes = _FIELD_CELL_INDEX_BUILD_WORK_BYTES_PER_CELL * cell_count
    return _FieldCellIndex(*arrays, build_transient_nbytes)


def _field_cell_index_node_count(cell_count: int) -> int:
    """Return the exact flat-tree size for deterministic half splits."""

    pending = [cell_count]
    result = 0
    while pending:
        size = pending.pop()
        result += 1
        if size > FIELD_CELL_BVH_LEAF_SIZE:
            lower = size // 2
            pending.extend((lower, size - lower))
    return result
