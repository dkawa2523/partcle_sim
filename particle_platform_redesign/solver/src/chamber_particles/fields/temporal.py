"""Fixed-topology snapshot brackets, coverage and linear time interpolation."""

from __future__ import annotations

import math

import numpy as np
from numba import njit

from ..case_format import FieldData
from .binding import FloatArray
from .conditioning import (
    FIELD_KERNEL_OK,
    FIELD_KERNEL_TIME_OUTSIDE,
    FieldLocationError,
    _field_two_term_sum,
)

FIELD_TIME_REVISION = "fixed_topology_linear_time_v3"


def _prepare_stage_times(
    time_s: FloatArray | None,
    count: int,
    required: bool,
) -> FloatArray | None:
    if not required:
        return None
    if time_s is None:
        raise ValueError("stage times are required for time-dependent fields")
    times = np.ascontiguousarray(np.asarray(time_s, dtype=np.float64))
    if times.shape != (count,):
        raise ValueError("stage times must have shape [N]")
    return times


def _validated_local_time_intervals(
    lower_s: FloatArray | None,
    upper_s: FloatArray | None,
    count: int,
) -> tuple[FloatArray | None, FloatArray | None]:
    if lower_s is None and upper_s is None:
        return None, None
    if lower_s is None or upper_s is None:
        raise ValueError("local field bounds require both time interval arrays")
    lower = np.ascontiguousarray(np.asarray(lower_s, dtype=np.float64))
    upper = np.ascontiguousarray(np.asarray(upper_s, dtype=np.float64))
    if lower.shape != (count,) or upper.shape != (count,):
        raise ValueError("time interval bounds must have matching shape [N]")
    if not bool(np.isfinite(lower).all() and np.isfinite(upper).all()):
        raise ValueError("time interval bounds must contain only finite values")
    if bool((lower > upper).any()):
        raise ValueError("time interval lower bounds exceed upper bounds")
    return lower, upper


@njit(cache=True, fastmath=False, parallel=False, nogil=True)
def _local_snapshot_range(
    snapshot_time_s: FloatArray,
    lower_time_s: float,
    upper_time_s: float,
    has_time_interval: bool,
) -> tuple[int, int, int]:
    if not snapshot_time_s.size:
        return FIELD_KERNEL_OK, 0, 1
    if not has_time_interval:
        return FIELD_KERNEL_OK, 0, snapshot_time_s.size
    if lower_time_s < snapshot_time_s[0] or upper_time_s > snapshot_time_s[-1]:
        return FIELD_KERNEL_TIME_OUTSIDE, 0, 0
    begin = int(np.searchsorted(snapshot_time_s, lower_time_s, side="right")) - 1
    begin = min(max(begin, 0), snapshot_time_s.size - 2)
    end = int(np.searchsorted(snapshot_time_s, upper_time_s, side="left")) + 1
    end = min(max(end, begin + 2), snapshot_time_s.size)
    return FIELD_KERNEL_OK, begin, end


def _certify_field_time_interval(
    field: FieldData,
    time_interval_s: tuple[float, float] | None,
) -> None:
    if field.time_s is None or time_interval_s is None:
        return
    start_s, end_s = time_interval_s
    if not math.isfinite(start_s) or not math.isfinite(end_s) or end_s < start_s:
        raise ValueError("required-field time interval must be finite and ordered")
    if start_s < float(field.time_s[0]) or end_s > float(field.time_s[-1]):
        raise FieldLocationError(
            f"required field {field.name!r} snapshot range does not cover the run interval"
        )


@njit(cache=True, fastmath=False, parallel=False, nogil=True)
def _field_time_bracket(snapshot_time_s: np.ndarray, query_time_s: float) -> tuple[int, int, float]:
    """Return one inclusive linear bracket or a fail-closed row status."""

    if (
        not np.isfinite(query_time_s)
        or query_time_s < snapshot_time_s[0]
        or query_time_s > snapshot_time_s[-1]
    ):
        return FIELD_KERNEL_TIME_OUTSIDE, 0, 0.0
    lower = 0
    upper = snapshot_time_s.size - 1
    while upper - lower > 1:
        middle = (lower + upper) // 2
        if snapshot_time_s[middle] <= query_time_s:
            lower = middle
        else:
            upper = middle
    width = snapshot_time_s[lower + 1] - snapshot_time_s[lower]
    if width <= 0.0:
        return FIELD_KERNEL_TIME_OUTSIDE, 0, 0.0
    if np.isfinite(width):
        weight = (query_time_s - snapshot_time_s[lower]) / width
    else:
        # Finite opposite-sign endpoints may have an unrepresentable difference.
        # Halving all terms preserves the affine ratio without overflow. This
        # branch cannot underflow its endpoint difference: the unscaled span
        # was larger than the greatest finite float64.
        left = snapshot_time_s[lower] * 0.5
        right = snapshot_time_s[lower + 1] * 0.5
        scaled_width = right - left
        if not np.isfinite(scaled_width) or scaled_width <= 0.0:
            return FIELD_KERNEL_TIME_OUTSIDE, 0, 0.0
        weight = (query_time_s * 0.5 - left) / scaled_width
    if not np.isfinite(weight) or weight < 0.0 or weight > 1.0:
        return FIELD_KERNEL_TIME_OUTSIDE, 0, 0.0
    return FIELD_KERNEL_OK, lower, weight


@njit(cache=True, fastmath=False, parallel=False, nogil=True)
def _field_linear_time_value(lower: float, upper: float, upper_weight: float) -> float:
    return _field_two_term_sum((1.0 - upper_weight) * lower, upper_weight * upper)
