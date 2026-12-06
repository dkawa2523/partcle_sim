"""Scale-aware exact first-hit localization for line and parabolic paths."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
from numba import njit
from numpy.typing import NDArray

from .coordinates import radial_interval_from_xy_box, xyz_to_rz_into
from .cpu import next_float64
from .geometry.aabb_index import _aabb_candidate_count_kernel, _aabb_candidate_fill_batch_kernel
from .geometry.domain import PreparedGeometry
from .geometry.revolved import (
    REVOLVED_WORK_SHAPE,
    first_cubic_facet_parameter,
    normal_rate_bounds,
    prepare_curved_revolved_paths_into,
    prepare_exact_revolved_paths_into,
    revolved_facet_interval_bounds,
    revolved_facet_interval_misses_surface,
    revolved_normal_into,
)
from .geometry.runtime import (
    PointClassification,
    classify_point,
    count_aabb_candidates,
    points_inside_volume,
)
from .integrators import curved_chord_deviation_component

type FloatArray = NDArray[np.float64]
type Int64Array = NDArray[np.int64]
type Int32Array = NDArray[np.int32]
type UInt8Array = NDArray[np.uint8]

EVENT_ALGORITHM_REVISION = "line_quadratic_curved_revolved_first_hit_v25"
_FLOAT64_EPS = np.finfo(np.float64).eps
_MAX_FLOAT64_INTEGER = int(np.finfo(np.float64).max)
_MAX_INT64 = int(np.iinfo(np.int64).max)

EXACT_PATH_LINEAR = np.uint8(1)
EXACT_PATH_QUADRATIC = np.uint8(2)

EXACT_STATUS_CLEAR = np.uint8(1)
EXACT_STATUS_WALL = np.uint8(2)
EXACT_STATUS_AXIS = np.uint8(3)
EXACT_STATUS_FAILURE = np.uint8(4)

EXACT_FAILURE_NONE = np.uint8(0)
EXACT_FAILURE_INDETERMINATE_EVENT = np.uint8(1)

EXACT_DEPARTURE_NONE = np.int64(-1)
EXACT_DEPARTURE_CONTACT_SET = np.int64(-2)

CURVED_STATUS_CLEAR = np.uint8(1)
CURVED_STATUS_SPLIT = np.uint8(2)
CURVED_STATUS_WALL = np.uint8(3)
CURVED_STATUS_AXIS = np.uint8(4)
CURVED_STATUS_FAILURE = np.uint8(5)

CURVED_FAILURE_NONE = np.uint8(0)
CURVED_FAILURE_INDETERMINATE_EVENT = np.uint8(1)

EVENT_QUERY_OK = np.uint8(0)
EVENT_QUERY_ROW_CAPACITY = np.uint8(1)
EVENT_QUERY_CANDIDATE_CAPACITY = np.uint8(2)
EVENT_QUERY_INVALID_RANGE = np.uint8(3)
EVENT_QUERY_STALE_COUNTS = np.uint8(4)
EVENT_QUERY_INCOMPLETE_CANDIDATES = np.uint8(5)

CURVED_EVENT_ARENA_ROW_BYTES = 100
CURVED_EVENT_ARENA_CANDIDATE_BYTES = 24
CURVED_EVENT_ARENA_MIXED_ROW_BYTES = 84
CURVED_EVENT_ARENA_MIXED_CANDIDATE_BYTES = 8
CURVED_EVENT_ARENA_FIXED_BYTES = 16
EXACT_EVENT_ARENA_ROW_BYTES = 124
EXACT_EVENT_ARENA_CANDIDATE_BYTES = 32
EXACT_EVENT_ARENA_MIXED_ROW_BYTES = 84
EXACT_EVENT_ARENA_FIXED_BYTES = 24

SURFACE_STATE_PENDING = np.uint8(0)
SURFACE_STATE_RESOLVED = np.uint8(1)
SURFACE_STATE_DEPARTURE = np.uint8(2)

SURFACE_ACTION_RESOLVED = np.uint8(1)
SURFACE_ACTION_CURVED_DEPARTURE = np.uint8(2)
SURFACE_ACTION_EXACT_DEPARTURE = np.uint8(3)
SURFACE_ACTION_RESPONSE_VELOCITY = np.uint8(4)
SURFACE_ACTION_RESPONSE_ACCELERATION = np.uint8(5)

SURFACE_STATUS_OK = np.uint8(0)
SURFACE_STATUS_INDETERMINATE_DIRECTION = np.uint8(1)
SURFACE_STATUS_INVALID_BUDGET = np.uint8(2)

_SURFACE_DIRECTION_INDETERMINATE = np.uint8(0)
_SURFACE_DIRECTION_VELOCITY_INWARD = np.uint8(1)
_SURFACE_DIRECTION_VELOCITY_OUTWARD = np.uint8(2)
_SURFACE_DIRECTION_ACCELERATION_INWARD = np.uint8(3)
_SURFACE_DIRECTION_ACCELERATION_OUTWARD = np.uint8(4)


class EventLocationError(RuntimeError):
    """A boundary event cannot be certified at float64 precision."""


class ExactCandidateCapacityError(EventLocationError):
    """Exact-event broad candidates exceed caller-owned memory capacity."""

    def __init__(
        self,
        required_count: int,
        capacity: int,
        oversized_row: int | None,
    ) -> None:
        self.required_count = required_count
        self.capacity = capacity
        self.oversized_row = oversized_row
        row_detail = ""
        if oversized_row is not None:
            row_detail = f"; row {oversized_row} alone exceeds capacity"
        super().__init__(
            f"exact-event candidates require {required_count} facet IDs, "
            f"capacity is {capacity}{row_detail}"
        )


class CurvedCandidateCapacityError(EventLocationError):
    """Curved-event broad candidates exceed caller-owned memory capacity."""

    def __init__(
        self,
        required_count: int,
        capacity: int,
        oversized_row: int | None,
    ) -> None:
        self.required_count = required_count
        self.capacity = capacity
        self.oversized_row = oversized_row
        row_detail = ""
        if oversized_row is not None:
            row_detail = f"; row {oversized_row} alone exceeds capacity"
        super().__init__(
            f"curved-event candidates require {required_count} facet IDs, "
            f"capacity is {capacity}{row_detail}"
        )


@dataclass(frozen=True, slots=True)
class EventBudget:
    """Resolved physical position and time budgets for one facet."""

    position_m: float
    time_s: float


@dataclass(frozen=True, slots=True)
class BoundaryHit:
    """The earliest geometric hit, before any boundary law is selected."""

    time_s: float
    position_m: FloatArray
    facet_id: int
    candidate_facet_ids: tuple[int, ...]
    normal: FloatArray
    position_budget_m: float
    time_budget_s: float
    localization_residual_m: float


@dataclass(frozen=True, slots=True)
class ExactEventBatch:
    """Columnar first-event result for independent exact-path rows."""

    status: UInt8Array
    failure_reason: UInt8Array
    time_s: FloatArray
    position_m: FloatArray
    primary_facet_id: Int64Array
    normal: FloatArray
    position_budget_m: FloatArray
    time_budget_s: FloatArray
    localization_residual_m: FloatArray
    candidate_offsets: Int64Array
    candidate_facet_ids: Int64Array


@dataclass(frozen=True, slots=True)
class CurvedEventBatch:
    """Columnar first-event result for independent curved-path rows."""

    status: UInt8Array
    failure_reason: UInt8Array
    start_contact_departure_certified: NDArray[np.bool_]
    time_s: FloatArray
    position_m: FloatArray
    primary_facet_id: Int64Array
    normal: FloatArray
    position_budget_m: FloatArray
    time_budget_s: FloatArray
    localization_residual_m: FloatArray
    candidate_offsets: Int64Array
    candidate_facet_ids: Int64Array


@dataclass(frozen=True, slots=True)
class SurfaceReleaseBatch:
    """Compiled initial-contact decisions aligned with release rows."""

    action: UInt8Array
    status: UInt8Array
    departure_facet_id: Int64Array
    position_budget_m: FloatArray
    time_budget_s: FloatArray


class _PreparedExactPathBatch(NamedTuple):
    """Numeric exact-path columns shared by sizing and localization."""

    path_kind: UInt8Array
    start_position_m: FloatArray
    velocity_m_s: FloatArray
    start_time_s: FloatArray
    target_time_s: FloatArray
    departing_facet_id: Int64Array
    query_lower_m: FloatArray
    query_upper_m: FloatArray
    linear_displacement_m: FloatArray
    quadratic_displacement_m: FloatArray
    path_position_bound_m: FloatArray
    speed_m_s: FloatArray
    parameter_speed_m: FloatArray
    ready: NDArray[np.bool_]
    failure_reason: UInt8Array


class PreparedExactEventBatch(NamedTuple):
    """One exact-path preparation shared by counting and bounded localization.

    State arrays and geometry masks are borrowed and must remain unchanged
    until all row prefixes have been consumed. Query bounds include the
    resolved contact radius; prefix projection allocates no array payload.
    """

    path: _PreparedExactPathBatch
    contact_radius_m: FloatArray
    geometry_rtol: float
    roundoff_ulps: int
    finite_contact_enabled: NDArray[np.bool_]
    separate_finite_mask: bool
    broad_counts: Int64Array


class _PreparedCurvedPathBatch(NamedTuple):
    """Numeric curved-path columns shared by sizing and localization."""

    start_position_m: FloatArray
    start_velocity_m_s: FloatArray
    end_position_m: FloatArray
    end_velocity_m_s: FloatArray
    position_lower_m: FloatArray
    position_upper_m: FloatArray
    velocity_lower_m_s: FloatArray
    velocity_upper_m_s: FloatArray
    start_time_s: FloatArray
    target_time_s: FloatArray
    root_interval_s: FloatArray
    certify_start_contact_departure: NDArray[np.bool_]
    chord_deviation_m: FloatArray
    chord_deviation_valid: NDArray[np.bool_]
    query_lower_m: FloatArray
    query_upper_m: FloatArray
    speed_upper_m_s: FloatArray
    ready: NDArray[np.bool_]
    failure_reason: UInt8Array


class PreparedCurvedEventBatch(NamedTuple):
    """One immutable numeric projection shared by counting and bounded locate.

    Input state/control arrays and geometry masks are borrowed. Their owner must
    retain them unchanged until every row prefix has been localized. Query
    bounds already include the resolved particle contact radius.
    """

    path: _PreparedCurvedPathBatch
    contact_radius_m: FloatArray
    geometry_rtol: float
    roundoff_ulps: int
    certify_monotone_approach: bool
    position_control_rows: NDArray[np.bool_]
    position_control_origin_m: FloatArray
    relative_position_control_lower_m: FloatArray
    relative_position_control_upper_m: FloatArray
    finite_contact_enabled: NDArray[np.bool_]
    separate_finite_mask: bool
    broad_counts: Int64Array
    volume_inside: NDArray[np.bool_]


class EventGeometry(NamedTuple):
    """Borrow the immutable geometry facts needed by either first-hit locator."""

    axisymmetric: bool
    bbox_diagonal_m: float
    facet_start_m: FloatArray
    facet_end_m: FloatArray
    facet_normal: FloatArray
    facet_length_m: FloatArray
    facet_node_ids: Int64Array
    facet_contact_enabled: NDArray[np.bool_]
    bvh_facet_id: Int64Array
    bvh_lower_m: FloatArray
    bvh_upper_m: FloatArray
    bvh_begin: Int64Array
    bvh_end: Int64Array
    bvh_skip: Int64Array


class _EventColumns(NamedTuple):
    """One row-aligned locator verdict, excluding its CSR storage."""

    status: UInt8Array
    failure_reason: UInt8Array
    start_contact_departure_certified: NDArray[np.bool_]
    time_s: FloatArray
    position_m: FloatArray
    primary_facet_id: Int64Array
    normal: FloatArray
    position_budget_m: FloatArray
    time_budget_s: FloatArray
    localization_residual_m: FloatArray


class EventArena(NamedTuple):
    """Exclusive fixed-capacity result and candidate scratch for one consumer.

    Results borrow this arena until its next successful query. Capacity failures
    leave every array unchanged; other failures invalidate the attempted query.
    The optional point bank preserves the first pass during finite arbitration.
    """

    result: _EventColumns
    broad_offsets: Int64Array
    broad_candidate_ids: Int64Array
    selected_candidate_ids: Int64Array
    candidate_offsets: Int64Array
    candidate_facet_ids: Int64Array
    candidate_count: Int64Array
    fill_valid: NDArray[np.bool_]
    point_result: _EventColumns
    point_candidate_count: Int64Array
    point_selected_candidate_ids: Int64Array
    use_point_candidates: NDArray[np.bool_]
    exact_first_position_budget_m: FloatArray
    exact_first_time_budget_s: FloatArray
    exact_point_offsets: Int64Array
    revolved_work: FloatArray


def prepare_event_geometry(geometry: PreparedGeometry) -> EventGeometry:
    return EventGeometry(
        geometry.coordinate_system == "axisymmetric_rz",
        geometry.bbox_diagonal_m,
        geometry.facet_start_m,
        geometry.facet_end_m,
        geometry.facet_normal,
        geometry.facet_length_m,
        geometry.facet_node_ids,
        geometry.facet_contact_enabled,
        geometry.bvh_facet_id,
        geometry.bvh_lower_m,
        geometry.bvh_upper_m,
        geometry.bvh_begin,
        geometry.bvh_end,
        geometry.bvh_skip,
    )


def _allocate_event_columns(capacity: int, state_dimension: int = 2) -> _EventColumns:
    return _EventColumns(
        np.empty(capacity, dtype=np.uint8),
        np.empty(capacity, dtype=np.uint8),
        np.empty(capacity, dtype=np.bool_),
        np.empty(capacity, dtype=np.float64),
        np.empty((capacity, state_dimension), dtype=np.float64),
        np.empty(capacity, dtype=np.int64),
        np.empty((capacity, state_dimension), dtype=np.float64),
        np.empty(capacity, dtype=np.float64),
        np.empty(capacity, dtype=np.float64),
        np.empty(capacity, dtype=np.float64),
    )


def allocate_event_arena(
    row_capacity: int,
    candidate_capacity: int,
    *,
    exact_enabled: bool = False,
    separate_finite_mask: bool = False,
    state_dimension: int = 2,
) -> EventArena:
    """Allocate once; even a disabled arena retains only its two offset origins."""

    if isinstance(row_capacity, bool) or not isinstance(row_capacity, int) or row_capacity < 0:
        raise ValueError("event row capacity must be a nonnegative integer")
    _validate_exact_candidate_capacity(candidate_capacity)
    if not isinstance(exact_enabled, (bool, np.bool_)):
        raise ValueError("exact_enabled must be boolean")
    if not isinstance(separate_finite_mask, (bool, np.bool_)):
        raise ValueError("separate_finite_mask must be boolean")
    if state_dimension not in (2, 3):
        raise ValueError("event state dimension must be 2 or 3")
    point_rows = row_capacity if separate_finite_mask else 0
    point_candidates = candidate_capacity if exact_enabled or separate_finite_mask else 0
    exact_rows = row_capacity if exact_enabled else 0
    return EventArena(
        _allocate_event_columns(row_capacity, state_dimension),
        np.empty(row_capacity + 1, dtype=np.int64),
        np.empty(candidate_capacity, dtype=np.int64),
        np.empty(candidate_capacity, dtype=np.int64),
        np.empty(row_capacity + 1, dtype=np.int64),
        np.empty(candidate_capacity, dtype=np.int64),
        np.empty(row_capacity, dtype=np.int64),
        np.empty(row_capacity, dtype=np.bool_),
        _allocate_event_columns(point_rows, state_dimension),
        np.empty(point_rows, dtype=np.int64),
        np.empty(point_candidates, dtype=np.int64),
        np.empty(point_rows, dtype=np.bool_),
        np.empty(exact_rows, dtype=np.float64),
        np.empty(exact_rows, dtype=np.float64),
        np.empty(exact_rows + 1 if exact_rows else 0, dtype=np.int64),
        np.empty(
            REVOLVED_WORK_SHAPE
            if state_dimension == 3 and row_capacity and candidate_capacity
            else (0, 0, 0, 0),
            dtype=np.float64,
        ),
    )


def resolve_event_budget(
    *,
    facet_length_m: float,
    geometry_bbox_diagonal_m: float,
    position_m: FloatArray,
    speed_m_s: float,
    interval_s: float,
    time_s: float,
    geometry_rtol: float,
    roundoff_ulps: int,
) -> EventBudget:
    """Resolve the single documented scale-aware event tolerance."""

    position, roundoff_factor = _validate_event_budget_inputs(
        facet_length_m=facet_length_m,
        geometry_bbox_diagonal_m=geometry_bbox_diagonal_m,
        position_m=position_m,
        speed_m_s=speed_m_s,
        interval_s=interval_s,
        time_s=time_s,
        geometry_rtol=geometry_rtol,
        roundoff_ulps=roundoff_ulps,
    )

    position_norm = math.hypot(*(float(component) for component in position))
    roundoff_position = roundoff_factor * max(
        geometry_bbox_diagonal_m, position_norm, facet_length_m
    )
    position_ulp_floor = float(roundoff_ulps) * max(
        max(math.ulp(float(component)) for component in position),
        math.ulp(geometry_bbox_diagonal_m),
        math.ulp(facet_length_m),
    )
    position_budget = math.nextafter(
        geometry_rtol * facet_length_m + max(roundoff_position, position_ulp_floor),
        math.inf,
    )
    effective_speed = max(speed_m_s, facet_length_m / interval_s)
    time_ulp_floor = float(roundoff_ulps) * max(
        math.ulp(time_s),
        math.ulp(interval_s),
    )
    time_budget = max(
        position_budget / effective_speed,
        roundoff_factor * max(abs(time_s), interval_s),
        time_ulp_floor,
    )
    if (
        not math.isfinite(position_budget)
        or not math.isfinite(time_budget)
        or position_budget <= 0.0
        or time_budget <= 0.0
    ):
        raise EventLocationError("resolved event budget is not finite and positive")
    return EventBudget(position_budget, time_budget)


def _validate_event_budget_inputs(
    *,
    facet_length_m: float,
    geometry_bbox_diagonal_m: float,
    position_m: FloatArray,
    speed_m_s: float,
    interval_s: float,
    time_s: float,
    geometry_rtol: float,
    roundoff_ulps: int,
) -> tuple[FloatArray, float]:
    """Validate event-budget primitives and return the float64 roundoff factor."""

    position = _finite_point(position_m, "position_m")
    scalar_values = (
        facet_length_m,
        geometry_bbox_diagonal_m,
        speed_m_s,
        interval_s,
        time_s,
        geometry_rtol,
    )
    if not all(math.isfinite(value) for value in scalar_values):
        raise ValueError("event-budget inputs must be finite")
    if facet_length_m <= 0.0 or geometry_bbox_diagonal_m <= 0.0 or interval_s <= 0.0:
        raise ValueError("event-budget length scales and interval_s must be positive")
    if speed_m_s < 0.0 or geometry_rtol <= 0.0 or geometry_rtol >= 1.0:
        raise ValueError("event-budget speed and relative tolerance are invalid")
    if isinstance(roundoff_ulps, bool) or not isinstance(roundoff_ulps, int):
        raise ValueError("roundoff_ulps must be an integer")
    if roundoff_ulps <= 0:
        raise ValueError("roundoff_ulps must be positive")
    if roundoff_ulps > _MAX_FLOAT64_INTEGER:
        raise ValueError("roundoff_ulps is too large for float64")
    return position, float(roundoff_ulps) * _FLOAT64_EPS


def _contact_radii(value: FloatArray, row_count: int) -> FloatArray:
    radii = np.asarray(value, dtype=np.float64)
    if radii.shape != (row_count,):
        raise ValueError("contact_radius_m must align with event rows")
    if not bool(np.isfinite(radii).all()) or bool((radii < 0.0).any()):
        raise ValueError("contact_radius_m must be finite and nonnegative")
    return radii


def _finite_contact_mask(
    geometry: PreparedGeometry,
    value: NDArray[np.bool_] | None,
) -> tuple[NDArray[np.bool_], bool]:
    """Resolve the material-capsule subset of the point-event facet mask."""

    if value is None:
        return geometry.facet_contact_enabled, False
    mask = np.asarray(value)
    if mask.dtype != np.dtype(np.bool_) or mask.shape != (geometry.facet_count,):
        raise ValueError("finite_contact_enabled must be a boolean array with shape [facet]")
    if bool((mask & ~geometry.facet_contact_enabled).any()):
        raise ValueError("finite contact facets must be a subset of point-event facets")
    return mask, not bool(np.array_equal(mask, geometry.facet_contact_enabled))


def _contact_query_bounds(
    lower_m: FloatArray,
    upper_m: FloatArray,
    contact_radius_m: FloatArray,
) -> tuple[FloatArray, FloatArray]:
    if not bool((contact_radius_m > 0.0).any()):
        return lower_m, upper_m
    with np.errstate(over="ignore", invalid="ignore"):
        lower = lower_m - contact_radius_m[:, None]
        upper = upper_m + contact_radius_m[:, None]
    if not bool(np.isfinite(lower).all() and np.isfinite(upper).all()):
        raise EventLocationError("contact-radius event AABB exceeds finite float64 range")
    return lower, upper


def _surface_motion_dimension(
    geometry: PreparedGeometry,
    positions: FloatArray,
    contact_radii: FloatArray,
) -> int:
    dimension = positions.shape[1] if positions.ndim == 2 else 0
    if dimension not in (2, 3):
        raise ValueError("surface-release motion dimension must be 2 or 3")
    if dimension == 3 and (
        geometry.coordinate_system != "axisymmetric_rz" or bool((contact_radii != 0.0).any())
    ):
        raise ValueError("XYZ surface release requires revolved RZ point contact")
    return dimension


def classify_surface_release_batch(
    geometry: PreparedGeometry,
    release_state: UInt8Array,
    source_facet_id: Int64Array,
    position_m: FloatArray,
    velocity_m_s: FloatArray,
    contact_radius_m: FloatArray,
    acceleration_m_s2: FloatArray | None,
    start_time_s: FloatArray,
    *,
    interval_s: float,
    curved_event_path: bool,
    geometry_rtol: float,
    roundoff_ulps: int,
) -> SurfaceReleaseBatch:
    """Classify independent initial wall contacts without scalar retries."""

    states = np.asarray(release_state, dtype=np.uint8)
    facets = np.asarray(source_facet_id, dtype=np.int64)
    positions = np.asarray(position_m, dtype=np.float64)
    velocities = np.asarray(velocity_m_s, dtype=np.float64)
    contact_radii = np.asarray(contact_radius_m, dtype=np.float64)
    times = np.asarray(start_time_s, dtype=np.float64)
    row_count = states.size
    dimension = _surface_motion_dimension(geometry, positions, contact_radii)
    actual_shapes = (
        states.shape,
        facets.shape,
        positions.shape,
        velocities.shape,
        contact_radii.shape,
        times.shape,
    )
    expected_shapes = (
        (row_count,),
        (row_count,),
        (row_count, dimension),
        (row_count, dimension),
        (row_count,),
        (row_count,),
    )
    if actual_shapes != expected_shapes:
        raise ValueError("surface-release columns must align by row")
    if bool(
        (
            (states != SURFACE_STATE_PENDING)
            & (states != SURFACE_STATE_RESOLVED)
            & (states != SURFACE_STATE_DEPARTURE)
        ).any()
    ):
        raise ValueError("surface-release state contains an unknown code")
    if bool(((facets < -1) | (facets >= geometry.facet_count)).any()):
        raise ValueError("surface source facet ID is outside the prepared geometry")
    if not bool(np.isfinite(positions).all() and np.isfinite(velocities).all()):
        raise ValueError("surface-release position and velocity must be finite")
    if not bool(np.isfinite(contact_radii).all()) or bool((contact_radii < 0.0).any()):
        raise ValueError("surface-release contact radius must be finite and nonnegative")
    if not bool(np.isfinite(times).all()) or not math.isfinite(interval_s) or interval_s <= 0.0:
        raise ValueError("surface-release times must be finite with a positive interval")
    _validate_exact_tolerances(geometry, geometry_rtol, roundoff_ulps)
    if acceleration_m_s2 is None:
        acceleration = np.empty((0, dimension), dtype=np.float64)
        has_acceleration = False
    else:
        acceleration = np.asarray(acceleration_m_s2, dtype=np.float64)
        if acceleration.shape != (row_count, dimension) or not bool(
            np.isfinite(acceleration).all()
        ):
            raise ValueError("surface-release acceleration must be finite and row-aligned")
        has_acceleration = True

    action = np.full(row_count, SURFACE_ACTION_RESOLVED, dtype=np.uint8)
    status = np.full(row_count, SURFACE_STATUS_OK, dtype=np.uint8)
    departure = np.full(row_count, -1, dtype=np.int64)
    position_budget = np.zeros(row_count, dtype=np.float64)
    time_budget = np.zeros(row_count, dtype=np.float64)
    _classify_surface_release_kernel(
        states,
        facets,
        positions,
        velocities,
        contact_radii,
        acceleration,
        has_acceleration,
        times,
        interval_s,
        curved_event_path,
        geometry.bbox_diagonal_m,
        geometry.facet_normal,
        geometry.facet_contact_enabled,
        geometry.facet_length_m,
        geometry_rtol,
        roundoff_ulps,
        action,
        status,
        departure,
        position_budget,
        time_budget,
    )
    return SurfaceReleaseBatch(
        action,
        status,
        departure,
        position_budget,
        time_budget,
    )


def prepare_exact_event_batch(
    geometry: PreparedGeometry,
    path_kind: UInt8Array,
    start_position_m: FloatArray,
    velocity_m_s: FloatArray,
    acceleration_m_s2: FloatArray,
    *,
    start_time_s: FloatArray,
    target_time_s: FloatArray,
    contact_radius_m: FloatArray,
    geometry_rtol: float,
    roundoff_ulps: int,
    certified_departing_facet_id: Int64Array | None = None,
    finite_contact_enabled: NDArray[np.bool_] | None = None,
) -> PreparedExactEventBatch:
    """Prepare one exact query without allocating broad candidate IDs.

    The sizing count is not an additional scientific candidate query. Input
    state and geometry masks must remain unchanged until all prefixes have
    been localized; no path metrics or tolerance resolution is repeated.
    """

    radii = _contact_radii(contact_radius_m, np.asarray(start_time_s).size)
    finite_mask, separate_finite_mask = _finite_contact_mask(geometry, finite_contact_enabled)
    prepared = _prepare_exact_path_batch(
        geometry,
        path_kind,
        start_position_m,
        velocity_m_s,
        acceleration_m_s2,
        start_time_s,
        target_time_s,
        geometry_rtol,
        roundoff_ulps,
        certified_departing_facet_id,
        radii,
    )
    query_lower, query_upper = _contact_query_bounds(
        prepared.query_lower_m, prepared.query_upper_m, radii
    )
    prepared = prepared._replace(query_lower_m=query_lower, query_upper_m=query_upper)
    broad_counts = count_aabb_candidates(geometry, query_lower, query_upper)
    return PreparedExactEventBatch(
        prepared,
        radii,
        float(geometry_rtol),
        int(roundoff_ulps),
        finite_mask,
        separate_finite_mask,
        broad_counts,
    )


@njit(cache=True, fastmath=False, parallel=False, nogil=True)
def project_exact_event_batch(
    batch: PreparedExactEventBatch, row_start: int, row_stop: int
) -> PreparedExactEventBatch:
    """Borrow a contiguous row prefix of the immutable exact query facts."""

    path = batch.path
    if row_start < 0 or row_stop < row_start or row_stop > path.start_time_s.size:
        raise ValueError("exact event row bounds exceed the prepared batch")
    rows = slice(row_start, row_stop)
    projected_path = _PreparedExactPathBatch(
        path.path_kind[rows],
        path.start_position_m[rows],
        path.velocity_m_s[rows],
        path.start_time_s[rows],
        path.target_time_s[rows],
        path.departing_facet_id[rows],
        path.query_lower_m[rows],
        path.query_upper_m[rows],
        path.linear_displacement_m[rows],
        path.quadratic_displacement_m[rows],
        path.path_position_bound_m[rows],
        path.speed_m_s[rows],
        path.parameter_speed_m[rows],
        path.ready[rows],
        path.failure_reason[rows],
    )
    return PreparedExactEventBatch(
        projected_path,
        batch.contact_radius_m[rows],
        batch.geometry_rtol,
        batch.roundoff_ulps,
        batch.finite_contact_enabled,
        batch.separate_finite_mask,
        batch.broad_counts[rows],
    )


def locate_exact_first_event_batch(
    geometry: PreparedGeometry,
    batch: PreparedExactEventBatch,
    *,
    candidate_capacity: int,
    row_start: int = 0,
    row_stop: int | None = None,
) -> ExactEventBatch:
    """Allocate a convenience result through the sole native exact into body."""

    _validate_exact_candidate_capacity(candidate_capacity)
    stop = batch.path.start_time_s.size if row_stop is None else row_stop
    if (
        not isinstance(row_start, int)
        or isinstance(row_start, bool)
        or not isinstance(stop, int)
        or isinstance(stop, bool)
    ):
        raise ValueError("exact event row bounds must be integers")
    projected = project_exact_event_batch(batch, row_start, stop)
    broad_count = _require_exact_candidate_capacity(projected.broad_counts, candidate_capacity)
    arena = allocate_event_arena(
        stop - row_start,
        broad_count,
        exact_enabled=True,
        separate_finite_mask=batch.separate_finite_mask,
        state_dimension=batch.path.start_position_m.shape[1],
    )
    status, rows, candidates, _ = locate_exact_first_event_into(
        prepare_event_geometry(geometry), batch, arena, row_start, stop
    )
    if status != EVENT_QUERY_OK:
        raise EventLocationError(f"compiled exact-event query failed with status {status}")
    return exact_event_result_view(arena, rows, candidates)


def exact_event_result_view(
    arena: EventArena, row_count: int, candidate_count: int
) -> ExactEventBatch:
    """Borrow one complete exact result until the exclusive arena is reused."""

    if not 0 <= row_count <= arena.result.status.size:
        raise ValueError("exact event result row count exceeds its arena")
    if not 0 <= candidate_count <= arena.candidate_facet_ids.size:
        raise ValueError("exact event result candidate count exceeds its arena")
    columns = _event_columns_view(arena.result, row_count)
    return ExactEventBatch(
        columns.status,
        columns.failure_reason,
        columns.time_s,
        columns.position_m,
        columns.primary_facet_id,
        columns.normal,
        columns.position_budget_m,
        columns.time_budget_s,
        columns.localization_residual_m,
        arena.candidate_offsets[: row_count + 1],
        arena.candidate_facet_ids[:candidate_count],
    )


@njit(cache=True, fastmath=False, parallel=False, nogil=True)
def _event_motion_arena_is_valid(arena: EventArena, dimension: int, broad_count: int) -> bool:
    if arena.result.position_m.shape[1] != dimension or arena.result.normal.shape[1] != dimension:
        return False
    if dimension == 3 and broad_count and arena.revolved_work.shape != REVOLVED_WORK_SHAPE:
        return False
    return True


@njit(cache=True, fastmath=False, parallel=False, nogil=True)
def _exact_event_arena_requirements(
    batch: PreparedExactEventBatch, arena: EventArena, start: int, stop: int
) -> tuple[np.uint8, int]:
    query_status, broad_count = _event_arena_requirements(
        batch.broad_counts, arena, start, stop, batch.separate_finite_mask
    )
    if query_status != EVENT_QUERY_OK:
        return query_status, broad_count
    if not _event_motion_arena_is_valid(arena, batch.path.start_position_m.shape[1], broad_count):
        return EVENT_QUERY_ROW_CAPACITY, broad_count
    rows = stop - start
    if rows and (
        arena.exact_first_position_budget_m.size < rows
        or arena.exact_first_time_budget_s.size < rows
        or arena.exact_point_offsets.size < rows + 1
    ):
        return EVENT_QUERY_ROW_CAPACITY, broad_count
    if broad_count > arena.point_selected_candidate_ids.size:
        return EVENT_QUERY_CANDIDATE_CAPACITY, broad_count
    return EVENT_QUERY_OK, broad_count


@njit(cache=True, fastmath=False, parallel=False, nogil=True)
def _fill_exact_point_candidates_into(
    geometry: EventGeometry, batch: PreparedExactEventBatch, arena: EventArena
) -> bool:
    """Keep the point contact CSR alive while the finite pass replaces verdicts."""

    prepared = batch.path
    row_count = prepared.path_kind.size
    point_offsets = arena.exact_point_offsets[: row_count + 1]
    complete, point_count = _event_candidate_offsets_into(
        row_count,
        arena.candidate_count,
        arena.broad_offsets,
        point_offsets,
        arena.point_selected_candidate_ids.size,
    )
    if not complete:
        return False
    point_candidates = arena.point_selected_candidate_ids[:point_count]
    for offset in range(point_count):
        point_candidates[offset] = -1
    kinds = prepared.path_kind
    position = prepared.start_position_m
    start_time, target_time = prepared.start_time_s, prepared.target_time_s
    departing = prepared.departing_facet_id
    linear_displacement = prepared.linear_displacement_m
    quadratic_displacement = prepared.quadratic_displacement_m
    path_position_bound = prepared.path_position_bound_m
    speed, parameter_speed = prepared.speed_m_s, prepared.parameter_speed_m
    broad_offsets = arena.broad_offsets[: row_count + 1]
    broad_candidate_ids = arena.broad_candidate_ids
    geometry_rtol, roundoff_ulps = batch.geometry_rtol, batch.roundoff_ulps
    result = _event_columns_view(arena.result, row_count)
    status, event_time, hit_position = result.status, result.time_s, result.position_m
    first_position_budget = arena.exact_first_position_budget_m
    first_time_budget = arena.exact_first_time_budget_s
    _fill_exact_event_candidates_kernel(
        kinds,
        position,
        start_time,
        target_time,
        departing,
        linear_displacement,
        quadratic_displacement,
        path_position_bound,
        speed,
        parameter_speed,
        broad_offsets,
        broad_candidate_ids,
        geometry.bbox_diagonal_m,
        geometry.facet_start_m,
        geometry.facet_end_m,
        geometry.facet_length_m,
        geometry.facet_contact_enabled,
        geometry_rtol,
        roundoff_ulps,
        status,
        event_time,
        hit_position,
        first_position_budget,
        first_time_budget,
        point_offsets,
        point_candidates,
    )
    for offset in range(point_count):
        if point_candidates[offset] < 0:
            return False
    return True


@njit(cache=True, fastmath=False, parallel=False, nogil=True)
def _pack_exact_arena_candidates_into(
    arena: EventArena, radii: FloatArray, separate_finite_mask: bool
) -> tuple[bool, int]:
    row_count = radii.size
    candidate_offsets = arena.candidate_offsets[: row_count + 1]
    complete, count = _event_candidate_offsets_into(
        row_count,
        arena.candidate_count,
        arena.broad_offsets,
        candidate_offsets,
        arena.candidate_facet_ids.size,
    )
    if not complete:
        return False, 0
    candidates = arena.candidate_facet_ids[:count]
    for offset in range(count):
        candidates[offset] = -1
    point_offsets = arena.exact_point_offsets[: row_count + 1]
    point_candidates = arena.point_selected_candidate_ids[: point_offsets[row_count]]
    if separate_finite_mask:
        _merge_exact_topology_contact_candidates_kernel(
            radii,
            arena.use_point_candidates[:row_count],
            point_offsets,
            point_candidates,
            arena.broad_offsets[: row_count + 1],
            arena.selected_candidate_ids,
            candidate_offsets,
            candidates,
        )
    else:
        _merge_exact_contact_candidates_kernel(
            radii,
            point_offsets,
            point_candidates,
            arena.broad_offsets[: row_count + 1],
            arena.selected_candidate_ids,
            candidate_offsets,
            candidates,
        )
    for offset in range(count):
        if candidates[offset] < 0:
            return False, 0
    return True, count


@njit(cache=True, fastmath=False, parallel=False, nogil=True)
def locate_exact_first_event_into(
    geometry: EventGeometry,
    batch: PreparedExactEventBatch,
    arena: EventArena,
    row_start: int,
    row_stop: int,
) -> tuple[np.uint8, int, int, int]:
    """Localize a prepared exact prefix without allocating array payloads.

    Range and capacity failures leave the prior result and scratch unchanged.
    On EVENT_QUERY_OK, logical row/CSR views borrow the arena until reuse.
    An internal stale-count or incomplete-packing failure publishes no result.
    """

    query_status, broad_candidate_count = _exact_event_arena_requirements(
        batch, arena, row_start, row_stop
    )
    if query_status != EVENT_QUERY_OK:
        return query_status, 0, 0, broad_candidate_count
    row_count = row_stop - row_start
    if not row_count:
        arena.candidate_offsets[0] = 0
        return EVENT_QUERY_OK, 0, 0, 0
    projected = project_exact_event_batch(batch, row_start, row_stop)
    prepared = projected.path
    if not _fill_event_arena_broad_candidates_into(
        geometry,
        prepared.query_lower_m,
        prepared.query_upper_m,
        projected.broad_counts,
        arena,
    ):
        return EVENT_QUERY_STALE_COUNTS, 0, 0, broad_candidate_count
    _initialize_event_arena_result_into(prepared.failure_reason, EXACT_STATUS_CLEAR, arena)
    if prepared.start_position_m.shape[1] == 3:
        _locate_revolved_exact_rows_into(geometry, projected, arena)
        complete, candidate_count = _pack_revolved_candidates_into(arena, row_count)
        if not complete:
            return EVENT_QUERY_INCOMPLETE_CANDIDATES, 0, 0, broad_candidate_count
        return EVENT_QUERY_OK, row_count, candidate_count, broad_candidate_count
    for row in range(row_count):
        arena.exact_first_position_budget_m[row] = 0.0
        arena.exact_first_time_budget_s[row] = 0.0
    kinds = prepared.path_kind
    position = prepared.start_position_m
    velocity = prepared.velocity_m_s
    start_time, target_time = prepared.start_time_s, prepared.target_time_s
    departing = prepared.departing_facet_id
    linear_displacement = prepared.linear_displacement_m
    quadratic_displacement = prepared.quadratic_displacement_m
    path_position_bound = prepared.path_position_bound_m
    speed, parameter_speed = prepared.speed_m_s, prepared.parameter_speed_m
    ready = prepared.ready
    radii = projected.contact_radius_m
    geometry_rtol, roundoff_ulps = projected.geometry_rtol, projected.roundoff_ulps
    finite_mask, separate_finite_mask = (
        projected.finite_contact_enabled,
        projected.separate_finite_mask,
    )
    broad_offsets = arena.broad_offsets[: row_count + 1]
    broad_candidate_ids = arena.broad_candidate_ids
    selected_candidates = arena.selected_candidate_ids
    result = _event_columns_view(arena.result, row_count)
    status = result.status
    failure_reason = result.failure_reason
    event_time = result.time_s
    hit_position = result.position_m
    primary_facet = result.primary_facet_id
    normal = result.normal
    position_budget = result.position_budget_m
    time_budget = result.time_budget_s
    residual = result.localization_residual_m
    first_position_budget = arena.exact_first_position_budget_m
    first_time_budget = arena.exact_first_time_budget_s
    simultaneous_count = arena.candidate_count[:row_count]
    _locate_exact_events_kernel(
        geometry.axisymmetric,
        kinds,
        position,
        velocity,
        start_time,
        target_time,
        departing,
        linear_displacement,
        quadratic_displacement,
        path_position_bound,
        speed,
        parameter_speed,
        ready,
        broad_offsets,
        broad_candidate_ids,
        geometry.bbox_diagonal_m,
        geometry.facet_start_m,
        geometry.facet_end_m,
        geometry.facet_normal,
        geometry.facet_length_m,
        geometry.facet_node_ids,
        geometry.facet_contact_enabled,
        geometry_rtol,
        roundoff_ulps,
        status,
        failure_reason,
        event_time,
        hit_position,
        primary_facet,
        normal,
        position_budget,
        time_budget,
        residual,
        first_position_budget,
        first_time_budget,
        simultaneous_count,
    )
    if not _fill_exact_point_candidates_into(geometry, projected, arena):
        return EVENT_QUERY_INCOMPLETE_CANDIDATES, 0, 0, broad_candidate_count
    if separate_finite_mask:
        _retain_point_result_into(arena, row_count)
    _locate_finite_exact_events_kernel(
        geometry.axisymmetric,
        radii,
        kinds,
        position,
        velocity,
        start_time,
        target_time,
        departing,
        linear_displacement,
        quadratic_displacement,
        speed,
        ready,
        broad_offsets,
        broad_candidate_ids,
        selected_candidates,
        geometry.bbox_diagonal_m,
        geometry.facet_start_m,
        geometry.facet_end_m,
        geometry.facet_normal,
        geometry.facet_length_m,
        finite_mask,
        geometry_rtol,
        roundoff_ulps,
        status,
        failure_reason,
        event_time,
        hit_position,
        primary_facet,
        normal,
        position_budget,
        time_budget,
        residual,
        simultaneous_count,
    )
    if separate_finite_mask:
        point = _event_columns_view(arena.point_result, row_count)
        point_offsets = arena.exact_point_offsets[: row_count + 1]
        point_candidates = arena.point_selected_candidate_ids[: point_offsets[row_count]]
        use_point_candidates = arena.use_point_candidates[:row_count]
        _arbitrate_exact_topology_events_kernel(
            radii,
            finite_mask,
            point_offsets,
            point_candidates,
            point.status,
            point.failure_reason,
            point.time_s,
            point.position_m,
            point.primary_facet_id,
            point.normal,
            point.position_budget_m,
            point.time_budget_s,
            point.localization_residual_m,
            arena.point_candidate_count[:row_count],
            status,
            failure_reason,
            event_time,
            hit_position,
            primary_facet,
            normal,
            position_budget,
            time_budget,
            residual,
            simultaneous_count,
            use_point_candidates,
        )
    complete, candidate_count = _pack_exact_arena_candidates_into(
        arena, radii, separate_finite_mask
    )
    if not complete:
        return EVENT_QUERY_INCOMPLETE_CANDIDATES, 0, 0, broad_candidate_count
    return EVENT_QUERY_OK, row_count, candidate_count, broad_candidate_count


@njit(cache=True, fastmath=False, parallel=False, nogil=True)
def _revolved_facet_is_material(geometry: EventGeometry, facet: int) -> bool:
    return bool(geometry.facet_contact_enabled[facet]) and not (
        geometry.facet_start_m[facet, 0] == 0.0 and geometry.facet_end_m[facet, 0] == 0.0
    )


@njit(cache=True, fastmath=False, parallel=False, nogil=True)
def _pack_revolved_candidates_into(arena: EventArena, row_count: int) -> tuple[bool, int]:
    complete, count = _event_candidate_offsets_into(
        row_count,
        arena.candidate_count,
        arena.broad_offsets,
        arena.candidate_offsets,
        arena.candidate_facet_ids.size,
    )
    if not complete:
        return False, 0
    for row in range(row_count):
        write = arena.candidate_offsets[row]
        for offset in range(arena.broad_offsets[row], arena.broad_offsets[row + 1]):
            facet = arena.selected_candidate_ids[offset]
            if facet >= 0:
                if write >= arena.candidate_offsets[row + 1]:
                    return False, 0
                arena.candidate_facet_ids[write] = facet
                write += 1
        if write != arena.candidate_offsets[row + 1]:
            return False, 0
    return True, count


@njit(cache=True, fastmath=False, parallel=False, nogil=True)
def _revolved_exact_control_bounds_into(
    path: _PreparedExactPathBatch, row: int, work: FloatArray
) -> None:
    """Cubic degree elevation of the actual line/quadratic numerical path."""
    slot = work.shape[0] - 1
    for axis in range(3):
        origin = path.start_position_m[row, axis]
        linear = path.linear_displacement_m[row, axis]
        quadratic = path.quadratic_displacement_m[row, axis]
        for control in range(4):
            value = origin
            if control == 1:
                value += linear / 3.0
            elif control == 2:
                value += (2.0 * linear + quadratic) / 3.0
            elif control == 3:
                value += linear + quadratic
            padding = 8.0 * _FLOAT64_EPS * max(abs(origin), abs(linear), abs(quadratic), abs(value))
            work[slot, 0, control, axis] = next_float64(value - padding, False)
            work[slot, 1, control, axis] = next_float64(value + padding, True)


@njit(cache=True, fastmath=False, parallel=False, nogil=True)
def _revolved_exact_facet_parameter(
    geometry: EventGeometry,
    batch: PreparedExactEventBatch,
    row: int,
    facet: int,
    arena: EventArena,
) -> tuple[int, float, float, float, float]:
    path = batch.path
    interval = path.target_time_s[row] - path.start_time_s[row]
    radius = math.hypot(path.start_position_m[row, 0], path.start_position_m[row, 1])
    valid, position_budget, time_budget = _exact_event_budget(
        geometry.facet_length_m[facet],
        geometry.bbox_diagonal_m,
        radius,
        path.start_position_m[row, 2],
        path.speed_m_s[row],
        interval,
        path.start_time_s[row],
        batch.geometry_rtol,
        batch.roundoff_ulps,
    )
    if not valid:
        return 2, 0.0, 1.0, position_budget, time_budget
    _revolved_exact_control_bounds_into(path, row, arena.revolved_work)
    controls = arena.revolved_work[-1]
    result, lower, upper = first_cubic_facet_parameter(
        controls[0, :4],
        controls[1, :4],
        geometry.facet_start_m[facet, 0],
        geometry.facet_start_m[facet, 1],
        geometry.facet_end_m[facet, 0],
        geometry.facet_end_m[facet, 1],
        geometry.facet_normal[facet, 0],
        geometry.facet_normal[facet, 1],
        position_budget,
        time_budget / interval,
        _revolved_departing_facet(geometry, path, row, facet, position_budget),
        arena.revolved_work,
    )
    return result, lower, upper, position_budget, time_budget


@njit(cache=True, fastmath=False, parallel=False, nogil=True)
def _revolved_departing_facet(
    geometry: EventGeometry,
    path: _PreparedExactPathBatch,
    row: int,
    facet: int,
    position_budget: float,
) -> bool:
    primary = path.departing_facet_id[row]
    if primary == EXACT_DEPARTURE_CONTACT_SET:
        return _revolved_origin_is_on_facet(
            geometry, path.start_position_m[row], facet, position_budget
        )
    if primary == facet:
        return True
    if primary < 0:
        return False
    radius = math.hypot(path.start_position_m[row, 0], path.start_position_m[row, 1])
    axial = path.start_position_m[row, 2]
    for vertex in range(2):
        node = geometry.facet_node_ids[primary, vertex]
        if node == geometry.facet_node_ids[facet, 0] or node == geometry.facet_node_ids[facet, 1]:
            point = (
                geometry.facet_start_m[primary] if vertex == 0 else geometry.facet_end_m[primary]
            )
            if math.hypot(radius - point[0], axial - point[1]) <= position_budget:
                return True
    return False


@njit(cache=True, fastmath=False, parallel=False, nogil=True)
def _revolved_origin_is_on_facet(
    geometry: EventGeometry,
    origin: FloatArray,
    facet: int,
    budget: float,
) -> bool:
    radius = math.hypot(origin[0], origin[1])
    start, end = geometry.facet_start_m[facet], geometry.facet_end_m[facet]
    length = geometry.facet_length_m[facet]
    tangent_r, tangent_z = (end[0] - start[0]) / length, (end[1] - start[1]) / length
    parameter = ((radius - start[0]) / length) * tangent_r + (
        (origin[2] - start[1]) / length
    ) * tangent_z
    parameter = min(1.0, max(0.0, parameter))
    projected_r = (1.0 - parameter) * start[0] + parameter * end[0]
    projected_z = (1.0 - parameter) * start[1] + parameter * end[1]
    return math.hypot(radius - projected_r, origin[2] - projected_z) <= budget


@njit(cache=True, fastmath=False, parallel=False, nogil=True)
def _commit_revolved_exact_hit(
    geometry: EventGeometry,
    path: _PreparedExactPathBatch,
    row: int,
    primary: int,
    parameter: float,
    position_budget: float,
    time_budget: float,
    output: _EventColumns,
) -> bool:
    duration = path.target_time_s[row] - path.start_time_s[row]
    for axis in range(3):
        output.position_m[row, axis] = path.start_position_m[row, axis] + parameter * (
            path.linear_displacement_m[row, axis]
            + parameter * path.quadratic_displacement_m[row, axis]
        )
    if not revolved_normal_into(
        geometry.facet_normal[primary, 0],
        geometry.facet_normal[primary, 1],
        output.position_m[row],
        output.normal[row],
    ):
        output.status[row], output.failure_reason[row] = (
            EXACT_STATUS_FAILURE,
            EXACT_FAILURE_INDETERMINATE_EVENT,
        )
        return False
    output.status[row], output.primary_facet_id[row] = EXACT_STATUS_WALL, primary
    output.time_s[row] = path.start_time_s[row] + parameter * duration
    output.position_budget_m[row], output.time_budget_s[row] = position_budget, time_budget
    r = math.hypot(output.position_m[row, 0], output.position_m[row, 1])
    output.localization_residual_m[row] = abs(
        geometry.facet_normal[primary, 0] * (r - geometry.facet_start_m[primary, 0])
        + geometry.facet_normal[primary, 1]
        * (output.position_m[row, 2] - geometry.facet_start_m[primary, 1])
    )
    return True


@njit(cache=True, fastmath=False, parallel=False, nogil=True)
def _revolved_exact_row_into(
    geometry: EventGeometry,
    batch: PreparedExactEventBatch,
    row: int,
    arena: EventArena,
) -> None:
    path, output = batch.path, arena.result
    begin, end = arena.broad_offsets[row], arena.broad_offsets[row + 1]
    first_lower, first_upper, uncertain_lower = math.inf, math.inf, math.inf
    primary = -1
    pos_budget = time_budget = 0.0
    for offset in range(begin, end):
        facet = arena.broad_candidate_ids[offset]
        arena.selected_candidate_ids[offset] = -1
        if not _revolved_facet_is_material(geometry, facet):
            continue
        kind, lower, upper, pb, tb = _revolved_exact_facet_parameter(
            geometry, batch, row, facet, arena
        )
        if kind == 2:
            uncertain_lower = min(uncertain_lower, lower)
        elif kind == 1 and upper < first_upper:
            first_lower, first_upper, primary = lower, upper, facet
            pos_budget, time_budget = pb, tb
    if math.isfinite(uncertain_lower) and uncertain_lower <= first_upper:
        output.status[row], output.failure_reason[row] = (
            EXACT_STATUS_FAILURE,
            EXACT_FAILURE_INDETERMINATE_EVENT,
        )
        return
    if primary < 0:
        return
    duration = path.target_time_s[row] - path.start_time_s[row]
    if not _commit_revolved_exact_hit(
        geometry, path, row, primary, first_lower, pos_budget, time_budget, output
    ):
        return
    for offset in range(begin, end):
        facet = arena.broad_candidate_ids[offset]
        if not _revolved_facet_is_material(geometry, facet):
            continue
        kind, lower, upper, _pb, tb = _revolved_exact_facet_parameter(
            geometry, batch, row, facet, arena
        )
        padding = max(tb, time_budget) / duration
        if kind == 1 and lower <= first_upper + padding and upper >= first_lower - padding:
            arena.selected_candidate_ids[offset] = facet
            arena.candidate_count[row] += 1


@njit(cache=True, fastmath=False, parallel=False, nogil=True)
def _locate_revolved_exact_rows_into(
    geometry: EventGeometry,
    batch: PreparedExactEventBatch,
    arena: EventArena,
) -> None:
    for row in range(batch.path.start_time_s.size):
        if not batch.path.ready[row] or batch.contact_radius_m[row] != 0.0:
            arena.result.status[row] = EXACT_STATUS_FAILURE
            arena.result.failure_reason[row] = EXACT_FAILURE_INDETERMINATE_EVENT
        else:
            _revolved_exact_row_into(geometry, batch, row, arena)


@njit(cache=True, fastmath=False, parallel=False, nogil=True)
def _revolved_curved_control_bounds_into(
    batch: PreparedCurvedEventBatch,
    row: int,
    work: FloatArray,
    chord: bool,
) -> None:
    slot = work.shape[0] - 1
    for control in range(4):
        for axis in range(3):
            if chord:
                parameter = control / 3.0
                start = batch.path.start_position_m[row, axis]
                end = batch.path.end_position_m[row, axis]
                value = start * (1.0 - parameter) + end * parameter
                padding = 8.0 * _FLOAT64_EPS * max(abs(start), abs(end))
                lower, upper = value - padding, value + padding
            else:
                origin = batch.position_control_origin_m[row, axis]
                lower = origin + batch.relative_position_control_lower_m[row, control, axis]
                upper = origin + batch.relative_position_control_upper_m[row, control, axis]
            work[slot, 0, control, axis] = next_float64(lower, False)
            work[slot, 1, control, axis] = next_float64(upper, True)


@njit(cache=True, fastmath=False, parallel=False, nogil=True)
def _revolved_curved_facet_range(
    geometry: EventGeometry,
    batch: PreparedCurvedEventBatch,
    row: int,
    facet: int,
) -> tuple[float, float, float, float]:
    lower, upper = batch.path.position_lower_m[row], batch.path.position_upper_m[row]
    rlo, rhi = radial_interval_from_xy_box(lower[0], upper[0], lower[1], upper[1])
    return revolved_facet_interval_bounds(
        rlo,
        rhi,
        lower[2],
        upper[2],
        geometry.facet_start_m[facet, 0],
        geometry.facet_start_m[facet, 1],
        geometry.facet_end_m[facet, 0],
        geometry.facet_end_m[facet, 1],
        geometry.facet_normal[facet, 0],
        geometry.facet_normal[facet, 1],
    )


@njit(cache=True, fastmath=False, parallel=False, nogil=True)
def _revolved_chord_tube_parameter(
    geometry: EventGeometry,
    batch: PreparedCurvedEventBatch,
    row: int,
    facet: int,
    pb: float,
    tb: float,
    work: FloatArray,
) -> tuple[int, float, float]:
    """Use a chord only with an actual-path tube and monotonicity proof."""
    path = batch.path
    if not batch.certify_monotone_approach or not path.chord_deviation_valid[row]:
        return 2, 0.0, 1.0
    nr, nz = geometry.facet_normal[facet, 0], geometry.facet_normal[facet, 1]
    lower, upper = path.position_lower_m[row], path.position_upper_m[row]
    vl, vu = path.velocity_lower_m_s[row], path.velocity_upper_m_s[row]
    rate_lo, rate_hi = normal_rate_bounds(
        lower[0],
        upper[0],
        lower[1],
        upper[1],
        vl[0],
        vu[0],
        vl[1],
        vu[1],
        vl[2],
        vu[2],
        nr,
        nz,
    )
    start, end = path.start_position_m[row], path.end_position_m[row]
    r0, z0 = geometry.facet_start_m[facet, 0], geometry.facet_start_m[facet, 1]
    f_start = nr * (math.hypot(start[0], start[1]) - r0) + nz * (start[2] - z0)
    f_end = nr * (math.hypot(end[0], end[1]) - r0) + nz * (end[2] - z0)
    if path.certify_start_contact_departure[row] and abs(f_start) <= pb and rate_hi < 0.0:
        return 0, math.nan, math.nan
    if rate_lo <= 0.0 or f_start > pb or f_end < -pb:
        return 2, 0.0, 1.0
    deviation = path.chord_deviation_m[row]
    position_error = next_float64(
        math.hypot(math.hypot(deviation[0], deviation[1]), deviation[2]), True
    )
    normal_norm = next_float64(math.hypot(nr, nz), True)
    time_error = _curved_upper_sum(
        _curved_upper_quotient(_curved_upper_product(position_error, normal_norm), rate_lo),
        _curved_upper_product(tb, 0.125),
    )
    contact_error = _curved_upper_sum(
        position_error, _curved_upper_product(time_error, path.speed_upper_m_s[row])
    )
    if time_error > tb or contact_error > pb:
        return 2, 0.0, 1.0
    _revolved_curved_control_bounds_into(batch, row, work, True)
    controls = work[-1]
    duration = path.target_time_s[row] - path.start_time_s[row]
    kind, lo, hi = first_cubic_facet_parameter(
        controls[0, :4],
        controls[1, :4],
        r0,
        z0,
        geometry.facet_end_m[facet, 0],
        geometry.facet_end_m[facet, 1],
        nr,
        nz,
        pb * 0.125,
        tb * 0.125 / duration,
        bool(path.certify_start_contact_departure[row]),
        work,
    )
    if kind != 1:
        return kind, lo, hi
    padding = time_error / duration
    return 1, max(0.0, lo - padding), min(1.0, hi + padding)


@njit(cache=True, fastmath=False, parallel=False, nogil=True)
def _revolved_curved_facet_parameter(
    geometry: EventGeometry,
    batch: PreparedCurvedEventBatch,
    row: int,
    facet: int,
    arena: EventArena,
) -> tuple[int, float, float, float, float]:
    path = batch.path
    radius = math.hypot(path.start_position_m[row, 0], path.start_position_m[row, 1])
    valid, pb, tb = _exact_event_budget(
        geometry.facet_length_m[facet],
        geometry.bbox_diagonal_m,
        radius,
        path.start_position_m[row, 2],
        path.speed_upper_m_s[row],
        path.root_interval_s[row],
        path.start_time_s[row],
        batch.geometry_rtol,
        batch.roundoff_ulps,
    )
    if not valid:
        return 2, 0.0, 1.0, pb, tb
    flo, fhi, llo, lhi = _revolved_curved_facet_range(geometry, batch, row, facet)
    lambda_budget = pb / geometry.facet_length_m[facet]
    if revolved_facet_interval_misses_surface(flo, fhi, llo, lhi, lambda_budget):
        return 0, math.nan, math.nan, pb, tb
    if not batch.position_control_rows[row]:
        kind, lo, hi = _revolved_chord_tube_parameter(
            geometry, batch, row, facet, pb, tb, arena.revolved_work
        )
        return kind, lo, hi, pb, tb
    _revolved_curved_control_bounds_into(batch, row, arena.revolved_work, False)
    controls = arena.revolved_work[-1]
    duration = path.target_time_s[row] - path.start_time_s[row]
    kind, lo, hi = first_cubic_facet_parameter(
        controls[0, :4],
        controls[1, :4],
        geometry.facet_start_m[facet, 0],
        geometry.facet_start_m[facet, 1],
        geometry.facet_end_m[facet, 0],
        geometry.facet_end_m[facet, 1],
        geometry.facet_normal[facet, 0],
        geometry.facet_normal[facet, 1],
        pb,
        tb / duration,
        bool(path.certify_start_contact_departure[row]),
        arena.revolved_work,
    )
    return kind, lo, hi, pb, tb


@njit(cache=True, fastmath=False, parallel=False, nogil=True)
def _revolved_curved_position_into(
    batch: PreparedCurvedEventBatch, row: int, parameter: float, output: FloatArray
) -> None:
    """A representative point inside the certified position/timing budget."""
    remainder = 1.0 - parameter
    weights = (
        remainder**3,
        3.0 * parameter * remainder**2,
        3.0 * parameter**2 * remainder,
        parameter**3,
    )
    for axis in range(3):
        if batch.position_control_rows[row]:
            value = batch.position_control_origin_m[row, axis]
            for control in range(4):
                midpoint = (
                    batch.relative_position_control_lower_m[row, control, axis]
                    + batch.relative_position_control_upper_m[row, control, axis]
                ) * 0.5
                value += weights[control] * midpoint
            output[axis] = value
        else:
            output[axis] = (
                remainder * batch.path.start_position_m[row, axis]
                + parameter * batch.path.end_position_m[row, axis]
            )


@njit(cache=True, fastmath=False, parallel=False, nogil=True)
def _revolved_curved_row_into(
    geometry: EventGeometry,
    batch: PreparedCurvedEventBatch,
    row: int,
    arena: EventArena,
) -> None:
    path, output = batch.path, arena.result
    begin, end = arena.broad_offsets[row], arena.broad_offsets[row + 1]
    first_lower, first_upper, uncertain_lower = math.inf, math.inf, math.inf
    primary = -1
    pos_budget = time_budget = 0.0
    for offset in range(begin, end):
        facet = arena.broad_candidate_ids[offset]
        arena.selected_candidate_ids[offset] = -1
        if not _revolved_facet_is_material(geometry, facet):
            continue
        kind, lower, upper, pb, tb = _revolved_curved_facet_parameter(
            geometry, batch, row, facet, arena
        )
        if kind == 2:
            uncertain_lower = min(uncertain_lower, lower)
        elif kind == 1 and upper < first_upper:
            first_lower, first_upper, primary = lower, upper, facet
            pos_budget, time_budget = pb, tb
    if math.isfinite(uncertain_lower) and uncertain_lower <= first_upper:
        output.status[row] = CURVED_STATUS_SPLIT
        return
    if primary < 0:
        output.start_contact_departure_certified[row] = path.certify_start_contact_departure[row]
        return
    _revolved_curved_position_into(batch, row, first_lower, output.position_m[row])
    if not revolved_normal_into(
        geometry.facet_normal[primary, 0],
        geometry.facet_normal[primary, 1],
        output.position_m[row],
        output.normal[row],
    ):
        output.status[row], output.failure_reason[row] = (
            CURVED_STATUS_FAILURE,
            CURVED_FAILURE_INDETERMINATE_EVENT,
        )
        return
    duration = path.target_time_s[row] - path.start_time_s[row]
    output.status[row], output.primary_facet_id[row] = CURVED_STATUS_WALL, primary
    output.time_s[row] = path.start_time_s[row] + first_lower * duration
    output.position_budget_m[row], output.time_budget_s[row] = pos_budget, time_budget
    radius = math.hypot(output.position_m[row, 0], output.position_m[row, 1])
    output.localization_residual_m[row] = abs(
        geometry.facet_normal[primary, 0] * (radius - geometry.facet_start_m[primary, 0])
        + geometry.facet_normal[primary, 1]
        * (output.position_m[row, 2] - geometry.facet_start_m[primary, 1])
    )
    for offset in range(begin, end):
        facet = arena.broad_candidate_ids[offset]
        if not _revolved_facet_is_material(geometry, facet):
            continue
        kind, lower, upper, _pb, tb = _revolved_curved_facet_parameter(
            geometry, batch, row, facet, arena
        )
        padding = max(tb, time_budget) / duration
        if kind == 1 and lower <= first_upper + padding and upper >= first_lower - padding:
            arena.selected_candidate_ids[offset] = facet
            arena.candidate_count[row] += 1


@njit(cache=True, fastmath=False, parallel=False, nogil=True)
def _locate_revolved_curved_rows_into(
    geometry: EventGeometry,
    batch: PreparedCurvedEventBatch,
    arena: EventArena,
) -> None:
    for row in range(batch.path.start_time_s.size):
        if not batch.path.ready[row] or batch.contact_radius_m[row] != 0.0:
            arena.result.status[row] = CURVED_STATUS_FAILURE
            arena.result.failure_reason[row] = CURVED_FAILURE_INDETERMINATE_EVENT
        else:
            _revolved_curved_row_into(geometry, batch, row, arena)


def prepare_curved_event_batch(
    geometry: PreparedGeometry,
    start_position_m: FloatArray,
    start_velocity_m_s: FloatArray,
    end_position_m: FloatArray,
    end_velocity_m_s: FloatArray,
    position_lower_m: FloatArray,
    position_upper_m: FloatArray,
    velocity_lower_m_s: FloatArray,
    velocity_upper_m_s: FloatArray,
    *,
    start_time_s: FloatArray,
    target_time_s: FloatArray,
    root_interval_s: FloatArray,
    contact_radius_m: FloatArray,
    geometry_rtol: float,
    roundoff_ulps: int,
    certify_start_contact_departure: NDArray[np.bool_] | None = None,
    chord_deviation_bound_m: FloatArray | None = None,
    certify_monotone_approach: bool = False,
    use_position_controls: NDArray[np.bool_] | None = None,
    position_control_origin_m: FloatArray | None = None,
    relative_position_control_lower_m: FloatArray | None = None,
    relative_position_control_upper_m: FloatArray | None = None,
    finite_contact_enabled: NDArray[np.bool_] | None = None,
) -> PreparedCurvedEventBatch:
    """Resolve a curved query once, without allocating broad candidate IDs."""

    if not isinstance(certify_monotone_approach, (bool, np.bool_)):
        raise ValueError("certify_monotone_approach must be boolean")
    prepared = _prepare_curved_path_batch(
        geometry,
        start_position_m,
        start_velocity_m_s,
        end_position_m,
        end_velocity_m_s,
        position_lower_m,
        position_upper_m,
        velocity_lower_m_s,
        velocity_upper_m_s,
        start_time_s,
        target_time_s,
        root_interval_s,
        geometry_rtol,
        roundoff_ulps,
        certify_start_contact_departure,
        chord_deviation_bound_m,
    )
    row_count = prepared.start_time_s.size
    controls, origin, control_lower, control_upper = _curved_position_control_bounds(
        position_control_origin_m,
        relative_position_control_lower_m,
        relative_position_control_upper_m,
        use_position_controls,
        row_count,
        prepared.start_position_m.shape[1],
    )
    radii = _contact_radii(contact_radius_m, row_count)
    if prepared.start_position_m.shape[1] == 3 and bool((radii != 0.0).any()):
        raise ValueError("XYZ revolved events currently require point contact")
    finite_mask, separate_finite_mask = _finite_contact_mask(geometry, finite_contact_enabled)
    query_lower, query_upper = _contact_query_bounds(
        prepared.query_lower_m, prepared.query_upper_m, radii
    )
    prepared = prepared._replace(query_lower_m=query_lower, query_upper_m=query_upper)
    broad_counts = count_aabb_candidates(geometry, query_lower, query_upper)
    volume_inside = points_inside_volume(geometry, prepared.end_position_m)
    return PreparedCurvedEventBatch(
        prepared,
        radii,
        float(geometry_rtol),
        int(roundoff_ulps),
        bool(certify_monotone_approach),
        controls,
        origin,
        control_lower,
        control_upper,
        finite_mask,
        separate_finite_mask,
        broad_counts,
        volume_inside,
    )


@njit(cache=True, fastmath=False, parallel=False, nogil=True)
def project_curved_event_batch(
    batch: PreparedCurvedEventBatch, row_start: int, row_stop: int
) -> PreparedCurvedEventBatch:
    """Borrow a stable contiguous row prefix; preserve all resolved query facts."""

    path = batch.path
    if row_start < 0 or row_stop < row_start or row_stop > path.start_time_s.size:
        raise ValueError("curved event row bounds exceed the prepared batch")
    rows = slice(row_start, row_stop)
    projected_path = _PreparedCurvedPathBatch(
        path.start_position_m[rows],
        path.start_velocity_m_s[rows],
        path.end_position_m[rows],
        path.end_velocity_m_s[rows],
        path.position_lower_m[rows],
        path.position_upper_m[rows],
        path.velocity_lower_m_s[rows],
        path.velocity_upper_m_s[rows],
        path.start_time_s[rows],
        path.target_time_s[rows],
        path.root_interval_s[rows],
        path.certify_start_contact_departure[rows],
        path.chord_deviation_m[rows],
        path.chord_deviation_valid[rows],
        path.query_lower_m[rows],
        path.query_upper_m[rows],
        path.speed_upper_m_s[rows],
        path.ready[rows],
        path.failure_reason[rows],
    )
    has_controls = batch.position_control_origin_m.shape[0] != 0
    return PreparedCurvedEventBatch(
        projected_path,
        batch.contact_radius_m[rows],
        batch.geometry_rtol,
        batch.roundoff_ulps,
        batch.certify_monotone_approach,
        batch.position_control_rows[rows],
        batch.position_control_origin_m[rows] if has_controls else batch.position_control_origin_m,
        batch.relative_position_control_lower_m[rows]
        if has_controls
        else batch.relative_position_control_lower_m,
        batch.relative_position_control_upper_m[rows]
        if has_controls
        else batch.relative_position_control_upper_m,
        batch.finite_contact_enabled,
        batch.separate_finite_mask,
        batch.broad_counts[rows],
        batch.volume_inside[rows],
    )


def locate_curved_first_event_batch(
    geometry: PreparedGeometry,
    batch: PreparedCurvedEventBatch,
    *,
    candidate_capacity: int,
    row_start: int = 0,
    row_stop: int | None = None,
) -> CurvedEventBatch:
    """Allocate a convenience result by delegating to the sole native into body."""

    _validate_exact_candidate_capacity(candidate_capacity)
    stop = batch.path.start_time_s.size if row_stop is None else row_stop
    if (
        not isinstance(row_start, int)
        or isinstance(row_start, bool)
        or not isinstance(stop, int)
        or isinstance(stop, bool)
    ):
        raise ValueError("curved event row bounds must be integers")
    projected = project_curved_event_batch(batch, row_start, stop)
    broad_count = _require_curved_candidate_capacity(projected.broad_counts, candidate_capacity)
    arena = allocate_event_arena(
        stop - row_start,
        broad_count,
        separate_finite_mask=batch.separate_finite_mask,
        state_dimension=batch.path.start_position_m.shape[1],
    )
    status, rows, candidates, _ = locate_curved_first_event_into(
        prepare_event_geometry(geometry), batch, arena, row_start, stop
    )
    if status != EVENT_QUERY_OK:
        raise EventLocationError(f"compiled curved-event query failed with status {status}")
    return curved_event_result_view(arena, rows, candidates)


def curved_event_result_view(
    arena: EventArena, row_count: int, candidate_count: int
) -> CurvedEventBatch:
    """Borrow a successful result until this arena's next query; copy no payload."""

    if not 0 <= row_count <= arena.result.status.size:
        raise ValueError("curved event result row count exceeds its arena")
    if not 0 <= candidate_count <= arena.candidate_facet_ids.size:
        raise ValueError("curved event result candidate count exceeds its arena")
    columns = _event_columns_view(arena.result, row_count)
    return CurvedEventBatch(
        *columns,
        arena.candidate_offsets[: row_count + 1],
        arena.candidate_facet_ids[:candidate_count],
    )


@njit(cache=True, fastmath=False, parallel=False, nogil=True)
def _event_columns_view(columns: _EventColumns, count: int) -> _EventColumns:
    return _EventColumns(
        columns.status[:count],
        columns.failure_reason[:count],
        columns.start_contact_departure_certified[:count],
        columns.time_s[:count],
        columns.position_m[:count],
        columns.primary_facet_id[:count],
        columns.normal[:count],
        columns.position_budget_m[:count],
        columns.time_budget_s[:count],
        columns.localization_residual_m[:count],
    )


@njit(cache=True, fastmath=False, parallel=False, nogil=True)
def _event_arena_requirements(
    broad_counts: Int64Array,
    arena: EventArena,
    start: int,
    stop: int,
    separate_finite_mask: bool,
) -> tuple[np.uint8, int]:
    """Check resources without changing a previous borrowed result or scratch."""

    if start < 0 or stop < start or stop > broad_counts.size:
        return EVENT_QUERY_INVALID_RANGE, 0
    rows = stop - start
    if rows > arena.result.status.size:
        return EVENT_QUERY_ROW_CAPACITY, 0
    if separate_finite_mask and rows > arena.point_result.status.size:
        return EVENT_QUERY_ROW_CAPACITY, 0
    broad_count = 0
    for row in range(start, stop):
        count = broad_counts[row]
        if count < 0:
            return EVENT_QUERY_STALE_COUNTS, 0
        if count > _MAX_INT64 - broad_count:
            return EVENT_QUERY_CANDIDATE_CAPACITY, _MAX_INT64
        broad_count += count
    if broad_count > arena.broad_candidate_ids.size:
        return EVENT_QUERY_CANDIDATE_CAPACITY, broad_count
    if separate_finite_mask and broad_count > arena.point_selected_candidate_ids.size:
        return EVENT_QUERY_CANDIDATE_CAPACITY, broad_count
    return EVENT_QUERY_OK, broad_count


@njit(cache=True, fastmath=False, parallel=False, nogil=True)
def _fill_event_arena_broad_candidates_into(
    geometry: EventGeometry,
    query_lower_m: FloatArray,
    query_upper_m: FloatArray,
    broad_counts: Int64Array,
    arena: EventArena,
) -> bool:
    """Reuse geometry's bounded CSR fill and canonical sorting, without recount."""

    count = broad_counts.size
    offsets = arena.broad_offsets[: count + 1]
    offsets[0] = 0
    for row in range(count):
        offsets[row + 1] = offsets[row] + broad_counts[row]
    _aabb_candidate_fill_batch_kernel(
        query_lower_m,
        query_upper_m,
        offsets,
        geometry.bvh_facet_id,
        geometry.bvh_lower_m,
        geometry.bvh_upper_m,
        geometry.bvh_begin,
        geometry.bvh_end,
        geometry.bvh_skip,
        geometry.facet_start_m,
        geometry.facet_end_m,
        arena.broad_candidate_ids,
        arena.fill_valid[:count],
    )
    for row in range(count):
        if not arena.fill_valid[row]:
            return False
    for offset in range(offsets[count]):
        arena.selected_candidate_ids[offset] = arena.broad_candidate_ids[offset]
    return True


@njit(cache=True, fastmath=False, parallel=False, nogil=True)
def _initialize_event_arena_result_into(
    inherited_failure_reason: UInt8Array, clear_status: np.uint8, arena: EventArena
) -> None:
    result = arena.result
    for row in range(inherited_failure_reason.size):
        result.status[row] = clear_status
        result.failure_reason[row] = inherited_failure_reason[row]
        result.start_contact_departure_certified[row] = False
        result.time_s[row] = np.nan
        result.primary_facet_id[row] = -1
        result.position_budget_m[row] = 0.0
        result.time_budget_s[row] = 0.0
        result.localization_residual_m[row] = 0.0
        arena.candidate_count[row] = 0
        for axis in range(result.position_m.shape[1]):
            result.position_m[row, axis] = np.nan
            result.normal[row, axis] = 0.0
        if arena.use_point_candidates.size:
            arena.use_point_candidates[row] = False


@njit(cache=True, fastmath=False, parallel=False, nogil=True)
def _retain_point_result_into(arena: EventArena, row_count: int) -> None:
    point, result = arena.point_result, arena.result
    for row in range(row_count):
        point.status[row] = result.status[row]
        point.failure_reason[row] = result.failure_reason[row]
        point.start_contact_departure_certified[row] = result.start_contact_departure_certified[row]
        point.time_s[row] = result.time_s[row]
        point.primary_facet_id[row] = result.primary_facet_id[row]
        point.position_budget_m[row] = result.position_budget_m[row]
        point.time_budget_s[row] = result.time_budget_s[row]
        point.localization_residual_m[row] = result.localization_residual_m[row]
        arena.point_candidate_count[row] = arena.candidate_count[row]
        for axis in range(2):
            point.position_m[row, axis] = result.position_m[row, axis]
            point.normal[row, axis] = result.normal[row, axis]


@njit(cache=True, fastmath=False, parallel=False, nogil=True)
def _event_candidate_offsets_into(
    row_count: int,
    counts: Int64Array,
    broad_offsets: Int64Array,
    offsets: Int64Array,
    candidate_capacity: int,
) -> tuple[bool, int]:
    """Bound a complete contact CSR by each row's immutable broad superset."""

    offsets[0] = 0
    for row in range(row_count):
        count = counts[row]
        broad_count = broad_offsets[row + 1] - broad_offsets[row]
        if count < 0 or count > broad_count:
            return False, 0
        offsets[row + 1] = offsets[row] + count
    count = offsets[row_count]
    return count <= candidate_capacity, count


@njit(cache=True, fastmath=False, parallel=False, nogil=True)
def _pack_curved_arena_candidates_into(
    arena: EventArena, row_count: int, separate_finite_mask: bool
) -> tuple[bool, int]:
    """Check the complete event CSR against its broad superset before packing."""

    offsets = arena.candidate_offsets[: row_count + 1]
    complete, count = _event_candidate_offsets_into(
        row_count,
        arena.candidate_count,
        arena.broad_offsets,
        offsets,
        arena.candidate_facet_ids.size,
    )
    if not complete:
        return False, 0
    candidates = arena.candidate_facet_ids[:count]
    for offset in range(count):
        candidates[offset] = -1
    if separate_finite_mask:
        _fill_curved_topology_event_candidates_kernel(
            arena.result.status[:row_count],
            arena.broad_offsets[: row_count + 1],
            arena.point_selected_candidate_ids,
            arena.selected_candidate_ids,
            arena.use_point_candidates[:row_count],
            offsets,
            candidates,
        )
    else:
        _fill_curved_event_candidates_kernel(
            arena.result.status[:row_count],
            arena.broad_offsets[: row_count + 1],
            arena.selected_candidate_ids,
            offsets,
            candidates,
        )
    for offset in range(count):
        if candidates[offset] < 0:
            return False, 0
    return True, count


@njit(cache=True, fastmath=False, parallel=False, nogil=True)
def locate_curved_first_event_into(
    geometry: EventGeometry,
    batch: PreparedCurvedEventBatch,
    arena: EventArena,
    row_start: int,
    row_stop: int,
) -> tuple[np.uint8, int, int, int]:
    """Run one prepared prefix in fixed storage, returning status and counts.

    The result is valid only on EVENT_QUERY_OK and borrows the arena until reuse.
    Range/row/candidate capacity checks precede every arena write and locator.
    Geometry and prepared input arrays remain immutable throughout the query.
    """

    query_status, broad_candidate_count = _event_arena_requirements(
        batch.broad_counts, arena, row_start, row_stop, batch.separate_finite_mask
    )
    if query_status != EVENT_QUERY_OK:
        return query_status, 0, 0, broad_candidate_count
    if not _event_motion_arena_is_valid(
        arena, batch.path.start_position_m.shape[1], broad_candidate_count
    ):
        return EVENT_QUERY_ROW_CAPACITY, 0, 0, broad_candidate_count
    projected = project_curved_event_batch(batch, row_start, row_stop)
    if not _fill_event_arena_broad_candidates_into(
        geometry,
        projected.path.query_lower_m,
        projected.path.query_upper_m,
        projected.broad_counts,
        arena,
    ):
        return EVENT_QUERY_STALE_COUNTS, 0, 0, broad_candidate_count
    _initialize_event_arena_result_into(projected.path.failure_reason, CURVED_STATUS_CLEAR, arena)
    if projected.path.start_position_m.shape[1] == 3:
        _locate_revolved_curved_rows_into(geometry, projected, arena)
        complete, candidate_count = _pack_revolved_candidates_into(arena, row_stop - row_start)
        if not complete:
            return EVENT_QUERY_INCOMPLETE_CANDIDATES, 0, 0, broad_candidate_count
        return EVENT_QUERY_OK, row_stop - row_start, candidate_count, broad_candidate_count
    prepared = projected.path
    row_count = prepared.start_time_s.size
    radii = projected.contact_radius_m
    geometry_rtol, roundoff_ulps = projected.geometry_rtol, projected.roundoff_ulps
    certify_monotone_approach = projected.certify_monotone_approach
    position_control_rows = projected.position_control_rows
    position_control_origin = projected.position_control_origin_m
    relative_position_control_lower = projected.relative_position_control_lower_m
    relative_position_control_upper = projected.relative_position_control_upper_m
    finite_mask, separate_finite_mask = (
        projected.finite_contact_enabled,
        projected.separate_finite_mask,
    )
    broad_offsets = arena.broad_offsets[: row_count + 1]
    broad_candidate_ids = arena.broad_candidate_ids[:broad_candidate_count]
    selected_candidates = arena.selected_candidate_ids[:broad_candidate_count]
    volume_inside = projected.volume_inside
    result = _event_columns_view(arena.result, row_count)
    status = result.status
    failure_reason = result.failure_reason
    departure_certified = result.start_contact_departure_certified
    event_time = result.time_s
    hit_position = result.position_m
    primary_facet = result.primary_facet_id
    normal = result.normal
    position_budget = result.position_budget_m
    time_budget = result.time_budget_s
    residual = result.localization_residual_m
    event_candidate_count = arena.candidate_count[:row_count]
    _locate_curved_events_kernel(
        geometry.axisymmetric,
        prepared.start_position_m,
        prepared.start_velocity_m_s,
        prepared.end_position_m,
        prepared.end_velocity_m_s,
        prepared.position_lower_m,
        prepared.position_upper_m,
        prepared.velocity_lower_m_s,
        prepared.velocity_upper_m_s,
        prepared.start_time_s,
        prepared.target_time_s,
        prepared.root_interval_s,
        prepared.certify_start_contact_departure,
        bool(certify_monotone_approach),
        position_control_rows,
        position_control_origin,
        relative_position_control_lower,
        relative_position_control_upper,
        prepared.chord_deviation_m,
        prepared.chord_deviation_valid,
        prepared.speed_upper_m_s,
        prepared.ready,
        volume_inside,
        broad_offsets,
        broad_candidate_ids,
        selected_candidates,
        geometry.bbox_diagonal_m,
        geometry.facet_start_m,
        geometry.facet_end_m,
        geometry.facet_normal,
        geometry.facet_length_m,
        geometry.facet_node_ids,
        geometry.facet_contact_enabled,
        geometry_rtol,
        roundoff_ulps,
        status,
        failure_reason,
        departure_certified,
        event_time,
        hit_position,
        primary_facet,
        normal,
        position_budget,
        time_budget,
        residual,
        event_candidate_count,
    )
    if separate_finite_mask:
        _retain_point_result_into(arena, row_count)
        for offset in range(broad_candidate_count):
            arena.point_selected_candidate_ids[offset] = arena.selected_candidate_ids[offset]
    _locate_finite_curved_events_kernel(
        geometry.axisymmetric,
        radii,
        prepared.start_position_m,
        prepared.start_velocity_m_s,
        prepared.end_position_m,
        prepared.end_velocity_m_s,
        prepared.position_lower_m,
        prepared.position_upper_m,
        prepared.velocity_lower_m_s,
        prepared.velocity_upper_m_s,
        prepared.start_time_s,
        prepared.target_time_s,
        prepared.root_interval_s,
        prepared.certify_start_contact_departure,
        prepared.chord_deviation_m,
        prepared.chord_deviation_valid,
        prepared.speed_upper_m_s,
        prepared.ready,
        broad_offsets,
        broad_candidate_ids,
        selected_candidates,
        geometry.bbox_diagonal_m,
        geometry.facet_start_m,
        geometry.facet_end_m,
        geometry.facet_normal,
        geometry.facet_length_m,
        finite_mask,
        geometry_rtol,
        roundoff_ulps,
        status,
        failure_reason,
        departure_certified,
        event_time,
        hit_position,
        primary_facet,
        normal,
        position_budget,
        time_budget,
        residual,
        event_candidate_count,
    )
    if separate_finite_mask:
        point = _event_columns_view(arena.point_result, row_count)
        point_candidates = arena.point_selected_candidate_ids[:broad_candidate_count]
        use_point_candidates = arena.use_point_candidates[:row_count]
        _arbitrate_curved_topology_events_kernel(
            radii,
            finite_mask,
            broad_offsets,
            point_candidates,
            point.status,
            point.failure_reason,
            point.start_contact_departure_certified,
            point.time_s,
            point.position_m,
            point.primary_facet_id,
            point.normal,
            point.position_budget_m,
            point.time_budget_s,
            point.localization_residual_m,
            arena.point_candidate_count[:row_count],
            status,
            failure_reason,
            departure_certified,
            event_time,
            hit_position,
            primary_facet,
            normal,
            position_budget,
            time_budget,
            residual,
            event_candidate_count,
            use_point_candidates,
        )
    complete, candidate_count = _pack_curved_arena_candidates_into(
        arena, row_count, separate_finite_mask
    )
    if not complete:
        return EVENT_QUERY_INCOMPLETE_CANDIDATES, 0, 0, broad_candidate_count
    return EVENT_QUERY_OK, row_count, candidate_count, broad_candidate_count


def _prepare_curved_path_batch(
    geometry: PreparedGeometry,
    start_position_m: FloatArray,
    start_velocity_m_s: FloatArray,
    end_position_m: FloatArray,
    end_velocity_m_s: FloatArray,
    position_lower_m: FloatArray,
    position_upper_m: FloatArray,
    velocity_lower_m_s: FloatArray,
    velocity_upper_m_s: FloatArray,
    start_time_s: FloatArray,
    target_time_s: FloatArray,
    root_interval_s: FloatArray,
    geometry_rtol: float,
    roundoff_ulps: int,
    certify_start_contact_departure: NDArray[np.bool_] | None,
    chord_deviation_bound_m: FloatArray | None,
) -> _PreparedCurvedPathBatch:
    arrays = _validate_curved_batch_inputs(
        geometry,
        start_position_m,
        start_velocity_m_s,
        end_position_m,
        end_velocity_m_s,
        position_lower_m,
        position_upper_m,
        velocity_lower_m_s,
        velocity_upper_m_s,
        start_time_s,
        target_time_s,
        root_interval_s,
        geometry_rtol,
        roundoff_ulps,
        certify_start_contact_departure,
        chord_deviation_bound_m,
    )
    (
        start_position,
        start_velocity,
        end_position,
        end_velocity,
        position_lower,
        position_upper,
        velocity_lower,
        velocity_upper,
        start_time,
        target_time,
        root_interval,
        departure,
        supplied_chord,
        use_supplied_chord,
    ) = arrays
    row_count = start_time.size
    dimension = start_position.shape[1]
    chord_deviation = np.empty((row_count, dimension), dtype=np.float64)
    chord_valid = np.empty(row_count, dtype=np.bool_)
    query_lower = np.empty((row_count, 2), dtype=np.float64)
    query_upper = np.empty((row_count, 2), dtype=np.float64)
    speed_upper = np.empty(row_count, dtype=np.float64)
    ready = np.empty(row_count, dtype=np.bool_)
    failure_reason = np.zeros(row_count, dtype=np.uint8)
    maximum_facet_length = (
        0.0 if geometry.facet_count == 0 else float(np.max(geometry.facet_length_m))
    )
    if dimension == 3:
        prepare_curved_revolved_paths_into(
            position_lower,
            position_upper,
            velocity_lower,
            velocity_upper,
            supplied_chord,
            use_supplied_chord,
            chord_deviation,
            chord_valid,
            query_lower,
            query_upper,
            speed_upper,
            ready,
            failure_reason,
        )
    else:
        _prepare_curved_paths_kernel(
            start_position,
            end_position,
            position_lower,
            position_upper,
            velocity_lower,
            velocity_upper,
            start_time,
            target_time,
            root_interval,
            supplied_chord,
            use_supplied_chord,
            geometry.bbox_diagonal_m,
            maximum_facet_length,
            geometry_rtol,
            roundoff_ulps,
            chord_deviation,
            chord_valid,
            query_lower,
            query_upper,
            speed_upper,
            ready,
            failure_reason,
        )
    return _PreparedCurvedPathBatch(
        start_position,
        start_velocity,
        end_position,
        end_velocity,
        position_lower,
        position_upper,
        velocity_lower,
        velocity_upper,
        start_time,
        target_time,
        root_interval,
        departure,
        chord_deviation,
        chord_valid,
        query_lower,
        query_upper,
        speed_upper,
        ready,
        failure_reason,
    )


def _validate_curved_batch_inputs(
    geometry: PreparedGeometry,
    start_position_m: FloatArray,
    start_velocity_m_s: FloatArray,
    end_position_m: FloatArray,
    end_velocity_m_s: FloatArray,
    position_lower_m: FloatArray,
    position_upper_m: FloatArray,
    velocity_lower_m_s: FloatArray,
    velocity_upper_m_s: FloatArray,
    start_time_s: FloatArray,
    target_time_s: FloatArray,
    root_interval_s: FloatArray,
    geometry_rtol: float,
    roundoff_ulps: int,
    certify_start_contact_departure: NDArray[np.bool_] | None,
    chord_deviation_bound_m: FloatArray | None,
) -> tuple[
    FloatArray,
    FloatArray,
    FloatArray,
    FloatArray,
    FloatArray,
    FloatArray,
    FloatArray,
    FloatArray,
    FloatArray,
    FloatArray,
    FloatArray,
    NDArray[np.bool_],
    FloatArray,
    bool,
]:
    start_position = np.asarray(start_position_m, dtype=np.float64)
    start_velocity = np.asarray(start_velocity_m_s, dtype=np.float64)
    end_position = np.asarray(end_position_m, dtype=np.float64)
    end_velocity = np.asarray(end_velocity_m_s, dtype=np.float64)
    position_lower = np.asarray(position_lower_m, dtype=np.float64)
    position_upper = np.asarray(position_upper_m, dtype=np.float64)
    velocity_lower = np.asarray(velocity_lower_m_s, dtype=np.float64)
    velocity_upper = np.asarray(velocity_upper_m_s, dtype=np.float64)
    start_time = np.asarray(start_time_s, dtype=np.float64)
    target_time = np.asarray(target_time_s, dtype=np.float64)
    root_interval = np.asarray(root_interval_s, dtype=np.float64)
    point_arrays = (
        start_position,
        start_velocity,
        end_position,
        end_velocity,
        position_lower,
        position_upper,
        velocity_lower,
        velocity_upper,
    )
    row_count = _validate_curved_batch_shapes(
        point_arrays,
        start_time,
        target_time,
        root_interval,
    )
    _validate_curved_batch_values(
        point_arrays,
        start_position,
        end_position,
        position_lower,
        position_upper,
        velocity_lower,
        velocity_upper,
        start_time,
        target_time,
        root_interval,
    )
    if start_position.shape[1] == 3 and geometry.coordinate_system != "axisymmetric_rz":
        raise ValueError("XYZ event paths require revolved RZ geometry")
    if start_position.shape[1] == 2 and geometry.coordinate_system == "axisymmetric_rz":
        _validate_curved_rz_values(
            start_position,
            start_velocity,
            end_velocity,
            velocity_lower,
            velocity_upper,
        )
    _validate_exact_tolerances(geometry, geometry_rtol, roundoff_ulps)
    departure = _curved_departure_flags(certify_start_contact_departure, row_count)
    supplied_chord, use_supplied_chord = _curved_chord_bounds(
        chord_deviation_bound_m,
        row_count,
        start_position.shape[1],
    )
    return (
        start_position,
        start_velocity,
        end_position,
        end_velocity,
        position_lower,
        position_upper,
        velocity_lower,
        velocity_upper,
        start_time,
        target_time,
        root_interval,
        departure,
        supplied_chord,
        use_supplied_chord,
    )


def _validate_curved_batch_shapes(
    point_arrays: tuple[FloatArray, ...],
    start_time_s: FloatArray,
    target_time_s: FloatArray,
    root_interval_s: FloatArray,
) -> int:
    row_count = int(start_time_s.size)
    dimension = point_arrays[0].shape[1] if point_arrays[0].ndim == 2 else 0
    if (
        start_time_s.ndim != 1
        or dimension not in (2, 3)
        or any(value.shape != (row_count, dimension) for value in point_arrays)
    ):
        raise ValueError("curved states and enclosures must align as [N, D], D=2 or 3")
    if target_time_s.shape != (row_count,) or root_interval_s.shape != (row_count,):
        raise ValueError("curved event times must align with path rows")
    return row_count


def _validate_curved_batch_values(
    point_arrays: tuple[FloatArray, ...],
    start_position_m: FloatArray,
    end_position_m: FloatArray,
    position_lower_m: FloatArray,
    position_upper_m: FloatArray,
    velocity_lower_m_s: FloatArray,
    velocity_upper_m_s: FloatArray,
    start_time_s: FloatArray,
    target_time_s: FloatArray,
    root_interval_s: FloatArray,
) -> None:
    finite_points = all(bool(np.isfinite(value).all()) for value in point_arrays)
    finite_times = all(
        bool(np.isfinite(value).all()) for value in (start_time_s, target_time_s, root_interval_s)
    )
    if not finite_points or not finite_times:
        raise ValueError("curved path states must be finite with positive intervals")
    if bool((target_time_s <= start_time_s).any()) or bool((root_interval_s <= 0.0).any()):
        raise ValueError("curved path states must be finite with positive intervals")
    if bool((position_lower_m > position_upper_m).any()):
        raise ValueError("curved path enclosure lower bounds exceed upper bounds")
    if bool((velocity_lower_m_s > velocity_upper_m_s).any()):
        raise ValueError("curved velocity enclosure lower bounds exceed upper bounds")
    start_outside = (start_position_m < position_lower_m).any() or (
        start_position_m > position_upper_m
    ).any()
    end_outside = (end_position_m < position_lower_m).any() or (
        end_position_m > position_upper_m
    ).any()
    if bool(start_outside or end_outside):
        raise ValueError("curved path enclosure does not contain its endpoints")


def _validate_curved_rz_values(
    start_position_m: FloatArray,
    start_velocity_m_s: FloatArray,
    end_velocity_m_s: FloatArray,
    velocity_lower_m_s: FloatArray,
    velocity_upper_m_s: FloatArray,
) -> None:
    start_outside = (start_velocity_m_s < velocity_lower_m_s).any() or (
        start_velocity_m_s > velocity_upper_m_s
    ).any()
    end_outside = (end_velocity_m_s < velocity_lower_m_s).any() or (
        end_velocity_m_s > velocity_upper_m_s
    ).any()
    if bool(start_outside or end_outside):
        raise ValueError("curved velocity enclosure does not contain its endpoints")
    if bool((start_position_m[:, 0] < 0.0).any()):
        raise ValueError("resident RZ radius must be nonnegative")


def _curved_departure_flags(
    value: NDArray[np.bool_] | None,
    row_count: int,
) -> NDArray[np.bool_]:
    if value is None:
        return np.zeros(row_count, dtype=np.bool_)
    departure = np.asarray(value, dtype=np.bool_)
    if departure.shape != (row_count,):
        raise ValueError("curved departure flags must align with path rows")
    return departure


def _curved_chord_bounds(
    value: FloatArray | None,
    row_count: int,
    state_dimension: int = 2,
) -> tuple[FloatArray, bool]:
    if value is None:
        return np.zeros((row_count, state_dimension), dtype=np.float64), False
    supplied = np.asarray(value, dtype=np.float64)
    if supplied.shape != (row_count, state_dimension):
        raise ValueError("chord_deviation_bound_m must match the declared state width")
    if not bool(np.isfinite(supplied).all()) or bool((supplied < 0.0).any()):
        raise ValueError("chord_deviation_bound_m must be finite and nonnegative")
    return supplied, True


def _curved_position_control_bounds(
    origin_m: FloatArray | None,
    relative_lower_m: FloatArray | None,
    relative_upper_m: FloatArray | None,
    use_controls: NDArray[np.bool_] | None,
    row_count: int,
    state_dimension: int = 2,
) -> tuple[NDArray[np.bool_], FloatArray, FloatArray, FloatArray]:
    values = (origin_m, relative_lower_m, relative_upper_m)
    if all(value is None for value in values):
        if use_controls is not None:
            raise ValueError("position-control rows require position-control bounds")
        return (
            np.zeros(row_count, dtype=np.bool_),
            np.empty((0, state_dimension), dtype=np.float64),
            np.empty((0, 4, state_dimension), dtype=np.float64),
            np.empty((0, 4, state_dimension), dtype=np.float64),
        )
    if any(value is None for value in values):
        raise ValueError("curved position-control bounds must be supplied together")
    if use_controls is None:
        controls_enabled = np.ones(row_count, dtype=np.bool_)
    else:
        controls_enabled = np.asarray(use_controls, dtype=np.bool_)
        if controls_enabled.shape != (row_count,):
            raise ValueError("use_position_controls must have shape [N]")
    origin = np.asarray(origin_m, dtype=np.float64)
    lower = np.asarray(relative_lower_m, dtype=np.float64)
    upper = np.asarray(relative_upper_m, dtype=np.float64)
    if origin.shape != (row_count, state_dimension):
        raise ValueError("position_control_origin_m must match the declared state width")
    if lower.shape != (row_count, 4, state_dimension) or upper.shape != (
        row_count,
        4,
        state_dimension,
    ):
        raise ValueError("relative position-control bounds must have shape [N, 4, D]")
    if not bool(
        np.isfinite(origin).all() and np.isfinite(lower).all() and np.isfinite(upper).all()
    ):
        raise ValueError("curved position-control bounds must be finite")
    if bool((lower > upper).any()):
        raise ValueError("curved position-control lower bounds exceed upper bounds")
    return controls_enabled, origin, lower, upper


def _require_curved_candidate_capacity(counts: Int64Array, candidate_capacity: int) -> int:
    if bool((counts < 0).any()):
        raise EventLocationError("curved-event candidate counts must be nonnegative")
    maximum = 0 if not counts.size else int(counts.max())
    int64_sum_is_safe = not counts.size or maximum <= _MAX_INT64 // counts.size
    required_count = (
        int(np.sum(counts, dtype=np.int64))
        if int64_sum_is_safe
        else sum(int(count) for count in counts)
    )
    if required_count <= candidate_capacity:
        return required_count
    oversized = np.flatnonzero(counts > candidate_capacity)
    oversized_row = None if not oversized.size else int(oversized[0])
    raise CurvedCandidateCapacityError(required_count, candidate_capacity, oversized_row)


@njit(cache=True, fastmath=False, parallel=False, nogil=True)
def _curved_upper_product(left: float, right: float) -> float:
    return next_float64(left * right, True)


@njit(cache=True, fastmath=False, parallel=False, nogil=True)
def _curved_upper_sum(left: float, right: float) -> float:
    return next_float64(left + right, True)


@njit(cache=True, fastmath=False, parallel=False, nogil=True)
def _curved_upper_quotient(value: float, divisor: float) -> float:
    return next_float64(value / divisor, True)


@njit(cache=True, fastmath=False, parallel=False, nogil=True)
def _curved_roundoff_margin(scale: float, roundoff_ulps: int) -> float:
    return _curved_upper_product(
        float(roundoff_ulps) * _FLOAT64_EPS,
        max(scale, _FLOAT64_EPS),
    )


@njit(cache=True, fastmath=False, parallel=False, nogil=True)
def _curved_two_diff(left: float, right: float) -> tuple[float, float]:
    difference = left - right
    virtual_right = left - difference
    virtual_left = difference + virtual_right
    residual = (left - virtual_left) + (virtual_right - right)
    return difference, residual


@njit(cache=True, fastmath=False, parallel=False, nogil=True)
def _curved_two_product(left: float, right: float) -> tuple[float, float]:
    product = left * right
    splitter = 134_217_729.0
    split_left = splitter * left
    left_high = split_left - (split_left - left)
    left_low = left - left_high
    split_right = splitter * right
    right_high = split_right - (split_right - right)
    right_low = right - right_high
    error = (
        ((left_high * right_high - product) + left_high * right_low) + left_low * right_high
    ) + left_low * right_low
    return product, error


@njit(cache=True, fastmath=False, parallel=False, nogil=True)
def _curved_hypot2(first: float, second: float) -> float:
    """Match CPython's compensated two-component ``math.hypot`` path."""

    maximum = max(abs(first), abs(second))
    if maximum == 0.0:
        return 0.0
    _, exponent = math.frexp(maximum)
    scaled_first = math.ldexp(first, -exponent)
    scaled_second = math.ldexp(second, -exponent)
    first_square, first_error = _curved_two_product(scaled_first, scaled_first)
    second_square, second_error = _curved_two_product(scaled_second, scaled_second)
    square_sum = first_square + second_square
    second_virtual = square_sum - first_square
    sum_error = (first_square - (square_sum - second_virtual)) + (second_square - second_virtual)
    low = sum_error + first_error + second_error
    root = math.sqrt(square_sum + low)
    root_square, root_error = _curved_two_product(root, root)
    difference = square_sum - root_square
    root_residual = difference + (low - root_error)
    corrected = root + root_residual / (2.0 * root)
    return math.ldexp(corrected, exponent)


@njit(cache=True, fastmath=False, parallel=False, nogil=True)
def _curved_event_budget(
    facet_length_m: float,
    geometry_bbox_diagonal_m: float,
    position_x: float,
    position_y: float,
    speed_m_s: float,
    interval_s: float,
    time_s: float,
    geometry_rtol: float,
    roundoff_ulps: int,
) -> tuple[bool, float, float]:
    roundoff_factor = float(roundoff_ulps) * _FLOAT64_EPS
    position_norm = _curved_hypot2(position_x, position_y)
    roundoff_position = roundoff_factor * max(
        geometry_bbox_diagonal_m,
        position_norm,
        facet_length_m,
    )
    position_ulp_floor = float(roundoff_ulps) * max(
        _exact_ulp(position_x),
        _exact_ulp(position_y),
        _exact_ulp(geometry_bbox_diagonal_m),
        _exact_ulp(facet_length_m),
    )
    position_budget = _curved_upper_sum(
        geometry_rtol * facet_length_m,
        max(roundoff_position, position_ulp_floor),
    )
    effective_speed = max(speed_m_s, facet_length_m / interval_s)
    time_ulp_floor = float(roundoff_ulps) * max(
        _exact_ulp(time_s),
        _exact_ulp(interval_s),
    )
    time_budget = max(
        position_budget / effective_speed,
        roundoff_factor * max(abs(time_s), interval_s),
        time_ulp_floor,
    )
    valid = (
        math.isfinite(position_budget)
        and math.isfinite(time_budget)
        and position_budget > 0.0
        and time_budget > 0.0
    )
    return valid, position_budget, time_budget


@njit(cache=True, fastmath=False, parallel=False, nogil=True)
def _prepare_curved_paths_kernel(
    start_position_m: FloatArray,
    end_position_m: FloatArray,
    position_lower_m: FloatArray,
    position_upper_m: FloatArray,
    velocity_lower_m_s: FloatArray,
    velocity_upper_m_s: FloatArray,
    start_time_s: FloatArray,
    target_time_s: FloatArray,
    root_interval_s: FloatArray,
    supplied_chord_deviation_m: FloatArray,
    use_supplied_chord_deviation: bool,
    geometry_bbox_diagonal_m: float,
    maximum_facet_length_m: float,
    geometry_rtol: float,
    roundoff_ulps: int,
    chord_deviation_m: FloatArray,
    chord_deviation_valid: NDArray[np.bool_],
    query_lower_m: FloatArray,
    query_upper_m: FloatArray,
    speed_upper_m_s: FloatArray,
    ready: NDArray[np.bool_],
    failure_reason: UInt8Array,
) -> None:
    for row in range(start_time_s.size):
        velocity_abs_x = max(abs(velocity_lower_m_s[row, 0]), abs(velocity_upper_m_s[row, 0]))
        velocity_abs_y = max(abs(velocity_lower_m_s[row, 1]), abs(velocity_upper_m_s[row, 1]))
        speed_upper = next_float64(_curved_hypot2(velocity_abs_x, velocity_abs_y), True)
        speed_upper_m_s[row] = speed_upper
        interval_s = target_time_s[row] - start_time_s[row]
        chord_valid = math.isfinite(speed_upper)
        for axis in range(2):
            if use_supplied_chord_deviation:
                deviation = supplied_chord_deviation_m[row, axis]
                component_valid = True
            else:
                component_valid, deviation = curved_chord_deviation_component(
                    start_position_m[row, axis],
                    end_position_m[row, axis],
                    velocity_lower_m_s[row, axis],
                    velocity_upper_m_s[row, axis],
                    interval_s,
                )
            chord_deviation_m[row, axis] = deviation
            chord_valid = chord_valid and component_valid
        chord_deviation_valid[row] = chord_valid
        bound_x = max(abs(position_lower_m[row, 0]), abs(position_upper_m[row, 0]))
        bound_y = max(abs(position_lower_m[row, 1]), abs(position_upper_m[row, 1]))
        time_scale = (
            start_time_s[row]
            if abs(start_time_s[row]) >= abs(target_time_s[row])
            else target_time_s[row]
        )
        if maximum_facet_length_m == 0.0:
            valid_budget, padding = True, 0.0
        else:
            valid_budget, padding, _ = _curved_event_budget(
                maximum_facet_length_m,
                geometry_bbox_diagonal_m,
                bound_x,
                bound_y,
                speed_upper,
                root_interval_s[row],
                time_scale,
                geometry_rtol,
                roundoff_ulps,
            )
        lower_x = next_float64(position_lower_m[row, 0] - padding, False)
        lower_y = next_float64(position_lower_m[row, 1] - padding, False)
        upper_x = next_float64(position_upper_m[row, 0] + padding, True)
        upper_y = next_float64(position_upper_m[row, 1] + padding, True)
        finite_query = (
            math.isfinite(lower_x)
            and math.isfinite(lower_y)
            and math.isfinite(upper_x)
            and math.isfinite(upper_y)
        )
        ready[row] = valid_budget and finite_query and math.isfinite(speed_upper)
        if not ready[row]:
            failure_reason[row] = CURVED_FAILURE_INDETERMINATE_EVENT
            lower_x = position_lower_m[row, 0]
            lower_y = position_lower_m[row, 1]
            upper_x = position_upper_m[row, 0]
            upper_y = position_upper_m[row, 1]
        query_lower_m[row, 0] = lower_x
        query_lower_m[row, 1] = lower_y
        query_upper_m[row, 0] = upper_x
        query_upper_m[row, 1] = upper_y


@njit(cache=True, fastmath=False, parallel=False, nogil=True)
def _curved_offset_dot_bounds(
    point_x: float,
    point_y: float,
    origin_x: float,
    origin_y: float,
    direction_x: float,
    direction_y: float,
    roundoff_ulps: int,
) -> tuple[float, float]:
    offset_x, residual_x = _curved_two_diff(point_x, origin_x)
    offset_y, residual_y = _curved_two_diff(point_y, origin_y)
    if not (
        _exact_four_finite(offset_x, offset_y, residual_x, residual_y)
        and math.isfinite(direction_x)
        and math.isfinite(direction_y)
    ):
        return -np.inf, np.inf
    first = offset_x * direction_x
    second = offset_y * direction_y
    residual_first = residual_x * direction_x
    residual_second = residual_y * direction_y
    value = _exact_sum3(
        first,
        second,
        _exact_sum2(residual_first, residual_second),
    )
    scale = _curved_upper_sum(
        _curved_upper_product(
            _curved_upper_sum(abs(offset_x), abs(residual_x)),
            abs(direction_x),
        ),
        _curved_upper_product(
            _curved_upper_sum(abs(offset_y), abs(residual_y)),
            abs(direction_y),
        ),
    )
    if not math.isfinite(value) or not math.isfinite(scale):
        return -np.inf, np.inf
    margin = _curved_roundoff_margin(scale, roundoff_ulps)
    return next_float64(value - margin, False), next_float64(value + margin, True)


@njit(cache=True, fastmath=False, parallel=False, nogil=True)
def _curved_distance_lower_bound(
    first_x: float,
    first_y: float,
    second_x: float,
    second_y: float,
    roundoff_ulps: int,
) -> float:
    separation_x = first_x - second_x
    separation_y = first_y - second_y
    if not _exact_four_finite(separation_x, separation_y, 0.0, 0.0):
        return -np.inf
    distance = _curved_hypot2(separation_x, separation_y)
    scale = _curved_upper_sum(
        _curved_upper_sum(abs(first_x), abs(second_x)),
        _curved_upper_sum(abs(first_y), abs(second_y)),
    )
    if not math.isfinite(distance) or not math.isfinite(scale):
        return -np.inf
    margin = _curved_roundoff_margin(scale, roundoff_ulps)
    return next_float64(distance - margin, False)


@njit(cache=True, fastmath=False, parallel=False, nogil=True)
def _curved_tube_may_reach_supporting_line(
    row: int,
    facet_id: int,
    position_lower_m: FloatArray,
    position_upper_m: FloatArray,
    speed_upper_m_s: FloatArray,
    start_time_s: FloatArray,
    target_time_s: FloatArray,
    root_interval_s: FloatArray,
    geometry_bbox_diagonal_m: float,
    facet_start_m: FloatArray,
    facet_normal: FloatArray,
    facet_length_m: FloatArray,
    geometry_rtol: float,
    roundoff_ulps: int,
) -> bool:
    normal_x = facet_normal[facet_id, 0]
    normal_y = facet_normal[facet_id, 1]
    minimum_x = position_lower_m[row, 0] if normal_x >= 0.0 else position_upper_m[row, 0]
    minimum_y = position_lower_m[row, 1] if normal_y >= 0.0 else position_upper_m[row, 1]
    maximum_x = position_upper_m[row, 0] if normal_x >= 0.0 else position_lower_m[row, 0]
    maximum_y = position_upper_m[row, 1] if normal_y >= 0.0 else position_lower_m[row, 1]
    signed_lower, _ = _curved_offset_dot_bounds(
        minimum_x,
        minimum_y,
        facet_start_m[facet_id, 0],
        facet_start_m[facet_id, 1],
        normal_x,
        normal_y,
        roundoff_ulps,
    )
    _, signed_upper = _curved_offset_dot_bounds(
        maximum_x,
        maximum_y,
        facet_start_m[facet_id, 0],
        facet_start_m[facet_id, 1],
        normal_x,
        normal_y,
        roundoff_ulps,
    )
    bound_x = max(abs(position_lower_m[row, 0]), abs(position_upper_m[row, 0]))
    bound_y = max(abs(position_lower_m[row, 1]), abs(position_upper_m[row, 1]))
    time_scale = (
        start_time_s[row]
        if abs(start_time_s[row]) >= abs(target_time_s[row])
        else target_time_s[row]
    )
    valid, budget, _ = _curved_event_budget(
        facet_length_m[facet_id],
        geometry_bbox_diagonal_m,
        bound_x,
        bound_y,
        speed_upper_m_s[row],
        root_interval_s[row],
        time_scale,
        geometry_rtol,
        roundoff_ulps,
    )
    return valid and signed_lower <= budget and signed_upper >= -budget


@njit(cache=True, fastmath=False, parallel=False, nogil=True)
def _curved_departure_is_certified(
    row: int,
    facet_id: int,
    start_position_m: FloatArray,
    position_lower_m: FloatArray,
    position_upper_m: FloatArray,
    velocity_lower_m_s: FloatArray,
    velocity_upper_m_s: FloatArray,
    speed_upper_m_s: FloatArray,
    start_time_s: FloatArray,
    root_interval_s: FloatArray,
    geometry_bbox_diagonal_m: float,
    facet_start_m: FloatArray,
    facet_end_m: FloatArray,
    facet_normal: FloatArray,
    facet_length_m: FloatArray,
    geometry_rtol: float,
    roundoff_ulps: int,
) -> bool:
    normal_x = facet_normal[facet_id, 0]
    normal_y = facet_normal[facet_id, 1]
    origin_x = facet_start_m[facet_id, 0]
    origin_y = facet_start_m[facet_id, 1]
    valid, budget, _ = _curved_event_budget(
        facet_length_m[facet_id],
        geometry_bbox_diagonal_m,
        start_position_m[row, 0],
        start_position_m[row, 1],
        speed_upper_m_s[row],
        root_interval_s[row],
        start_time_s[row],
        geometry_rtol,
        roundoff_ulps,
    )
    if not valid:
        return False
    signed_lower, signed_upper = _curved_offset_dot_bounds(
        start_position_m[row, 0],
        start_position_m[row, 1],
        origin_x,
        origin_y,
        normal_x,
        normal_y,
        roundoff_ulps,
    )
    if signed_lower < -budget or signed_upper > budget:
        return False
    length = facet_length_m[facet_id]
    tangent_x = (facet_end_m[facet_id, 0] - origin_x) / length
    tangent_y = (facet_end_m[facet_id, 1] - origin_y) / length
    start_clearance, _ = _curved_offset_dot_bounds(
        start_position_m[row, 0],
        start_position_m[row, 1],
        origin_x,
        origin_y,
        tangent_x,
        tangent_y,
        roundoff_ulps,
    )
    end_clearance, _ = _curved_offset_dot_bounds(
        start_position_m[row, 0],
        start_position_m[row, 1],
        facet_end_m[facet_id, 0],
        facet_end_m[facet_id, 1],
        -tangent_x,
        -tangent_y,
        roundoff_ulps,
    )
    if min(start_clearance, end_clearance) <= budget:
        return False
    velocity_x = velocity_upper_m_s[row, 0] if normal_x >= 0.0 else velocity_lower_m_s[row, 0]
    velocity_y = velocity_upper_m_s[row, 1] if normal_y >= 0.0 else velocity_lower_m_s[row, 1]
    normal_velocity = _exact_sum2(normal_x * velocity_x, normal_y * velocity_y)
    velocity_scale = _curved_upper_sum(
        _curved_upper_product(
            abs(normal_x),
            max(abs(velocity_lower_m_s[row, 0]), abs(velocity_upper_m_s[row, 0])),
        ),
        _curved_upper_product(
            abs(normal_y),
            max(abs(velocity_lower_m_s[row, 1]), abs(velocity_upper_m_s[row, 1])),
        ),
    )
    margin = _curved_roundoff_margin(velocity_scale, roundoff_ulps)
    normal_velocity_upper = next_float64(normal_velocity + margin, True)
    return math.isfinite(normal_velocity_upper) and normal_velocity_upper < 0.0


@njit(cache=True, fastmath=False, parallel=False, nogil=True)
def _curved_bernstein_controls_are_inside(
    row: int,
    facet_id: int,
    position_lower_m: FloatArray,
    position_upper_m: FloatArray,
    speed_upper_m_s: FloatArray,
    start_time_s: FloatArray,
    target_time_s: FloatArray,
    root_interval_s: FloatArray,
    position_control_origin_m: FloatArray,
    relative_position_control_lower_m: FloatArray,
    relative_position_control_upper_m: FloatArray,
    geometry_bbox_diagonal_m: float,
    facet_start_m: FloatArray,
    facet_normal: FloatArray,
    facet_length_m: FloatArray,
    geometry_rtol: float,
    roundoff_ulps: int,
) -> bool:
    """Prove one Bernstein path remains strictly inside a facet line band."""

    bound_x = max(abs(position_lower_m[row, 0]), abs(position_upper_m[row, 0]))
    bound_y = max(abs(position_lower_m[row, 1]), abs(position_upper_m[row, 1]))
    time_scale = (
        start_time_s[row]
        if abs(start_time_s[row]) >= abs(target_time_s[row])
        else target_time_s[row]
    )
    valid, budget, _ = _curved_event_budget(
        facet_length_m[facet_id],
        geometry_bbox_diagonal_m,
        bound_x,
        bound_y,
        speed_upper_m_s[row],
        root_interval_s[row],
        time_scale,
        geometry_rtol,
        roundoff_ulps,
    )
    if not valid:
        return False
    normal_x = facet_normal[facet_id, 0]
    normal_y = facet_normal[facet_id, 1]
    _, origin_signed_upper = _curved_offset_dot_bounds(
        position_control_origin_m[row, 0],
        position_control_origin_m[row, 1],
        facet_start_m[facet_id, 0],
        facet_start_m[facet_id, 1],
        normal_x,
        normal_y,
        roundoff_ulps,
    )
    if not math.isfinite(origin_signed_upper):
        return False
    for control in range(4):
        relative_x = (
            relative_position_control_upper_m[row, control, 0]
            if normal_x >= 0.0
            else relative_position_control_lower_m[row, control, 0]
        )
        relative_y = (
            relative_position_control_upper_m[row, control, 1]
            if normal_y >= 0.0
            else relative_position_control_lower_m[row, control, 1]
        )
        _, relative_signed_upper = _curved_offset_dot_bounds(
            relative_x,
            relative_y,
            0.0,
            0.0,
            normal_x,
            normal_y,
            roundoff_ulps,
        )
        signed_upper = _curved_upper_sum(origin_signed_upper, relative_signed_upper)
        if not math.isfinite(signed_upper) or signed_upper >= -budget:
            return False
    return True


@njit(cache=True, fastmath=False, parallel=False, nogil=True)
def _curved_monotone_approach_is_clear(
    row: int,
    facet_id: int,
    end_position_m: FloatArray,
    velocity_lower_m_s: FloatArray,
    velocity_upper_m_s: FloatArray,
    speed_upper_m_s: FloatArray,
    target_time_s: FloatArray,
    root_interval_s: FloatArray,
    geometry_bbox_diagonal_m: float,
    facet_start_m: FloatArray,
    facet_normal: FloatArray,
    facet_length_m: FloatArray,
    geometry_rtol: float,
    roundoff_ulps: int,
) -> bool:
    normal_x = facet_normal[facet_id, 0]
    normal_y = facet_normal[facet_id, 1]
    valid, _, _ = _curved_event_budget(
        facet_length_m[facet_id],
        geometry_bbox_diagonal_m,
        end_position_m[row, 0],
        end_position_m[row, 1],
        speed_upper_m_s[row],
        root_interval_s[row],
        target_time_s[row],
        geometry_rtol,
        roundoff_ulps,
    )
    if not valid:
        return False
    _, signed_upper = _curved_offset_dot_bounds(
        end_position_m[row, 0],
        end_position_m[row, 1],
        facet_start_m[facet_id, 0],
        facet_start_m[facet_id, 1],
        normal_x,
        normal_y,
        roundoff_ulps,
    )
    # Strictly inward endpoints and positive normal velocity certify the whole
    # monotone path. The localization budget is not a physical wall thickness.
    if not math.isfinite(signed_upper) or signed_upper >= 0.0:
        return False
    velocity_x = velocity_lower_m_s[row, 0] if normal_x >= 0.0 else velocity_upper_m_s[row, 0]
    velocity_y = velocity_lower_m_s[row, 1] if normal_y >= 0.0 else velocity_upper_m_s[row, 1]
    normal_velocity = _exact_sum2(normal_x * velocity_x, normal_y * velocity_y)
    velocity_scale = _curved_upper_sum(
        _curved_upper_product(
            abs(normal_x),
            max(abs(velocity_lower_m_s[row, 0]), abs(velocity_upper_m_s[row, 0])),
        ),
        _curved_upper_product(
            abs(normal_y),
            max(abs(velocity_lower_m_s[row, 1]), abs(velocity_upper_m_s[row, 1])),
        ),
    )
    margin = _curved_roundoff_margin(velocity_scale, roundoff_ulps)
    normal_velocity_lower = next_float64(normal_velocity - margin, False)
    return math.isfinite(normal_velocity_lower) and normal_velocity_lower > 0.0


@njit(cache=True, fastmath=False, parallel=False, nogil=True)
def _curved_point_segment_distance(
    point_x: float,
    point_y: float,
    facet_id: int,
    facet_start_m: FloatArray,
    facet_end_m: FloatArray,
    facet_length_m: FloatArray,
) -> float:
    edge_x = facet_end_m[facet_id, 0] - facet_start_m[facet_id, 0]
    edge_y = facet_end_m[facet_id, 1] - facet_start_m[facet_id, 1]
    tangent_x = edge_x / facet_length_m[facet_id]
    tangent_y = edge_y / facet_length_m[facet_id]
    along = _exact_sum2(
        (point_x - facet_start_m[facet_id, 0]) * tangent_x,
        (point_y - facet_start_m[facet_id, 1]) * tangent_y,
    )
    parameter = min(max(along / facet_length_m[facet_id], 0.0), 1.0)
    projected_x = facet_start_m[facet_id, 0] + parameter * edge_x
    projected_y = facet_start_m[facet_id, 1] + parameter * edge_y
    return _curved_hypot2(point_x - projected_x, point_y - projected_y)


@njit(cache=True, fastmath=False, parallel=False, nogil=True)
def _curved_endpoint_is_boundary(
    row: int,
    broad_begin: int,
    broad_end: int,
    broad_candidates: Int64Array,
    end_position_m: FloatArray,
    speed_upper_m_s: FloatArray,
    target_time_s: FloatArray,
    root_interval_s: FloatArray,
    geometry_bbox_diagonal_m: float,
    facet_start_m: FloatArray,
    facet_end_m: FloatArray,
    facet_length_m: FloatArray,
    geometry_rtol: float,
    roundoff_ulps: int,
) -> bool:
    for offset in range(broad_begin, broad_end):
        facet_id = broad_candidates[offset]
        if facet_id < 0:
            continue
        valid, budget, _ = _curved_event_budget(
            facet_length_m[facet_id],
            geometry_bbox_diagonal_m,
            end_position_m[row, 0],
            end_position_m[row, 1],
            speed_upper_m_s[row],
            root_interval_s[row],
            target_time_s[row],
            geometry_rtol,
            roundoff_ulps,
        )
        distance = _curved_point_segment_distance(
            end_position_m[row, 0],
            end_position_m[row, 1],
            facet_id,
            facet_start_m,
            facet_end_m,
            facet_length_m,
        )
        if valid and math.isfinite(distance) and distance <= budget:
            return True
    return False


@njit(cache=True, fastmath=False, parallel=False, nogil=True)
def _curved_piece_is_certified_split(
    row: int,
    facet_id: int,
    position_lower_m: FloatArray,
    position_upper_m: FloatArray,
    chord_deviation_m: FloatArray,
    speed_upper_m_s: FloatArray,
    start_time_s: FloatArray,
    target_time_s: FloatArray,
    root_interval_s: FloatArray,
    geometry_bbox_diagonal_m: float,
    facet_length_m: FloatArray,
    geometry_rtol: float,
    roundoff_ulps: int,
) -> bool:
    bound_x = max(abs(position_lower_m[row, 0]), abs(position_upper_m[row, 0]))
    bound_y = max(abs(position_lower_m[row, 1]), abs(position_upper_m[row, 1]))
    time_scale = (
        start_time_s[row]
        if abs(start_time_s[row]) >= abs(target_time_s[row])
        else target_time_s[row]
    )
    valid, position_budget, time_budget = _curved_event_budget(
        facet_length_m[facet_id],
        geometry_bbox_diagonal_m,
        bound_x,
        bound_y,
        speed_upper_m_s[row],
        root_interval_s[row],
        time_scale,
        geometry_rtol,
        roundoff_ulps,
    )
    if not valid:
        return False
    deviation_radius = _curved_hypot2(chord_deviation_m[row, 0], chord_deviation_m[row, 1])
    if deviation_radius <= position_budget:
        return False
    span_x = position_upper_m[row, 0] - position_lower_m[row, 0]
    span_y = position_upper_m[row, 1] - position_lower_m[row, 1]
    tube_diameter = _curved_hypot2(span_x, span_y)
    interval_s = target_time_s[row] - start_time_s[row]
    return interval_s > time_budget or tube_diameter > position_budget


@njit(cache=True, fastmath=False, parallel=False, nogil=True)
def _curved_chord(
    row: int,
    start_position_m: FloatArray,
    end_position_m: FloatArray,
    start_time_s: FloatArray,
    target_time_s: FloatArray,
) -> tuple[bool, float, float, float, float, float, float]:
    interval_s = target_time_s[row] - start_time_s[row]
    endpoint_x = end_position_m[row, 0] - start_position_m[row, 0]
    endpoint_y = end_position_m[row, 1] - start_position_m[row, 1]
    velocity_x = endpoint_x / interval_s
    velocity_y = endpoint_y / interval_s
    displacement_x = interval_s * velocity_x
    displacement_y = interval_s * velocity_y
    error_x = next_float64(abs(displacement_x - endpoint_x), True)
    error_y = next_float64(abs(displacement_y - endpoint_y), True)
    valid = (
        _exact_four_finite(velocity_x, velocity_y, displacement_x, displacement_y)
        and math.isfinite(error_x)
        and math.isfinite(error_y)
    )
    return valid, velocity_x, velocity_y, displacement_x, displacement_y, error_x, error_y


@njit(cache=True, fastmath=False, parallel=False, nogil=True)
def _curved_project_boundary_hit(
    row: int,
    facet_id: int,
    end_position_m: FloatArray,
    speed_upper_m_s: FloatArray,
    target_time_s: FloatArray,
    root_interval_s: FloatArray,
    geometry_bbox_diagonal_m: float,
    facet_start_m: FloatArray,
    facet_end_m: FloatArray,
    facet_length_m: FloatArray,
    geometry_rtol: float,
    roundoff_ulps: int,
) -> tuple[bool, float, float, float, float, float]:
    length = facet_length_m[facet_id]
    edge_x = facet_end_m[facet_id, 0] - facet_start_m[facet_id, 0]
    edge_y = facet_end_m[facet_id, 1] - facet_start_m[facet_id, 1]
    tangent_x = edge_x / length
    tangent_y = edge_y / length
    offset_x = end_position_m[row, 0] - facet_start_m[facet_id, 0]
    offset_y = end_position_m[row, 1] - facet_start_m[facet_id, 1]
    distance_along = _exact_sum2(offset_x * tangent_x, offset_y * tangent_y)
    parameter = min(max(distance_along / length, 0.0), 1.0)
    position_x = facet_start_m[facet_id, 0] + parameter * edge_x
    position_y = facet_start_m[facet_id, 1] + parameter * edge_y
    residual = _curved_hypot2(
        end_position_m[row, 0] - position_x,
        end_position_m[row, 1] - position_y,
    )
    valid, position_budget, time_budget = _curved_event_budget(
        length,
        geometry_bbox_diagonal_m,
        position_x,
        position_y,
        speed_upper_m_s[row],
        root_interval_s[row],
        target_time_s[row],
        geometry_rtol,
        roundoff_ulps,
    )
    accepted = valid and math.isfinite(residual) and residual <= position_budget
    return accepted, position_x, position_y, position_budget, time_budget, residual


@njit(cache=True, fastmath=False, parallel=False, nogil=True)
def _curved_transverse_position_radius(
    interval_s: float,
    time_radius_s: float,
    displacement_x: float,
    displacement_y: float,
    component_deviation_x: float,
    component_deviation_y: float,
    hit_residual_m: float,
) -> float:
    time_fraction = _curved_upper_quotient(time_radius_s, interval_s)
    error_x = _curved_upper_sum(
        component_deviation_x,
        _curved_upper_product(abs(displacement_x), time_fraction),
    )
    error_y = _curved_upper_sum(
        component_deviation_y,
        _curved_upper_product(abs(displacement_y), time_fraction),
    )
    component_radius = next_float64(_curved_hypot2(error_x, error_y), True)
    return _curved_upper_sum(component_radius, hit_residual_m)


@njit(cache=True, fastmath=False, parallel=False, nogil=True)
def _curved_transverse_residual(
    row: int,
    facet_id: int,
    hit_time_s: float,
    hit_x: float,
    hit_y: float,
    hit_residual_m: float,
    position_budget_m: float,
    time_budget_s: float,
    displacement_x: float,
    displacement_y: float,
    roundtrip_error_x: float,
    roundtrip_error_y: float,
    start_position_m: FloatArray,
    end_position_m: FloatArray,
    start_time_s: FloatArray,
    target_time_s: FloatArray,
    chord_deviation_m: FloatArray,
    facet_start_m: FloatArray,
    facet_end_m: FloatArray,
    facet_normal: FloatArray,
    roundoff_ulps: int,
) -> tuple[bool, float]:
    normal_x = facet_normal[facet_id, 0]
    normal_y = facet_normal[facet_id, 1]
    _, start_upper = _curved_offset_dot_bounds(
        start_position_m[row, 0],
        start_position_m[row, 1],
        facet_start_m[facet_id, 0],
        facet_start_m[facet_id, 1],
        normal_x,
        normal_y,
        roundoff_ulps,
    )
    end_lower, _ = _curved_offset_dot_bounds(
        end_position_m[row, 0],
        end_position_m[row, 1],
        facet_start_m[facet_id, 0],
        facet_start_m[facet_id, 1],
        normal_x,
        normal_y,
        roundoff_ulps,
    )
    if start_upper >= -position_budget_m or end_lower <= position_budget_m:
        return False, 0.0
    normal_progress = _exact_sum2(displacement_x * normal_x, displacement_y * normal_y)
    product_scale = _curved_upper_sum(
        _curved_upper_product(abs(displacement_x), abs(normal_x)),
        _curved_upper_product(abs(displacement_y), abs(normal_y)),
    )
    progress_error = _curved_roundoff_margin(product_scale, roundoff_ulps)
    progress_lower = next_float64(normal_progress - progress_error, False)
    if not math.isfinite(progress_lower) or progress_lower <= 0.0:
        return False, 0.0
    component_deviation_x = _curved_upper_sum(
        chord_deviation_m[row, 0],
        roundtrip_error_x,
    )
    component_deviation_y = _curved_upper_sum(
        chord_deviation_m[row, 1],
        roundtrip_error_y,
    )
    normal_deviation = _curved_upper_sum(
        _curved_upper_product(abs(normal_x), component_deviation_x),
        _curved_upper_product(abs(normal_y), component_deviation_y),
    )
    normal_uncertainty = _curved_upper_sum(normal_deviation, hit_residual_m)
    interval_s = target_time_s[row] - start_time_s[row]
    time_radius = _curved_upper_quotient(
        _curved_upper_product(interval_s, normal_uncertainty),
        progress_lower,
    )
    bracket_lower = next_float64(hit_time_s - time_radius, False)
    bracket_upper = next_float64(hit_time_s + time_radius, True)
    if (
        not math.isfinite(time_radius)
        or time_radius > time_budget_s
        or bracket_lower <= start_time_s[row]
        or bracket_upper > target_time_s[row]
    ):
        return False, 0.0
    position_radius = _curved_transverse_position_radius(
        interval_s,
        time_radius,
        displacement_x,
        displacement_y,
        component_deviation_x,
        component_deviation_y,
        hit_residual_m,
    )
    if not math.isfinite(position_radius) or position_radius > position_budget_m:
        return False, 0.0
    clearance_required = _curved_upper_sum(position_radius, position_budget_m)
    start_clearance = _curved_distance_lower_bound(
        hit_x,
        hit_y,
        facet_start_m[facet_id, 0],
        facet_start_m[facet_id, 1],
        roundoff_ulps,
    )
    end_clearance = _curved_distance_lower_bound(
        hit_x,
        hit_y,
        facet_end_m[facet_id, 0],
        facet_end_m[facet_id, 1],
        roundoff_ulps,
    )
    if min(start_clearance, end_clearance) <= clearance_required:
        return False, 0.0
    return True, position_radius


@njit(cache=True, fastmath=False, parallel=False, nogil=True)
def _curved_wall_facet_is_retained(
    row: int,
    facet_id: int,
    start_position_m: FloatArray,
    end_position_m: FloatArray,
    position_lower_m: FloatArray,
    position_upper_m: FloatArray,
    velocity_lower_m_s: FloatArray,
    velocity_upper_m_s: FloatArray,
    start_time_s: FloatArray,
    target_time_s: FloatArray,
    root_interval_s: FloatArray,
    certify_start_contact_departure: NDArray[np.bool_],
    certify_monotone_approach: bool,
    use_position_controls: NDArray[np.bool_],
    position_control_origin_m: FloatArray,
    relative_position_control_lower_m: FloatArray,
    relative_position_control_upper_m: FloatArray,
    speed_upper_m_s: FloatArray,
    geometry_bbox_diagonal_m: float,
    facet_start_m: FloatArray,
    facet_end_m: FloatArray,
    facet_normal: FloatArray,
    facet_length_m: FloatArray,
    geometry_rtol: float,
    roundoff_ulps: int,
) -> tuple[bool, bool]:
    if use_position_controls[row] and _curved_bernstein_controls_are_inside(
        row,
        facet_id,
        position_lower_m,
        position_upper_m,
        speed_upper_m_s,
        start_time_s,
        target_time_s,
        root_interval_s,
        position_control_origin_m,
        relative_position_control_lower_m,
        relative_position_control_upper_m,
        geometry_bbox_diagonal_m,
        facet_start_m,
        facet_normal,
        facet_length_m,
        geometry_rtol,
        roundoff_ulps,
    ):
        return False, False
    if certify_monotone_approach and _curved_monotone_approach_is_clear(
        row,
        facet_id,
        end_position_m,
        velocity_lower_m_s,
        velocity_upper_m_s,
        speed_upper_m_s,
        target_time_s,
        root_interval_s,
        geometry_bbox_diagonal_m,
        facet_start_m,
        facet_normal,
        facet_length_m,
        geometry_rtol,
        roundoff_ulps,
    ):
        return False, False
    if not _curved_tube_may_reach_supporting_line(
        row,
        facet_id,
        position_lower_m,
        position_upper_m,
        speed_upper_m_s,
        start_time_s,
        target_time_s,
        root_interval_s,
        geometry_bbox_diagonal_m,
        facet_start_m,
        facet_normal,
        facet_length_m,
        geometry_rtol,
        roundoff_ulps,
    ):
        return False, False
    departing = certify_start_contact_departure[row] and _curved_departure_is_certified(
        row,
        facet_id,
        start_position_m,
        position_lower_m,
        position_upper_m,
        velocity_lower_m_s,
        velocity_upper_m_s,
        speed_upper_m_s,
        start_time_s,
        root_interval_s,
        geometry_bbox_diagonal_m,
        facet_start_m,
        facet_end_m,
        facet_normal,
        facet_length_m,
        geometry_rtol,
        roundoff_ulps,
    )
    return not departing, departing


@njit(cache=True, fastmath=False, parallel=False, nogil=True)
def _curved_wall_localization(  # pyrefly: ignore [bad-return]
    row: int,
    facet_id: int,
    start_position_m: FloatArray,
    end_position_m: FloatArray,
    start_time_s: FloatArray,
    target_time_s: FloatArray,
    root_interval_s: FloatArray,
    speed_upper_m_s: FloatArray,
    volume_inside: NDArray[np.bool_],
    broad_offsets: Int64Array,
    broad_candidates: Int64Array,
    geometry_bbox_diagonal_m: float,
    facet_start_m: FloatArray,
    facet_end_m: FloatArray,
    facet_length_m: FloatArray,
    geometry_rtol: float,
    roundoff_ulps: int,
) -> tuple[np.uint8, float, float, float, float, float, float]:
    endpoint_boundary = _curved_endpoint_is_boundary(
        row,
        broad_offsets[row],
        broad_offsets[row + 1],
        broad_candidates,
        end_position_m,
        speed_upper_m_s,
        target_time_s,
        root_interval_s,
        geometry_bbox_diagonal_m,
        facet_start_m,
        facet_end_m,
        facet_length_m,
        geometry_rtol,
        roundoff_ulps,
    )
    if not endpoint_boundary and volume_inside[row]:
        return CURVED_STATUS_SPLIT, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
    chord = _curved_chord(
        row,
        start_position_m,
        end_position_m,
        start_time_s,
        target_time_s,
    )
    if not chord[0]:
        return CURVED_STATUS_SPLIT, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
    interval_s = target_time_s[row] - start_time_s[row]
    line = _exact_line_facet_hit(
        facet_id,
        start_position_m[row, 0],
        start_position_m[row, 1],
        chord[3],
        chord[4],
        _curved_hypot2(chord[1], chord[2]),
        start_time_s[row],
        interval_s,
        geometry_bbox_diagonal_m,
        facet_start_m,
        facet_end_m,
        facet_length_m,
        geometry_rtol,
        roundoff_ulps,
    )
    if line[1]:
        hit_time, hit_x, hit_y, hit_residual = line[2], line[3], line[4], line[7]
    else:
        if not endpoint_boundary:
            return CURVED_STATUS_SPLIT, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
        projected = _curved_project_boundary_hit(
            row,
            facet_id,
            end_position_m,
            speed_upper_m_s,
            target_time_s,
            root_interval_s,
            geometry_bbox_diagonal_m,
            facet_start_m,
            facet_end_m,
            facet_length_m,
            geometry_rtol,
            roundoff_ulps,
        )
        if not projected[0]:
            return CURVED_STATUS_SPLIT, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
        hit_time = target_time_s[row]
        hit_x, hit_y, hit_residual = projected[1], projected[2], projected[5]
    valid, position_budget, time_budget = _curved_event_budget(
        facet_length_m[facet_id],
        geometry_bbox_diagonal_m,
        hit_x,
        hit_y,
        speed_upper_m_s[row],
        root_interval_s[row],
        hit_time,
        geometry_rtol,
        roundoff_ulps,
    )
    if not valid:
        return CURVED_STATUS_SPLIT, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
    return CURVED_STATUS_WALL, hit_time, hit_x, hit_y, position_budget, time_budget, hit_residual


@njit(cache=True, fastmath=False, parallel=False, nogil=True)
def _certify_curved_wall_facet_hit(
    row: int,
    facet_id: int,
    start_position_m: FloatArray,
    end_position_m: FloatArray,
    position_lower_m: FloatArray,
    position_upper_m: FloatArray,
    start_time_s: FloatArray,
    target_time_s: FloatArray,
    root_interval_s: FloatArray,
    chord_deviation_m: FloatArray,
    chord_deviation_valid: NDArray[np.bool_],
    speed_upper_m_s: FloatArray,
    volume_inside: NDArray[np.bool_],
    broad_offsets: Int64Array,
    broad_candidates: Int64Array,
    geometry_bbox_diagonal_m: float,
    facet_start_m: FloatArray,
    facet_end_m: FloatArray,
    facet_normal: FloatArray,
    facet_length_m: FloatArray,
    geometry_rtol: float,
    roundoff_ulps: int,
) -> tuple[np.uint8, float, float, float, float, float, float]:
    if chord_deviation_valid[row] and _curved_piece_is_certified_split(
        row,
        facet_id,
        position_lower_m,
        position_upper_m,
        chord_deviation_m,
        speed_upper_m_s,
        start_time_s,
        target_time_s,
        root_interval_s,
        geometry_bbox_diagonal_m,
        facet_length_m,
        geometry_rtol,
        roundoff_ulps,
    ):
        return CURVED_STATUS_SPLIT, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
    localized = _curved_wall_localization(
        row,
        facet_id,
        start_position_m,
        end_position_m,
        start_time_s,
        target_time_s,
        root_interval_s,
        speed_upper_m_s,
        volume_inside,
        broad_offsets,
        broad_candidates,
        geometry_bbox_diagonal_m,
        facet_start_m,
        facet_end_m,
        facet_length_m,
        geometry_rtol,
        roundoff_ulps,
    )
    if localized[0] != CURVED_STATUS_WALL:
        return CURVED_STATUS_SPLIT, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
    hit_time, hit_x, hit_y = localized[1], localized[2], localized[3]
    position_budget, time_budget, hit_residual = localized[4], localized[5], localized[6]
    chord = _curved_chord(row, start_position_m, end_position_m, start_time_s, target_time_s)
    if chord_deviation_valid[row]:
        transverse, transverse_residual = _curved_transverse_residual(
            row,
            facet_id,
            hit_time,
            hit_x,
            hit_y,
            hit_residual,
            position_budget,
            time_budget,
            chord[3],
            chord[4],
            chord[5],
            chord[6],
            start_position_m,
            end_position_m,
            start_time_s,
            target_time_s,
            chord_deviation_m,
            facet_start_m,
            facet_end_m,
            facet_normal,
            roundoff_ulps,
        )
        if transverse:
            return (
                CURVED_STATUS_WALL,
                hit_time,
                hit_x,
                hit_y,
                position_budget,
                time_budget,
                transverse_residual,
            )
    span_x = position_upper_m[row, 0] - position_lower_m[row, 0]
    span_y = position_upper_m[row, 1] - position_lower_m[row, 1]
    tube_diameter = next_float64(_curved_hypot2(span_x, span_y), True)
    interval_s = target_time_s[row] - start_time_s[row]
    if interval_s > time_budget or tube_diameter > position_budget:
        return CURVED_STATUS_SPLIT, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
    return (
        CURVED_STATUS_WALL,
        hit_time,
        hit_x,
        hit_y,
        position_budget,
        time_budget,
        max(hit_residual, tube_diameter),
    )


@njit(cache=True, fastmath=False, parallel=False, nogil=True)
def _find_first_curved_wall_hit(  # pyrefly: ignore [bad-return]
    row: int,
    start_position_m: FloatArray,
    end_position_m: FloatArray,
    position_lower_m: FloatArray,
    position_upper_m: FloatArray,
    velocity_lower_m_s: FloatArray,
    velocity_upper_m_s: FloatArray,
    start_time_s: FloatArray,
    target_time_s: FloatArray,
    root_interval_s: FloatArray,
    certify_start_contact_departure: NDArray[np.bool_],
    certify_monotone_approach: bool,
    use_position_controls: NDArray[np.bool_],
    position_control_origin_m: FloatArray,
    relative_position_control_lower_m: FloatArray,
    relative_position_control_upper_m: FloatArray,
    chord_deviation_m: FloatArray,
    chord_deviation_valid: NDArray[np.bool_],
    speed_upper_m_s: FloatArray,
    volume_inside: NDArray[np.bool_],
    broad_offsets: Int64Array,
    broad_candidate_ids: Int64Array,
    selected_candidates: Int64Array,
    geometry_bbox_diagonal_m: float,
    facet_start_m: FloatArray,
    facet_end_m: FloatArray,
    facet_normal: FloatArray,
    facet_length_m: FloatArray,
    facet_contact_enabled: NDArray[np.bool_],
    geometry_rtol: float,
    roundoff_ulps: int,
) -> tuple[np.uint8, bool, int, float, float, float, float, float, float]:
    departure_certified = False
    primary_facet = -1
    first_time = 0.0
    first_x = 0.0
    first_y = 0.0
    first_position_budget = 0.0
    first_time_budget = 0.0
    first_residual = 0.0
    for offset in range(broad_offsets[row], broad_offsets[row + 1]):
        facet_id = broad_candidate_ids[offset]
        if not facet_contact_enabled[facet_id]:
            selected_candidates[offset] = -1
            continue
        retained, departing = _curved_wall_facet_is_retained(
            row,
            facet_id,
            start_position_m,
            end_position_m,
            position_lower_m,
            position_upper_m,
            velocity_lower_m_s,
            velocity_upper_m_s,
            start_time_s,
            target_time_s,
            root_interval_s,
            certify_start_contact_departure,
            certify_monotone_approach,
            use_position_controls,
            position_control_origin_m,
            relative_position_control_lower_m,
            relative_position_control_upper_m,
            speed_upper_m_s,
            geometry_bbox_diagonal_m,
            facet_start_m,
            facet_end_m,
            facet_normal,
            facet_length_m,
            geometry_rtol,
            roundoff_ulps,
        )
        departure_certified |= departing
        if not retained:
            selected_candidates[offset] = -1
            continue
        candidate = _certify_curved_wall_facet_hit(
            row,
            facet_id,
            start_position_m,
            end_position_m,
            position_lower_m,
            position_upper_m,
            start_time_s,
            target_time_s,
            root_interval_s,
            chord_deviation_m,
            chord_deviation_valid,
            speed_upper_m_s,
            volume_inside,
            broad_offsets,
            broad_candidate_ids,
            geometry_bbox_diagonal_m,
            facet_start_m,
            facet_end_m,
            facet_normal,
            facet_length_m,
            geometry_rtol,
            roundoff_ulps,
        )
        if candidate[0] != CURVED_STATUS_WALL:
            return CURVED_STATUS_SPLIT, departure_certified, -1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
        if (
            primary_facet < 0
            or candidate[1] < first_time
            or (candidate[1] == first_time and facet_id < primary_facet)
        ):
            primary_facet = facet_id
            first_time = candidate[1]
            first_x = candidate[2]
            first_y = candidate[3]
            first_position_budget = candidate[4]
            first_time_budget = candidate[5]
            first_residual = candidate[6]
    if primary_facet < 0:
        return CURVED_STATUS_CLEAR, departure_certified, -1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
    return (
        CURVED_STATUS_WALL,
        departure_certified,
        primary_facet,
        first_time,
        first_x,
        first_y,
        first_position_budget,
        first_time_budget,
        first_residual,
    )


@njit(cache=True, fastmath=False, parallel=False, nogil=True)
def _curved_shared_node_coordinates(
    first_facet_id: int,
    candidate_facet_id: int,
    facet_start_m: FloatArray,
    facet_end_m: FloatArray,
    facet_node_ids: Int64Array,
) -> tuple[bool, float, float]:
    if candidate_facet_id == first_facet_id:
        return False, 0.0, 0.0
    first_node0 = facet_node_ids[first_facet_id, 0]
    first_node1 = facet_node_ids[first_facet_id, 1]
    candidate_node0 = facet_node_ids[candidate_facet_id, 0]
    candidate_node1 = facet_node_ids[candidate_facet_id, 1]
    if first_node0 == candidate_node0 or first_node0 == candidate_node1:
        node_x = facet_start_m[first_facet_id, 0]
        node_y = facet_start_m[first_facet_id, 1]
    elif first_node1 == candidate_node0 or first_node1 == candidate_node1:
        node_x = facet_end_m[first_facet_id, 0]
        node_y = facet_end_m[first_facet_id, 1]
    else:
        return False, 0.0, 0.0
    return True, node_x, node_y


@njit(cache=True, fastmath=False, parallel=False, nogil=True)
def _curved_velocity_targets_node(
    row: int,
    node_x: float,
    node_y: float,
    first_position_budget: float,
    start_position_m: FloatArray,
    velocity_lower_m_s: FloatArray,
    velocity_upper_m_s: FloatArray,
    start_time_s: FloatArray,
    target_time_s: FloatArray,
    chord_deviation_m: FloatArray,
    roundoff_ulps: int,
) -> bool:
    velocity_x = 0.5 * (velocity_lower_m_s[row, 0] + velocity_upper_m_s[row, 0])
    velocity_y = 0.5 * (velocity_lower_m_s[row, 1] + velocity_upper_m_s[row, 1])
    speed_squared = _exact_sum2(velocity_x * velocity_x, velocity_y * velocity_y)
    if not math.isfinite(speed_squared) or speed_squared <= 0.0:
        return False
    offset_x = node_x - start_position_m[row, 0]
    offset_y = node_y - start_position_m[row, 1]
    time_offset = (
        _exact_sum2(
            offset_x * velocity_x,
            offset_y * velocity_y,
        )
        / speed_squared
    )
    if not math.isfinite(time_offset) or time_offset < 0.0:
        return False
    speed = _curved_hypot2(velocity_x, velocity_y)
    path_length = time_offset * speed
    interval_s = target_time_s[row] - start_time_s[row]
    extension = max(time_offset - interval_s, 0.0) * speed
    if not math.isfinite(extension) or extension > _curved_upper_product(
        2.0,
        first_position_budget,
    ):
        return False
    projected_x = start_position_m[row, 0] + time_offset * velocity_x
    projected_y = start_position_m[row, 1] + time_offset * velocity_y
    transverse_residual = _curved_hypot2(projected_x - node_x, projected_y - node_y)
    velocity_radius = 0.5 * _curved_hypot2(
        velocity_upper_m_s[row, 0] - velocity_lower_m_s[row, 0],
        velocity_upper_m_s[row, 1] - velocity_lower_m_s[row, 1],
    )
    chord_radius = _curved_hypot2(
        chord_deviation_m[row, 0],
        chord_deviation_m[row, 1],
    )
    scale = max(
        path_length,
        abs(node_x),
        abs(node_y),
        abs(projected_x),
        abs(projected_y),
    )
    path_radius = _curved_upper_sum(
        chord_radius,
        _curved_upper_sum(
            _curved_upper_product(time_offset, velocity_radius),
            _curved_roundoff_margin(scale, roundoff_ulps),
        ),
    )
    return math.isfinite(transverse_residual) and transverse_residual <= path_radius


@njit(cache=True, fastmath=False, parallel=False, nogil=True)
def _curved_shared_node_is_path_ambiguous(
    row: int,
    first_facet_id: int,
    candidate_facet_id: int,
    first_x: float,
    first_y: float,
    first_position_budget: float,
    start_position_m: FloatArray,
    velocity_lower_m_s: FloatArray,
    velocity_upper_m_s: FloatArray,
    start_time_s: FloatArray,
    target_time_s: FloatArray,
    chord_deviation_m: FloatArray,
    chord_deviation_valid: NDArray[np.bool_],
    facet_start_m: FloatArray,
    facet_end_m: FloatArray,
    facet_node_ids: Int64Array,
    roundoff_ulps: int,
) -> tuple[bool, float]:
    shared = _curved_shared_node_coordinates(
        first_facet_id,
        candidate_facet_id,
        facet_start_m,
        facet_end_m,
        facet_node_ids,
    )
    if not shared[0] or not chord_deviation_valid[row]:
        return False, 0.0
    node_distance = _curved_hypot2(first_x - shared[1], first_y - shared[2])
    if not math.isfinite(node_distance) or node_distance > first_position_budget:
        return False, 0.0
    if not _curved_velocity_targets_node(
        row,
        shared[1],
        shared[2],
        first_position_budget,
        start_position_m,
        velocity_lower_m_s,
        velocity_upper_m_s,
        start_time_s,
        target_time_s,
        chord_deviation_m,
        roundoff_ulps,
    ):
        return False, 0.0
    return True, node_distance


@njit(cache=True, fastmath=False, parallel=False, nogil=True)
def _collect_simultaneous_curved_hits(  # pyrefly: ignore [bad-return]
    row: int,
    first_facet_id: int,
    first_time: float,
    first_x: float,
    first_y: float,
    first_position_budget: float,
    first_time_budget: float,
    first_residual: float,
    start_position_m: FloatArray,
    end_position_m: FloatArray,
    velocity_lower_m_s: FloatArray,
    velocity_upper_m_s: FloatArray,
    position_lower_m: FloatArray,
    position_upper_m: FloatArray,
    start_time_s: FloatArray,
    target_time_s: FloatArray,
    root_interval_s: FloatArray,
    chord_deviation_m: FloatArray,
    chord_deviation_valid: NDArray[np.bool_],
    speed_upper_m_s: FloatArray,
    volume_inside: NDArray[np.bool_],
    broad_offsets: Int64Array,
    broad_candidate_ids: Int64Array,
    selected_candidates: Int64Array,
    geometry_bbox_diagonal_m: float,
    facet_start_m: FloatArray,
    facet_end_m: FloatArray,
    facet_normal: FloatArray,
    facet_length_m: FloatArray,
    facet_node_ids: Int64Array,
    facet_contact_enabled: NDArray[np.bool_],
    geometry_rtol: float,
    roundoff_ulps: int,
) -> tuple[bool, int, float, float, float]:
    count = 0
    position_budget = first_position_budget
    time_budget = first_time_budget
    residual = first_residual
    common_node0 = facet_node_ids[first_facet_id, 0]
    common_node1 = facet_node_ids[first_facet_id, 1]
    for offset in range(broad_offsets[row], broad_offsets[row + 1]):
        facet_id = broad_candidate_ids[offset]
        if not facet_contact_enabled[facet_id]:
            selected_candidates[offset] = -1
            continue
        candidate = _certify_curved_wall_facet_hit(
            row,
            facet_id,
            start_position_m,
            end_position_m,
            position_lower_m,
            position_upper_m,
            start_time_s,
            target_time_s,
            root_interval_s,
            chord_deviation_m,
            chord_deviation_valid,
            speed_upper_m_s,
            volume_inside,
            broad_offsets,
            broad_candidate_ids,
            geometry_bbox_diagonal_m,
            facet_start_m,
            facet_end_m,
            facet_normal,
            facet_length_m,
            geometry_rtol,
            roundoff_ulps,
        )
        candidate_node0 = facet_node_ids[facet_id, 0]
        candidate_node1 = facet_node_ids[facet_id, 1]
        node_ambiguity = _curved_shared_node_is_path_ambiguous(
            row,
            first_facet_id,
            facet_id,
            first_x,
            first_y,
            first_position_budget,
            start_position_m,
            velocity_lower_m_s,
            velocity_upper_m_s,
            start_time_s,
            target_time_s,
            chord_deviation_m,
            chord_deviation_valid,
            facet_start_m,
            facet_end_m,
            facet_node_ids,
            roundoff_ulps,
        )
        node_ambiguous = node_ambiguity[0]
        simultaneous = node_ambiguous or (
            candidate[0] == CURVED_STATUS_WALL
            and _hits_are_simultaneous(
                candidate[1],
                candidate[2],
                candidate[3],
                candidate[4],
                candidate[5],
                first_time,
                first_x,
                first_y,
                first_position_budget,
                first_time_budget,
            )
        )
        if not simultaneous:
            selected_candidates[offset] = -1
            continue
        selected_candidates[offset] = facet_id
        if common_node0 != candidate_node0 and common_node0 != candidate_node1:
            common_node0 = -1
        if common_node1 != candidate_node0 and common_node1 != candidate_node1:
            common_node1 = -1
        if common_node0 < 0 and common_node1 < 0:
            return False, 0, 0.0, 0.0, 0.0
        count += 1
        if node_ambiguous:
            position_budget = max(position_budget, node_ambiguity[1])
        if candidate[0] == CURVED_STATUS_WALL:
            position_budget = max(position_budget, candidate[4])
            time_budget = max(time_budget, candidate[5])
            residual = max(residual, candidate[6])
    return count > 0, count, position_budget, time_budget, residual


@njit(cache=True, fastmath=False, parallel=False, nogil=True)
def _curved_wall_decision(
    row: int,
    start_position_m: FloatArray,
    end_position_m: FloatArray,
    position_lower_m: FloatArray,
    position_upper_m: FloatArray,
    velocity_lower_m_s: FloatArray,
    velocity_upper_m_s: FloatArray,
    start_time_s: FloatArray,
    target_time_s: FloatArray,
    root_interval_s: FloatArray,
    certify_start_contact_departure: NDArray[np.bool_],
    certify_monotone_approach: bool,
    use_position_controls: NDArray[np.bool_],
    position_control_origin_m: FloatArray,
    relative_position_control_lower_m: FloatArray,
    relative_position_control_upper_m: FloatArray,
    chord_deviation_m: FloatArray,
    chord_deviation_valid: NDArray[np.bool_],
    speed_upper_m_s: FloatArray,
    volume_inside: NDArray[np.bool_],
    broad_offsets: Int64Array,
    broad_candidate_ids: Int64Array,
    selected_candidates: Int64Array,
    geometry_bbox_diagonal_m: float,
    facet_start_m: FloatArray,
    facet_end_m: FloatArray,
    facet_normal: FloatArray,
    facet_length_m: FloatArray,
    facet_node_ids: Int64Array,
    facet_contact_enabled: NDArray[np.bool_],
    geometry_rtol: float,
    roundoff_ulps: int,
) -> tuple[np.uint8, bool, int, float, float, float, float, float, float, int]:
    first = _find_first_curved_wall_hit(
        row,
        start_position_m,
        end_position_m,
        position_lower_m,
        position_upper_m,
        velocity_lower_m_s,
        velocity_upper_m_s,
        start_time_s,
        target_time_s,
        root_interval_s,
        certify_start_contact_departure,
        certify_monotone_approach,
        use_position_controls,
        position_control_origin_m,
        relative_position_control_lower_m,
        relative_position_control_upper_m,
        chord_deviation_m,
        chord_deviation_valid,
        speed_upper_m_s,
        volume_inside,
        broad_offsets,
        broad_candidate_ids,
        selected_candidates,
        geometry_bbox_diagonal_m,
        facet_start_m,
        facet_end_m,
        facet_normal,
        facet_length_m,
        facet_contact_enabled,
        geometry_rtol,
        roundoff_ulps,
    )
    if first[0] != CURVED_STATUS_WALL:
        return (*first, 0)
    simultaneous = _collect_simultaneous_curved_hits(
        row,
        first[2],
        first[3],
        first[4],
        first[5],
        first[6],
        first[7],
        first[8],
        start_position_m,
        end_position_m,
        velocity_lower_m_s,
        velocity_upper_m_s,
        position_lower_m,
        position_upper_m,
        start_time_s,
        target_time_s,
        root_interval_s,
        chord_deviation_m,
        chord_deviation_valid,
        speed_upper_m_s,
        volume_inside,
        broad_offsets,
        broad_candidate_ids,
        selected_candidates,
        geometry_bbox_diagonal_m,
        facet_start_m,
        facet_end_m,
        facet_normal,
        facet_length_m,
        facet_node_ids,
        facet_contact_enabled,
        geometry_rtol,
        roundoff_ulps,
    )
    if not simultaneous[0]:
        return CURVED_STATUS_SPLIT, first[1], -1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0
    return (
        CURVED_STATUS_WALL,
        first[1],
        first[2],
        first[3],
        first[4],
        first[5],
        simultaneous[2],
        simultaneous[3],
        simultaneous[4],
        simultaneous[1],
    )


@njit(cache=True, fastmath=False, parallel=False, nogil=True)
def _curved_radial_direction(
    lower_velocity_m_s: float,
    upper_velocity_m_s: float,
    roundoff_ulps: int,
) -> tuple[int, float]:
    margin = _curved_roundoff_margin(
        max(abs(lower_velocity_m_s), abs(upper_velocity_m_s)),
        roundoff_ulps,
    )
    lower = next_float64(lower_velocity_m_s - margin, False)
    upper = next_float64(upper_velocity_m_s + margin, True)
    if lower > 0.0:
        return 1, lower
    if upper < 0.0:
        return -1, -upper
    return 0, 0.0


@njit(cache=True, fastmath=False, parallel=False, nogil=True)
def _curved_axis_start_status(
    start_radius_m: float,
    start_radial_velocity_m_s: float,
    end_radius_m: float,
    end_radial_velocity_m_s: float,
    radial_direction: int,
) -> np.uint8:
    if start_radius_m != 0.0:
        return np.uint8(0)
    if start_radial_velocity_m_s < 0.0:
        return CURVED_STATUS_AXIS
    if start_radial_velocity_m_s == 0.0 and end_radius_m == 0.0 and end_radial_velocity_m_s == 0.0:
        return CURVED_STATUS_CLEAR
    if start_radial_velocity_m_s > 0.0 and radial_direction == 1:
        return CURVED_STATUS_CLEAR
    return CURVED_STATUS_SPLIT


@njit(cache=True, fastmath=False, parallel=False, nogil=True)
def _curved_localize_axis_crossing(
    row: int,
    radial_speed_lower_m_s: float,
    position_budget_m: float,
    time_budget_s: float,
    start_position_m: FloatArray,
    end_position_m: FloatArray,
    start_time_s: FloatArray,
    target_time_s: FloatArray,
    chord_deviation_m: FloatArray,
    chord_deviation_valid: NDArray[np.bool_],
) -> tuple[np.uint8, float, float, float]:
    if end_position_m[row, 0] == 0.0:
        return CURVED_STATUS_AXIS, target_time_s[row], end_position_m[row, 1], 0.0
    chord = _curved_chord(
        row,
        start_position_m,
        end_position_m,
        start_time_s,
        target_time_s,
    )
    if not chord[0] or not chord_deviation_valid[row] or chord[1] >= 0.0:
        return CURVED_STATUS_SPLIT, 0.0, 0.0, 0.0
    offset_s = start_position_m[row, 0] / -chord[1]
    hit_time = start_time_s[row] + offset_s
    effective_offset = hit_time - start_time_s[row]
    radial_product = effective_offset * chord[1]
    if (
        not math.isfinite(radial_product)
        or not math.isfinite(hit_time)
        or hit_time <= start_time_s[row]
        or hit_time >= target_time_s[row]
    ):
        return CURVED_STATUS_SPLIT, 0.0, 0.0, 0.0
    radial_roundoff = abs(_exact_sum2(start_position_m[row, 0], radial_product))
    residual = _curved_upper_sum(
        _curved_upper_sum(chord_deviation_m[row, 0], chord[5]),
        next_float64(radial_roundoff, True),
    )
    if not math.isfinite(residual) or residual > position_budget_m:
        return CURVED_STATUS_SPLIT, 0.0, 0.0, 0.0
    time_radius = _curved_upper_quotient(residual, radial_speed_lower_m_s)
    if not math.isfinite(time_radius) or time_radius > time_budget_s:
        return CURVED_STATUS_SPLIT, 0.0, 0.0, 0.0
    hit_y = start_position_m[row, 1] + effective_offset * chord[2]
    if not math.isfinite(hit_y):
        return CURVED_STATUS_SPLIT, 0.0, 0.0, 0.0
    return CURVED_STATUS_AXIS, hit_time, hit_y, residual


@njit(cache=True, fastmath=False, parallel=False, nogil=True)
def _curved_axis_decision(
    row: int,
    start_position_m: FloatArray,
    start_velocity_m_s: FloatArray,
    end_position_m: FloatArray,
    end_velocity_m_s: FloatArray,
    position_lower_m: FloatArray,
    position_upper_m: FloatArray,
    velocity_lower_m_s: FloatArray,
    velocity_upper_m_s: FloatArray,
    start_time_s: FloatArray,
    target_time_s: FloatArray,
    root_interval_s: FloatArray,
    chord_deviation_m: FloatArray,
    chord_deviation_valid: NDArray[np.bool_],
    speed_upper_m_s: FloatArray,
    geometry_bbox_diagonal_m: float,
    geometry_rtol: float,
    roundoff_ulps: int,
) -> tuple[np.uint8, float, float, float, float, float, float]:
    bound_x = max(abs(position_lower_m[row, 0]), abs(position_upper_m[row, 0]))
    bound_y = max(abs(position_lower_m[row, 1]), abs(position_upper_m[row, 1]))
    time_scale = (
        start_time_s[row]
        if abs(start_time_s[row]) >= abs(target_time_s[row])
        else target_time_s[row]
    )
    valid_budget, position_budget, time_budget = _curved_event_budget(
        geometry_bbox_diagonal_m,
        geometry_bbox_diagonal_m,
        bound_x,
        bound_y,
        speed_upper_m_s[row],
        root_interval_s[row],
        time_scale,
        geometry_rtol,
        roundoff_ulps,
    )
    if not valid_budget:
        return CURVED_STATUS_FAILURE, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
    radial_direction, radial_speed_lower = _curved_radial_direction(
        velocity_lower_m_s[row, 0],
        velocity_upper_m_s[row, 0],
        roundoff_ulps,
    )
    start_radius = start_position_m[row, 0]
    end_radius = end_position_m[row, 0]
    start_status = _curved_axis_start_status(
        start_radius,
        start_velocity_m_s[row, 0],
        end_radius,
        end_velocity_m_s[row, 0],
        radial_direction,
    )
    if start_status != 0:
        if start_status == CURVED_STATUS_AXIS:
            return (
                CURVED_STATUS_AXIS,
                start_time_s[row],
                0.0,
                start_position_m[row, 1],
                position_budget,
                time_budget,
                0.0,
            )
        return start_status, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
    if position_lower_m[row, 0] > position_budget or radial_direction == 1:
        return CURVED_STATUS_CLEAR, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
    if radial_direction == -1 and end_radius > 0.0:
        return CURVED_STATUS_CLEAR, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
    if end_radius > 0.0 or radial_direction != -1:
        return CURVED_STATUS_SPLIT, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
    localized = _curved_localize_axis_crossing(
        row,
        radial_speed_lower,
        position_budget,
        time_budget,
        start_position_m,
        end_position_m,
        start_time_s,
        target_time_s,
        chord_deviation_m,
        chord_deviation_valid,
    )
    if localized[0] != CURVED_STATUS_AXIS:
        return CURVED_STATUS_SPLIT, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
    return (
        CURVED_STATUS_AXIS,
        localized[1],
        0.0,
        localized[2],
        position_budget,
        time_budget,
        localized[3],
    )


@njit(cache=True, fastmath=False, parallel=False, nogil=True)
def _locate_curved_events_kernel(
    axisymmetric_rz: bool,
    start_position_m: FloatArray,
    start_velocity_m_s: FloatArray,
    end_position_m: FloatArray,
    end_velocity_m_s: FloatArray,
    position_lower_m: FloatArray,
    position_upper_m: FloatArray,
    velocity_lower_m_s: FloatArray,
    velocity_upper_m_s: FloatArray,
    start_time_s: FloatArray,
    target_time_s: FloatArray,
    root_interval_s: FloatArray,
    certify_start_contact_departure: NDArray[np.bool_],
    certify_monotone_approach: bool,
    use_position_controls: NDArray[np.bool_],
    position_control_origin_m: FloatArray,
    relative_position_control_lower_m: FloatArray,
    relative_position_control_upper_m: FloatArray,
    chord_deviation_m: FloatArray,
    chord_deviation_valid: NDArray[np.bool_],
    speed_upper_m_s: FloatArray,
    ready: NDArray[np.bool_],
    volume_inside: NDArray[np.bool_],
    broad_offsets: Int64Array,
    broad_candidate_ids: Int64Array,
    selected_candidates: Int64Array,
    geometry_bbox_diagonal_m: float,
    facet_start_m: FloatArray,
    facet_end_m: FloatArray,
    facet_normal: FloatArray,
    facet_length_m: FloatArray,
    facet_node_ids: Int64Array,
    facet_contact_enabled: NDArray[np.bool_],
    geometry_rtol: float,
    roundoff_ulps: int,
    status: UInt8Array,
    failure_reason: UInt8Array,
    departure_certified: NDArray[np.bool_],
    event_time_s: FloatArray,
    hit_position_m: FloatArray,
    primary_facet_id: Int64Array,
    normal: FloatArray,
    position_budget_m: FloatArray,
    time_budget_s: FloatArray,
    localization_residual_m: FloatArray,
    event_candidate_count: Int64Array,
) -> None:
    for row in range(start_time_s.size):
        if not ready[row]:
            status[row] = CURVED_STATUS_FAILURE
            failure_reason[row] = CURVED_FAILURE_INDETERMINATE_EVENT
            continue
        wall = _curved_wall_decision(
            row,
            start_position_m,
            end_position_m,
            position_lower_m,
            position_upper_m,
            velocity_lower_m_s,
            velocity_upper_m_s,
            start_time_s,
            target_time_s,
            root_interval_s,
            certify_start_contact_departure,
            certify_monotone_approach,
            use_position_controls,
            position_control_origin_m,
            relative_position_control_lower_m,
            relative_position_control_upper_m,
            chord_deviation_m,
            chord_deviation_valid,
            speed_upper_m_s,
            volume_inside,
            broad_offsets,
            broad_candidate_ids,
            selected_candidates,
            geometry_bbox_diagonal_m,
            facet_start_m,
            facet_end_m,
            facet_normal,
            facet_length_m,
            facet_node_ids,
            facet_contact_enabled,
            geometry_rtol,
            roundoff_ulps,
        )
        departure_certified[row] = wall[1]
        axis = (CURVED_STATUS_CLEAR, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        if axisymmetric_rz:
            axis = _curved_axis_decision(
                row,
                start_position_m,
                start_velocity_m_s,
                end_position_m,
                end_velocity_m_s,
                position_lower_m,
                position_upper_m,
                velocity_lower_m_s,
                velocity_upper_m_s,
                start_time_s,
                target_time_s,
                root_interval_s,
                chord_deviation_m,
                chord_deviation_valid,
                speed_upper_m_s,
                geometry_bbox_diagonal_m,
                geometry_rtol,
                roundoff_ulps,
            )
        if wall[0] == CURVED_STATUS_FAILURE or axis[0] == CURVED_STATUS_FAILURE:
            status[row] = CURVED_STATUS_FAILURE
            failure_reason[row] = CURVED_FAILURE_INDETERMINATE_EVENT
            continue
        if wall[0] == CURVED_STATUS_SPLIT or axis[0] == CURVED_STATUS_SPLIT:
            status[row] = CURVED_STATUS_SPLIT
            continue
        wall_hit = wall[0] == CURVED_STATUS_WALL
        axis_hit = axis[0] == CURVED_STATUS_AXIS
        choose_wall = wall_hit and (not axis_hit or wall[3] - wall[7] <= axis[1] + axis[5])
        if choose_wall:
            status[row] = CURVED_STATUS_WALL
            primary_facet_id[row] = wall[2]
            event_time_s[row] = wall[3]
            hit_position_m[row, 0] = wall[4]
            hit_position_m[row, 1] = wall[5]
            position_budget_m[row] = wall[6]
            time_budget_s[row] = wall[7]
            localization_residual_m[row] = wall[8]
            normal[row, 0] = facet_normal[wall[2], 0]
            normal[row, 1] = facet_normal[wall[2], 1]
            event_candidate_count[row] = wall[9]
        elif axis_hit:
            status[row] = CURVED_STATUS_AXIS
            event_time_s[row] = axis[1]
            hit_position_m[row, 0] = axis[2]
            hit_position_m[row, 1] = axis[3]
            position_budget_m[row] = axis[4]
            time_budget_s[row] = axis[5]
            localization_residual_m[row] = axis[6]
        else:
            status[row] = CURVED_STATUS_CLEAR


@njit(cache=True, fastmath=False, parallel=False, nogil=True)
def _has_topology_candidate(
    row: int,
    offsets: Int64Array,
    candidates: Int64Array,
    finite_contact_enabled: NDArray[np.bool_],
) -> bool:
    for offset in range(offsets[row], offsets[row + 1]):
        facet_id = candidates[offset]
        if facet_id >= 0 and not finite_contact_enabled[facet_id]:
            return True
    return False


@njit(cache=True, fastmath=False, parallel=False, nogil=True)
def _event_interval_precedence(
    point_time_s: float,
    point_budget_s: float,
    current_time_s: float,
    current_budget_s: float,
) -> int:
    """Return -1 for point first, +1 for current first, and zero if ambiguous."""

    if point_time_s + point_budget_s < current_time_s - current_budget_s:
        return -1
    if current_time_s + current_budget_s < point_time_s - point_budget_s:
        return 1
    return 0


@njit(cache=True, fastmath=False, parallel=False, nogil=True)
def _arbitrate_curved_topology_events_kernel(
    contact_radius_m: FloatArray,
    finite_contact_enabled: NDArray[np.bool_],
    broad_offsets: Int64Array,
    point_selected_candidates: Int64Array,
    point_status: UInt8Array,
    point_failure_reason: UInt8Array,
    point_departure_certified: NDArray[np.bool_],
    point_time_s: FloatArray,
    point_position_m: FloatArray,
    point_primary_facet_id: Int64Array,
    point_normal: FloatArray,
    point_position_budget_m: FloatArray,
    point_time_budget_s: FloatArray,
    point_residual_m: FloatArray,
    point_candidate_count: Int64Array,
    status: UInt8Array,
    failure_reason: UInt8Array,
    departure_certified: NDArray[np.bool_],
    event_time_s: FloatArray,
    hit_position_m: FloatArray,
    primary_facet_id: Int64Array,
    normal: FloatArray,
    position_budget_m: FloatArray,
    time_budget_s: FloatArray,
    localization_residual_m: FloatArray,
    candidate_count: Int64Array,
    use_point_candidates: NDArray[np.bool_],
) -> None:
    """Choose material-capsule or topology-centre curved first events."""

    for row in range(contact_radius_m.size):
        if contact_radius_m[row] <= 0.0:
            continue
        if point_status[row] in (CURVED_STATUS_FAILURE, CURVED_STATUS_SPLIT):
            status[row] = point_status[row]
            failure_reason[row] = point_failure_reason[row]
            departure_certified[row] = point_departure_certified[row]
            primary_facet_id[row] = -1
            candidate_count[row] = 0
            continue
        if point_status[row] != CURVED_STATUS_WALL:
            continue
        if not _has_topology_candidate(
            row,
            broad_offsets,
            point_selected_candidates,
            finite_contact_enabled,
        ):
            continue
        choose_point = False
        precedence = 1
        if status[row] == CURVED_STATUS_CLEAR:
            choose_point = True
        elif status[row] in (CURVED_STATUS_FAILURE, CURVED_STATUS_SPLIT):
            continue
        else:
            precedence = _event_interval_precedence(
                point_time_s[row],
                point_time_budget_s[row],
                event_time_s[row],
                time_budget_s[row],
            )
            choose_point = precedence < 0
        if not choose_point and precedence == 0:
            status[row] = CURVED_STATUS_SPLIT
            failure_reason[row] = CURVED_FAILURE_NONE
            departure_certified[row] = False
            primary_facet_id[row] = -1
            candidate_count[row] = 0
            continue
        if not choose_point:
            continue
        status[row] = point_status[row]
        failure_reason[row] = point_failure_reason[row]
        departure_certified[row] = point_departure_certified[row]
        event_time_s[row] = point_time_s[row]
        hit_position_m[row, 0] = point_position_m[row, 0]
        hit_position_m[row, 1] = point_position_m[row, 1]
        primary_facet_id[row] = point_primary_facet_id[row]
        normal[row, 0] = point_normal[row, 0]
        normal[row, 1] = point_normal[row, 1]
        position_budget_m[row] = point_position_budget_m[row]
        time_budget_s[row] = point_time_budget_s[row]
        localization_residual_m[row] = point_residual_m[row]
        candidate_count[row] = point_candidate_count[row]
        use_point_candidates[row] = True


@njit(cache=True, fastmath=False, parallel=False, nogil=True)
def _fill_curved_topology_event_candidates_kernel(
    status: UInt8Array,
    broad_offsets: Int64Array,
    point_candidates: Int64Array,
    finite_candidates: Int64Array,
    use_point_candidates: NDArray[np.bool_],
    candidate_offsets: Int64Array,
    candidate_facet_ids: Int64Array,
) -> None:
    for row in range(status.size):
        if status[row] != CURVED_STATUS_WALL:
            continue
        source = point_candidates if use_point_candidates[row] else finite_candidates
        write = candidate_offsets[row]
        for offset in range(broad_offsets[row], broad_offsets[row + 1]):
            facet_id = source[offset]
            if facet_id >= 0:
                candidate_facet_ids[write] = facet_id
                write += 1


@njit(cache=True, fastmath=False, parallel=False, nogil=True)
def _fill_curved_event_candidates_kernel(
    status: UInt8Array,
    broad_offsets: Int64Array,
    broad_candidates: Int64Array,
    candidate_offsets: Int64Array,
    candidate_facet_ids: Int64Array,
) -> None:
    for row in range(status.size):
        if status[row] != CURVED_STATUS_WALL:
            continue
        write = candidate_offsets[row]
        for offset in range(broad_offsets[row], broad_offsets[row + 1]):
            facet_id = broad_candidates[offset]
            if facet_id >= 0:
                candidate_facet_ids[write] = facet_id
                write += 1


def _prepare_exact_path_batch(
    geometry: PreparedGeometry,
    path_kind: UInt8Array,
    start_position_m: FloatArray,
    velocity_m_s: FloatArray,
    acceleration_m_s2: FloatArray,
    start_time_s: FloatArray,
    target_time_s: FloatArray,
    geometry_rtol: float,
    roundoff_ulps: int,
    certified_departing_facet_id: Int64Array | None,
    contact_radius_m: FloatArray,
) -> _PreparedExactPathBatch:
    kinds = np.asarray(path_kind, dtype=np.uint8)
    position = np.asarray(start_position_m, dtype=np.float64)
    velocity = np.asarray(velocity_m_s, dtype=np.float64)
    acceleration = np.asarray(acceleration_m_s2, dtype=np.float64)
    start_time = np.asarray(start_time_s, dtype=np.float64)
    target_time = np.asarray(target_time_s, dtype=np.float64)
    row_count = _validate_exact_batch_inputs(
        geometry,
        kinds,
        position,
        velocity,
        acceleration,
        start_time,
        target_time,
        geometry_rtol,
        roundoff_ulps,
    )
    dimension = position.shape[1]
    if dimension == 3 and (
        geometry.coordinate_system != "axisymmetric_rz" or bool((contact_radius_m != 0.0).any())
    ):
        raise ValueError("XYZ revolved events require RZ geometry and point contact")
    departing = _exact_departing_facets(
        geometry,
        kinds,
        acceleration,
        certified_departing_facet_id,
        contact_radius_m,
        row_count,
    )
    query_lower = np.empty((row_count, 2), dtype=np.float64)
    query_upper = np.empty((row_count, 2), dtype=np.float64)
    linear_displacement = np.empty((row_count, dimension), dtype=np.float64)
    quadratic_displacement = np.empty((row_count, dimension), dtype=np.float64)
    path_position_bound = np.empty((row_count, dimension), dtype=np.float64)
    speed = np.empty(row_count, dtype=np.float64)
    parameter_speed = np.empty(row_count, dtype=np.float64)
    ready = np.empty(row_count, dtype=np.bool_)
    failure_reason = np.zeros(row_count, dtype=np.uint8)
    if dimension == 3:
        prepare_exact_revolved_paths_into(
            kinds,
            position,
            velocity,
            acceleration,
            start_time,
            target_time,
            geometry.bbox_diagonal_m,
            geometry_rtol,
            roundoff_ulps,
            query_lower,
            query_upper,
            linear_displacement,
            quadratic_displacement,
            path_position_bound,
            speed,
            parameter_speed,
            ready,
            failure_reason,
        )
    else:
        _prepare_exact_paths_kernel(
            kinds,
            position,
            velocity,
            acceleration,
            start_time,
            target_time,
            departing,
            geometry.bbox_diagonal_m,
            geometry.facet_start_m,
            geometry.facet_end_m,
            geometry.facet_normal,
            geometry.facet_length_m,
            geometry.group_id,
            geometry_rtol,
            roundoff_ulps,
            query_lower,
            query_upper,
            linear_displacement,
            quadratic_displacement,
            path_position_bound,
            speed,
            parameter_speed,
            ready,
            failure_reason,
        )
    return _PreparedExactPathBatch(
        kinds,
        position,
        velocity,
        start_time,
        target_time,
        departing,
        query_lower,
        query_upper,
        linear_displacement,
        quadratic_displacement,
        path_position_bound,
        speed,
        parameter_speed,
        ready,
        failure_reason,
    )


def _validate_exact_candidate_capacity(candidate_capacity: int) -> None:
    if isinstance(candidate_capacity, bool) or not isinstance(candidate_capacity, int):
        raise ValueError("candidate_capacity must be an integer")
    if candidate_capacity < 0 or candidate_capacity > _MAX_INT64:
        raise ValueError("candidate_capacity must be nonnegative and fit int64")


def _require_exact_candidate_capacity(
    counts: Int64Array,
    candidate_capacity: int,
) -> int:
    if bool((counts < 0).any()):
        raise EventLocationError("exact-event candidate counts must be nonnegative")
    maximum = 0 if not counts.size else int(counts.max())
    int64_sum_is_safe = not counts.size or maximum <= _MAX_INT64 // counts.size
    if int64_sum_is_safe:
        required_count = int(np.sum(counts, dtype=np.int64))
    else:
        required_count = sum(int(count) for count in counts)
    if required_count <= candidate_capacity:
        return required_count
    oversized = np.flatnonzero(counts > candidate_capacity)
    oversized_row = None if not oversized.size else int(oversized[0])
    raise ExactCandidateCapacityError(required_count, candidate_capacity, oversized_row)


def _validate_exact_batch_inputs(
    geometry: PreparedGeometry,
    path_kind: UInt8Array,
    position_m: FloatArray,
    velocity_m_s: FloatArray,
    acceleration_m_s2: FloatArray,
    start_time_s: FloatArray,
    target_time_s: FloatArray,
    geometry_rtol: float,
    roundoff_ulps: int,
) -> int:
    row_count = _validate_exact_batch_shapes(
        path_kind,
        position_m,
        velocity_m_s,
        acceleration_m_s2,
        start_time_s,
        target_time_s,
    )
    _validate_exact_batch_values(
        position_m,
        velocity_m_s,
        acceleration_m_s2,
        start_time_s,
        target_time_s,
    )
    if bool(((path_kind != EXACT_PATH_LINEAR) & (path_kind != EXACT_PATH_QUADRATIC)).any()):
        raise ValueError("exact path kind is unsupported")
    if (
        position_m.shape[1] == 2
        and geometry.coordinate_system == "axisymmetric_rz"
        and bool((path_kind == EXACT_PATH_QUADRATIC).any())
    ):
        raise ValueError("quadratic exact paths require cartesian_xy geometry")
    _validate_exact_tolerances(geometry, geometry_rtol, roundoff_ulps)
    return row_count


def _validate_exact_batch_shapes(
    path_kind: UInt8Array,
    position_m: FloatArray,
    velocity_m_s: FloatArray,
    acceleration_m_s2: FloatArray,
    start_time_s: FloatArray,
    target_time_s: FloatArray,
) -> int:
    row_count = int(path_kind.size)
    if (
        path_kind.ndim != 1
        or position_m.ndim != 2
        or position_m.shape[0] != row_count
        or position_m.shape[1] not in (2, 3)
    ):
        raise ValueError("exact path kinds and positions must align")
    if velocity_m_s.shape != position_m.shape or acceleration_m_s2.shape != position_m.shape:
        raise ValueError("exact velocity and acceleration rows must align with positions")
    if start_time_s.shape != (row_count,) or target_time_s.shape != (row_count,):
        raise ValueError("exact start and target times must align with path rows")
    return row_count


def _validate_exact_batch_values(
    position_m: FloatArray,
    velocity_m_s: FloatArray,
    acceleration_m_s2: FloatArray,
    start_time_s: FloatArray,
    target_time_s: FloatArray,
) -> None:
    finite = (
        np.isfinite(position_m).all()
        and np.isfinite(velocity_m_s).all()
        and np.isfinite(acceleration_m_s2).all()
        and np.isfinite(start_time_s).all()
        and np.isfinite(target_time_s).all()
    )
    if not bool(finite) or bool((target_time_s <= start_time_s).any()):
        raise ValueError("exact path states must be finite with positive intervals")


def _validate_exact_tolerances(
    geometry: PreparedGeometry,
    geometry_rtol: float,
    roundoff_ulps: int,
) -> None:
    if not math.isfinite(geometry.bbox_diagonal_m) or geometry.bbox_diagonal_m <= 0.0:
        raise ValueError("geometry scale must be finite and positive")
    if not math.isfinite(geometry_rtol) or not 0.0 < geometry_rtol < 1.0:
        raise ValueError("geometry_rtol must be finite and in (0, 1)")
    if isinstance(roundoff_ulps, bool) or not isinstance(roundoff_ulps, int):
        raise ValueError("roundoff_ulps must be an integer")
    if roundoff_ulps <= 0 or roundoff_ulps > _MAX_FLOAT64_INTEGER:
        raise ValueError("roundoff_ulps must be positive and representable in float64")


def _exact_departing_facets(
    geometry: PreparedGeometry,
    path_kind: UInt8Array,
    acceleration_m_s2: FloatArray,
    value: Int64Array | None,
    contact_radius_m: FloatArray,
    row_count: int,
) -> Int64Array:
    if value is None:
        return np.full(row_count, -1, dtype=np.int64)
    departing = np.asarray(value, dtype=np.int64)
    if departing.shape != (row_count,):
        raise ValueError("certified departing facet IDs must align with exact path rows")
    if bool(
        ((departing < EXACT_DEPARTURE_CONTACT_SET) | (departing >= geometry.facet_count)).any()
    ):
        raise ValueError("certified departing facet ID is outside the geometry")
    if acceleration_m_s2.shape[1] == 2 and bool(
        ((departing == EXACT_DEPARTURE_CONTACT_SET) & (contact_radius_m <= 0.0)).any()
    ):
        raise ValueError("a planar finite contact-set departure requires a positive contact radius")
    zero_acceleration = np.equal(acceleration_m_s2, 0.0).all(axis=1)
    if bool(((departing >= 0) & (path_kind == EXACT_PATH_QUADRATIC) & zero_acceleration).any()):
        raise ValueError("a certified quadratic departure requires nonzero acceleration")
    return departing


@njit(cache=True, fastmath=False, parallel=False, nogil=True)
def _exact_sum2(first: float, second: float) -> float:
    total = first + second
    second_virtual = total - first
    error = (first - (total - second_virtual)) + (second - second_virtual)
    return total + error


@njit(cache=True, fastmath=False, parallel=False, nogil=True)
def _exact_sum3(first: float, second: float, third: float) -> float:
    partial = first + second
    second_virtual = partial - first
    first_error = (first - (partial - second_virtual)) + (second - second_virtual)
    total = partial + third
    third_virtual = total - partial
    second_error = (partial - (total - third_virtual)) + (third - third_virtual)
    return _exact_sum2(total, first_error + second_error)


@njit(cache=True, fastmath=False, parallel=False, nogil=True)
def _surface_departure_direction(
    normal_x: float,
    normal_y: float,
    velocity_x: float,
    velocity_y: float,
    acceleration_x: float,
    acceleration_y: float,
    has_acceleration: bool,
    roundoff_ulps: int,
) -> np.uint8:
    normal_speed = _exact_sum2(velocity_x * normal_x, velocity_y * normal_y)
    speed = math.hypot(velocity_x, velocity_y)
    margin = float(roundoff_ulps) * _FLOAT64_EPS * speed
    if normal_speed < -margin:
        return _SURFACE_DIRECTION_VELOCITY_INWARD
    if normal_speed > margin:
        return _SURFACE_DIRECTION_VELOCITY_OUTWARD
    if normal_speed != 0.0 or not has_acceleration:
        return _SURFACE_DIRECTION_INDETERMINATE

    normal_acceleration = _exact_sum2(
        acceleration_x * normal_x,
        acceleration_y * normal_y,
    )
    acceleration_scale = math.hypot(acceleration_x, acceleration_y)
    acceleration_margin = float(roundoff_ulps) * _FLOAT64_EPS * acceleration_scale
    if normal_acceleration < -acceleration_margin:
        return _SURFACE_DIRECTION_ACCELERATION_INWARD
    if normal_acceleration > acceleration_margin:
        return _SURFACE_DIRECTION_ACCELERATION_OUTWARD
    return _SURFACE_DIRECTION_INDETERMINATE


@njit(cache=True, fastmath=False, parallel=False, nogil=True)
def _surface_inward_departure_action(
    curved_event_path: bool,
    contact_radius_m: float,
    facet_id: int = -1,
    revolved_point: bool = False,
) -> tuple[np.uint8, np.int64]:
    """Choose the one departure token consumed by the selected event path."""

    if curved_event_path:
        return SURFACE_ACTION_CURVED_DEPARTURE, EXACT_DEPARTURE_NONE
    if contact_radius_m > 0.0 or revolved_point:
        return SURFACE_ACTION_EXACT_DEPARTURE, EXACT_DEPARTURE_CONTACT_SET
    if facet_id >= 0:
        return SURFACE_ACTION_EXACT_DEPARTURE, np.int64(facet_id)
    return SURFACE_ACTION_RESOLVED, EXACT_DEPARTURE_NONE


@njit(cache=True, fastmath=False, parallel=False, nogil=True)
def _surface_xyz_departure_direction(
    facet_normal: FloatArray,
    position: FloatArray,
    velocity: FloatArray,
    acceleration: FloatArray,
    has_acceleration: bool,
    curved: bool,
    roundoff_ulps: int,
) -> np.uint8:
    radius = math.hypot(position[0], position[1])
    nr, nz = facet_normal[0], facet_normal[1]
    if radius == 0.0 and nr != 0.0:
        return _SURFACE_DIRECTION_INDETERMINATE
    vr = (
        0.0
        if radius == 0.0
        else (position[0] / radius) * velocity[0] + (position[1] / radius) * velocity[1]
    )
    normal_speed = _exact_sum2(nr * vr, nz * velocity[2])
    speed = math.hypot(math.hypot(velocity[0], velocity[1]), velocity[2])
    margin = roundoff_ulps * _FLOAT64_EPS * speed
    if normal_speed < -margin:
        return _SURFACE_DIRECTION_VELOCITY_INWARD
    if normal_speed > margin:
        return _SURFACE_DIRECTION_VELOCITY_OUTWARD
    if normal_speed != 0.0 or (curved and not has_acceleration):
        return _SURFACE_DIRECTION_INDETERMINATE
    # A Cartesian tangent to a cylinder/cone can immediately leave it even
    # with zero physical acceleration. Use the geometric second derivative.
    curvature = 0.0
    if radius != 0.0:
        vtheta = -(position[1] / radius) * velocity[0] + (position[0] / radius) * velocity[1]
        curvature = nr * vtheta * vtheta / radius
    normal_acceleration = curvature
    scale = abs(curvature)
    if has_acceleration:
        ar = (
            0.0
            if radius == 0.0
            else (position[0] / radius) * acceleration[0] + (position[1] / radius) * acceleration[1]
        )
        normal_acceleration += nr * ar + nz * acceleration[2]
        scale += math.hypot(math.hypot(acceleration[0], acceleration[1]), acceleration[2])
    acceleration_margin = roundoff_ulps * _FLOAT64_EPS * scale
    if normal_acceleration < -acceleration_margin:
        return _SURFACE_DIRECTION_ACCELERATION_INWARD
    if normal_acceleration > acceleration_margin:
        return _SURFACE_DIRECTION_ACCELERATION_OUTWARD
    return _SURFACE_DIRECTION_INDETERMINATE


@njit(cache=True, fastmath=False, parallel=False, nogil=True)
def _surface_motion_row_metrics(
    normal: FloatArray,
    position: FloatArray,
    velocity: FloatArray,
    acceleration: FloatArray,
    has_acceleration: bool,
    curved: bool,
    roundoff_ulps: int,
) -> tuple[np.uint8, float, float, float]:
    if position.size == 3:
        direction = _surface_xyz_departure_direction(
            normal,
            position,
            velocity,
            acceleration,
            has_acceleration,
            curved,
            roundoff_ulps,
        )
        return (
            direction,
            math.hypot(position[0], position[1]),
            position[2],
            math.hypot(math.hypot(velocity[0], velocity[1]), velocity[2]),
        )
    direction = _surface_departure_direction(
        normal[0],
        normal[1],
        velocity[0],
        velocity[1],
        acceleration[0] if has_acceleration else 0.0,
        acceleration[1] if has_acceleration else 0.0,
        has_acceleration,
        roundoff_ulps,
    )
    return direction, position[0], position[1], math.hypot(velocity[0], velocity[1])


@njit(cache=True, fastmath=False, parallel=False, nogil=True)
def _classify_surface_release_kernel(
    release_state: UInt8Array,
    source_facet_id: Int64Array,
    position_m: FloatArray,
    velocity_m_s: FloatArray,
    contact_radius_m: FloatArray,
    acceleration_m_s2: FloatArray,
    has_acceleration: bool,
    start_time_s: FloatArray,
    interval_s: float,
    curved_event_path: bool,
    geometry_bbox_diagonal_m: float,
    facet_normal: FloatArray,
    facet_contact_enabled: NDArray[np.bool_],
    facet_length_m: FloatArray,
    geometry_rtol: float,
    roundoff_ulps: int,
    action: UInt8Array,
    status: UInt8Array,
    departure_facet_id: Int64Array,
    position_budget_m: FloatArray,
    time_budget_s: FloatArray,
) -> None:
    for row in range(release_state.size):
        state = release_state[row]
        facet_id = source_facet_id[row]
        if state == SURFACE_STATE_RESOLVED:
            action[row] = SURFACE_ACTION_RESOLVED
            continue
        if state == SURFACE_STATE_DEPARTURE:
            # Internal-source reflections retain the analytic contact origin
            # across macro steps, while their source facet remains -1.  The
            # finite contact-set token belongs to that origin and must survive
            # a clear prefix before the next target time.
            action[row], departure_facet_id[row] = _surface_inward_departure_action(
                curved_event_path,
                contact_radius_m[row],
                facet_id,
                position_m.shape[1] == 3,
            )
            continue
        if facet_id < 0:
            action[row] = SURFACE_ACTION_RESOLVED
            continue
        radius = contact_radius_m[row] * facet_contact_enabled[facet_id]
        direction, position0, position1, speed = _surface_motion_row_metrics(
            facet_normal[facet_id],
            position_m[row],
            velocity_m_s[row],
            acceleration_m_s2[row] if has_acceleration else velocity_m_s[row],
            has_acceleration,
            curved_event_path,
            roundoff_ulps,
        )
        if direction == _SURFACE_DIRECTION_VELOCITY_INWARD:
            row_action, departure_reference = _surface_inward_departure_action(
                curved_event_path,
                radius,
                facet_id if position_m.shape[1] == 3 else -1,
                position_m.shape[1] == 3,
            )
            action[row] = row_action
            departure_facet_id[row] = departure_reference
            continue
        if direction == _SURFACE_DIRECTION_ACCELERATION_INWARD:
            action[row] = SURFACE_ACTION_EXACT_DEPARTURE
            departure_facet_id[row] = (
                EXACT_DEPARTURE_CONTACT_SET
                if radius > 0.0 or position_m.shape[1] == 3
                else facet_id
            )
            continue
        if direction == _SURFACE_DIRECTION_INDETERMINATE:
            status[row] = SURFACE_STATUS_INDETERMINATE_DIRECTION
            continue

        action[row] = (
            SURFACE_ACTION_RESPONSE_VELOCITY
            if direction == _SURFACE_DIRECTION_VELOCITY_OUTWARD
            else SURFACE_ACTION_RESPONSE_ACCELERATION
        )
        valid_budget, position_budget, time_budget = _exact_event_budget(
            facet_length_m[facet_id],
            geometry_bbox_diagonal_m,
            position0,
            position1,
            speed,
            interval_s,
            start_time_s[row],
            geometry_rtol,
            roundoff_ulps,
        )
        if not valid_budget:
            status[row] = SURFACE_STATUS_INVALID_BUDGET
            continue
        position_budget_m[row] = position_budget
        time_budget_s[row] = time_budget


@njit(cache=True, fastmath=False, parallel=False, nogil=True)
def _exact_ulp(value: float) -> float:
    return abs(float(np.spacing(np.float64(value))))


@njit(cache=True, fastmath=False, parallel=False, nogil=True)
def _exact_event_budget(
    facet_length_m: float,
    geometry_bbox_diagonal_m: float,
    position_x: float,
    position_y: float,
    speed_m_s: float,
    interval_s: float,
    time_s: float,
    geometry_rtol: float,
    roundoff_ulps: int,
) -> tuple[bool, float, float]:
    roundoff_factor = float(roundoff_ulps) * _FLOAT64_EPS
    position_norm = math.hypot(position_x, position_y)
    roundoff_position = roundoff_factor * max(
        geometry_bbox_diagonal_m,
        position_norm,
        facet_length_m,
    )
    position_ulp_floor = float(roundoff_ulps) * max(
        _exact_ulp(position_x),
        _exact_ulp(position_y),
        _exact_ulp(geometry_bbox_diagonal_m),
        _exact_ulp(facet_length_m),
    )
    position_budget = float(
        next_float64(
            geometry_rtol * facet_length_m + max(roundoff_position, position_ulp_floor),
            True,
        )
    )
    effective_speed = max(speed_m_s, facet_length_m / interval_s)
    time_ulp_floor = float(roundoff_ulps) * max(
        _exact_ulp(time_s),
        _exact_ulp(interval_s),
    )
    time_budget = max(
        position_budget / effective_speed,
        roundoff_factor * max(abs(time_s), interval_s),
        time_ulp_floor,
    )
    valid = (
        math.isfinite(position_budget)
        and math.isfinite(time_budget)
        and position_budget > 0.0
        and time_budget > 0.0
    )
    return valid, position_budget, time_budget


@njit(cache=True, fastmath=False, parallel=False, nogil=True)
def _exact_quadratic_component_bound(
    start: float,
    linear: float,
    quadratic: float,
) -> tuple[bool, float]:
    endpoint = _exact_sum3(start, linear, quadratic)
    bound = max(abs(start), abs(endpoint))
    if quadratic != 0.0:
        turning = -linear / (2.0 * quadratic)
        if math.isfinite(turning) and 0.0 < turning < 1.0:
            turning_value = _exact_sum3(
                start,
                turning * linear,
                turning * turning * quadratic,
            )
            bound = max(bound, abs(turning_value))
    return math.isfinite(bound), bound


@njit(cache=True, fastmath=False, parallel=False, nogil=True)
def _exact_departure_is_certified(
    facet_id: int,
    start_x: float,
    start_y: float,
    velocity_x: float,
    velocity_y: float,
    acceleration_x: float,
    acceleration_y: float,
    speed_m_s: float,
    start_time_s: float,
    interval_s: float,
    geometry_bbox_diagonal_m: float,
    facet_start_m: FloatArray,
    facet_end_m: FloatArray,
    facet_normal: FloatArray,
    facet_length_m: FloatArray,
    facet_group_id: Int32Array,
    geometry_rtol: float,
    roundoff_ulps: int,
) -> bool:
    if facet_id < 0:
        return True
    length = facet_length_m[facet_id]
    edge_x = facet_end_m[facet_id, 0] - facet_start_m[facet_id, 0]
    edge_y = facet_end_m[facet_id, 1] - facet_start_m[facet_id, 1]
    tangent_x = edge_x / length
    tangent_y = edge_y / length
    offset_x = start_x - facet_start_m[facet_id, 0]
    offset_y = start_y - facet_start_m[facet_id, 1]
    distance_along = _exact_sum2(offset_x * tangent_x, offset_y * tangent_y)
    parameter = distance_along / length
    projection_x = facet_start_m[facet_id, 0] + parameter * edge_x
    projection_y = facet_start_m[facet_id, 1] + parameter * edge_y
    normal_x = facet_normal[facet_id, 0]
    normal_y = facet_normal[facet_id, 1]
    signed_distance = _exact_sum2(offset_x * normal_x, offset_y * normal_y)
    line_residual = math.hypot(start_x - projection_x, start_y - projection_y)
    valid, position_budget, _ = _exact_event_budget(
        length,
        geometry_bbox_diagonal_m,
        start_x,
        start_y,
        speed_m_s,
        interval_s,
        start_time_s,
        geometry_rtol,
        roundoff_ulps,
    )
    endpoint_margin = position_budget / length
    if _departure_projection_is_invalid(valid, signed_distance, position_budget):
        return False
    if _departure_line_projection_is_invalid(
        signed_distance,
        position_budget,
        parameter,
        line_residual,
    ):
        return False
    endpoint_contact = _departure_is_endpoint_contact(
        signed_distance,
        position_budget,
        parameter,
        endpoint_margin,
    )
    if endpoint_contact and not _same_group_support_continues_through_node(
        facet_id,
        start_x,
        start_y,
        facet_start_m,
        facet_end_m,
        facet_group_id,
    ):
        return False
    normal_speed = _exact_sum2(velocity_x * normal_x, velocity_y * normal_y)
    velocity_margin = float(roundoff_ulps) * _FLOAT64_EPS * math.hypot(velocity_x, velocity_y)
    if normal_speed != 0.0 and normal_speed >= -velocity_margin:
        return False
    if acceleration_x == 0.0 and acceleration_y == 0.0:
        return normal_speed < -velocity_margin
    normal_acceleration = _exact_sum2(
        acceleration_x * normal_x,
        acceleration_y * normal_y,
    )
    acceleration_margin = (
        float(roundoff_ulps) * _FLOAT64_EPS * math.hypot(acceleration_x, acceleration_y)
    )
    return normal_acceleration < -acceleration_margin


@njit(cache=True, fastmath=False, parallel=False, nogil=True)
def _departure_projection_is_invalid(
    valid: bool,
    signed_distance: float,
    position_budget: float,
) -> bool:
    return not valid or not math.isfinite(signed_distance) or signed_distance > position_budget


@njit(cache=True, fastmath=False, parallel=False, nogil=True)
def _departure_line_projection_is_invalid(
    signed_distance: float,
    position_budget: float,
    parameter: float,
    line_residual: float,
) -> bool:
    if abs(signed_distance) > position_budget:
        return False
    return not math.isfinite(parameter) or line_residual > position_budget


@njit(cache=True, fastmath=False, parallel=False, nogil=True)
def _departure_is_endpoint_contact(
    signed_distance: float,
    position_budget: float,
    parameter: float,
    endpoint_margin: float,
) -> bool:
    if abs(signed_distance) > position_budget:
        return False
    return parameter <= endpoint_margin or parameter >= 1.0 - endpoint_margin


@njit(cache=True, fastmath=False, parallel=False, nogil=True)
def _same_group_support_continues_through_node(
    facet_id: int,
    start_x: float,
    start_y: float,
    facet_start_m: FloatArray,
    facet_end_m: FloatArray,
    facet_group_id: Int32Array,
) -> bool:
    """Prove a split facet continues collinearly beyond its shared node."""

    if facet_start_m[facet_id, 0] == start_x and facet_start_m[facet_id, 1] == start_y:
        direction_x = facet_end_m[facet_id, 0] - start_x
        direction_y = facet_end_m[facet_id, 1] - start_y
    elif facet_end_m[facet_id, 0] == start_x and facet_end_m[facet_id, 1] == start_y:
        direction_x = facet_start_m[facet_id, 0] - start_x
        direction_y = facet_start_m[facet_id, 1] - start_y
    else:
        return False
    group_id = facet_group_id[facet_id]
    for candidate in range(facet_group_id.size):
        if candidate == facet_id or facet_group_id[candidate] != group_id:
            continue
        if facet_start_m[candidate, 0] == start_x and facet_start_m[candidate, 1] == start_y:
            other_x = facet_end_m[candidate, 0] - start_x
            other_y = facet_end_m[candidate, 1] - start_y
        elif facet_end_m[candidate, 0] == start_x and facet_end_m[candidate, 1] == start_y:
            other_x = facet_start_m[candidate, 0] - start_x
            other_y = facet_start_m[candidate, 1] - start_y
        else:
            continue
        cross = direction_x * other_y - direction_y * other_x
        dot = direction_x * other_x + direction_y * other_y
        if cross == 0.0 and dot < 0.0:
            return True
    return False


@njit(cache=True, fastmath=False, parallel=False, nogil=True)
def _exact_query_padding(
    path_kind: np.uint8,
    start_x: float,
    start_y: float,
    end_x: float,
    end_y: float,
    bound_x: float,
    bound_y: float,
    speed_m_s: float,
    chord_deviation_m: float,
    start_time_s: float,
    interval_s: float,
    maximum_facet_length_m: float,
    geometry_bbox_diagonal_m: float,
    geometry_rtol: float,
    roundoff_ulps: int,
) -> tuple[bool, float]:
    if maximum_facet_length_m == 0.0:
        return True, 0.0
    if path_kind == EXACT_PATH_LINEAR:
        if math.hypot(start_x, start_y) >= math.hypot(end_x, end_y):
            representative_x, representative_y = start_x, start_y
        else:
            representative_x, representative_y = end_x, end_y
        representative_time = start_time_s
    else:
        representative_x, representative_y = bound_x, bound_y
        end_time_s = start_time_s + interval_s
        representative_time = start_time_s if abs(start_time_s) >= abs(end_time_s) else end_time_s
    valid, padding, _ = _exact_event_budget(
        maximum_facet_length_m,
        geometry_bbox_diagonal_m,
        representative_x,
        representative_y,
        speed_m_s,
        interval_s,
        representative_time,
        geometry_rtol,
        roundoff_ulps,
    )
    if path_kind == EXACT_PATH_QUADRATIC:
        padding = _exact_sum2(padding, chord_deviation_m)
    return valid and math.isfinite(padding), padding


@njit(cache=True, fastmath=False, parallel=False, nogil=True)
def _exact_path_metrics(
    path_kind: np.uint8,
    start_x: float,
    start_y: float,
    velocity_x: float,
    velocity_y: float,
    acceleration_x: float,
    acceleration_y: float,
    interval_s: float,
) -> tuple[
    bool,
    float,
    float,
    float,
    float,
    float,
    float,
    float,
    float,
    float,
    float,
    float,
]:
    linear_x = interval_s * velocity_x
    linear_y = interval_s * velocity_y
    quadratic_x = 0.0
    quadratic_y = 0.0
    if path_kind == EXACT_PATH_QUADRATIC:
        quadratic_x = 0.5 * interval_s * (interval_s * acceleration_x)
        quadratic_y = 0.5 * interval_s * (interval_s * acceleration_y)
    end_x = start_x + linear_x + quadratic_x
    end_y = start_y + linear_y + quadratic_y
    end_velocity_x = velocity_x + interval_s * acceleration_x
    end_velocity_y = velocity_y + interval_s * acceleration_y
    end_parameter_velocity_x = linear_x + 2.0 * quadratic_x
    end_parameter_velocity_y = linear_y + 2.0 * quadratic_y
    speed = math.hypot(velocity_x, velocity_y)
    parameter_speed = math.hypot(linear_x, linear_y)
    chord_deviation = 0.0
    bound_x = max(abs(start_x), abs(end_x))
    bound_y = max(abs(start_y), abs(end_y))
    bound_valid = True
    if path_kind == EXACT_PATH_QUADRATIC:
        speed = max(speed, math.hypot(end_velocity_x, end_velocity_y))
        parameter_speed = max(
            parameter_speed,
            math.hypot(end_parameter_velocity_x, end_parameter_velocity_y),
        )
        chord_deviation = 0.25 * math.hypot(quadratic_x, quadratic_y)
        valid_x, bound_x = _exact_quadratic_component_bound(start_x, linear_x, quadratic_x)
        valid_y, bound_y = _exact_quadratic_component_bound(start_y, linear_y, quadratic_y)
        bound_valid = valid_x and valid_y
    values = (
        linear_x,
        linear_y,
        quadratic_x,
        quadratic_y,
        end_x,
        end_y,
        end_velocity_x,
        end_velocity_y,
        end_parameter_velocity_x,
        end_parameter_velocity_y,
        speed,
        parameter_speed,
        chord_deviation,
    )
    valid = bound_valid
    for value in values:
        if not math.isfinite(value):
            valid = False
    return (
        valid,
        end_x,
        end_y,
        linear_x,
        linear_y,
        quadratic_x,
        quadratic_y,
        bound_x,
        bound_y,
        speed,
        parameter_speed,
        chord_deviation,
    )


@njit(cache=True, fastmath=False, parallel=False, nogil=True)
def _prepare_exact_path_row(
    row: int,
    path_kind: UInt8Array,
    start_position_m: FloatArray,
    velocity_m_s: FloatArray,
    acceleration_m_s2: FloatArray,
    start_time_s: FloatArray,
    target_time_s: FloatArray,
    departing_facet_id: Int64Array,
    geometry_bbox_diagonal_m: float,
    facet_start_m: FloatArray,
    facet_end_m: FloatArray,
    facet_normal: FloatArray,
    facet_length_m: FloatArray,
    facet_group_id: Int32Array,
    maximum_facet_length_m: float,
    geometry_rtol: float,
    roundoff_ulps: int,
    query_lower_m: FloatArray,
    query_upper_m: FloatArray,
    linear_displacement_m: FloatArray,
    quadratic_displacement_m: FloatArray,
    path_position_bound_m: FloatArray,
    speed_m_s: FloatArray,
    parameter_speed_m: FloatArray,
) -> tuple[bool, bool]:
    start_x = start_position_m[row, 0]
    start_y = start_position_m[row, 1]
    velocity_x = velocity_m_s[row, 0]
    velocity_y = velocity_m_s[row, 1]
    acceleration_x = acceleration_m_s2[row, 0]
    acceleration_y = acceleration_m_s2[row, 1]
    interval_s = target_time_s[row] - start_time_s[row]
    metrics = _exact_path_metrics(
        path_kind[row],
        start_x,
        start_y,
        velocity_x,
        velocity_y,
        acceleration_x,
        acceleration_y,
        interval_s,
    )
    (
        valid,
        end_x,
        end_y,
        linear_x,
        linear_y,
        quadratic_x,
        quadratic_y,
        bound_x,
        bound_y,
        speed,
        parameter_speed,
        chord_deviation,
    ) = metrics
    linear_displacement_m[row, 0] = linear_x
    linear_displacement_m[row, 1] = linear_y
    quadratic_displacement_m[row, 0] = quadratic_x
    quadratic_displacement_m[row, 1] = quadratic_y
    path_position_bound_m[row, 0] = bound_x
    path_position_bound_m[row, 1] = bound_y
    speed_m_s[row] = speed
    parameter_speed_m[row] = parameter_speed
    if not valid:
        return False, False
    departure_valid = _exact_departure_is_certified(
        departing_facet_id[row],
        start_x,
        start_y,
        velocity_x,
        velocity_y,
        acceleration_x,
        acceleration_y,
        speed,
        start_time_s[row],
        interval_s,
        geometry_bbox_diagonal_m,
        facet_start_m,
        facet_end_m,
        facet_normal,
        facet_length_m,
        facet_group_id,
        geometry_rtol,
        roundoff_ulps,
    )
    if departing_facet_id[row] >= 0 and not departure_valid:
        return False, False
    if parameter_speed == 0.0:
        return True, False
    valid_padding, padding = _exact_query_padding(
        path_kind[row],
        start_x,
        start_y,
        end_x,
        end_y,
        bound_x,
        bound_y,
        speed,
        chord_deviation,
        start_time_s[row],
        interval_s,
        maximum_facet_length_m,
        geometry_bbox_diagonal_m,
        geometry_rtol,
        roundoff_ulps,
    )
    lower_x = min(start_x, end_x) - padding
    lower_y = min(start_y, end_y) - padding
    upper_x = max(start_x, end_x) + padding
    upper_y = max(start_y, end_y) + padding
    query_values = (lower_x, lower_y, upper_x, upper_y)
    for value in query_values:
        if not math.isfinite(value):
            valid_padding = False
    if not valid_padding:
        return False, False
    query_lower_m[row, 0] = lower_x
    query_lower_m[row, 1] = lower_y
    query_upper_m[row, 0] = upper_x
    query_upper_m[row, 1] = upper_y
    return True, True


@njit(cache=True, fastmath=False, parallel=False, nogil=True)
def _prepare_exact_paths_kernel(
    path_kind: UInt8Array,
    start_position_m: FloatArray,
    velocity_m_s: FloatArray,
    acceleration_m_s2: FloatArray,
    start_time_s: FloatArray,
    target_time_s: FloatArray,
    departing_facet_id: Int64Array,
    geometry_bbox_diagonal_m: float,
    facet_start_m: FloatArray,
    facet_end_m: FloatArray,
    facet_normal: FloatArray,
    facet_length_m: FloatArray,
    facet_group_id: Int32Array,
    geometry_rtol: float,
    roundoff_ulps: int,
    query_lower_m: FloatArray,
    query_upper_m: FloatArray,
    linear_displacement_m: FloatArray,
    quadratic_displacement_m: FloatArray,
    path_position_bound_m: FloatArray,
    speed_m_s: FloatArray,
    parameter_speed_m: FloatArray,
    ready: NDArray[np.bool_],
    failure_reason: UInt8Array,
) -> None:
    maximum_facet_length_m = 0.0
    for facet_id in range(facet_length_m.size):
        maximum_facet_length_m = max(maximum_facet_length_m, facet_length_m[facet_id])
    for row in range(path_kind.size):
        ready[row] = False
        failure_reason[row] = EXACT_FAILURE_NONE
        query_lower_m[row, 0] = 0.0
        query_lower_m[row, 1] = 0.0
        query_upper_m[row, 0] = 0.0
        query_upper_m[row, 1] = 0.0
        valid, row_ready = _prepare_exact_path_row(
            row,
            path_kind,
            start_position_m,
            velocity_m_s,
            acceleration_m_s2,
            start_time_s,
            target_time_s,
            departing_facet_id,
            geometry_bbox_diagonal_m,
            facet_start_m,
            facet_end_m,
            facet_normal,
            facet_length_m,
            facet_group_id,
            maximum_facet_length_m,
            geometry_rtol,
            roundoff_ulps,
            query_lower_m,
            query_upper_m,
            linear_displacement_m,
            quadratic_displacement_m,
            path_position_bound_m,
            speed_m_s,
            parameter_speed_m,
        )
        if not valid:
            failure_reason[row] = EXACT_FAILURE_INDETERMINATE_EVENT
            continue
        ready[row] = row_ready


@njit(cache=True, fastmath=False, parallel=False, nogil=True)
def _exact_line_parameters(
    displacement_x: float,
    displacement_y: float,
    facet_edge_x: float,
    facet_edge_y: float,
    offset_x: float,
    offset_y: float,
    path_length_m: float,
    facet_length_m: float,
    roundoff_ulps: int,
    path_padding_m: float,
) -> tuple[int, float, float]:
    local_scale = max(
        path_length_m,
        facet_length_m,
        abs(offset_x),
        abs(offset_y),
    )
    if not math.isfinite(local_scale) or local_scale <= 0.0:
        return 2, 0.0, 0.0
    path_x = displacement_x / local_scale
    path_y = displacement_y / local_scale
    facet_x = facet_edge_x / local_scale
    facet_y = facet_edge_y / local_scale
    local_offset_x = offset_x / local_scale
    local_offset_y = offset_y / local_scale
    denominator = _exact_sum2(path_x * facet_y, -path_y * facet_x)
    product_scale = abs(path_x * facet_y) + abs(path_y * facet_x)
    denominator_error = float(roundoff_ulps) * _FLOAT64_EPS * max(product_scale, _FLOAT64_EPS)
    if abs(denominator) <= denominator_error:
        local_length = math.hypot(facet_x, facet_y)
        if not math.isfinite(local_length) or local_length <= 0.0:
            return 2, 0.0, 0.0
        separation = (
            abs(_exact_sum2(local_offset_x * facet_y, -local_offset_y * facet_x))
            / local_length
            * local_scale
        )
        if not math.isfinite(separation) or separation <= path_padding_m:
            return 2, 0.0, 0.0
        return 0, 0.0, 0.0
    path_parameter = (
        _exact_sum2(
            local_offset_x * facet_y,
            -local_offset_y * facet_x,
        )
        / denominator
    )
    facet_parameter = (
        _exact_sum2(
            local_offset_x * path_y,
            -local_offset_y * path_x,
        )
        / denominator
    )
    if not math.isfinite(path_parameter) or not math.isfinite(facet_parameter):
        return 2, 0.0, 0.0
    return 1, path_parameter, facet_parameter


@njit(cache=True, fastmath=False, parallel=False, nogil=True)
def _exact_four_finite(first: float, second: float, third: float, fourth: float) -> bool:
    values = (first, second, third, fourth)
    for value in values:
        if not math.isfinite(value):
            return False
    return True


@njit(cache=True, fastmath=False, parallel=False, nogil=True)
def _exact_line_path_padding(
    start_x: float,
    start_y: float,
    displacement_x: float,
    displacement_y: float,
    speed_m_s: float,
    start_time_s: float,
    interval_s: float,
    facet_length_m: float,
    geometry_bbox_diagonal_m: float,
    geometry_rtol: float,
    roundoff_ulps: int,
) -> tuple[bool, float]:
    end_x = start_x + displacement_x
    end_y = start_y + displacement_y
    if math.hypot(start_x, start_y) >= math.hypot(end_x, end_y):
        representative_x, representative_y = start_x, start_y
    else:
        representative_x, representative_y = end_x, end_y
    end_time_s = start_time_s + interval_s
    representative_time = start_time_s if abs(start_time_s) >= abs(end_time_s) else end_time_s
    valid, path_padding, _ = _exact_event_budget(
        facet_length_m,
        geometry_bbox_diagonal_m,
        representative_x,
        representative_y,
        speed_m_s,
        interval_s,
        representative_time,
        geometry_rtol,
        roundoff_ulps,
    )
    return valid, path_padding


@njit(cache=True, fastmath=False, parallel=False, nogil=True)
def _exact_line_parameters_are_outside(
    path_parameter: float,
    facet_parameter: float,
    bounded_path: float,
    position_budget_m: float,
    time_budget_s: float,
    path_length_m: float,
    facet_length_m: float,
    interval_s: float,
) -> bool:
    path_slack = min(position_budget_m / path_length_m, time_budget_s / interval_s)
    facet_slack = position_budget_m / facet_length_m
    return (
        path_parameter < -path_slack
        or path_parameter > 1.0 + path_slack
        or facet_parameter < -facet_slack
        or facet_parameter > 1.0 + facet_slack
        or bounded_path <= 0.0
    )


@njit(cache=True, fastmath=False, parallel=False, nogil=True)
def _exact_line_facet_hit(
    facet_id: int,
    start_x: float,
    start_y: float,
    displacement_x: float,
    displacement_y: float,
    speed_m_s: float,
    start_time_s: float,
    interval_s: float,
    geometry_bbox_diagonal_m: float,
    facet_start_m: FloatArray,
    facet_end_m: FloatArray,
    facet_length_m: FloatArray,
    geometry_rtol: float,
    roundoff_ulps: int,
) -> tuple[bool, bool, float, float, float, float, float, float]:
    facet_start_x = facet_start_m[facet_id, 0]
    facet_start_y = facet_start_m[facet_id, 1]
    facet_edge_x = facet_end_m[facet_id, 0] - facet_start_x
    facet_edge_y = facet_end_m[facet_id, 1] - facet_start_y
    offset_x = facet_start_x - start_x
    offset_y = facet_start_y - start_y
    if not _exact_four_finite(facet_edge_x, facet_edge_y, offset_x, offset_y):
        return True, False, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
    path_length = math.hypot(displacement_x, displacement_y)
    facet_length = facet_length_m[facet_id]
    valid, path_padding = _exact_line_path_padding(
        start_x,
        start_y,
        displacement_x,
        displacement_y,
        speed_m_s,
        start_time_s,
        interval_s,
        facet_length,
        geometry_bbox_diagonal_m,
        geometry_rtol,
        roundoff_ulps,
    )
    if not valid:
        return True, False, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
    parameter_status, path_parameter, facet_parameter = _exact_line_parameters(
        displacement_x,
        displacement_y,
        facet_edge_x,
        facet_edge_y,
        offset_x,
        offset_y,
        path_length,
        facet_length,
        roundoff_ulps,
        path_padding,
    )
    if parameter_status == 2:
        return True, False, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
    if parameter_status == 0:
        return False, False, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
    bounded_path = min(max(path_parameter, 0.0), 1.0)
    approximate_x = start_x + bounded_path * displacement_x
    approximate_y = start_y + bounded_path * displacement_y
    approximate_time = start_time_s + bounded_path * interval_s
    valid, position_budget, time_budget = _exact_event_budget(
        facet_length,
        geometry_bbox_diagonal_m,
        approximate_x,
        approximate_y,
        speed_m_s,
        interval_s,
        approximate_time,
        geometry_rtol,
        roundoff_ulps,
    )
    if not valid:
        return True, False, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
    if _exact_line_parameters_are_outside(
        path_parameter,
        facet_parameter,
        bounded_path,
        position_budget,
        time_budget,
        path_length,
        facet_length,
        interval_s,
    ):
        return False, False, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
    bounded_facet = min(max(facet_parameter, 0.0), 1.0)
    path_x = start_x + bounded_path * displacement_x
    path_y = start_y + bounded_path * displacement_y
    facet_x = facet_start_x + bounded_facet * facet_edge_x
    facet_y = facet_start_y + bounded_facet * facet_edge_y
    residual = math.hypot(path_x - facet_x, path_y - facet_y)
    hit_time = start_time_s + bounded_path * interval_s
    if not math.isfinite(residual) or residual > position_budget:
        return True, False, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
    if not math.isfinite(hit_time) or hit_time <= start_time_s:
        return True, False, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
    valid, position_budget, time_budget = _exact_event_budget(
        facet_length,
        geometry_bbox_diagonal_m,
        path_x,
        path_y,
        speed_m_s,
        interval_s,
        hit_time,
        geometry_rtol,
        roundoff_ulps,
    )
    return (
        not valid,
        valid,
        hit_time,
        path_x,
        path_y,
        position_budget,
        time_budget,
        residual,
    )


@njit(cache=True, fastmath=False, parallel=False, nogil=True)
def _exact_degenerate_quadratic_roots(
    constant: float,
    linear: float,
    facet_local_x: float,
    facet_local_y: float,
    local_scale: float,
    path_padding_m: float,
) -> tuple[bool, int, float, float]:
    if linear != 0.0:
        root = -constant / linear
        return not math.isfinite(root), 1, root, 0.0
    local_length = math.hypot(facet_local_x, facet_local_y)
    if not math.isfinite(local_length) or local_length <= 0.0:
        return True, 0, 0.0, 0.0
    separation = abs(constant) / local_length * local_scale
    if not math.isfinite(separation) or separation <= path_padding_m:
        return True, 0, 0.0, 0.0
    return False, 0, 0.0, 0.0


@njit(cache=True, fastmath=False, parallel=False, nogil=True)
def _exact_nondegenerate_quadratic_roots(
    constant: float,
    linear: float,
    quadratic: float,
    roundoff_ulps: int,
) -> tuple[bool, int, float, float]:
    squared_linear = linear * linear
    four_quadratic_constant = 4.0 * quadratic * constant
    discriminant = _exact_sum2(squared_linear, -four_quadratic_constant)
    discriminant_error = (
        float(roundoff_ulps)
        * _FLOAT64_EPS
        * max(squared_linear + abs(four_quadratic_constant), _FLOAT64_EPS)
    )
    if not math.isfinite(discriminant) or not math.isfinite(discriminant_error):
        return True, 0, 0.0, 0.0
    if discriminant < -discriminant_error:
        return False, 0, 0.0, 0.0
    if abs(discriminant) <= discriminant_error:
        return True, 0, 0.0, 0.0
    square_root = math.sqrt(discriminant)
    stable_term = -0.5 * (linear + math.copysign(square_root, linear))
    if stable_term == 0.0 or not math.isfinite(stable_term):
        return True, 0, 0.0, 0.0
    first = stable_term / quadratic
    second = constant / stable_term
    if not math.isfinite(first) or not math.isfinite(second):
        return True, 0, 0.0, 0.0
    return False, 2, min(first, second), max(first, second)


@njit(cache=True, fastmath=False, parallel=False, nogil=True)
def _exact_quadratic_roots(
    linear_x: float,
    linear_y: float,
    quadratic_x: float,
    quadratic_y: float,
    facet_edge_x: float,
    facet_edge_y: float,
    offset_x: float,
    offset_y: float,
    facet_length_m: float,
    roundoff_ulps: int,
    path_padding_m: float,
) -> tuple[bool, int, float, float]:
    local_scale = max(
        math.hypot(linear_x, linear_y),
        math.hypot(quadratic_x, quadratic_y),
        facet_length_m,
        abs(offset_x),
        abs(offset_y),
    )
    if not math.isfinite(local_scale) or local_scale <= 0.0:
        return True, 0, 0.0, 0.0
    linear_local_x = linear_x / local_scale
    linear_local_y = linear_y / local_scale
    quadratic_local_x = quadratic_x / local_scale
    quadratic_local_y = quadratic_y / local_scale
    facet_local_x = facet_edge_x / local_scale
    facet_local_y = facet_edge_y / local_scale
    offset_local_x = offset_x / local_scale
    offset_local_y = offset_y / local_scale
    constant = _exact_sum2(
        offset_local_x * facet_local_y,
        -offset_local_y * facet_local_x,
    )
    linear = _exact_sum2(
        linear_local_x * facet_local_y,
        -linear_local_y * facet_local_x,
    )
    quadratic = _exact_sum2(
        quadratic_local_x * facet_local_y,
        -quadratic_local_y * facet_local_x,
    )
    if not _exact_four_finite(constant, linear, quadratic, local_scale):
        return True, 0, 0.0, 0.0
    if quadratic == 0.0:
        return _exact_degenerate_quadratic_roots(
            constant,
            linear,
            facet_local_x,
            facet_local_y,
            local_scale,
            path_padding_m,
        )
    return _exact_nondegenerate_quadratic_roots(
        constant,
        linear,
        quadratic,
        roundoff_ulps,
    )


@njit(cache=True, fastmath=False, parallel=False, nogil=True)
def _exact_quadratic_root_is_outside_interval(
    root: float,
    root_slack: float,
) -> bool:
    return root < -root_slack or root > 1.0 + root_slack


@njit(cache=True, fastmath=False, parallel=False, nogil=True)
def _exact_quadratic_facet_is_outside(
    facet_parameter: float,
    facet_slack: float,
    bounded_root: float,
) -> bool:
    return (
        facet_parameter < -facet_slack or facet_parameter > 1.0 + facet_slack or bounded_root <= 0.0
    )


@njit(cache=True, fastmath=False, parallel=False, nogil=True)
def _exact_quadratic_root_hit(
    root: float,
    start_x: float,
    start_y: float,
    linear_x: float,
    linear_y: float,
    quadratic_x: float,
    quadratic_y: float,
    facet_start_x: float,
    facet_start_y: float,
    facet_edge_x: float,
    facet_edge_y: float,
    facet_length_m: float,
    speed_m_s: float,
    parameter_speed_m: float,
    start_time_s: float,
    interval_s: float,
    geometry_bbox_diagonal_m: float,
    geometry_rtol: float,
    roundoff_ulps: int,
) -> tuple[bool, bool, float, float, float, float, float, float]:
    bounded_root = min(max(root, 0.0), 1.0)
    squared_root = bounded_root * bounded_root
    position_x = _exact_sum3(
        start_x,
        bounded_root * linear_x,
        squared_root * quadratic_x,
    )
    position_y = _exact_sum3(
        start_y,
        bounded_root * linear_y,
        squared_root * quadratic_y,
    )
    approximate_time = start_time_s + bounded_root * interval_s
    if not _exact_four_finite(position_x, position_y, 0.0, 0.0):
        return True, False, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
    valid, position_budget, time_budget = _exact_event_budget(
        facet_length_m,
        geometry_bbox_diagonal_m,
        position_x,
        position_y,
        speed_m_s,
        interval_s,
        approximate_time,
        geometry_rtol,
        roundoff_ulps,
    )
    if not valid:
        return True, False, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
    root_slack = min(position_budget / parameter_speed_m, time_budget / interval_s)
    if _exact_quadratic_root_is_outside_interval(root, root_slack):
        return False, False, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
    offset_x = position_x - facet_start_x
    offset_y = position_y - facet_start_y
    if not _exact_four_finite(offset_x, offset_y, 0.0, 0.0):
        return True, False, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
    tangent_x = facet_edge_x / facet_length_m
    tangent_y = facet_edge_y / facet_length_m
    facet_distance = _exact_sum2(offset_x * tangent_x, offset_y * tangent_y)
    facet_parameter = facet_distance / facet_length_m
    if not math.isfinite(facet_parameter):
        return True, False, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
    facet_slack = position_budget / facet_length_m
    if _exact_quadratic_facet_is_outside(
        facet_parameter,
        facet_slack,
        bounded_root,
    ):
        return False, False, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
    bounded_facet = min(max(facet_parameter, 0.0), 1.0)
    facet_x = facet_start_x + bounded_facet * facet_edge_x
    facet_y = facet_start_y + bounded_facet * facet_edge_y
    residual = math.hypot(position_x - facet_x, position_y - facet_y)
    hit_time = start_time_s + bounded_root * interval_s
    if not math.isfinite(residual) or residual > position_budget:
        return True, False, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
    if not math.isfinite(hit_time) or hit_time <= start_time_s:
        return True, False, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
    valid, position_budget, time_budget = _exact_event_budget(
        facet_length_m,
        geometry_bbox_diagonal_m,
        position_x,
        position_y,
        speed_m_s,
        interval_s,
        hit_time,
        geometry_rtol,
        roundoff_ulps,
    )
    return (
        not valid,
        valid,
        hit_time,
        position_x,
        position_y,
        position_budget,
        time_budget,
        residual,
    )


@njit(cache=True, fastmath=False, parallel=False, nogil=True)
def _exact_quadratic_facet_hit(
    facet_id: int,
    start_x: float,
    start_y: float,
    linear_x: float,
    linear_y: float,
    quadratic_x: float,
    quadratic_y: float,
    path_bound_x: float,
    path_bound_y: float,
    speed_m_s: float,
    parameter_speed_m: float,
    start_time_s: float,
    interval_s: float,
    geometry_bbox_diagonal_m: float,
    facet_start_m: FloatArray,
    facet_end_m: FloatArray,
    facet_length_m: FloatArray,
    geometry_rtol: float,
    roundoff_ulps: int,
) -> tuple[bool, bool, float, float, float, float, float, float]:
    facet_start_x = facet_start_m[facet_id, 0]
    facet_start_y = facet_start_m[facet_id, 1]
    facet_edge_x = facet_end_m[facet_id, 0] - facet_start_x
    facet_edge_y = facet_end_m[facet_id, 1] - facet_start_y
    offset_x = start_x - facet_start_x
    offset_y = start_y - facet_start_y
    if not (
        math.isfinite(facet_edge_x)
        and math.isfinite(facet_edge_y)
        and math.isfinite(offset_x)
        and math.isfinite(offset_y)
    ):
        return True, False, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
    facet_length = facet_length_m[facet_id]
    end_time_s = start_time_s + interval_s
    representative_time = start_time_s if abs(start_time_s) >= abs(end_time_s) else end_time_s
    valid, path_padding, _ = _exact_event_budget(
        facet_length,
        geometry_bbox_diagonal_m,
        path_bound_x,
        path_bound_y,
        speed_m_s,
        interval_s,
        representative_time,
        geometry_rtol,
        roundoff_ulps,
    )
    if not valid:
        return True, False, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
    failure, root_count, first_root, second_root = _exact_quadratic_roots(
        linear_x,
        linear_y,
        quadratic_x,
        quadratic_y,
        facet_edge_x,
        facet_edge_y,
        offset_x,
        offset_y,
        facet_length,
        roundoff_ulps,
        path_padding,
    )
    if failure:
        return True, False, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
    found = False
    selected = (False, False, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    for root_index in range(root_count):
        root = first_root if root_index == 0 else second_root
        candidate = _exact_quadratic_root_hit(
            root,
            start_x,
            start_y,
            linear_x,
            linear_y,
            quadratic_x,
            quadratic_y,
            facet_start_x,
            facet_start_y,
            facet_edge_x,
            facet_edge_y,
            facet_length,
            speed_m_s,
            parameter_speed_m,
            start_time_s,
            interval_s,
            geometry_bbox_diagonal_m,
            geometry_rtol,
            roundoff_ulps,
        )
        if candidate[0]:
            return candidate
        if candidate[1] and (not found or candidate[2] < selected[2]):
            selected = candidate
            found = True
    return selected


@njit(cache=True, fastmath=False, parallel=False, nogil=True)
def _exact_facet_hit(
    path_kind: np.uint8,
    facet_id: int,
    start_x: float,
    start_y: float,
    linear_x: float,
    linear_y: float,
    quadratic_x: float,
    quadratic_y: float,
    path_bound_x: float,
    path_bound_y: float,
    speed_m_s: float,
    parameter_speed_m: float,
    start_time_s: float,
    interval_s: float,
    geometry_bbox_diagonal_m: float,
    facet_start_m: FloatArray,
    facet_end_m: FloatArray,
    facet_length_m: FloatArray,
    geometry_rtol: float,
    roundoff_ulps: int,
) -> tuple[bool, bool, float, float, float, float, float, float]:
    if path_kind == EXACT_PATH_LINEAR:
        return _exact_line_facet_hit(
            facet_id,
            start_x,
            start_y,
            linear_x,
            linear_y,
            speed_m_s,
            start_time_s,
            interval_s,
            geometry_bbox_diagonal_m,
            facet_start_m,
            facet_end_m,
            facet_length_m,
            geometry_rtol,
            roundoff_ulps,
        )
    return _exact_quadratic_facet_hit(
        facet_id,
        start_x,
        start_y,
        linear_x,
        linear_y,
        quadratic_x,
        quadratic_y,
        path_bound_x,
        path_bound_y,
        speed_m_s,
        parameter_speed_m,
        start_time_s,
        interval_s,
        geometry_bbox_diagonal_m,
        facet_start_m,
        facet_end_m,
        facet_length_m,
        geometry_rtol,
        roundoff_ulps,
    )


@njit(cache=True, fastmath=False, parallel=False, nogil=True)
def _exact_axis_hit(
    axisymmetric_rz: bool,
    start_x: float,
    start_y: float,
    velocity_x: float,
    velocity_y: float,
    start_time_s: float,
    target_time_s: float,
) -> tuple[bool, bool, float, float, float]:
    if not axisymmetric_rz:
        return False, False, 0.0, 0.0, 0.0
    if start_x < 0.0:
        return True, False, 0.0, 0.0, 0.0
    if velocity_x >= 0.0:
        return False, False, 0.0, 0.0, 0.0
    interval_s = target_time_s - start_time_s
    radial_end = start_x + interval_s * velocity_x
    if radial_end > 0.0:
        return False, False, 0.0, 0.0, 0.0
    crossing_time = start_time_s + start_x / -velocity_x
    if start_x > 0.0 and not start_time_s < crossing_time <= target_time_s:
        return True, False, 0.0, 0.0, 0.0
    axial_position = start_y + (crossing_time - start_time_s) * velocity_y
    if not math.isfinite(crossing_time) or not math.isfinite(axial_position):
        return True, False, 0.0, 0.0, 0.0
    return False, True, crossing_time, 0.0, axial_position


@njit(cache=True, fastmath=False, parallel=False, nogil=True)
def _is_same_departing_support(
    facet_id: int,
    departing_facet_id: int,
    start_x: float,
    start_y: float,
    facet_start_m: FloatArray,
    facet_end_m: FloatArray,
) -> bool:
    """Recognize collinear split facets sharing the certified departure node."""

    if departing_facet_id < 0:
        return False
    if facet_id == departing_facet_id:
        return True
    departing_touches = (
        (facet_start_m[departing_facet_id, 0] == start_x)
        and (facet_start_m[departing_facet_id, 1] == start_y)
    ) or (
        (facet_end_m[departing_facet_id, 0] == start_x)
        and (facet_end_m[departing_facet_id, 1] == start_y)
    )
    candidate_touches = (
        (facet_start_m[facet_id, 0] == start_x) and (facet_start_m[facet_id, 1] == start_y)
    ) or ((facet_end_m[facet_id, 0] == start_x) and (facet_end_m[facet_id, 1] == start_y))
    if not departing_touches or not candidate_touches:
        return False
    departing_x = facet_end_m[departing_facet_id, 0] - facet_start_m[departing_facet_id, 0]
    departing_y = facet_end_m[departing_facet_id, 1] - facet_start_m[departing_facet_id, 1]
    candidate_x = facet_end_m[facet_id, 0] - facet_start_m[facet_id, 0]
    candidate_y = facet_end_m[facet_id, 1] - facet_start_m[facet_id, 1]
    return departing_x * candidate_y == departing_y * candidate_x


@njit(cache=True, fastmath=False, parallel=False, nogil=True)
def _find_first_exact_wall(
    path_kind: np.uint8,
    start_x: float,
    start_y: float,
    linear_x: float,
    linear_y: float,
    quadratic_x: float,
    quadratic_y: float,
    path_bound_x: float,
    path_bound_y: float,
    speed_m_s: float,
    parameter_speed_m: float,
    start_time_s: float,
    interval_s: float,
    departing_facet_id: int,
    broad_begin: int,
    broad_end: int,
    broad_candidates: Int64Array,
    geometry_bbox_diagonal_m: float,
    facet_start_m: FloatArray,
    facet_end_m: FloatArray,
    facet_length_m: FloatArray,
    facet_contact_enabled: NDArray[np.bool_],
    geometry_rtol: float,
    roundoff_ulps: int,
) -> tuple[bool, bool, int, float, float, float, float, float, float]:
    found = False
    primary = -1
    selected_time = 0.0
    selected_x = 0.0
    selected_y = 0.0
    selected_position_budget = 0.0
    selected_time_budget = 0.0
    selected_residual = 0.0
    for offset in range(broad_begin, broad_end):
        facet_id = broad_candidates[offset]
        if (
            _is_same_departing_support(
                facet_id,
                departing_facet_id,
                start_x,
                start_y,
                facet_start_m,
                facet_end_m,
            )
            or not facet_contact_enabled[facet_id]
        ):
            continue
        candidate = _exact_facet_hit(
            path_kind,
            facet_id,
            start_x,
            start_y,
            linear_x,
            linear_y,
            quadratic_x,
            quadratic_y,
            path_bound_x,
            path_bound_y,
            speed_m_s,
            parameter_speed_m,
            start_time_s,
            interval_s,
            geometry_bbox_diagonal_m,
            facet_start_m,
            facet_end_m,
            facet_length_m,
            geometry_rtol,
            roundoff_ulps,
        )
        if candidate[0]:
            return True, False, -1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
        if candidate[1] and (
            not found
            or candidate[2] < selected_time
            or (candidate[2] == selected_time and facet_id < primary)
        ):
            found = True
            primary = facet_id
            selected_time = candidate[2]
            selected_x = candidate[3]
            selected_y = candidate[4]
            selected_position_budget = candidate[5]
            selected_time_budget = candidate[6]
            selected_residual = candidate[7]
    return (
        False,
        found,
        primary,
        selected_time,
        selected_x,
        selected_y,
        selected_position_budget,
        selected_time_budget,
        selected_residual,
    )


@njit(cache=True, fastmath=False, parallel=False, nogil=True)
def _hits_are_simultaneous(
    candidate_time: float,
    candidate_x: float,
    candidate_y: float,
    candidate_position_budget: float,
    candidate_time_budget: float,
    first_time: float,
    first_x: float,
    first_y: float,
    first_position_budget: float,
    first_time_budget: float,
) -> bool:
    position_budget = max(first_position_budget, candidate_position_budget)
    time_budget = max(first_time_budget, candidate_time_budget)
    separation = math.hypot(candidate_x - first_x, candidate_y - first_y)
    return abs(candidate_time - first_time) <= time_budget and separation <= position_budget


@njit(cache=True, fastmath=False, parallel=False, nogil=True)
def _reduce_simultaneous_exact_hits(
    path_kind: np.uint8,
    start_x: float,
    start_y: float,
    linear_x: float,
    linear_y: float,
    quadratic_x: float,
    quadratic_y: float,
    path_bound_x: float,
    path_bound_y: float,
    speed_m_s: float,
    parameter_speed_m: float,
    start_time_s: float,
    interval_s: float,
    departing_facet_id: int,
    broad_begin: int,
    broad_end: int,
    broad_candidates: Int64Array,
    first_facet_id: int,
    first_time: float,
    first_x: float,
    first_y: float,
    first_position_budget: float,
    first_time_budget: float,
    first_residual: float,
    geometry_bbox_diagonal_m: float,
    facet_start_m: FloatArray,
    facet_end_m: FloatArray,
    facet_length_m: FloatArray,
    facet_node_ids: Int64Array,
    facet_contact_enabled: NDArray[np.bool_],
    geometry_rtol: float,
    roundoff_ulps: int,
) -> tuple[bool, int, float, float, float]:
    count = 0
    position_budget = first_position_budget
    time_budget = first_time_budget
    residual = first_residual
    common_node0 = facet_node_ids[first_facet_id, 0]
    common_node1 = facet_node_ids[first_facet_id, 1]
    for offset in range(broad_begin, broad_end):
        facet_id = broad_candidates[offset]
        if (
            _is_same_departing_support(
                facet_id,
                departing_facet_id,
                start_x,
                start_y,
                facet_start_m,
                facet_end_m,
            )
            or not facet_contact_enabled[facet_id]
        ):
            continue
        candidate = _exact_facet_hit(
            path_kind,
            facet_id,
            start_x,
            start_y,
            linear_x,
            linear_y,
            quadratic_x,
            quadratic_y,
            path_bound_x,
            path_bound_y,
            speed_m_s,
            parameter_speed_m,
            start_time_s,
            interval_s,
            geometry_bbox_diagonal_m,
            facet_start_m,
            facet_end_m,
            facet_length_m,
            geometry_rtol,
            roundoff_ulps,
        )
        if candidate[0]:
            return True, 0, 0.0, 0.0, 0.0
        if candidate[1] and _hits_are_simultaneous(
            candidate[2],
            candidate[3],
            candidate[4],
            candidate[5],
            candidate[6],
            first_time,
            first_x,
            first_y,
            first_position_budget,
            first_time_budget,
        ):
            candidate_node0 = facet_node_ids[facet_id, 0]
            candidate_node1 = facet_node_ids[facet_id, 1]
            if common_node0 != candidate_node0 and common_node0 != candidate_node1:
                common_node0 = -1
            if common_node1 != candidate_node0 and common_node1 != candidate_node1:
                common_node1 = -1
            if common_node0 < 0 and common_node1 < 0:
                return True, 0, 0.0, 0.0, 0.0
            count += 1
            position_budget = max(position_budget, candidate[5])
            time_budget = max(time_budget, candidate[6])
            residual = max(residual, candidate[7])
    return False, count, position_budget, time_budget, residual


@njit(cache=True, fastmath=False, parallel=False, nogil=True)
def _locate_exact_event_row(
    axisymmetric_rz: bool,
    path_kind: np.uint8,
    start_x: float,
    start_y: float,
    velocity_x: float,
    velocity_y: float,
    start_time_s: float,
    target_time_s: float,
    departing_facet_id: int,
    linear_x: float,
    linear_y: float,
    quadratic_x: float,
    quadratic_y: float,
    path_bound_x: float,
    path_bound_y: float,
    speed_m_s: float,
    parameter_speed_m: float,
    broad_begin: int,
    broad_end: int,
    broad_candidates: Int64Array,
    geometry_bbox_diagonal_m: float,
    facet_start_m: FloatArray,
    facet_end_m: FloatArray,
    facet_length_m: FloatArray,
    facet_node_ids: Int64Array,
    facet_contact_enabled: NDArray[np.bool_],
    geometry_rtol: float,
    roundoff_ulps: int,
) -> tuple[np.uint8, int, float, float, float, float, float, float, float, float, int]:
    interval_s = target_time_s - start_time_s
    wall = _find_first_exact_wall(
        path_kind,
        start_x,
        start_y,
        linear_x,
        linear_y,
        quadratic_x,
        quadratic_y,
        path_bound_x,
        path_bound_y,
        speed_m_s,
        parameter_speed_m,
        start_time_s,
        interval_s,
        departing_facet_id,
        broad_begin,
        broad_end,
        broad_candidates,
        geometry_bbox_diagonal_m,
        facet_start_m,
        facet_end_m,
        facet_length_m,
        facet_contact_enabled,
        geometry_rtol,
        roundoff_ulps,
    )
    if wall[0]:
        return EXACT_STATUS_FAILURE, -1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0
    wall_found = wall[1]
    count = 0
    position_budget = wall[6]
    time_budget = wall[7]
    residual = wall[8]
    if wall_found:
        reduced = _reduce_simultaneous_exact_hits(
            path_kind,
            start_x,
            start_y,
            linear_x,
            linear_y,
            quadratic_x,
            quadratic_y,
            path_bound_x,
            path_bound_y,
            speed_m_s,
            parameter_speed_m,
            start_time_s,
            interval_s,
            departing_facet_id,
            broad_begin,
            broad_end,
            broad_candidates,
            wall[2],
            wall[3],
            wall[4],
            wall[5],
            wall[6],
            wall[7],
            wall[8],
            geometry_bbox_diagonal_m,
            facet_start_m,
            facet_end_m,
            facet_length_m,
            facet_node_ids,
            facet_contact_enabled,
            geometry_rtol,
            roundoff_ulps,
        )
        if reduced[0]:
            return EXACT_STATUS_FAILURE, -1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0
        count, position_budget, time_budget, residual = (
            reduced[1],
            reduced[2],
            reduced[3],
            reduced[4],
        )
    axis = _exact_axis_hit(
        axisymmetric_rz,
        start_x,
        start_y,
        velocity_x,
        velocity_y,
        start_time_s,
        target_time_s,
    )
    if axis[0]:
        return EXACT_STATUS_FAILURE, -1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0
    if axis[1] and (not wall_found or wall[3] > axis[2] + time_budget):
        return (
            EXACT_STATUS_AXIS,
            -1,
            axis[2],
            axis[3],
            axis[4],
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0,
        )
    if wall_found:
        return (
            EXACT_STATUS_WALL,
            wall[2],
            wall[3],
            wall[4],
            wall[5],
            position_budget,
            time_budget,
            residual,
            wall[6],
            wall[7],
            count,
        )
    return EXACT_STATUS_CLEAR, -1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0


@njit(cache=True, fastmath=False, parallel=False, nogil=True)
def _finite_point_aabb_distance(
    point_x: float,
    point_y: float,
    lower_x: float,
    lower_y: float,
    upper_x: float,
    upper_y: float,
) -> float:
    dx = max(lower_x - point_x, 0.0, point_x - upper_x)
    dy = max(lower_y - point_y, 0.0, point_y - upper_y)
    return math.hypot(dx, dy)


@njit(cache=True, fastmath=False, parallel=False, nogil=True)
def _finite_segment_intersects_aabb(
    start_x: float,
    start_y: float,
    end_x: float,
    end_y: float,
    lower_x: float,
    lower_y: float,
    upper_x: float,
    upper_y: float,
) -> bool:
    low = 0.0
    high = 1.0
    delta_x = end_x - start_x
    delta_y = end_y - start_y
    for origin, delta, lower, upper in (
        (start_x, delta_x, lower_x, upper_x),
        (start_y, delta_y, lower_y, upper_y),
    ):
        if delta == 0.0:
            if origin < lower or origin > upper:
                return False
            continue
        first = (lower - origin) / delta
        second = (upper - origin) / delta
        if first > second:
            first, second = second, first
        low = max(low, first)
        high = min(high, second)
        if low > high:
            return False
    return True


@njit(cache=True, fastmath=False, parallel=False, nogil=True)
def _finite_segment_aabb_distance(
    start_x: float,
    start_y: float,
    end_x: float,
    end_y: float,
    lower_x: float,
    lower_y: float,
    upper_x: float,
    upper_y: float,
) -> float:
    if _finite_segment_intersects_aabb(
        start_x, start_y, end_x, end_y, lower_x, lower_y, upper_x, upper_y
    ):
        return 0.0
    minimum = min(
        _finite_point_aabb_distance(start_x, start_y, lower_x, lower_y, upper_x, upper_y),
        _finite_point_aabb_distance(end_x, end_y, lower_x, lower_y, upper_x, upper_y),
    )
    edge_x = end_x - start_x
    edge_y = end_y - start_y
    length = math.hypot(edge_x, edge_y)
    for corner_x, corner_y in (
        (lower_x, lower_y),
        (lower_x, upper_y),
        (upper_x, lower_y),
        (upper_x, upper_y),
    ):
        along = ((corner_x - start_x) * edge_x + (corner_y - start_y) * edge_y) / (length * length)
        parameter = min(max(along, 0.0), 1.0)
        projected_x = start_x + parameter * edge_x
        projected_y = start_y + parameter * edge_y
        minimum = min(minimum, math.hypot(corner_x - projected_x, corner_y - projected_y))
    return minimum


@njit(cache=True, fastmath=False, parallel=False, nogil=True)
def _finite_quadratic_position(
    parameter: float,
    start_x: float,
    start_y: float,
    linear_x: float,
    linear_y: float,
    quadratic_x: float,
    quadratic_y: float,
) -> tuple[float, float]:
    return (
        start_x + parameter * linear_x + parameter * parameter * quadratic_x,
        start_y + parameter * linear_y + parameter * parameter * quadratic_y,
    )


@njit(cache=True, fastmath=False, parallel=False, nogil=True)
def _finite_quadratic_interval_bounds(
    lower: float,
    upper: float,
    start_x: float,
    start_y: float,
    linear_x: float,
    linear_y: float,
    quadratic_x: float,
    quadratic_y: float,
) -> tuple[float, float, float, float]:
    lower_x, lower_y = _finite_quadratic_position(
        lower, start_x, start_y, linear_x, linear_y, quadratic_x, quadratic_y
    )
    upper_x, upper_y = _finite_quadratic_position(
        upper, start_x, start_y, linear_x, linear_y, quadratic_x, quadratic_y
    )
    minimum_x = min(lower_x, upper_x)
    maximum_x = max(lower_x, upper_x)
    minimum_y = min(lower_y, upper_y)
    maximum_y = max(lower_y, upper_y)
    if quadratic_x != 0.0:
        stationary_x = -linear_x / (2.0 * quadratic_x)
        if lower < stationary_x < upper:
            value_x, _ = _finite_quadratic_position(
                stationary_x,
                start_x,
                start_y,
                linear_x,
                linear_y,
                quadratic_x,
                quadratic_y,
            )
            minimum_x = min(minimum_x, value_x)
            maximum_x = max(maximum_x, value_x)
    if quadratic_y != 0.0:
        stationary_y = -linear_y / (2.0 * quadratic_y)
        if lower < stationary_y < upper:
            _, value_y = _finite_quadratic_position(
                stationary_y,
                start_x,
                start_y,
                linear_x,
                linear_y,
                quadratic_x,
                quadratic_y,
            )
            minimum_y = min(minimum_y, value_y)
            maximum_y = max(maximum_y, value_y)
    return minimum_x, minimum_y, maximum_x, maximum_y


@njit(cache=True, fastmath=False, parallel=False, nogil=True)
def _finite_line_circle_root(
    start_x: float,
    start_y: float,
    displacement_x: float,
    displacement_y: float,
    center_x: float,
    center_y: float,
    radius: float,
    skip_start: bool,
    start_tolerance: float,
) -> float:
    offset_x = start_x - center_x
    offset_y = start_y - center_y
    coefficient_a = displacement_x * displacement_x + displacement_y * displacement_y
    if coefficient_a == 0.0:
        return math.inf
    coefficient_b = 2.0 * (offset_x * displacement_x + offset_y * displacement_y)
    coefficient_c = offset_x * offset_x + offset_y * offset_y - radius * radius
    discriminant = coefficient_b * coefficient_b - 4.0 * coefficient_a * coefficient_c
    if discriminant < 0.0 or not math.isfinite(discriminant):
        return math.inf
    root = math.sqrt(max(discriminant, 0.0))
    first = (-coefficient_b - root) / (2.0 * coefficient_a)
    second = (-coefficient_b + root) / (2.0 * coefficient_a)
    best = math.inf
    for candidate in (first, second):
        if candidate < 0.0 or candidate > 1.0:
            continue
        if skip_start and candidate <= start_tolerance:
            continue
        best = min(best, candidate)
    return best


@njit(cache=True, fastmath=False, parallel=False, nogil=True)
def _finite_line_capsule_first_parameter(
    start_x: float,
    start_y: float,
    displacement_x: float,
    displacement_y: float,
    facet_start_x: float,
    facet_start_y: float,
    facet_end_x: float,
    facet_end_y: float,
    facet_normal_x: float,
    facet_normal_y: float,
    facet_length: float,
    radius: float,
    skip_start: bool,
    start_tolerance: float,
) -> float:
    edge_x = facet_end_x - facet_start_x
    edge_y = facet_end_y - facet_start_y
    tangent_x = edge_x / facet_length
    tangent_y = edge_y / facet_length
    offset_x = start_x - facet_start_x
    offset_y = start_y - facet_start_y
    signed_start = offset_x * facet_normal_x + offset_y * facet_normal_y
    signed_delta = displacement_x * facet_normal_x + displacement_y * facet_normal_y
    best = math.inf
    if signed_delta != 0.0:
        for signed_target in (-radius, radius):
            candidate = (signed_target - signed_start) / signed_delta
            if candidate < 0.0 or candidate > 1.0:
                continue
            if skip_start and candidate <= start_tolerance:
                continue
            hit_x = start_x + candidate * displacement_x
            hit_y = start_y + candidate * displacement_y
            along = (hit_x - facet_start_x) * tangent_x + (hit_y - facet_start_y) * tangent_y
            if 0.0 <= along <= facet_length:
                best = min(best, candidate)
    best = min(
        best,
        _finite_line_circle_root(
            start_x,
            start_y,
            displacement_x,
            displacement_y,
            facet_start_x,
            facet_start_y,
            radius,
            skip_start,
            start_tolerance,
        ),
        _finite_line_circle_root(
            start_x,
            start_y,
            displacement_x,
            displacement_y,
            facet_end_x,
            facet_end_y,
            radius,
            skip_start,
            start_tolerance,
        ),
    )
    return best


@njit(cache=True, fastmath=False, parallel=False, nogil=True)
def _finite_quadratic_capsule_value(
    parameter: float,
    start_x: float,
    start_y: float,
    linear_x: float,
    linear_y: float,
    quadratic_x: float,
    quadratic_y: float,
    facet_start_x: float,
    facet_start_y: float,
    facet_end_x: float,
    facet_end_y: float,
    facet_length: float,
    radius: float,
) -> float:
    position = _finite_quadratic_position(
        parameter,
        start_x,
        start_y,
        linear_x,
        linear_y,
        quadratic_x,
        quadratic_y,
    )
    return (
        _finite_point_segment_distance_values(
            position[0],
            position[1],
            facet_start_x,
            facet_start_y,
            facet_end_x,
            facet_end_y,
            facet_length,
        )
        - radius
    )


@njit(cache=True, fastmath=False, parallel=False, nogil=True)
def _finite_bisect_quadratic_capsule_entry(
    outside_parameter: float,
    inside_parameter: float,
    start_x: float,
    start_y: float,
    linear_x: float,
    linear_y: float,
    quadratic_x: float,
    quadratic_y: float,
    facet_start_x: float,
    facet_start_y: float,
    facet_end_x: float,
    facet_end_y: float,
    facet_length: float,
    radius: float,
    time_parameter_budget: float,
) -> float:
    for _ in range(64):
        if inside_parameter - outside_parameter <= time_parameter_budget:
            break
        trial = 0.5 * (outside_parameter + inside_parameter)
        trial_value = _finite_quadratic_capsule_value(
            trial,
            start_x,
            start_y,
            linear_x,
            linear_y,
            quadratic_x,
            quadratic_y,
            facet_start_x,
            facet_start_y,
            facet_end_x,
            facet_end_y,
            facet_length,
            radius,
        )
        if trial_value <= 0.0:
            inside_parameter = trial
        else:
            outside_parameter = trial
    return inside_parameter


@njit(cache=True, fastmath=False, parallel=False, nogil=True)
def _finite_quadratic_bracketed_entry(
    lower: float,
    midpoint: float,
    upper: float,
    lower_value: float,
    midpoint_value: float,
    upper_value: float,
    start_x: float,
    start_y: float,
    linear_x: float,
    linear_y: float,
    quadratic_x: float,
    quadratic_y: float,
    facet_start_x: float,
    facet_start_y: float,
    facet_end_x: float,
    facet_end_y: float,
    facet_length: float,
    radius: float,
    position_budget: float,
    time_parameter_budget: float,
) -> float:
    inside_parameter = midpoint if midpoint_value <= position_budget else math.inf
    bracket_lower = lower
    if not math.isfinite(inside_parameter) and upper_value <= position_budget:
        inside_parameter = upper
        bracket_lower = midpoint
    if not math.isfinite(inside_parameter):
        return math.inf
    outside_value = _finite_quadratic_capsule_value(
        bracket_lower,
        start_x,
        start_y,
        linear_x,
        linear_y,
        quadratic_x,
        quadratic_y,
        facet_start_x,
        facet_start_y,
        facet_end_x,
        facet_end_y,
        facet_length,
        radius,
    )
    if lower_value <= position_budget and outside_value <= position_budget:
        return math.inf
    return _finite_bisect_quadratic_capsule_entry(
        bracket_lower,
        inside_parameter,
        start_x,
        start_y,
        linear_x,
        linear_y,
        quadratic_x,
        quadratic_y,
        facet_start_x,
        facet_start_y,
        facet_end_x,
        facet_end_y,
        facet_length,
        radius,
        time_parameter_budget,
    )


@njit(cache=True, fastmath=False, parallel=False, nogil=True)
def _finite_quadratic_capsule_interval(
    lower: float,
    upper: float,
    start_x: float,
    start_y: float,
    linear_x: float,
    linear_y: float,
    quadratic_x: float,
    quadratic_y: float,
    facet_start_x: float,
    facet_start_y: float,
    facet_end_x: float,
    facet_end_y: float,
    facet_length: float,
    radius: float,
    position_budget: float,
    time_parameter_budget: float,
    skip_start: bool,
) -> tuple[int, float]:
    bounds = _finite_quadratic_interval_bounds(
        lower, upper, start_x, start_y, linear_x, linear_y, quadratic_x, quadratic_y
    )
    lower_distance = _finite_segment_aabb_distance(
        facet_start_x,
        facet_start_y,
        facet_end_x,
        facet_end_y,
        bounds[0],
        bounds[1],
        bounds[2],
        bounds[3],
    )
    if lower_distance > radius + position_budget:
        return 0, 0.0
    midpoint = 0.5 * (lower + upper)
    lower_value = _finite_quadratic_capsule_value(
        lower,
        start_x,
        start_y,
        linear_x,
        linear_y,
        quadratic_x,
        quadratic_y,
        facet_start_x,
        facet_start_y,
        facet_end_x,
        facet_end_y,
        facet_length,
        radius,
    )
    if lower_value <= position_budget and not (skip_start and lower <= time_parameter_budget):
        return 1, lower
    midpoint_value = _finite_quadratic_capsule_value(
        midpoint,
        start_x,
        start_y,
        linear_x,
        linear_y,
        quadratic_x,
        quadratic_y,
        facet_start_x,
        facet_start_y,
        facet_end_x,
        facet_end_y,
        facet_length,
        radius,
    )
    upper_value = _finite_quadratic_capsule_value(
        upper,
        start_x,
        start_y,
        linear_x,
        linear_y,
        quadratic_x,
        quadratic_y,
        facet_start_x,
        facet_start_y,
        facet_end_x,
        facet_end_y,
        facet_length,
        radius,
    )
    entry = _finite_quadratic_bracketed_entry(
        lower,
        midpoint,
        upper,
        lower_value,
        midpoint_value,
        upper_value,
        start_x,
        start_y,
        linear_x,
        linear_y,
        quadratic_x,
        quadratic_y,
        facet_start_x,
        facet_start_y,
        facet_end_x,
        facet_end_y,
        facet_length,
        radius,
        position_budget,
        time_parameter_budget,
    )
    if math.isfinite(entry) and not (skip_start and entry <= time_parameter_budget):
        return 1, entry
    span = math.hypot(bounds[2] - bounds[0], bounds[3] - bounds[1])
    resolved = upper - lower <= time_parameter_budget or span <= position_budget
    if resolved:
        return (0, 0.0) if skip_start and lower <= time_parameter_budget else (-1, 0.0)
    return 2, midpoint


@njit(cache=True, fastmath=False, parallel=False, nogil=True)
def _finite_quadratic_capsule_first_parameter(
    start_x: float,
    start_y: float,
    linear_x: float,
    linear_y: float,
    quadratic_x: float,
    quadratic_y: float,
    facet_start_x: float,
    facet_start_y: float,
    facet_end_x: float,
    facet_end_y: float,
    facet_length: float,
    radius: float,
    position_budget: float,
    time_parameter_budget: float,
    skip_start: bool,
) -> tuple[int, float]:
    stack_lower = np.empty(80, dtype=np.float64)
    stack_upper = np.empty(80, dtype=np.float64)
    stack_lower[0] = 0.0
    stack_upper[0] = 1.0
    top = 0
    work = 0
    while top >= 0:
        lower = stack_lower[top]
        upper = stack_upper[top]
        top -= 1
        work += 1
        if work > 8192:
            return -1, 0.0
        decision, parameter = _finite_quadratic_capsule_interval(
            lower,
            upper,
            start_x,
            start_y,
            linear_x,
            linear_y,
            quadratic_x,
            quadratic_y,
            facet_start_x,
            facet_start_y,
            facet_end_x,
            facet_end_y,
            facet_length,
            radius,
            position_budget,
            time_parameter_budget,
            skip_start,
        )
        if decision < 0:
            return -1, 0.0
        if decision == 1:
            return 1, parameter
        if decision == 0:
            continue
        if top + 2 >= stack_lower.size:
            return -1, 0.0
        top += 1
        stack_lower[top] = parameter
        stack_upper[top] = upper
        top += 1
        stack_lower[top] = lower
        stack_upper[top] = parameter
    return 0, 0.0


@njit(cache=True, fastmath=False, parallel=False, nogil=True)
def _finite_point_segment_distance_values(
    point_x: float,
    point_y: float,
    start_x: float,
    start_y: float,
    end_x: float,
    end_y: float,
    length: float,
) -> float:
    edge_x = end_x - start_x
    edge_y = end_y - start_y
    along = ((point_x - start_x) * edge_x + (point_y - start_y) * edge_y) / length
    parameter = min(max(along / length, 0.0), 1.0)
    projected_x = start_x + parameter * edge_x
    projected_y = start_y + parameter * edge_y
    return math.hypot(point_x - projected_x, point_y - projected_y)


@njit(cache=True, fastmath=False, parallel=False, nogil=True)
def _finite_segments_intersect(
    first_start_x: float,
    first_start_y: float,
    first_end_x: float,
    first_end_y: float,
    second_start_x: float,
    second_start_y: float,
    second_end_x: float,
    second_end_y: float,
) -> bool:
    first_x = first_end_x - first_start_x
    first_y = first_end_y - first_start_y
    second_x = second_end_x - second_start_x
    second_y = second_end_y - second_start_y
    offset_x = second_start_x - first_start_x
    offset_y = second_start_y - first_start_y
    denominator = first_x * second_y - first_y * second_x
    if denominator == 0.0:
        return False
    first_parameter = (offset_x * second_y - offset_y * second_x) / denominator
    second_parameter = (offset_x * first_y - offset_y * first_x) / denominator
    return 0.0 <= first_parameter <= 1.0 and 0.0 <= second_parameter <= 1.0


@njit(cache=True, fastmath=False, parallel=False, nogil=True)
def _finite_segment_segment_distance(
    first_start_x: float,
    first_start_y: float,
    first_end_x: float,
    first_end_y: float,
    second_start_x: float,
    second_start_y: float,
    second_end_x: float,
    second_end_y: float,
    second_length: float,
) -> float:
    first_length = math.hypot(first_end_x - first_start_x, first_end_y - first_start_y)
    if _finite_segments_intersect(
        first_start_x,
        first_start_y,
        first_end_x,
        first_end_y,
        second_start_x,
        second_start_y,
        second_end_x,
        second_end_y,
    ):
        return 0.0
    return min(
        _finite_point_segment_distance_values(
            first_start_x,
            first_start_y,
            second_start_x,
            second_start_y,
            second_end_x,
            second_end_y,
            second_length,
        ),
        _finite_point_segment_distance_values(
            first_end_x,
            first_end_y,
            second_start_x,
            second_start_y,
            second_end_x,
            second_end_y,
            second_length,
        ),
        _finite_point_segment_distance_values(
            second_start_x,
            second_start_y,
            first_start_x,
            first_start_y,
            first_end_x,
            first_end_y,
            first_length,
        ),
        _finite_point_segment_distance_values(
            second_end_x,
            second_end_y,
            first_start_x,
            first_start_y,
            first_end_x,
            first_end_y,
            first_length,
        ),
    )


@njit(cache=True, fastmath=False, parallel=False, nogil=True)
def _finite_contact_departure_is_certified(
    row: int,
    facet_id: int,
    radius: float,
    position_budget: float,
    start_position_m: FloatArray,
    position_lower_m: FloatArray,
    position_upper_m: FloatArray,
    velocity_lower_m_s: FloatArray,
    velocity_upper_m_s: FloatArray,
    facet_start_m: FloatArray,
    facet_end_m: FloatArray,
    facet_length_m: FloatArray,
    roundoff_ulps: int,
) -> bool:
    start_x = start_position_m[row, 0]
    start_y = start_position_m[row, 1]
    edge_x = facet_end_m[facet_id, 0] - facet_start_m[facet_id, 0]
    edge_y = facet_end_m[facet_id, 1] - facet_start_m[facet_id, 1]
    length = facet_length_m[facet_id]
    tangent_x = edge_x / length
    tangent_y = edge_y / length
    along_lower = (
        (position_lower_m[row, 0] if tangent_x >= 0.0 else position_upper_m[row, 0])
        - facet_start_m[facet_id, 0]
    ) * tangent_x + (
        (position_lower_m[row, 1] if tangent_y >= 0.0 else position_upper_m[row, 1])
        - facet_start_m[facet_id, 1]
    ) * tangent_y
    along_upper = (
        (position_upper_m[row, 0] if tangent_x >= 0.0 else position_lower_m[row, 0])
        - facet_start_m[facet_id, 0]
    ) * tangent_x + (
        (position_upper_m[row, 1] if tangent_y >= 0.0 else position_lower_m[row, 1])
        - facet_start_m[facet_id, 1]
    ) * tangent_y
    if along_lower <= position_budget or along_upper >= length - position_budget:
        return False
    along = (
        (start_x - facet_start_m[facet_id, 0]) * edge_x
        + (start_y - facet_start_m[facet_id, 1]) * edge_y
    ) / (length * length)
    along = min(max(along, 0.0), 1.0)
    closest_x = facet_start_m[facet_id, 0] + along * edge_x
    closest_y = facet_start_m[facet_id, 1] + along * edge_y
    normal_x = closest_x - start_x
    normal_y = closest_y - start_y
    distance = math.hypot(normal_x, normal_y)
    if distance == 0.0 or abs(distance - radius) > position_budget:
        return False
    normal_x /= distance
    normal_y /= distance
    maximum_outward_speed = (
        velocity_upper_m_s[row, 0] if normal_x >= 0.0 else velocity_lower_m_s[row, 0]
    ) * normal_x + (
        velocity_upper_m_s[row, 1] if normal_y >= 0.0 else velocity_lower_m_s[row, 1]
    ) * normal_y
    speed_scale = max(
        abs(velocity_lower_m_s[row, 0]),
        abs(velocity_lower_m_s[row, 1]),
        abs(velocity_upper_m_s[row, 0]),
        abs(velocity_upper_m_s[row, 1]),
    )
    margin = float(roundoff_ulps) * _FLOAT64_EPS * max(speed_scale, _FLOAT64_EPS)
    return maximum_outward_speed < -margin


@njit(cache=True, fastmath=False, parallel=False, nogil=True)
def _finite_curved_facet_decision(
    row: int,
    facet_id: int,
    radius: float,
    interval_s: float,
    displacement_x: float,
    displacement_y: float,
    chord_deviation: float,
    start_position_m: FloatArray,
    end_position_m: FloatArray,
    position_lower_m: FloatArray,
    position_upper_m: FloatArray,
    velocity_lower_m_s: FloatArray,
    velocity_upper_m_s: FloatArray,
    start_time_s: FloatArray,
    root_interval_s: FloatArray,
    certify_start_contact_departure: NDArray[np.bool_],
    chord_deviation_valid: NDArray[np.bool_],
    speed_upper_m_s: FloatArray,
    geometry_bbox_diagonal_m: float,
    facet_start_m: FloatArray,
    facet_end_m: FloatArray,
    facet_normal: FloatArray,
    facet_length_m: FloatArray,
    geometry_rtol: float,
    roundoff_ulps: int,
) -> tuple[int, float, float, float, bool]:
    valid_budget, position_budget, time_budget = _curved_event_budget(
        facet_length_m[facet_id],
        geometry_bbox_diagonal_m,
        start_position_m[row, 0],
        start_position_m[row, 1],
        speed_upper_m_s[row],
        root_interval_s[row],
        start_time_s[row],
        geometry_rtol,
        roundoff_ulps,
    )
    if not valid_budget:
        return -1, 0.0, 0.0, 0.0, False
    enclosure_distance = _finite_segment_aabb_distance(
        facet_start_m[facet_id, 0],
        facet_start_m[facet_id, 1],
        facet_end_m[facet_id, 0],
        facet_end_m[facet_id, 1],
        position_lower_m[row, 0],
        position_lower_m[row, 1],
        position_upper_m[row, 0],
        position_upper_m[row, 1],
    )
    if enclosure_distance > radius + position_budget:
        return 0, 0.0, position_budget, time_budget, False
    start_distance = _finite_point_segment_distance_values(
        start_position_m[row, 0],
        start_position_m[row, 1],
        facet_start_m[facet_id, 0],
        facet_start_m[facet_id, 1],
        facet_end_m[facet_id, 0],
        facet_end_m[facet_id, 1],
        facet_length_m[facet_id],
    )
    if start_distance < radius - position_budget:
        return -2, 0.0, position_budget, time_budget, False
    departing = certify_start_contact_departure[row] and _finite_contact_departure_is_certified(
        row,
        facet_id,
        radius,
        position_budget,
        start_position_m,
        position_lower_m,
        position_upper_m,
        velocity_lower_m_s,
        velocity_upper_m_s,
        facet_start_m,
        facet_end_m,
        facet_length_m,
        roundoff_ulps,
    )
    if departing:
        return 0, 0.0, position_budget, time_budget, True
    if abs(start_distance - radius) <= position_budget:
        candidate_parameter = 0.0
    else:
        candidate_parameter = _finite_line_capsule_first_parameter(
            start_position_m[row, 0],
            start_position_m[row, 1],
            displacement_x,
            displacement_y,
            facet_start_m[facet_id, 0],
            facet_start_m[facet_id, 1],
            facet_end_m[facet_id, 0],
            facet_end_m[facet_id, 1],
            facet_normal[facet_id, 0],
            facet_normal[facet_id, 1],
            facet_length_m[facet_id],
            radius,
            False,
            min(time_budget / interval_s, 0.5),
        )
    if math.isfinite(candidate_parameter):
        resolved = chord_deviation_valid[row] and chord_deviation <= position_budget
        return (1 if resolved else -1), candidate_parameter, position_budget, time_budget, False
    if not chord_deviation_valid[row]:
        return -1, 0.0, position_budget, time_budget, False
    chord_distance = _finite_segment_segment_distance(
        start_position_m[row, 0],
        start_position_m[row, 1],
        end_position_m[row, 0],
        end_position_m[row, 1],
        facet_start_m[facet_id, 0],
        facet_start_m[facet_id, 1],
        facet_end_m[facet_id, 0],
        facet_end_m[facet_id, 1],
        facet_length_m[facet_id],
    )
    decision = -1 if chord_distance <= radius + chord_deviation + position_budget else 0
    return decision, 0.0, position_budget, time_budget, False


@njit(cache=True, fastmath=False, parallel=False, nogil=True)
def _find_finite_curved_hit(
    row: int,
    radius: float,
    interval_s: float,
    displacement_x: float,
    displacement_y: float,
    chord_deviation: float,
    start_position_m: FloatArray,
    end_position_m: FloatArray,
    position_lower_m: FloatArray,
    position_upper_m: FloatArray,
    velocity_lower_m_s: FloatArray,
    velocity_upper_m_s: FloatArray,
    start_time_s: FloatArray,
    root_interval_s: FloatArray,
    certify_start_contact_departure: NDArray[np.bool_],
    chord_deviation_valid: NDArray[np.bool_],
    speed_upper_m_s: FloatArray,
    broad_offsets: Int64Array,
    broad_candidates: Int64Array,
    geometry_bbox_diagonal_m: float,
    facet_start_m: FloatArray,
    facet_end_m: FloatArray,
    facet_normal: FloatArray,
    facet_length_m: FloatArray,
    facet_contact_enabled: NDArray[np.bool_],
    geometry_rtol: float,
    roundoff_ulps: int,
) -> tuple[int, bool, float, int, float, float]:
    best_parameter = math.inf
    best_facet = -1
    best_position_budget = 0.0
    best_time_budget = 0.0
    need_split = False
    departing_any = False
    for offset in range(broad_offsets[row], broad_offsets[row + 1]):
        facet_id = broad_candidates[offset]
        if not facet_contact_enabled[facet_id]:
            continue
        candidate = _finite_curved_facet_decision(
            row,
            facet_id,
            radius,
            interval_s,
            displacement_x,
            displacement_y,
            chord_deviation,
            start_position_m,
            end_position_m,
            position_lower_m,
            position_upper_m,
            velocity_lower_m_s,
            velocity_upper_m_s,
            start_time_s,
            root_interval_s,
            certify_start_contact_departure,
            chord_deviation_valid,
            speed_upper_m_s,
            geometry_bbox_diagonal_m,
            facet_start_m,
            facet_end_m,
            facet_normal,
            facet_length_m,
            geometry_rtol,
            roundoff_ulps,
        )
        if candidate[0] == -2:
            return -2, departing_any, 0.0, -1, 0.0, 0.0
        if candidate[0] < 0:
            need_split = True
        departing_any = departing_any or candidate[4]
        earlier = candidate[1] < best_parameter or (
            candidate[1] == best_parameter and facet_id < best_facet
        )
        if candidate[0] > 0 and earlier:
            best_parameter = candidate[1]
            best_facet = facet_id
            best_position_budget = candidate[2]
            best_time_budget = candidate[3]
    if need_split:
        return -1, departing_any, 0.0, -1, 0.0, 0.0
    return (
        1 if best_facet >= 0 else 0,
        departing_any,
        best_parameter,
        best_facet,
        best_position_budget,
        best_time_budget,
    )


@njit(cache=True, fastmath=False, parallel=False, nogil=True)
def _commit_finite_curved_hit(
    row: int,
    radius: float,
    wall_time: float,
    hit_x: float,
    hit_y: float,
    best_facet: int,
    position_budget: float,
    time_budget: float,
    chord_deviation: float,
    broad_offsets: Int64Array,
    broad_candidates: Int64Array,
    selected_candidates: Int64Array,
    facet_start_m: FloatArray,
    facet_end_m: FloatArray,
    facet_normal: FloatArray,
    facet_length_m: FloatArray,
    facet_contact_enabled: NDArray[np.bool_],
    status: UInt8Array,
    failure_reason: UInt8Array,
    event_time_s: FloatArray,
    hit_position_m: FloatArray,
    primary_facet_id: Int64Array,
    normal: FloatArray,
    position_budget_m: FloatArray,
    time_budget_s: FloatArray,
    localization_residual_m: FloatArray,
) -> int:
    status[row] = CURVED_STATUS_WALL
    failure_reason[row] = CURVED_FAILURE_NONE
    event_time_s[row] = wall_time
    hit_position_m[row, 0] = hit_x
    hit_position_m[row, 1] = hit_y
    primary_facet_id[row] = best_facet
    normal[row, 0] = facet_normal[best_facet, 0]
    normal[row, 1] = facet_normal[best_facet, 1]
    position_budget_m[row] = position_budget
    time_budget_s[row] = time_budget
    primary_distance = _finite_point_segment_distance_values(
        hit_x,
        hit_y,
        facet_start_m[best_facet, 0],
        facet_start_m[best_facet, 1],
        facet_end_m[best_facet, 0],
        facet_end_m[best_facet, 1],
        facet_length_m[best_facet],
    )
    localization_residual_m[row] = max(abs(primary_distance - radius), chord_deviation)
    count = 0
    for offset in range(broad_offsets[row], broad_offsets[row + 1]):
        facet_id = broad_candidates[offset]
        if facet_contact_enabled[facet_id]:
            distance = _finite_point_segment_distance_values(
                hit_x,
                hit_y,
                facet_start_m[facet_id, 0],
                facet_start_m[facet_id, 1],
                facet_end_m[facet_id, 0],
                facet_end_m[facet_id, 1],
                facet_length_m[facet_id],
            )
            if abs(distance - radius) <= position_budget + chord_deviation:
                selected_candidates[offset] = facet_id
                count += 1
                continue
        selected_candidates[offset] = -1
    return count


@njit(cache=True, fastmath=False, parallel=False, nogil=True)
def _locate_finite_curved_events_kernel(
    axisymmetric_rz: bool,
    contact_radius_m: FloatArray,
    start_position_m: FloatArray,
    start_velocity_m_s: FloatArray,
    end_position_m: FloatArray,
    end_velocity_m_s: FloatArray,
    position_lower_m: FloatArray,
    position_upper_m: FloatArray,
    velocity_lower_m_s: FloatArray,
    velocity_upper_m_s: FloatArray,
    start_time_s: FloatArray,
    target_time_s: FloatArray,
    root_interval_s: FloatArray,
    certify_start_contact_departure: NDArray[np.bool_],
    chord_deviation_m: FloatArray,
    chord_deviation_valid: NDArray[np.bool_],
    speed_upper_m_s: FloatArray,
    ready: NDArray[np.bool_],
    broad_offsets: Int64Array,
    broad_candidates: Int64Array,
    selected_candidates: Int64Array,
    geometry_bbox_diagonal_m: float,
    facet_start_m: FloatArray,
    facet_end_m: FloatArray,
    facet_normal: FloatArray,
    facet_length_m: FloatArray,
    facet_contact_enabled: NDArray[np.bool_],
    geometry_rtol: float,
    roundoff_ulps: int,
    status: UInt8Array,
    failure_reason: UInt8Array,
    departure_certified: NDArray[np.bool_],
    event_time_s: FloatArray,
    hit_position_m: FloatArray,
    primary_facet_id: Int64Array,
    normal: FloatArray,
    position_budget_m: FloatArray,
    time_budget_s: FloatArray,
    localization_residual_m: FloatArray,
    event_candidate_count: Int64Array,
) -> None:
    for row in range(contact_radius_m.size):
        radius = contact_radius_m[row]
        if radius <= 0.0:
            continue
        for offset in range(broad_offsets[row], broad_offsets[row + 1]):
            selected_candidates[offset] = -1
        event_candidate_count[row] = 0
        departure_certified[row] = False
        if not ready[row]:
            status[row] = CURVED_STATUS_FAILURE
            failure_reason[row] = CURVED_FAILURE_INDETERMINATE_EVENT
            continue

        axis = (CURVED_STATUS_CLEAR, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        if axisymmetric_rz:
            axis = _curved_axis_decision(
                row,
                start_position_m,
                start_velocity_m_s,
                end_position_m,
                end_velocity_m_s,
                position_lower_m,
                position_upper_m,
                velocity_lower_m_s,
                velocity_upper_m_s,
                start_time_s,
                target_time_s,
                root_interval_s,
                chord_deviation_m,
                chord_deviation_valid,
                speed_upper_m_s,
                geometry_bbox_diagonal_m,
                geometry_rtol,
                roundoff_ulps,
            )
        if axis[0] == CURVED_STATUS_FAILURE:
            status[row] = CURVED_STATUS_FAILURE
            failure_reason[row] = CURVED_FAILURE_INDETERMINATE_EVENT
            continue
        if axis[0] == CURVED_STATUS_SPLIT:
            status[row] = CURVED_STATUS_SPLIT
            failure_reason[row] = CURVED_FAILURE_NONE
            continue

        interval_s = target_time_s[row] - start_time_s[row]
        displacement_x = end_position_m[row, 0] - start_position_m[row, 0]
        displacement_y = end_position_m[row, 1] - start_position_m[row, 1]
        chord_deviation = _curved_hypot2(chord_deviation_m[row, 0], chord_deviation_m[row, 1])
        hit = _find_finite_curved_hit(
            row,
            radius,
            interval_s,
            displacement_x,
            displacement_y,
            chord_deviation,
            start_position_m,
            end_position_m,
            position_lower_m,
            position_upper_m,
            velocity_lower_m_s,
            velocity_upper_m_s,
            start_time_s,
            root_interval_s,
            certify_start_contact_departure,
            chord_deviation_valid,
            speed_upper_m_s,
            broad_offsets,
            broad_candidates,
            geometry_bbox_diagonal_m,
            facet_start_m,
            facet_end_m,
            facet_normal,
            facet_length_m,
            facet_contact_enabled,
            geometry_rtol,
            roundoff_ulps,
        )
        departure_certified[row] = hit[1]
        if hit[0] == -2:
            status[row] = CURVED_STATUS_FAILURE
            failure_reason[row] = CURVED_FAILURE_INDETERMINATE_EVENT
            continue
        if hit[0] < 0:
            status[row] = CURVED_STATUS_SPLIT
            failure_reason[row] = CURVED_FAILURE_NONE
            continue
        wall_hit = hit[0] > 0
        axis_hit = axis[0] == CURVED_STATUS_AXIS
        wall_time = start_time_s[row] + hit[2] * interval_s if wall_hit else math.inf
        choose_wall = wall_hit and (not axis_hit or wall_time - hit[5] <= axis[1] + axis[5])
        if choose_wall:
            hit_x = start_position_m[row, 0] + hit[2] * displacement_x
            hit_y = start_position_m[row, 1] + hit[2] * displacement_y
            event_candidate_count[row] = _commit_finite_curved_hit(
                row,
                radius,
                wall_time,
                hit_x,
                hit_y,
                hit[3],
                hit[4],
                hit[5],
                chord_deviation,
                broad_offsets,
                broad_candidates,
                selected_candidates,
                facet_start_m,
                facet_end_m,
                facet_normal,
                facet_length_m,
                facet_contact_enabled,
                status,
                failure_reason,
                event_time_s,
                hit_position_m,
                primary_facet_id,
                normal,
                position_budget_m,
                time_budget_s,
                localization_residual_m,
            )
        elif axis_hit:
            status[row] = CURVED_STATUS_AXIS
            failure_reason[row] = CURVED_FAILURE_NONE
            event_time_s[row] = axis[1]
            hit_position_m[row, 0] = axis[2]
            hit_position_m[row, 1] = axis[3]
            position_budget_m[row] = axis[4]
            time_budget_s[row] = axis[5]
            localization_residual_m[row] = axis[6]
        else:
            status[row] = CURVED_STATUS_CLEAR
            failure_reason[row] = CURVED_FAILURE_NONE


@njit(cache=True, fastmath=False, parallel=False, nogil=True)
def _finite_exact_contact_departure_is_certified(
    row: int,
    facet_id: int,
    radius: float,
    position_budget: float,
    start_position_m: FloatArray,
    linear_displacement_m: FloatArray,
    quadratic_displacement_m: FloatArray,
    facet_start_m: FloatArray,
    facet_end_m: FloatArray,
    facet_length_m: FloatArray,
    roundoff_ulps: int,
) -> bool:
    """Prove one start-contact capsule is left throughout this exact interval."""

    start_x = start_position_m[row, 0]
    start_y = start_position_m[row, 1]
    linear_x = linear_displacement_m[row, 0]
    linear_y = linear_displacement_m[row, 1]
    quadratic_x = quadratic_displacement_m[row, 0]
    quadratic_y = quadratic_displacement_m[row, 1]
    edge_x = facet_end_m[facet_id, 0] - facet_start_m[facet_id, 0]
    edge_y = facet_end_m[facet_id, 1] - facet_start_m[facet_id, 1]
    length = facet_length_m[facet_id]
    along = (
        (start_x - facet_start_m[facet_id, 0]) * edge_x
        + (start_y - facet_start_m[facet_id, 1]) * edge_y
    ) / (length * length)
    # A capsule is convex.  Its closest-point normal defines a supporting
    # plane for both the segment interior and either spherical end cap.
    # Strict motion away from that plane throughout the quadratic interval
    # certifies departure without suppressing a later approach to another
    # facet.  Restricting this proof to interior projections incorrectly
    # repeated a just-committed end-cap contact at zero residual time.
    along = min(1.0, max(0.0, along))
    closest_x = facet_start_m[facet_id, 0] + along * edge_x
    closest_y = facet_start_m[facet_id, 1] + along * edge_y
    normal_x = closest_x - start_x
    normal_y = closest_y - start_y
    distance = math.hypot(normal_x, normal_y)
    if distance == 0.0 or abs(distance - radius) > position_budget:
        return False
    normal_x /= distance
    normal_y /= distance

    start_normal_motion = linear_x * normal_x + linear_y * normal_y
    end_normal_motion = (linear_x + 2.0 * quadratic_x) * normal_x + (
        linear_y + 2.0 * quadratic_y
    ) * normal_y
    motion_scale = max(
        math.hypot(linear_x, linear_y),
        math.hypot(linear_x + 2.0 * quadratic_x, linear_y + 2.0 * quadratic_y),
    )
    margin = float(roundoff_ulps) * _FLOAT64_EPS * max(motion_scale, _FLOAT64_EPS)
    if max(start_normal_motion, end_normal_motion) < -margin:
        return True
    return start_normal_motion == 0.0 and end_normal_motion <= 0.0


@njit(cache=True, fastmath=False, parallel=False, nogil=True)
def _finite_exact_facet_hit_parameter(
    row: int,
    facet_id: int,
    radius: float,
    interval_s: float,
    path_kind: UInt8Array,
    start_position_m: FloatArray,
    start_time_s: FloatArray,
    departing_facet_id: Int64Array,
    linear_displacement_m: FloatArray,
    quadratic_displacement_m: FloatArray,
    speed_m_s: FloatArray,
    geometry_bbox_diagonal_m: float,
    facet_start_m: FloatArray,
    facet_end_m: FloatArray,
    facet_normal: FloatArray,
    facet_length_m: FloatArray,
    geometry_rtol: float,
    roundoff_ulps: int,
) -> tuple[int, float, float, float]:
    valid_budget, budget, time_budget = _exact_event_budget(
        facet_length_m[facet_id],
        geometry_bbox_diagonal_m,
        start_position_m[row, 0],
        start_position_m[row, 1],
        speed_m_s[row],
        interval_s,
        start_time_s[row],
        geometry_rtol,
        roundoff_ulps,
    )
    if not valid_budget:
        return -1, 0.0, 0.0, 0.0
    parameter_budget = min(time_budget / interval_s, 0.5)
    departure_reference = departing_facet_id[row]
    skip_start = departure_reference == facet_id
    if departure_reference == EXACT_DEPARTURE_CONTACT_SET:
        contact_departure_is_certified = _finite_exact_contact_departure_is_certified(
            row,
            facet_id,
            radius,
            budget,
            start_position_m,
            linear_displacement_m,
            quadratic_displacement_m,
            facet_start_m,
            facet_end_m,
            facet_length_m,
            roundoff_ulps,
        )
        if contact_departure_is_certified:
            return 0, 0.0, budget, time_budget
    if path_kind[row] == EXACT_PATH_LINEAR:
        parameter = _finite_line_capsule_first_parameter(
            start_position_m[row, 0],
            start_position_m[row, 1],
            linear_displacement_m[row, 0],
            linear_displacement_m[row, 1],
            facet_start_m[facet_id, 0],
            facet_start_m[facet_id, 1],
            facet_end_m[facet_id, 0],
            facet_end_m[facet_id, 1],
            facet_normal[facet_id, 0],
            facet_normal[facet_id, 1],
            facet_length_m[facet_id],
            radius,
            skip_start,
            parameter_budget,
        )
        return (1 if math.isfinite(parameter) else 0), parameter, budget, time_budget
    status, parameter = _finite_quadratic_capsule_first_parameter(
        start_position_m[row, 0],
        start_position_m[row, 1],
        linear_displacement_m[row, 0],
        linear_displacement_m[row, 1],
        quadratic_displacement_m[row, 0],
        quadratic_displacement_m[row, 1],
        facet_start_m[facet_id, 0],
        facet_start_m[facet_id, 1],
        facet_end_m[facet_id, 0],
        facet_end_m[facet_id, 1],
        facet_length_m[facet_id],
        radius,
        budget,
        parameter_budget,
        skip_start,
    )
    return status, parameter, budget, time_budget


@njit(cache=True, fastmath=False, parallel=False, nogil=True)
def _find_finite_exact_hit(
    row: int,
    radius: float,
    interval_s: float,
    path_kind: UInt8Array,
    start_position_m: FloatArray,
    start_time_s: FloatArray,
    departing_facet_id: Int64Array,
    linear_displacement_m: FloatArray,
    quadratic_displacement_m: FloatArray,
    speed_m_s: FloatArray,
    broad_offsets: Int64Array,
    broad_candidates: Int64Array,
    geometry_bbox_diagonal_m: float,
    facet_start_m: FloatArray,
    facet_end_m: FloatArray,
    facet_normal: FloatArray,
    facet_length_m: FloatArray,
    facet_contact_enabled: NDArray[np.bool_],
    geometry_rtol: float,
    roundoff_ulps: int,
) -> tuple[int, float, int, float, float]:
    best_parameter = math.inf
    best_facet = -1
    best_position_budget = 0.0
    best_time_budget = 0.0
    for offset in range(broad_offsets[row], broad_offsets[row + 1]):
        facet_id = broad_candidates[offset]
        if not facet_contact_enabled[facet_id]:
            continue
        candidate = _finite_exact_facet_hit_parameter(
            row,
            facet_id,
            radius,
            interval_s,
            path_kind,
            start_position_m,
            start_time_s,
            departing_facet_id,
            linear_displacement_m,
            quadratic_displacement_m,
            speed_m_s,
            geometry_bbox_diagonal_m,
            facet_start_m,
            facet_end_m,
            facet_normal,
            facet_length_m,
            geometry_rtol,
            roundoff_ulps,
        )
        if candidate[0] < 0:
            return -1, 0.0, -1, 0.0, 0.0
        earlier = candidate[1] < best_parameter or (
            candidate[1] == best_parameter and facet_id < best_facet
        )
        if candidate[0] > 0 and earlier:
            best_parameter = candidate[1]
            best_facet = facet_id
            best_position_budget = candidate[2]
            best_time_budget = candidate[3]
    return (
        (1 if best_facet >= 0 else 0),
        best_parameter,
        best_facet,
        best_position_budget,
        best_time_budget,
    )


@njit(cache=True, fastmath=False, parallel=False, nogil=True)
def _commit_finite_exact_hit(
    row: int,
    radius: float,
    contact_time: float,
    hit_x: float,
    hit_y: float,
    best_facet: int,
    position_budget: float,
    time_budget: float,
    broad_offsets: Int64Array,
    broad_candidates: Int64Array,
    selected_candidates: Int64Array,
    facet_start_m: FloatArray,
    facet_end_m: FloatArray,
    facet_normal: FloatArray,
    facet_length_m: FloatArray,
    facet_contact_enabled: NDArray[np.bool_],
    status: UInt8Array,
    failure_reason: UInt8Array,
    event_time_s: FloatArray,
    hit_position_m: FloatArray,
    primary_facet_id: Int64Array,
    normal: FloatArray,
    position_budget_m: FloatArray,
    time_budget_s: FloatArray,
    localization_residual_m: FloatArray,
) -> int:
    status[row] = EXACT_STATUS_WALL
    failure_reason[row] = EXACT_FAILURE_NONE
    event_time_s[row] = contact_time
    hit_position_m[row, 0] = hit_x
    hit_position_m[row, 1] = hit_y
    primary_facet_id[row] = best_facet
    normal[row, 0] = facet_normal[best_facet, 0]
    normal[row, 1] = facet_normal[best_facet, 1]
    position_budget_m[row] = position_budget
    time_budget_s[row] = time_budget
    primary_distance = _finite_point_segment_distance_values(
        hit_x,
        hit_y,
        facet_start_m[best_facet, 0],
        facet_start_m[best_facet, 1],
        facet_end_m[best_facet, 0],
        facet_end_m[best_facet, 1],
        facet_length_m[best_facet],
    )
    localization_residual_m[row] = abs(primary_distance - radius)
    count = 0
    for offset in range(broad_offsets[row], broad_offsets[row + 1]):
        facet_id = broad_candidates[offset]
        if facet_contact_enabled[facet_id]:
            distance = _finite_point_segment_distance_values(
                hit_x,
                hit_y,
                facet_start_m[facet_id, 0],
                facet_start_m[facet_id, 1],
                facet_end_m[facet_id, 0],
                facet_end_m[facet_id, 1],
                facet_length_m[facet_id],
            )
            if abs(distance - radius) <= position_budget:
                selected_candidates[offset] = facet_id
                count += 1
                continue
        selected_candidates[offset] = -1
    return count


@njit(cache=True, fastmath=False, parallel=False, nogil=True)
def _locate_finite_exact_events_kernel(
    axisymmetric_rz: bool,
    contact_radius_m: FloatArray,
    path_kind: UInt8Array,
    start_position_m: FloatArray,
    velocity_m_s: FloatArray,
    start_time_s: FloatArray,
    target_time_s: FloatArray,
    departing_facet_id: Int64Array,
    linear_displacement_m: FloatArray,
    quadratic_displacement_m: FloatArray,
    speed_m_s: FloatArray,
    ready: NDArray[np.bool_],
    broad_offsets: Int64Array,
    broad_candidates: Int64Array,
    selected_candidates: Int64Array,
    geometry_bbox_diagonal_m: float,
    facet_start_m: FloatArray,
    facet_end_m: FloatArray,
    facet_normal: FloatArray,
    facet_length_m: FloatArray,
    facet_contact_enabled: NDArray[np.bool_],
    geometry_rtol: float,
    roundoff_ulps: int,
    status: UInt8Array,
    failure_reason: UInt8Array,
    event_time_s: FloatArray,
    hit_position_m: FloatArray,
    primary_facet_id: Int64Array,
    normal: FloatArray,
    position_budget_m: FloatArray,
    time_budget_s: FloatArray,
    localization_residual_m: FloatArray,
    simultaneous_count: Int64Array,
) -> None:
    for row in range(contact_radius_m.size):
        radius = contact_radius_m[row]
        if radius <= 0.0:
            continue
        for offset in range(broad_offsets[row], broad_offsets[row + 1]):
            selected_candidates[offset] = -1
        simultaneous_count[row] = 0
        if not ready[row]:
            # The point query already distinguishes valid zero paths and axis
            # events from invalid paths. Preserve that verdict here.
            continue
        interval_s = target_time_s[row] - start_time_s[row]
        hit = _find_finite_exact_hit(
            row,
            radius,
            interval_s,
            path_kind,
            start_position_m,
            start_time_s,
            departing_facet_id,
            linear_displacement_m,
            quadratic_displacement_m,
            speed_m_s,
            broad_offsets,
            broad_candidates,
            geometry_bbox_diagonal_m,
            facet_start_m,
            facet_end_m,
            facet_normal,
            facet_length_m,
            facet_contact_enabled,
            geometry_rtol,
            roundoff_ulps,
        )
        if hit[0] < 0:
            status[row] = EXACT_STATUS_FAILURE
            failure_reason[row] = EXACT_FAILURE_INDETERMINATE_EVENT
            continue
        existing_axis = status[row] == EXACT_STATUS_AXIS
        if hit[0] == 0:
            if not existing_axis:
                status[row] = EXACT_STATUS_CLEAR
                failure_reason[row] = EXACT_FAILURE_NONE
            continue
        contact_time = start_time_s[row] + hit[1] * interval_s
        if existing_axis and event_time_s[row] + time_budget_s[row] < contact_time:
            continue
        hit_x, hit_y = _finite_quadratic_position(
            hit[1],
            start_position_m[row, 0],
            start_position_m[row, 1],
            linear_displacement_m[row, 0],
            linear_displacement_m[row, 1],
            quadratic_displacement_m[row, 0],
            quadratic_displacement_m[row, 1],
        )
        simultaneous_count[row] = _commit_finite_exact_hit(
            row,
            radius,
            contact_time,
            hit_x,
            hit_y,
            hit[2],
            hit[3],
            hit[4],
            broad_offsets,
            broad_candidates,
            selected_candidates,
            facet_start_m,
            facet_end_m,
            facet_normal,
            facet_length_m,
            facet_contact_enabled,
            status,
            failure_reason,
            event_time_s,
            hit_position_m,
            primary_facet_id,
            normal,
            position_budget_m,
            time_budget_s,
            localization_residual_m,
        )


@njit(cache=True, fastmath=False, parallel=False, nogil=True)
def _arbitrate_exact_topology_events_kernel(
    contact_radius_m: FloatArray,
    finite_contact_enabled: NDArray[np.bool_],
    point_offsets: Int64Array,
    point_candidates: Int64Array,
    point_status: UInt8Array,
    point_failure_reason: UInt8Array,
    point_time_s: FloatArray,
    point_position_m: FloatArray,
    point_primary_facet_id: Int64Array,
    point_normal: FloatArray,
    point_position_budget_m: FloatArray,
    point_time_budget_s: FloatArray,
    point_residual_m: FloatArray,
    point_candidate_count: Int64Array,
    status: UInt8Array,
    failure_reason: UInt8Array,
    event_time_s: FloatArray,
    hit_position_m: FloatArray,
    primary_facet_id: Int64Array,
    normal: FloatArray,
    position_budget_m: FloatArray,
    time_budget_s: FloatArray,
    localization_residual_m: FloatArray,
    candidate_count: Int64Array,
    use_point_candidates: NDArray[np.bool_],
) -> None:
    """Choose material-capsule or topology-centre first events per row."""

    for row in range(contact_radius_m.size):
        if contact_radius_m[row] <= 0.0:
            continue
        point_has_topology = _has_topology_candidate(
            row,
            point_offsets,
            point_candidates,
            finite_contact_enabled,
        )
        if point_status[row] == EXACT_STATUS_FAILURE:
            status[row] = EXACT_STATUS_FAILURE
            failure_reason[row] = point_failure_reason[row]
            candidate_count[row] = 0
            continue
        if point_status[row] != EXACT_STATUS_WALL or not point_has_topology:
            continue
        choose_point = False
        precedence = 1
        if status[row] == EXACT_STATUS_CLEAR:
            choose_point = True
        elif status[row] == EXACT_STATUS_FAILURE:
            continue
        else:
            precedence = _event_interval_precedence(
                point_time_s[row],
                point_time_budget_s[row],
                event_time_s[row],
                time_budget_s[row],
            )
            choose_point = precedence < 0
        if not choose_point and precedence == 0:
            status[row] = EXACT_STATUS_FAILURE
            failure_reason[row] = EXACT_FAILURE_INDETERMINATE_EVENT
            primary_facet_id[row] = -1
            candidate_count[row] = 0
            continue
        if not choose_point:
            continue
        status[row] = point_status[row]
        failure_reason[row] = point_failure_reason[row]
        event_time_s[row] = point_time_s[row]
        hit_position_m[row, 0] = point_position_m[row, 0]
        hit_position_m[row, 1] = point_position_m[row, 1]
        primary_facet_id[row] = point_primary_facet_id[row]
        normal[row, 0] = point_normal[row, 0]
        normal[row, 1] = point_normal[row, 1]
        position_budget_m[row] = point_position_budget_m[row]
        time_budget_s[row] = point_time_budget_s[row]
        localization_residual_m[row] = point_residual_m[row]
        candidate_count[row] = point_candidate_count[row]
        use_point_candidates[row] = True


@njit(cache=True, fastmath=False, parallel=False, nogil=True)
def _merge_exact_topology_contact_candidates_kernel(
    contact_radius_m: FloatArray,
    use_point_candidates: NDArray[np.bool_],
    point_offsets: Int64Array,
    point_candidates: Int64Array,
    broad_offsets: Int64Array,
    selected_candidates: Int64Array,
    output_offsets: Int64Array,
    output_candidates: Int64Array,
) -> None:
    for row in range(contact_radius_m.size):
        write = output_offsets[row]
        if contact_radius_m[row] == 0.0 or use_point_candidates[row]:
            for offset in range(point_offsets[row], point_offsets[row + 1]):
                output_candidates[write] = point_candidates[offset]
                write += 1
        else:
            for offset in range(broad_offsets[row], broad_offsets[row + 1]):
                if selected_candidates[offset] >= 0:
                    output_candidates[write] = selected_candidates[offset]
                    write += 1


@njit(cache=True, fastmath=False, parallel=False, nogil=True)
def _merge_exact_contact_candidates_kernel(
    contact_radius_m: FloatArray,
    point_offsets: Int64Array,
    point_candidates: Int64Array,
    broad_offsets: Int64Array,
    selected_candidates: Int64Array,
    output_offsets: Int64Array,
    output_candidates: Int64Array,
) -> None:
    """Preserve the allocation-free no-topology candidate packing path."""

    for row in range(contact_radius_m.size):
        write = output_offsets[row]
        if contact_radius_m[row] == 0.0:
            for offset in range(point_offsets[row], point_offsets[row + 1]):
                output_candidates[write] = point_candidates[offset]
                write += 1
        else:
            for offset in range(broad_offsets[row], broad_offsets[row + 1]):
                if selected_candidates[offset] >= 0:
                    output_candidates[write] = selected_candidates[offset]
                    write += 1


@njit(cache=True, fastmath=False, parallel=False, nogil=True)
def _locate_exact_events_kernel(
    axisymmetric_rz: bool,
    path_kind: UInt8Array,
    start_position_m: FloatArray,
    velocity_m_s: FloatArray,
    start_time_s: FloatArray,
    target_time_s: FloatArray,
    departing_facet_id: Int64Array,
    linear_displacement_m: FloatArray,
    quadratic_displacement_m: FloatArray,
    path_position_bound_m: FloatArray,
    speed_m_s: FloatArray,
    parameter_speed_m: FloatArray,
    ready: NDArray[np.bool_],
    broad_offsets: Int64Array,
    broad_candidates: Int64Array,
    geometry_bbox_diagonal_m: float,
    facet_start_m: FloatArray,
    facet_end_m: FloatArray,
    facet_normal: FloatArray,
    facet_length_m: FloatArray,
    facet_node_ids: Int64Array,
    facet_contact_enabled: NDArray[np.bool_],
    geometry_rtol: float,
    roundoff_ulps: int,
    status: UInt8Array,
    failure_reason: UInt8Array,
    event_time_s: FloatArray,
    hit_position_m: FloatArray,
    primary_facet_id: Int64Array,
    normal: FloatArray,
    position_budget_m: FloatArray,
    time_budget_s: FloatArray,
    localization_residual_m: FloatArray,
    first_position_budget_m: FloatArray,
    first_time_budget_s: FloatArray,
    simultaneous_count: Int64Array,
) -> None:
    for row in range(path_kind.size):
        if failure_reason[row] != EXACT_FAILURE_NONE:
            status[row] = EXACT_STATUS_FAILURE
            continue
        if not ready[row]:
            axis = _exact_axis_hit(
                axisymmetric_rz,
                start_position_m[row, 0],
                start_position_m[row, 1],
                velocity_m_s[row, 0],
                velocity_m_s[row, 1],
                start_time_s[row],
                target_time_s[row],
            )
            if axis[0]:
                status[row] = EXACT_STATUS_FAILURE
                failure_reason[row] = EXACT_FAILURE_INDETERMINATE_EVENT
            elif axis[1]:
                status[row] = EXACT_STATUS_AXIS
                event_time_s[row] = axis[2]
                hit_position_m[row, 0] = axis[3]
                hit_position_m[row, 1] = axis[4]
            continue
        event = _locate_exact_event_row(
            axisymmetric_rz,
            path_kind[row],
            start_position_m[row, 0],
            start_position_m[row, 1],
            velocity_m_s[row, 0],
            velocity_m_s[row, 1],
            start_time_s[row],
            target_time_s[row],
            departing_facet_id[row],
            linear_displacement_m[row, 0],
            linear_displacement_m[row, 1],
            quadratic_displacement_m[row, 0],
            quadratic_displacement_m[row, 1],
            path_position_bound_m[row, 0],
            path_position_bound_m[row, 1],
            speed_m_s[row],
            parameter_speed_m[row],
            broad_offsets[row],
            broad_offsets[row + 1],
            broad_candidates,
            geometry_bbox_diagonal_m,
            facet_start_m,
            facet_end_m,
            facet_length_m,
            facet_node_ids,
            facet_contact_enabled,
            geometry_rtol,
            roundoff_ulps,
        )
        status[row] = event[0]
        primary_facet_id[row] = event[1]
        event_time_s[row] = event[2]
        hit_position_m[row, 0] = event[3]
        hit_position_m[row, 1] = event[4]
        position_budget_m[row] = event[5]
        time_budget_s[row] = event[6]
        localization_residual_m[row] = event[7]
        first_position_budget_m[row] = event[8]
        first_time_budget_s[row] = event[9]
        simultaneous_count[row] = event[10]
        if event[0] == EXACT_STATUS_WALL:
            normal[row, 0] = facet_normal[event[1], 0]
            normal[row, 1] = facet_normal[event[1], 1]
        elif event[0] == EXACT_STATUS_FAILURE:
            failure_reason[row] = EXACT_FAILURE_INDETERMINATE_EVENT


@njit(cache=True, fastmath=False, parallel=False, nogil=True)
def _fill_exact_event_candidates_kernel(
    path_kind: UInt8Array,
    start_position_m: FloatArray,
    start_time_s: FloatArray,
    target_time_s: FloatArray,
    departing_facet_id: Int64Array,
    linear_displacement_m: FloatArray,
    quadratic_displacement_m: FloatArray,
    path_position_bound_m: FloatArray,
    speed_m_s: FloatArray,
    parameter_speed_m: FloatArray,
    broad_offsets: Int64Array,
    broad_candidates: Int64Array,
    geometry_bbox_diagonal_m: float,
    facet_start_m: FloatArray,
    facet_end_m: FloatArray,
    facet_length_m: FloatArray,
    facet_contact_enabled: NDArray[np.bool_],
    geometry_rtol: float,
    roundoff_ulps: int,
    status: UInt8Array,
    first_time_s: FloatArray,
    first_position_m: FloatArray,
    first_position_budget_m: FloatArray,
    first_time_budget_s: FloatArray,
    candidate_offsets: Int64Array,
    candidate_facet_ids: Int64Array,
) -> None:
    for row in range(path_kind.size):
        if status[row] != EXACT_STATUS_WALL:
            continue
        write = candidate_offsets[row]
        interval_s = target_time_s[row] - start_time_s[row]
        for offset in range(broad_offsets[row], broad_offsets[row + 1]):
            facet_id = broad_candidates[offset]
            if (
                _is_same_departing_support(
                    facet_id,
                    departing_facet_id[row],
                    start_position_m[row, 0],
                    start_position_m[row, 1],
                    facet_start_m,
                    facet_end_m,
                )
                or not facet_contact_enabled[facet_id]
            ):
                continue
            hit = _exact_facet_hit(
                path_kind[row],
                facet_id,
                start_position_m[row, 0],
                start_position_m[row, 1],
                linear_displacement_m[row, 0],
                linear_displacement_m[row, 1],
                quadratic_displacement_m[row, 0],
                quadratic_displacement_m[row, 1],
                path_position_bound_m[row, 0],
                path_position_bound_m[row, 1],
                speed_m_s[row],
                parameter_speed_m[row],
                start_time_s[row],
                interval_s,
                geometry_bbox_diagonal_m,
                facet_start_m,
                facet_end_m,
                facet_length_m,
                geometry_rtol,
                roundoff_ulps,
            )
            if hit[1] and _hits_are_simultaneous(
                hit[2],
                hit[3],
                hit[4],
                hit[5],
                hit[6],
                first_time_s[row],
                first_position_m[row, 0],
                first_position_m[row, 1],
                first_position_budget_m[row],
                first_time_budget_s[row],
            ):
                candidate_facet_ids[write] = facet_id
                write += 1


def classify_event_point(
    geometry: PreparedGeometry,
    position_m: FloatArray,
    *,
    speed_m_s: float,
    interval_s: float,
    time_s: float,
    geometry_rtol: float,
    roundoff_ulps: int,
    volume_containment: bool | None = None,
) -> PointClassification:
    """Classify a point with broad-phase padding and facet-specific budgets."""

    position = _finite_point(position_m, "position_m")
    if geometry.facet_count == 0:
        raise ValueError("event point classification requires at least one boundary facet")
    padding = _conservative_path_padding(
        geometry,
        position,
        position,
        speed_m_s=speed_m_s,
        interval_s=interval_s,
        time_s=time_s,
        geometry_rtol=geometry_rtol,
        roundoff_ulps=roundoff_ulps,
    )

    def facet_budget(facet_id: int) -> float:
        return resolve_event_budget(
            facet_length_m=float(geometry.facet_length_m[facet_id]),
            geometry_bbox_diagonal_m=geometry.bbox_diagonal_m,
            position_m=position,
            speed_m_s=speed_m_s,
            interval_s=interval_s,
            time_s=time_s,
            geometry_rtol=geometry_rtol,
            roundoff_ulps=roundoff_ulps,
        ).position_m

    return classify_point(
        geometry,
        position,
        candidate_padding_m=padding,
        facet_position_budget_m=facet_budget,
        volume_containment=volume_containment,
    )


def certify_event_point_interiors(
    geometry: PreparedGeometry,
    position_m: FloatArray,
    velocity_m_s: FloatArray,
    time_s: FloatArray,
    eligible: NDArray[np.bool_],
    volume_containment: NDArray[np.bool_],
    *,
    interval_s: float,
    geometry_rtol: float,
    roundoff_ulps: int,
) -> NDArray[np.bool_]:
    """Certify checked initial rows whose padded AABBs miss every facet.

    The engine supplies aligned finite position, velocity and release arrays,
    an eligible table-row mask, and its already computed volume containment.
    False means use ``classify_event_point`` in the original particle order.
    A speculative bound never publishes its own numerical error.

    Componentwise absolute maxima dominate every selected position norm and
    ULP floor. The same event-budget owner with zero speed therefore bounds
    every selected padding and its associated time budget. A finite CPython
    norm of the velocity maxima also proves every scalar speed is finite.
    """

    if position_m.ndim == 2 and position_m.shape[1] == 3:
        if geometry.coordinate_system != "axisymmetric_rz":
            raise ValueError("XYZ point certificates require revolved RZ geometry")
        query = np.empty((position_m.shape[0], 2), dtype=np.float64)
        xyz_to_rz_into(position_m, query)
        # This is a speed envelope, not a projection of the physical state.
        envelope = np.column_stack(
            (np.hypot(velocity_m_s[:, 0], velocity_m_s[:, 1]), velocity_m_s[:, 2])
        )
        return certify_event_point_interiors(
            geometry,
            query,
            envelope,
            time_s,
            eligible,
            volume_containment,
            interval_s=interval_s,
            geometry_rtol=geometry_rtol,
            roundoff_ulps=roundoff_ulps,
        )
    result = np.zeros(time_s.size, dtype=np.bool_)
    if geometry.facet_count == 0:
        return result
    found, position_x, position_y, velocity_x, velocity_y, maximum_time = (
        _event_point_batch_extrema(position_m, velocity_m_s, time_s, eligible)
    )
    if not found or not math.isfinite(math.hypot(velocity_x, velocity_y)):
        return result
    try:
        budget = resolve_event_budget(
            facet_length_m=float(np.max(geometry.facet_length_m)),
            geometry_bbox_diagonal_m=geometry.bbox_diagonal_m,
            position_m=np.asarray([position_x, position_y], dtype=np.float64),
            speed_m_s=0.0,
            interval_s=interval_s,
            time_s=maximum_time,
            geometry_rtol=geometry_rtol,
            roundoff_ulps=roundoff_ulps,
        )
    except (ValueError, EventLocationError, ZeroDivisionError, OverflowError):
        return result
    _certify_event_point_interiors_into(
        prepare_event_geometry(geometry),
        position_m,
        eligible,
        volume_containment,
        budget.position_m,
        result,
    )
    return result


@njit(cache=True, fastmath=False, parallel=False, nogil=True)
def _event_point_batch_extrema(
    position_m: FloatArray,
    velocity_m_s: FloatArray,
    time_s: FloatArray,
    eligible: NDArray[np.bool_],
) -> tuple[bool, float, float, float, float, float]:
    found = False
    position_x = position_y = velocity_x = velocity_y = maximum_time = 0.0
    for row in range(time_s.size):
        if not eligible[row]:
            continue
        found = True
        position_x = max(position_x, abs(position_m[row, 0]))
        position_y = max(position_y, abs(position_m[row, 1]))
        velocity_x = max(velocity_x, abs(velocity_m_s[row, 0]))
        velocity_y = max(velocity_y, abs(velocity_m_s[row, 1]))
        maximum_time = max(maximum_time, abs(time_s[row]))
    return found, position_x, position_y, velocity_x, velocity_y, maximum_time


@njit(cache=True, fastmath=False, parallel=False, nogil=True)
def _certify_event_point_interiors_into(
    geometry: EventGeometry,
    position_m: FloatArray,
    eligible: NDArray[np.bool_],
    volume_containment: NDArray[np.bool_],
    padding_m: float,
    result: NDArray[np.bool_],
) -> None:
    lower = np.empty(2, dtype=np.float64)
    upper = np.empty(2, dtype=np.float64)
    for row in range(result.size):
        if not eligible[row] or not volume_containment[row]:
            continue
        lower[0] = position_m[row, 0] - padding_m
        lower[1] = position_m[row, 1] - padding_m
        upper[0] = position_m[row, 0] + padding_m
        upper[1] = position_m[row, 1] + padding_m
        if not (
            math.isfinite(lower[0])
            and math.isfinite(lower[1])
            and math.isfinite(upper[0])
            and math.isfinite(upper[1])
        ):
            continue
        result[row] = (
            _aabb_candidate_count_kernel(
                lower,
                upper,
                geometry.bvh_facet_id,
                geometry.bvh_lower_m,
                geometry.bvh_upper_m,
                geometry.bvh_begin,
                geometry.bvh_end,
                geometry.bvh_skip,
                geometry.facet_start_m,
                geometry.facet_end_m,
            )
            == 0
        )


def _conservative_path_padding(
    geometry: PreparedGeometry,
    start_m: FloatArray,
    end_m: FloatArray,
    *,
    speed_m_s: float,
    interval_s: float,
    time_s: float,
    geometry_rtol: float,
    roundoff_ulps: int,
) -> float:
    maximum_length = float(np.max(geometry.facet_length_m))
    representative_position = max(
        (start_m, end_m),
        key=lambda point: math.hypot(float(point[0]), float(point[1])),
    )
    padding = resolve_event_budget(
        facet_length_m=maximum_length,
        geometry_bbox_diagonal_m=geometry.bbox_diagonal_m,
        position_m=representative_position,
        speed_m_s=speed_m_s,
        interval_s=interval_s,
        time_s=time_s,
        geometry_rtol=geometry_rtol,
        roundoff_ulps=roundoff_ulps,
    )
    return padding.position_m


def _quadratic_position(
    start_m: FloatArray,
    linear_displacement_m: FloatArray,
    quadratic_displacement_m: FloatArray,
    path_parameter: float,
) -> FloatArray:
    squared_parameter = path_parameter * path_parameter
    return np.asarray(
        [
            _finite_sum(
                float(start_m[axis]),
                path_parameter * float(linear_displacement_m[axis]),
                squared_parameter * float(quadratic_displacement_m[axis]),
            )
            for axis in range(2)
        ],
        dtype=np.float64,
    )


def _finite_sum(*values: float) -> float:
    try:
        result = math.fsum(values)
    except OverflowError as error:
        raise EventLocationError("quadratic path sum exceeds float64 range") from error
    if not math.isfinite(result):
        raise EventLocationError("quadratic path sum is not finite")
    return result


def _cross(first: FloatArray, second: FloatArray) -> float:
    return math.fsum(
        (
            float(first[0]) * float(second[1]),
            -float(first[1]) * float(second[0]),
        )
    )


def _finite_point(value: FloatArray, label: str) -> FloatArray:
    point = np.asarray(value, dtype=np.float64)
    if point.ndim != 1 or point.size not in (2, 3):
        raise ValueError(f"{label} must have shape (2,) or (3,)")
    if not bool(np.isfinite(point).all()):
        raise ValueError(f"{label} must contain only finite values")
    return point
