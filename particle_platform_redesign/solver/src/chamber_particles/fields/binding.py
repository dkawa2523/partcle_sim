"""Fixed numeric field bindings and caller-owned array declarations."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal, NamedTuple

import numpy as np
from numpy.typing import NDArray

from ..case_format import FieldData

type FloatArray = NDArray[np.float64]


type Int64Array = NDArray[np.int64]


# A wider local query is unavailable, rather than outside support, so the
# same immutable path can be restricted without allocating an unbounded arena.
LOCAL_FIELD_RANGE_MAX_CELLS_PER_ROW = 64


@dataclass(frozen=True, slots=True)
class RequiredFieldMetadata:
    """Exact canonical metadata requested by a resolved physics model."""

    unit: str
    components: tuple[str, ...]
    stored_basis: str
    value_constraint: Literal["finite", "positive", "nonnegative"]
    zero_on_rz_axis: bool = False

    def __post_init__(self) -> None:
        if self.value_constraint not in {"finite", "positive", "nonnegative"}:
            raise ValueError("required field value_constraint is invalid")


@dataclass(frozen=True, slots=True)
class FieldBatch:
    """Values and support returned from one shared-layout stage lookup."""

    values: Mapping[str, FloatArray]
    support_inside: NDArray[np.bool_]
    cell_id: Int64Array


@dataclass(frozen=True, slots=True)
class LocalFieldRangeBatch:
    """Conservative primitive ranges over spatial cell candidates.

    ``range_available`` means that one to
    ``LOCAL_FIELD_RANGE_MAX_CELLS_PER_ROW`` supported cells overlap the row's
    query AABB.  A larger candidate set is intentionally unavailable rather
    than dynamically allocating an unbounded arena.  Availability does not
    certify that the complete AABB is inside field support; continuous support
    remains an engine/event responsibility.
    """

    lower: Mapping[str, FloatArray]
    upper: Mapping[str, FloatArray]
    candidate_count: Int64Array
    range_available: NDArray[np.bool_]


class NumericFieldWorkspace(NamedTuple):
    """Caller-owned numeric columns shared by Python and native stage sampling."""

    packed_values: FloatArray
    support_inside: NDArray[np.bool_]
    cell_id: Int64Array
    weights: FloatArray
    row_status: NDArray[np.uint8]
    numerical_status: NDArray[np.uint8]


class NumericFieldRangeWorkspace(NamedTuple):
    """Bounded caller-owned candidates and packed primitive ranges."""

    packed_lower: FloatArray
    packed_upper: FloatArray
    candidate_count: Int64Array
    range_available: NDArray[np.bool_]
    row_status: NDArray[np.uint8]
    candidates: Int64Array

    @staticmethod
    def allocation_layout(
        capacity: int, components: int, candidate_capacity: int
    ) -> tuple[tuple[tuple[int, ...], str], ...]:
        """The fixed packed range and bounded candidate columns."""
        return (
            ((capacity, components), "<f8"),
            ((capacity, components), "<f8"),
            ((capacity,), "<i8"),
            ((capacity,), "?"),
            ((capacity,), "<u1"),
            ((capacity, candidate_capacity), "<i8"),
        )

    @classmethod
    def bytes_for(cls, capacity: int, components: int, candidate_capacity: int) -> int:
        return sum(
            math.prod(shape) * np.dtype(dtype).itemsize
            for shape, dtype in cls.allocation_layout(capacity, components, candidate_capacity)
        )


@dataclass(frozen=True, slots=True)
class _FieldCellIndex:
    """Stackless read-only AABB index for unstructured containing-cell queries."""

    cell_id: Int64Array
    lower_m: FloatArray
    upper_m: FloatArray
    begin: Int64Array
    end: Int64Array
    skip: Int64Array
    build_transient_nbytes: int

    @property
    def nbytes(self) -> int:
        """Return the exact resident bytes owned by this prepared index."""

        arrays = (self.cell_id, self.lower_m, self.upper_m, self.begin, self.end, self.skip)
        return sum(int(array.nbytes) for array in arrays)


class NumericFieldContext(NamedTuple):
    """Closed read-only field projection for a native stage provider.

    Fields and component offsets retain the required physics-plan order.
    Static values use a one-snapshot view; no canonical value array is copied.
    Layout tags are 0 (empty), 1 (regular), 3 (P1), and 4 (Q1).
    Element identity is independent of the explicitly resolved local node count.
    """

    layout_kind: int
    local_node_count: int
    axis0_m: FloatArray
    axis1_m: FloatArray
    axis_metrics: tuple[float, float, float, float, bool]
    nodes_m: FloatArray
    connectivity: Int64Array
    cell_support: NDArray[np.uint8]
    cell_metrics: FloatArray
    cell_status: NDArray[np.uint8]
    cell_bounds_m: FloatArray
    index_cell_id: Int64Array
    index_lower_m: FloatArray
    index_upper_m: FloatArray
    index_begin: Int64Array
    index_end: Int64Array
    index_skip: Int64Array
    field_count: int
    values: tuple[FloatArray, ...]
    time_s: tuple[FloatArray, ...]
    association: NDArray[np.uint8]
    zero_axis_radial: NDArray[np.bool_]
    component_offsets: Int64Array
    owned_normalization_nbytes: int


def _readonly_field_view(array: np.ndarray) -> np.ndarray:
    view = array.view()
    view.setflags(write=False)
    return view


def _numeric_field_snapshots(
    field: FieldData,
    empty_time_s: FloatArray,
) -> tuple[FloatArray, FloatArray, int]:
    """Share canonical arrays and normalize only direct strided numerical inputs."""

    values = np.ascontiguousarray(field.values)
    owned_bytes = 0 if values is field.values else int(values.nbytes)
    if field.time_s is None:
        return _readonly_field_view(values[None, :, :]), empty_time_s, owned_bytes
    times = np.ascontiguousarray(field.time_s)
    if times is not field.time_s:
        owned_bytes += int(times.nbytes)
    return _readonly_field_view(values), _readonly_field_view(times), owned_bytes
