"""Prepared field composition, required-field certification and stage sampling."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from dataclasses import field as dataclass_field
from types import MappingProxyType

import numpy as np
from numba import njit
from numpy.typing import NDArray

from ..case_format import DataBundle, FieldData, Layout, P1TriLayout, Q1QuadLayout, RegularLayout
from ..geometry.domain import PreparedGeometry
from ..numerical_status import FIELD_NUMERICAL_FAILURE, NUMERICAL_STATUS_OK
from ..topology import PreparedPeriodicTopology
from .binding import (
    LOCAL_FIELD_RANGE_MAX_CELLS_PER_ROW,
    FieldBatch,
    FloatArray,
    Int64Array,
    LocalFieldRangeBatch,
    NumericFieldContext,
    NumericFieldRangeWorkspace,
    NumericFieldWorkspace,
    RequiredFieldMetadata,
    _FieldCellIndex,
    _numeric_field_snapshots,
    _readonly_field_view,
)
from .conditioning import (
    _FIELD_KERNEL_ERRORS,
    FIELD_FLOAT_EPS,
    FIELD_KERNEL_NONFINITE_SAMPLE,
    FIELD_KERNEL_OK,
    FIELD_LOCATION_ULPS,
    FieldLocationError,
)
from .intervals import (
    _build_field_cell_index,
    _prepare_local_cell_bounds,
    _validate_range_workspace,
    _validated_local_range_boxes,
    local_prepared_field_ranges_into,
)
from .quadrilateral import sample_q1_nodal_gradient
from .regular import (
    _regular_projected_uncertainty_is_certified,
    field_axis_spacing,
    sample_regular_nodal_gradient,
)
from .simplex import sample_p1_nodal_gradient
from .spatial import (
    _certify_layout_numerics,
    _field_spatial_value,
    locate_prepared_field_batch,
    prepare_field_cell_metrics,
)
from .temporal import (
    _certify_field_time_interval,
    _field_linear_time_value,
    _field_time_bracket,
    _prepare_stage_times,
    _validated_local_time_intervals,
)

REQUIRED_FIELD_REVISION = "required_field_value_constraints_v7"


@dataclass(frozen=True, slots=True)
class FieldWorkspace:
    """Reusable location and interpolation columns for one stage slab."""

    field_names: tuple[str, ...]
    packed_values: FloatArray
    sampled_values: Mapping[str, FloatArray]
    support_inside: NDArray[np.bool_]
    cell_id: Int64Array
    weights: FloatArray
    row_status: NDArray[np.uint8]
    numerical_status: NDArray[np.uint8]
    numeric: NumericFieldWorkspace = dataclass_field(init=False, repr=False)

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "numeric",
            NumericFieldWorkspace(
                self.packed_values,
                self.support_inside,
                self.cell_id,
                self.weights,
                self.row_status,
                self.numerical_status,
            ),
        )

    @classmethod
    def allocate(cls, fields: Mapping[str, FieldData], capacity: int) -> FieldWorkspace:
        """Allocate exact columns for one prepared field catalog."""

        if capacity < 0:
            raise ValueError("field workspace capacity must be nonnegative")
        names = tuple(fields)
        packed = np.empty(
            (capacity, sum(len(fields[name].components) for name in names)), dtype="<f8"
        )
        sampled: dict[str, FloatArray] = {}
        begin = 0
        for name in names:
            end = begin + len(fields[name].components)
            sampled[name] = packed[:, begin:end]
            begin = end
        return cls(
            names,
            packed,
            MappingProxyType(sampled),
            np.empty(capacity, dtype=np.bool_),
            np.empty(capacity, dtype="<i8"),
            np.empty((capacity, 4), dtype="<f8"),
            np.empty(capacity, dtype=np.uint8),
            np.empty(capacity, dtype=np.uint8),
        )

    @property
    def capacity(self) -> int:
        """Return the number of stage rows owned by the workspace."""

        return int(self.cell_id.size)

    def batch(self, count: int) -> FieldBatch:
        """Expose only the filled prefix without copying numerical payload."""

        if count < 0 or count > self.capacity:
            raise ValueError("field workspace does not cover the requested rows")
        sampled = MappingProxyType(
            {name: self.sampled_values[name][:count] for name in self.field_names}
        )
        return FieldBatch(sampled, self.support_inside[:count], self.cell_id[:count])


@dataclass(frozen=True, slots=True)
class PreparedFieldSet:
    """Required fields certified on one layout for the complete particle domain."""

    layout: Layout | None
    fields: Mapping[str, FieldData]
    axis_accessible: bool = False
    cell_index: _FieldCellIndex | None = None
    has_time_dependent_fields: bool = False
    numeric_context: NumericFieldContext = dataclass_field(init=False, repr=False)

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "has_time_dependent_fields",
            any(field.time_s is not None for field in self.fields.values()),
        )
        object.__setattr__(self, "numeric_context", _prepare_numeric_field_context(self))

    @property
    def uses_cell_hint(self) -> bool:
        """Return whether this layout consumes a previous-cell search hint."""

        return isinstance(self.layout, P1TriLayout | Q1QuadLayout)

    @property
    def prepared_nbytes(self) -> int:
        """Return non-canonical resident bytes owned by field preparation."""

        context = self.numeric_context
        index_bytes = 0 if self.cell_index is None else self.cell_index.nbytes
        return (
            index_bytes
            + context.owned_normalization_nbytes
            + sum(
                int(array.nbytes)
                for array in (
                    context.cell_metrics,
                    context.cell_status,
                    context.cell_bounds_m,
                    context.association,
                    context.zero_axis_radial,
                    context.component_offsets,
                )
            )
        )

    @property
    def preparation_transient_nbytes(self) -> int:
        """Return the explicit upper bound for temporary index-build arrays."""

        return 0 if self.cell_index is None else self.cell_index.build_transient_nbytes

    def allocate_workspace(self, capacity: int) -> FieldWorkspace:
        """Allocate one reusable stage workspace for this prepared catalog."""

        return FieldWorkspace.allocate(self.fields, capacity)

    def allocate_range_workspace(self, capacity: int) -> NumericFieldRangeWorkspace:
        """Allocate reusable ranges and at most 64 candidate slots per row."""

        if capacity < 0:
            raise ValueError("field range workspace capacity must be nonnegative")
        components = int(self.numeric_context.component_offsets[-1])
        candidate_capacity = LOCAL_FIELD_RANGE_MAX_CELLS_PER_ROW if self.layout is not None else 0
        return NumericFieldRangeWorkspace(
            *(
                np.empty(shape, dtype=dtype)
                for shape, dtype in NumericFieldRangeWorkspace.allocation_layout(
                    capacity, components, candidate_capacity
                )
            )
        )

    def regular_support_box(self) -> tuple[FloatArray, FloatArray] | None:
        """Return the closed convex support box for a fully supported regular layout."""

        if not isinstance(self.layout, RegularLayout):
            return None
        lower = np.asarray(
            [self.layout.axis0_m[0], self.layout.axis1_m[0]],
            dtype=np.float64,
        )
        upper = np.asarray(
            [self.layout.axis0_m[-1], self.layout.axis1_m[-1]],
            dtype=np.float64,
        )
        lower.setflags(write=False)
        upper.setflags(write=False)
        return lower, upper

    def constant_value(self, name: str) -> FloatArray | None:
        """Return a value only when every spatial node and snapshot stores it exactly."""

        values = self.fields[name].values
        flattened = values.reshape(-1, values.shape[-1])
        value = flattened[0].copy()
        if not bool(np.array_equal(flattened, np.broadcast_to(value, flattened.shape))):
            return None
        value.setflags(write=False)
        return value

    def component_bounds(self, name: str) -> tuple[FloatArray, FloatArray]:
        """Bound every supported nodal interpolation component conservatively.

        Supported P1, Q1, and regular nodal interpolation uses nonnegative
        partition-of-unity weights, so canonical node extrema bound the exact
        interpolant.  The scale-aware expansion also covers the finite
        multiply/add roundoff of the at-most-four-node float64 interpolation.
        """

        values = self.fields[name].values
        reduction_axes = tuple(range(values.ndim - 1))
        lower = np.min(values, axis=reduction_axes)
        upper = np.max(values, axis=reduction_axes)
        scale = np.maximum(np.abs(lower), np.abs(upper))
        expansion = FIELD_LOCATION_ULPS * FIELD_FLOAT_EPS * scale
        with np.errstate(over="ignore", invalid="ignore"):
            lower = np.nextafter(lower - expansion, -np.inf)
            upper = np.nextafter(upper + expansion, np.inf)
        if not bool(np.isfinite(lower).all() and np.isfinite(upper).all()):
            raise FieldLocationError(f"field {name!r} component bounds are not finite")
        lower.setflags(write=False)
        upper.setflags(write=False)
        return lower, upper

    def time_knots_s(self) -> tuple[float, ...]:
        """Return the sorted union of snapshot knots used by required fields."""

        return tuple(
            sorted(
                {
                    float(time_s)
                    for field in self.fields.values()
                    if field.time_s is not None
                    for time_s in field.time_s
                }
            )
        )

    def local_component_bounds(
        self,
        position_lower_m: FloatArray,
        position_upper_m: FloatArray,
        *,
        time_lower_s: FloatArray | None = None,
        time_upper_s: FloatArray | None = None,
        workspace: NumericFieldRangeWorkspace | None = None,
    ) -> LocalFieldRangeBatch:
        """Bound nodal primitives over overlapping cells and bracketing snapshots.

        A range is available only for one to 64 supported candidate cells.
        Availability does not certify that the complete spatial box is covered.
        The optional caller-owned workspace is reused by repeated path queries.
        """

        lower_m, upper_m = _validated_local_range_boxes(position_lower_m, position_upper_m)
        count = int(lower_m.shape[0])
        lower_time_s, upper_time_s = _validated_local_time_intervals(
            time_lower_s, time_upper_s, count
        )
        for name, field in self.fields.items():
            if field.association != "node":
                raise FieldLocationError(f"local bounds require node-associated field {name!r}")
            if field.time_s is not None and lower_time_s is not None and upper_time_s is not None:
                if bool(
                    (lower_time_s < field.time_s[0]).any()
                    or (upper_time_s > field.time_s[-1]).any()
                ):
                    raise FieldLocationError(
                        f"field {name!r} cannot bound time outside its snapshot range"
                    )
        range_workspace = (
            workspace if workspace is not None else self.allocate_range_workspace(count)
        )
        _validate_range_workspace(self.numeric_context, range_workspace, count)
        local_prepared_field_ranges_into(
            self.numeric_context, lower_m, upper_m, lower_time_s, upper_time_s, range_workspace
        )
        failed = np.flatnonzero(range_workspace.row_status[:count] != FIELD_KERNEL_OK)
        if failed.size:
            _raise_kernel_error(
                int(range_workspace.row_status[int(failed[0])]),
                int(failed[0]),
                "local field bounds",
            )
        offsets = self.numeric_context.component_offsets
        result_lower = {
            name: _readonly_field_view(
                range_workspace.packed_lower[:count, offsets[slot] : offsets[slot + 1]]
            )
            for slot, name in enumerate(self.fields)
        }
        result_upper = {
            name: _readonly_field_view(
                range_workspace.packed_upper[:count, offsets[slot] : offsets[slot + 1]]
            )
            for slot, name in enumerate(self.fields)
        }
        return LocalFieldRangeBatch(
            MappingProxyType(result_lower),
            MappingProxyType(result_upper),
            _readonly_field_view(range_workspace.candidate_count[:count]),
            _readonly_field_view(range_workspace.range_available[:count]),
        )

    def sample(
        self,
        position_m: FloatArray,
        cell_hint: Int64Array | None = None,
        workspace: FieldWorkspace | None = None,
        *,
        time_s: FloatArray | None = None,
    ) -> FieldBatch:
        """Locate one stage, then sample every required field at its stage time."""

        positions = np.asarray(position_m)
        stage_workspace = workspace
        if stage_workspace is None and positions.ndim == 2:
            stage_workspace = self.allocate_workspace(int(positions.shape[0]))
        batch, numerical_status = self.sample_batch(
            position_m,
            cell_hint,
            stage_workspace,
            time_s=time_s,
        )
        failed = np.flatnonzero(numerical_status != NUMERICAL_STATUS_OK)
        if failed.size:
            row = int(failed[0])
            if stage_workspace is None:
                raise AssertionError("field workspace was not allocated")
            _raise_kernel_error(int(stage_workspace.row_status[row]), row, "field")
        return batch

    def sample_batch(
        self,
        position_m: FloatArray,
        cell_hint: Int64Array | None = None,
        workspace: FieldWorkspace | None = None,
        *,
        time_s: FloatArray | None = None,
    ) -> tuple[FieldBatch, NDArray[np.uint8]]:
        """Sample rows while returning locator/interpolation failures as row status."""

        positions = np.ascontiguousarray(np.asarray(position_m, dtype=np.float64))
        if positions.ndim != 2 or positions.shape[1:] != (2,):
            raise ValueError("stage positions must have shape [N, 2]")
        count = int(positions.shape[0])
        stage_times = _prepare_stage_times(time_s, count, self.has_time_dependent_fields)
        cell_count = 0 if self.layout is None else _cell_count(self.layout)
        hints = _prepare_cell_hints(cell_hint, count, cell_count)
        stage_workspace = self.allocate_workspace(count) if workspace is None else workspace
        if stage_workspace.field_names != tuple(self.fields):
            raise ValueError("field workspace does not match the prepared field catalog")
        batch = stage_workspace.batch(count)
        numerical_status = stage_workspace.numerical_status[:count]
        sample_prepared_fields_into(
            self.numeric_context,
            positions,
            self.numeric_context.time_s[0] if stage_times is None else stage_times,
            hints,
            stage_workspace.numeric,
        )
        return batch, numerical_status

    def spatial_gradient(self, name: str, workspace: FieldWorkspace, output: FloatArray) -> None:
        """Differentiate a static nodal field at an already sampled stage.

        This opt-in operation consumes the same cell IDs and basis weights as
        ``sample``. It neither locates again nor adds production-stage scratch.
        Derivatives refer to stored components in the canonical two coordinates.
        """

        field = self.fields[name]
        if field.time_s is not None or field.association != "node":
            raise ValueError("spatial gradients require a static nodal field")
        if not isinstance(self.layout, P1TriLayout | RegularLayout | Q1QuadLayout):
            raise ValueError("spatial gradients require a supported field layout")
        count = int(output.shape[0])
        if output.shape != (count, len(field.components), 2):
            raise ValueError("spatial gradient output must have shape [N, C, 2]")
        if output.dtype != np.float64 or not output.flags.c_contiguous:
            raise ValueError("spatial gradient output must be contiguous float64")
        if workspace.field_names != tuple(self.fields) or count > workspace.capacity:
            raise ValueError("spatial gradient workspace does not match the sampled stage")
        if not bool(workspace.support_inside[:count].all()):
            raise ValueError("spatial gradients require supported sampled rows")
        status = workspace.row_status[:count]
        sample_prepared_field_gradient_into(
            self.numeric_context,
            workspace.field_names.index(name),
            workspace.numeric,
            output,
        )
        failed = np.flatnonzero(status != FIELD_KERNEL_OK)
        if failed.size:
            _raise_kernel_error(int(status[int(failed[0])]), int(failed[0]), "field gradient")


def _prepare_numeric_field_context(prepared: PreparedFieldSet) -> NumericFieldContext:
    """Project the one field owner to fixed arrays without copying primitive values."""

    empty_float = _readonly_field_view(np.empty(0, dtype="<f8"))
    empty_int = _readonly_field_view(np.empty(0, dtype="<i8"))
    empty_points = _readonly_field_view(np.empty((0, 2), dtype="<f8"))
    layout = prepared.layout
    kind = 0
    axes = (empty_float, empty_float)
    axis_metrics: tuple[float, float, float, float, bool] = (0.0, 0.0, 0.0, 0.0, False)
    nodes = empty_points
    connectivity = _readonly_field_view(np.empty((0, 4), dtype="<i8"))
    support = np.empty(0, dtype=np.uint8)
    metrics = np.empty((0, 9), dtype="<f8")
    cell_status = np.empty(0, dtype=np.uint8)
    cell_bounds = np.empty((0, 4), dtype="<f8")
    if isinstance(layout, RegularLayout):
        kind = 1
        axes = (_readonly_field_view(layout.axis0_m), _readonly_field_view(layout.axis1_m))
        regular_metrics = (
            float(field_axis_spacing(layout.axis0_m)),
            float(field_axis_spacing(layout.axis1_m)),
            float(layout.axis0_m[-1] - layout.axis0_m[0]),
            float(layout.axis1_m[-1] - layout.axis1_m[0]),
        )
        axis_metrics = (
            *regular_metrics,
            _regular_projected_uncertainty_is_certified(layout, regular_metrics),
        )
        support = layout.cell_support.reshape(-1)
    elif isinstance(layout, P1TriLayout | Q1QuadLayout):
        kind = 3 if isinstance(layout, P1TriLayout) else 4
        nodes = _readonly_field_view(layout.nodes_m)
        connectivity = _readonly_field_view(layout.connectivity)
        support = layout.cell_support
        metrics = np.empty((connectivity.shape[0], 9), dtype="<f8")
        cell_status = np.empty(connectivity.shape[0], dtype=np.uint8)
        prepare_field_cell_metrics(kind, nodes, connectivity, metrics, cell_status)
        cell_bounds = np.empty((connectivity.shape[0], 4), dtype="<f8")
        _prepare_local_cell_bounds(nodes, connectivity, cell_bounds)
    index = prepared.cell_index
    index_arrays = (
        (empty_int, empty_points, empty_points, empty_int, empty_int, empty_int)
        if index is None
        else (index.cell_id, index.lower_m, index.upper_m, index.begin, index.end, index.skip)
    )
    names = tuple(prepared.fields)
    association = np.empty(len(names), dtype=np.uint8)
    zero_axis = np.empty(len(names), dtype=np.bool_)
    offsets = np.zeros(len(names) + 1, dtype="<i8")
    values: list[FloatArray] = []
    times: list[FloatArray] = []
    normalization_nbytes = 0
    for slot, name in enumerate(names):
        field = prepared.fields[name]
        if layout is None or field.layout != layout.name:
            raise ValueError(f"field {field.name} does not use the prepared field layout")
        association[slot] = field.association == "cell"
        zero_axis[slot] = prepared.axis_accessible and (
            field.components == ("r", "z") and field.stored_basis == "axisymmetric_rz"
        )
        offsets[slot + 1] = offsets[slot] + len(field.components)
        field_values, field_times, owned_bytes = _numeric_field_snapshots(field, empty_float)
        values.append(field_values)
        times.append(field_times)
        normalization_nbytes += owned_bytes
    # A zero-field catalog still gives Numba one homogeneous array type.  The
    # field_count, rather than this non-scientific empty sentinel, controls use.
    if not values:
        values.append(_readonly_field_view(np.empty((0, 0, 0), dtype="<f8")))
        times.append(empty_float)
    local_node_count = 0 if layout is None else (4 if kind == 1 else connectivity.shape[1])
    return NumericFieldContext(
        kind,
        local_node_count,
        *axes,
        axis_metrics,
        nodes,
        connectivity,
        _readonly_field_view(support),
        _readonly_field_view(metrics),
        _readonly_field_view(cell_status),
        _readonly_field_view(cell_bounds),
        *index_arrays,
        len(names),
        tuple(values),
        tuple(times),
        _readonly_field_view(association),
        _readonly_field_view(zero_axis),
        _readonly_field_view(offsets),
        normalization_nbytes,
    )


@njit(cache=True, fastmath=False, parallel=False, nogil=True)
def sample_prepared_fields_into(
    context: NumericFieldContext,
    position_m: FloatArray,
    time_s: FloatArray,
    cell_hint: Int64Array | None,
    workspace: NumericFieldWorkspace,
) -> None:
    """Locate once and sample the required primitive slots into caller-owned arrays."""

    locate_prepared_field_batch(
        context.layout_kind,
        context.axis0_m,
        context.axis1_m,
        context.axis_metrics,
        context.nodes_m,
        context.connectivity,
        context.cell_support,
        context.cell_metrics,
        context.cell_status,
        context.index_cell_id,
        context.index_lower_m,
        context.index_upper_m,
        context.index_begin,
        context.index_end,
        context.index_skip,
        position_m,
        cell_hint,
        workspace.support_inside,
        workspace.cell_id,
        workspace.weights,
        workspace.row_status,
    )
    for slot in range(context.field_count):
        begin = context.component_offsets[slot]
        end = context.component_offsets[slot + 1]
        sample_prepared_field_into(
            context.layout_kind,
            context.local_node_count,
            context.axis1_m.size,
            context.connectivity,
            context.association[slot],
            position_m,
            time_s,
            workspace.cell_id,
            workspace.weights,
            context.time_s[slot],
            context.values[slot],
            context.zero_axis_radial[slot],
            workspace.packed_values[:, begin:end],
            workspace.row_status,
        )
    for row in range(position_m.shape[0]):
        workspace.numerical_status[row] = (
            NUMERICAL_STATUS_OK
            if workspace.row_status[row] == FIELD_KERNEL_OK
            else FIELD_NUMERICAL_FAILURE
        )


@njit(cache=True, fastmath=False, parallel=False, nogil=True)
def sample_prepared_field_gradient_into(
    context: NumericFieldContext,
    field_slot: int,
    workspace: NumericFieldWorkspace,
    output: FloatArray,
) -> None:
    """Use the already sampled static nodal basis; never run another locator."""

    if context.time_s[field_slot].size or context.association[field_slot] != 0:
        raise ValueError("spatial gradients require a static nodal field")
    if context.layout_kind == 0:
        raise ValueError("spatial gradients require a supported field layout")
    values = context.values[field_slot][0]
    count = output.shape[0]
    cell_id = workspace.cell_id[:count]
    weights = workspace.weights[:count]
    row_status = workspace.row_status[:count]
    if context.layout_kind == 3:
        sample_p1_nodal_gradient(
            context.cell_metrics,
            context.connectivity,
            cell_id,
            values,
            output,
            row_status,
        )
    elif context.layout_kind == 4:
        sample_q1_nodal_gradient(
            context.nodes_m,
            context.connectivity,
            cell_id,
            weights,
            values,
            output,
            row_status,
        )
    else:
        sample_regular_nodal_gradient(
            context.axis0_m,
            context.axis1_m,
            cell_id,
            weights,
            values,
            output,
            row_status,
        )


def _cell_count(layout: Layout) -> int:
    if isinstance(layout, RegularLayout):
        return int((layout.axis0_m.size - 1) * (layout.axis1_m.size - 1))
    return int(layout.connectivity.shape[0])


def _prepare_cell_hints(
    cell_hint: Int64Array | None, count: int, cell_count: int
) -> Int64Array | None:
    if cell_hint is None:
        return None
    hints = np.asarray(cell_hint)
    if hints.shape != (count,) or hints.dtype.kind not in "iu":
        raise ValueError("cell_hint must be an integer array with shape [N]")
    if bool((hints < -1).any()) or bool((hints >= cell_count).any()):
        raise ValueError("cell_hint contains an entry outside the layout cell range")
    return np.ascontiguousarray(hints, dtype=np.int64)


def _raise_kernel_error(status: int, row: int, owner: str) -> None:
    if status == FIELD_KERNEL_OK:
        return
    if 0 <= status < len(_FIELD_KERNEL_ERRORS):
        detail = _FIELD_KERNEL_ERRORS[status]
    else:
        detail = f"unknown compiled field-kernel status {status}"
    raise FieldLocationError(f"{owner!r} failed at stage row {row}: {detail}")


def _validate_required_field(field: FieldData, requirement: RequiredFieldMetadata) -> None:
    """Check one primitive's declared metadata and nodal value constraint."""
    name = field.name
    if field.association != "node":
        raise FieldLocationError(f"required field {name!r} must be node-associated")
    actual = (field.unit, field.components, field.stored_basis)
    expected = (requirement.unit, requirement.components, requirement.stored_basis)
    if actual != expected:
        raise FieldLocationError(
            f"required field {name!r} metadata does not match unit/components/basis"
        )
    if requirement.value_constraint == "positive" and bool((field.values <= 0.0).any()):
        raise FieldLocationError(f"required field {name!r} must be positive at every node")
    if requirement.value_constraint == "nonnegative" and bool((field.values < 0.0).any()):
        raise FieldLocationError(f"required field {name!r} must be nonnegative at every node")


def prepare_required_fields(
    data: DataBundle,
    requirements: Mapping[str, RequiredFieldMetadata],
    *,
    time_interval_s: tuple[float, float] | None = None,
) -> PreparedFieldSet:
    """Bind exact field metadata and certify the supported particle domain."""

    if not requirements:
        return PreparedFieldSet(
            None,
            MappingProxyType({}),
            data.coordinate_system == "axisymmetric_rz"
            and bool((data.geometry.nodes_m[:, 0] == 0.0).any()),
        )
    available_fields = {field.name: field for field in data.fields}
    available_layouts = {layout.name: layout for layout in data.layouts}
    selected: dict[str, FieldData] = {}
    layout_name: str | None = None
    for name in requirements:
        requirement = requirements[name]
        field = available_fields.get(name)
        if field is None:
            raise FieldLocationError(f"required field {name!r} is missing")
        _validate_required_field(field, requirement)
        _certify_field_time_interval(field, time_interval_s)
        if layout_name is None:
            layout_name = field.layout
        elif field.layout != layout_name:
            raise FieldLocationError("all required fields must use one common layout")
        selected[name] = field
    if layout_name is None:
        raise FieldLocationError("required field binding did not resolve a layout")
    layout = available_layouts[layout_name]
    _certify_particle_domain_coverage(data, layout)
    _certify_layout_numerics(layout)
    axis_accessible = rz_axis_accessible(data, layout)
    certify_rz_axis_field_regularity(
        data.coordinate_system,
        layout,
        selected,
        axis_accessible,
        requirements,
    )
    cell_index = _build_field_cell_index(layout)
    return PreparedFieldSet(layout, MappingProxyType(selected), axis_accessible, cell_index)


def validate_periodic_field_seams(
    prepared: PreparedFieldSet,
    topology: PreparedPeriodicTopology | None,
    geometry: PreparedGeometry,
) -> None:
    """Require every selected static primitive to be continuous across a seam.

    Pure translations preserve stored Cartesian components.  P1 and Q1 fields
    share the geometry mesh, so equality at paired edge nodes proves equality
    along their linear boundary traces.  A regular field is accepted only for
    an axis-aligned pair of opposite support-box faces.
    """

    if topology is None or not prepared.fields:
        return
    if prepared.has_time_dependent_fields:
        raise FieldLocationError(
            "translation_periodic_xy_v1 does not support time-dependent required fields"
        )
    if any(field.association != "node" for field in prepared.fields.values()):
        raise FieldLocationError(
            "translation_periodic_xy_v1 requires nodal required fields for seam matching"
        )
    layout = prepared.layout
    if layout is None:
        raise FieldLocationError("periodic required fields unexpectedly have no layout")
    if isinstance(layout, RegularLayout):
        _validate_regular_periodic_seams(prepared, topology, geometry, layout)
        return
    _validate_unstructured_periodic_seams(prepared, topology, geometry)


def _validate_unstructured_periodic_seams(
    prepared: PreparedFieldSet,
    topology: PreparedPeriodicTopology,
    geometry: PreparedGeometry,
) -> None:
    for facet_id in topology.periodic_facet_id:
        facet = int(facet_id)
        peer = int(topology.peer_facet_id[facet])
        if facet > peer:
            continue
        source_node_ids = geometry.facet_node_ids[facet]
        peer_node_ids = topology.peer_node_ids[facet]
        for name, field in prepared.fields.items():
            _require_periodic_values_match(
                name,
                field.values[source_node_ids],
                field.values[peer_node_ids],
                field.values,
                topology.field_match_rtol,
            )


def _validate_regular_periodic_seams(
    prepared: PreparedFieldSet,
    topology: PreparedPeriodicTopology,
    geometry: PreparedGeometry,
    layout: RegularLayout,
) -> None:
    checked_pairs: set[int] = set()
    for facet_id in topology.periodic_facet_id:
        facet = int(facet_id)
        seam_pair_id = int(topology.pair_id[facet])
        if seam_pair_id in checked_pairs:
            continue
        checked_pairs.add(seam_pair_id)
        translation = topology.translation_m[facet]
        axis = _regular_periodic_axis(layout, translation, topology.position_tolerance_m)
        _require_facets_on_regular_support_faces(
            geometry,
            topology,
            seam_pair_id,
            facet,
            layout,
            axis,
        )
        for name, field in prepared.fields.items():
            values = field.values.reshape(
                layout.axis0_m.size,
                layout.axis1_m.size,
                field.values.shape[-1],
            )
            first = values[0, :, :] if axis == 0 else values[:, 0, :]
            second = values[-1, :, :] if axis == 0 else values[:, -1, :]
            _require_periodic_values_match(
                name,
                first,
                second,
                field.values,
                topology.field_match_rtol,
            )


def _regular_periodic_axis(
    layout: RegularLayout, translation_m: FloatArray, tolerance_m: float
) -> int:
    spans = np.asarray(
        [layout.axis0_m[-1] - layout.axis0_m[0], layout.axis1_m[-1] - layout.axis1_m[0]],
        dtype=np.float64,
    )
    candidates = [
        axis
        for axis in (0, 1)
        if abs(float(translation_m[1 - axis])) <= tolerance_m
        and abs(abs(float(translation_m[axis])) - float(spans[axis])) <= tolerance_m
    ]
    if len(candidates) != 1:
        raise FieldLocationError(
            "regular periodic fields require one axis-aligned support-box translation"
        )
    return candidates[0]


def _require_facets_on_regular_support_faces(
    geometry: PreparedGeometry,
    topology: PreparedPeriodicTopology,
    seam_pair_id: int,
    facet: int,
    layout: RegularLayout,
    axis: int,
) -> None:
    translation = topology.translation_m[facet]
    if float(translation[axis]) > 0.0:
        source_coordinate = float((layout.axis0_m if axis == 0 else layout.axis1_m)[0])
        peer_coordinate = float((layout.axis0_m if axis == 0 else layout.axis1_m)[-1])
    else:
        source_coordinate = float((layout.axis0_m if axis == 0 else layout.axis1_m)[-1])
        peer_coordinate = float((layout.axis0_m if axis == 0 else layout.axis1_m)[0])
    pair_facets = topology.periodic_facet_id[
        topology.pair_id[topology.periodic_facet_id] == seam_pair_id
    ]
    source_facets = pair_facets[topology.translation_m[pair_facets, axis] * translation[axis] > 0.0]
    peer_facets = pair_facets[topology.translation_m[pair_facets, axis] * translation[axis] < 0.0]
    if source_facets.size == 0 or peer_facets.size == 0:
        raise FieldLocationError("regular periodic seam has an incomplete reciprocal facet map")
    source_points = np.concatenate(
        (geometry.facet_start_m[source_facets, axis], geometry.facet_end_m[source_facets, axis])
    )
    peer_points = np.concatenate(
        (geometry.facet_start_m[peer_facets, axis], geometry.facet_end_m[peer_facets, axis])
    )
    tolerance_m = topology.position_tolerance_m
    if bool((np.abs(source_points - source_coordinate) > tolerance_m).any()) or bool(
        (np.abs(peer_points - peer_coordinate) > tolerance_m).any()
    ):
        raise FieldLocationError(
            "regular periodic facets must lie on opposite field support-box faces"
        )


def _require_periodic_values_match(
    name: str,
    first: FloatArray,
    second: FloatArray,
    all_values: FloatArray,
    relative_tolerance: float,
) -> None:
    if first.shape != second.shape:
        raise FieldLocationError(f"required field {name!r} has unmatched periodic seam nodes")
    component_scale = np.max(np.abs(all_values), axis=tuple(range(all_values.ndim - 1)))
    error = np.abs(first - second)
    tolerance = relative_tolerance * component_scale
    matches = np.where(component_scale == 0.0, error == 0.0, error <= tolerance)
    if not bool(matches.all()):
        raise FieldLocationError(f"required field {name!r} is discontinuous across a periodic seam")


def rz_axis_accessible(data: DataBundle, layout: Layout) -> bool:
    """Return whether the certified particle domain includes the RZ axis."""

    if data.coordinate_system != "axisymmetric_rz":
        return False
    if bool((data.geometry.nodes_m[:, 0] == 0.0).any()):
        return True
    return (
        data.geometry.boundary.line2.shape[0] == 0
        and isinstance(layout, RegularLayout)
        and float(layout.axis0_m[0]) == 0.0
    )


def certify_rz_axis_field_regularity(
    coordinate_system: str,
    layout: Layout,
    selected: Mapping[str, FieldData],
    axis_accessible: bool,
    requirements: Mapping[str, RequiredFieldMetadata] | None = None,
) -> None:
    """Require axis-odd primitive components to vanish on an accessible RZ axis."""

    if coordinate_system != "axisymmetric_rz" or not axis_accessible:
        return
    if isinstance(layout, RegularLayout):
        if float(layout.axis0_m[0]) != 0.0:
            raise FieldLocationError("RZ field layout does not include the accessible axis")
        axis_node_ids = np.arange(layout.axis1_m.size, dtype=np.int64)
    else:
        axis_node_ids = np.flatnonzero(layout.nodes_m[:, 0] == 0.0)

    for name, field in selected.items():
        axis_values = (
            field.values[axis_node_ids] if field.time_s is None else field.values[:, axis_node_ids]
        )
        if (
            field.components == ("r", "z")
            and field.stored_basis == "axisymmetric_rz"
            and not bool((axis_values[..., 0] == 0.0).all())
        ):
            raise FieldLocationError(
                f"required RZ vector field {name!r} must have zero radial component on the axis"
            )
        requirement = None if requirements is None else requirements.get(name)
        if (
            requirement is not None
            and requirement.zero_on_rz_axis
            and not bool((axis_values == 0.0).all())
        ):
            raise FieldLocationError(f"required RZ scalar field {name!r} must be zero on the axis")


def _certify_particle_domain_coverage(data: DataBundle, layout: Layout) -> None:
    if not bool((layout.cell_support == 1).all()):
        raise FieldLocationError("required field layout must support every layout cell")
    geometry = data.geometry
    if isinstance(layout, RegularLayout):
        nodes = geometry.nodes_m
        covered = bool(
            (nodes[:, 0] >= layout.axis0_m[0]).all()
            and (nodes[:, 0] <= layout.axis0_m[-1]).all()
            and (nodes[:, 1] >= layout.axis1_m[0]).all()
            and (nodes[:, 1] <= layout.axis1_m[-1]).all()
        )
        if not covered:
            raise FieldLocationError(
                "required regular field layout does not cover every particle-domain node"
            )
        return
    if isinstance(layout, P1TriLayout):
        same_mesh = (
            geometry.tri3 is not None
            and geometry.quad4 is None
            and np.array_equal(layout.nodes_m, geometry.nodes_m)
            and np.array_equal(layout.connectivity, geometry.tri3)
        )
    else:
        same_mesh = (
            geometry.quad4 is not None
            and geometry.tri3 is None
            and np.array_equal(layout.nodes_m, geometry.nodes_m)
            and np.array_equal(layout.connectivity, geometry.quad4)
        )
    if not same_mesh:
        raise FieldLocationError(
            "required unstructured field layout must exactly match the particle-domain mesh"
        )


@njit(cache=True, fastmath=False, parallel=False, nogil=True)
def sample_prepared_field_into(
    layout_kind: int,
    local_node_count: int,
    axis1_size: int,
    connectivity: np.ndarray,
    association: int,
    position_m: np.ndarray,
    time_s: np.ndarray,
    cell_id: np.ndarray,
    weights: np.ndarray,
    snapshot_time_s: np.ndarray,
    canonical_values: np.ndarray,
    zero_axis_radial: bool,
    sampled_values: np.ndarray,
    row_status: np.ndarray,
) -> None:
    """Sample one fixed primitive slot, retaining the first failed row status."""

    for row in range(position_m.shape[0]):
        sampled_values[row, :] = 0.0
        if row_status[row] != FIELD_KERNEL_OK:
            continue
        snapshot = 0
        time_weight = 0.0
        status = FIELD_KERNEL_OK
        if snapshot_time_s.size:
            status, snapshot, time_weight = _field_time_bracket(snapshot_time_s, time_s[row])
            if status != FIELD_KERNEL_OK:
                row_status[row] = status
                continue
        for component in range(canonical_values.shape[2]):
            value = _field_spatial_value(
                layout_kind,
                local_node_count,
                axis1_size,
                connectivity,
                association,
                cell_id[row],
                weights,
                row,
                canonical_values,
                snapshot,
                component,
            )
            if snapshot_time_s.size:
                upper = _field_spatial_value(
                    layout_kind,
                    local_node_count,
                    axis1_size,
                    connectivity,
                    association,
                    cell_id[row],
                    weights,
                    row,
                    canonical_values,
                    snapshot + 1,
                    component,
                )
                value = _field_linear_time_value(value, upper, time_weight)
            if not np.isfinite(value):
                status = FIELD_KERNEL_NONFINITE_SAMPLE
            sampled_values[row, component] = value
        if zero_axis_radial and position_m[row, 0] == 0.0:
            sampled_values[row, 0] = 0.0
        if status != FIELD_KERNEL_OK:
            sampled_values[row, :] = 0.0
        row_status[row] = status
