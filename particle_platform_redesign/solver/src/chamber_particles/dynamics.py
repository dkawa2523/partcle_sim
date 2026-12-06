"""Compose coordinate maps, sampled fields, same-stage physics and interval proofs."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from dataclasses import field as dataclass_field
from dataclasses import fields as dataclass_fields
from typing import NamedTuple

import numpy as np
from numba import njit

from .coordinates import (
    MotionMap,
    canonicalize_rz_enclosure_into,
    canonicalize_rz_velocity_enclosure_into,
    rz_canonical_vector_to_signed,
    rz_primitive_pack_to_xyz_into,
    rz_primitive_ranges_to_xyz_into,
    rz_signed_stage_into,
    rz_vector_to_signed_into,
    xyz_enclosure_to_rz_into,
    xyz_to_rz_into,
)
from .errors import EngineError
from .fields.binding import (
    FieldBatch,
    NumericFieldContext,
    NumericFieldRangeWorkspace,
    NumericFieldWorkspace,
)
from .fields.intervals import local_prepared_field_ranges_into
from .fields.runtime import (
    FieldWorkspace,
    PreparedFieldSet,
    sample_prepared_fields_into,
)
from .integrators import (
    DynamicsEvaluation,
    RelaxationAdvanceWorkspace,
    RelaxationEvaluation,
    Rk4AdvanceWorkspace,
    StageAdvanceWorkspace,
    allocate_relaxation_advance_workspace,
    allocate_rk4_advance_workspace,
    allocate_stage_advance_workspace,
)
from .numerical_status import (
    NUMERICAL_STATUS_OK,
    PHYSICS_NUMERICAL_FAILURE,
)
from .physics.compiled import NOISE_FDT, NOISE_NONE, NOISE_PRESCRIBED_FORCE
from .physics.forces import (
    PhysicsEvaluationError,
)
from .physics.runtime import (
    AccelerationBoundContext,
    ContinuousApplicabilityContext,
    PhysicsNumericContext,
    PhysicsNumericOutputs,
    PhysicsRuntime,
    PhysicsRuntimeEvaluation,
    PhysicsRuntimeWorkspace,
    acceleration_abs_upper_into,
    brownian_thermal_variance_into,
    charge_interval_inside_prepared_invariant_into,
    evaluate_continuous_applicability_into,
    evaluate_local_continuous_applicability_into,
    evaluate_prepared_physics_into,
    local_additive_acceleration_abs_upper_into,
    prescribed_force_variance_into,
)


class _LangevinCoefficients(NamedTuple):
    """Frozen macro-root coefficients for the supported inertial OU model."""

    drag_rate_s_inv: np.ndarray
    equilibrium_velocity_m_s: np.ndarray
    additive_acceleration_m_s2: np.ndarray
    charge_affine_rate_number_s: np.ndarray
    charge_rate_derivative_s_inv: np.ndarray
    thermal_velocity_variance_m2_s2: np.ndarray
    support_inside: np.ndarray
    applicability_inside: np.ndarray
    numerical_status: np.ndarray
    field_cell_id: np.ndarray | None


class _NumericStageContext(NamedTuple):
    """Prepared stage facts and accepted resident hints, sampled without writes."""

    fields: NumericFieldContext
    physics: PhysicsNumericContext
    axisymmetric_rz: bool
    accepted_field_cell: np.ndarray
    revolved: bool
    primitive_stage_bindings: np.ndarray


class _NumericStageWorkspace(NamedTuple):
    """One exclusive stage slot; no array is selected by operating-system thread ID."""

    fields: NumericFieldWorkspace
    physics: PhysicsNumericOutputs
    physics_incoming_status: np.ndarray
    canonical_position_m: np.ndarray
    canonical_velocity_m_s: np.ndarray
    radial_sign: np.ndarray
    cell_hint: np.ndarray
    stage_primitive_values: np.ndarray

    @staticmethod
    def allocation_layout(
        capacity: int, axisymmetric_rz: bool, revolved: bool = False, stage_components: int = 0
    ) -> tuple[tuple[tuple[int, ...], str], ...]:
        """Declare the owned numeric columns, excluding borrowed stage arrays."""
        rz_capacity = capacity if axisymmetric_rz else 0
        query_capacity = capacity if axisymmetric_rz or revolved else 0
        return (
            ((query_capacity, 2), "<f8"),
            ((rz_capacity, 2), "<f8"),
            ((rz_capacity,), "<f8"),
            ((capacity,), "<i8"),
            ((capacity, stage_components), "<f8"),
        )

    @classmethod
    def bytes_for(
        cls, capacity: int, axisymmetric_rz: bool, revolved: bool = False, stage_components: int = 0
    ) -> int:
        return sum(
            math.prod(shape) * np.dtype(dtype).itemsize
            for shape, dtype in cls.allocation_layout(
                capacity, axisymmetric_rz, revolved, stage_components
            )
        )


@njit(cache=True, fastmath=False, nogil=True, error_model="numpy")
def _evaluate_prepared_stage_into(
    context: _NumericStageContext,
    workspace: _NumericStageWorkspace,
    particle_index: np.ndarray,
    time_s: np.ndarray,
    position_m: np.ndarray,
    velocity_m_s: np.ndarray,
    charge_number: np.ndarray,
) -> None:
    """Compose coordinate, field and physics owners without a Python stage return."""

    count = particle_index.size
    stage_position = position_m
    stage_velocity = velocity_m_s
    if context.axisymmetric_rz:
        stage_position = workspace.canonical_position_m[:count]
        stage_velocity = workspace.canonical_velocity_m_s[:count]
        rz_signed_stage_into(
            position_m, velocity_m_s, stage_position, stage_velocity, workspace.radial_sign[:count]
        )
    elif context.revolved:
        stage_position = workspace.canonical_position_m[:count]
        xyz_to_rz_into(position_m, stage_position)
    for row in range(count):
        workspace.cell_hint[row] = (
            context.accepted_field_cell[particle_index[row]]
            if context.accepted_field_cell.size
            else -1
        )
    sample_prepared_fields_into(
        context.fields, stage_position, time_s, workspace.cell_hint[:count], workspace.fields
    )
    values = workspace.fields.packed_values[:count]
    if context.revolved:
        stage_values = workspace.stage_primitive_values[:count]
        rz_primitive_pack_to_xyz_into(
            values, position_m, context.primitive_stage_bindings, stage_values
        )
        values = stage_values
    evaluate_prepared_physics_into(
        context.physics,
        particle_index,
        stage_velocity,
        charge_number,
        values,
        workspace.physics,
        workspace.fields.numerical_status[:count],
        workspace.physics_incoming_status[:count],
    )


@njit(cache=True, fastmath=False, nogil=True, error_model="numpy")
def _native_stage_evaluator(
    context: _NumericStageContext,
    workspace: _NumericStageWorkspace,
    particle_index: np.ndarray,
    time_s: np.ndarray,
    position_m: np.ndarray,
    velocity_m_s: np.ndarray,
    charge_number: np.ndarray,
    incoming_status: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Integrator-facing fixed stage tuple; accepted hints remain read-only."""

    _evaluate_prepared_stage_into(
        context, workspace, particle_index, time_s, position_m, velocity_m_s, charge_number
    )
    count = particle_index.size
    if context.axisymmetric_rz:
        rz_vector_to_signed_into(
            workspace.physics.acceleration_m_s2[:count],
            workspace.radial_sign[:count],
            workspace.physics.acceleration_m_s2[:count],
        )
    status = workspace.fields.numerical_status[:count]
    for row in range(count):
        if incoming_status[row] != NUMERICAL_STATUS_OK:
            status[row] = incoming_status[row]
    return (
        workspace.physics.acceleration_m_s2[:count],
        workspace.physics.charge_rate_number_s[:count],
        workspace.fields.support_inside[:count],
        workspace.physics.applicable[:count],
        status,
        workspace.fields.cell_id[:count],
    )


@njit(cache=True, fastmath=False, nogil=True, error_model="numpy")
def _native_relaxation_stage_evaluator(
    context: _NumericStageContext,
    workspace: _NumericStageWorkspace,
    particle_index: np.ndarray,
    time_s: np.ndarray,
    position_m: np.ndarray,
    velocity_m_s: np.ndarray,
    charge_number: np.ndarray,
    incoming_status: np.ndarray,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    """Expose the physics owner's affine relaxation in the signed stage basis."""

    _evaluate_prepared_stage_into(
        context, workspace, particle_index, time_s, position_m, velocity_m_s, charge_number
    )
    count = particle_index.size
    target = workspace.physics.target_velocity_m_s[:count]
    additive = workspace.physics.additive_acceleration_m_s2[:count]
    if context.axisymmetric_rz:
        rz_vector_to_signed_into(target, workspace.radial_sign[:count], target)
        rz_vector_to_signed_into(additive, workspace.radial_sign[:count], additive)
    status = workspace.fields.numerical_status[:count]
    for row in range(count):
        if incoming_status[row] != NUMERICAL_STATUS_OK:
            status[row] = incoming_status[row]
    return (
        workspace.physics.linear_drag_rate_s_inv[:count],
        target,
        additive,
        workspace.physics.charge_rate_number_s[:count],
        workspace.physics.charge_rate_derivative_s_inv[:count],
        workspace.fields.support_inside[:count],
        workspace.physics.applicable[:count],
        status,
        workspace.fields.cell_id[:count],
    )


class _GlobalCertificateWorkspace(NamedTuple):
    velocity_abs_upper_m_s: np.ndarray
    acceleration_abs_upper_m_s2: np.ndarray
    applicable: np.ndarray
    status: np.ndarray

    @staticmethod
    def allocation_layout(
        capacity: int, state_dimension: int = 2
    ) -> tuple[tuple[tuple[int, ...], str], ...]:
        """Declare the owned numeric columns, excluding borrowed stage arrays."""
        return (
            ((capacity, state_dimension), "<f8"),
            ((capacity, state_dimension), "<f8"),
            ((capacity,), "?"),
            ((capacity,), "<u1"),
        )

    @classmethod
    def bytes_for(cls, capacity: int, state_dimension: int = 2) -> int:
        return sum(
            math.prod(shape) * np.dtype(dtype).itemsize
            for shape, dtype in cls.allocation_layout(capacity, state_dimension)
        )


class _LangevinCoefficientWorkspace(NamedTuple):
    thermal_variance_m2_s2: np.ndarray
    numerical_status: np.ndarray

    @staticmethod
    def allocation_layout(capacity: int) -> tuple[tuple[tuple[int, ...], str], ...]:
        """Declare the owned numeric columns, excluding borrowed stage arrays."""
        return (
            ((capacity,), "<f8"),
            ((capacity,), "<u1"),
        )

    @classmethod
    def bytes_for(cls, capacity: int) -> int:
        return sum(
            math.prod(shape) * np.dtype(dtype).itemsize
            for shape, dtype in cls.allocation_layout(capacity)
        )


@njit(cache=True, fastmath=False, nogil=True, error_model="numpy")
def _evaluate_langevin_coefficients_into(
    context: _NumericStageContext,
    stage_workspace: _NumericStageWorkspace,
    particle_index: np.ndarray,
    time_s: np.ndarray,
    position_m: np.ndarray,
    velocity_m_s: np.ndarray,
    charge_number: np.ndarray,
    workspace: _LangevinCoefficientWorkspace,
) -> None:
    """Compose sampled relaxation and the selected noise before any draw."""

    count = particle_index.size
    thermal_status = workspace.numerical_status[:count]
    thermal_status.fill(NUMERICAL_STATUS_OK)
    rate, target, additive, charge_rate, derivative, _, _, status, _ = (
        _native_relaxation_stage_evaluator(
            context,
            stage_workspace,
            particle_index,
            time_s,
            position_m,
            velocity_m_s,
            charge_number,
            thermal_status,
        )
    )
    noise = context.physics.noise
    values = (
        stage_workspace.stage_primitive_values
        if context.revolved
        else stage_workspace.fields.packed_values
    )
    if noise.code == NOISE_PRESCRIBED_FORCE:
        prescribed_force_variance_into(
            context.physics.mass_kg,
            particle_index,
            values[:count, noise.friction_kg_s],
            values[:count, noise.diffusion_N2_s],
            workspace.thermal_variance_m2_s2[:count],
            thermal_status,
        )
    elif noise.code == NOISE_FDT:
        brownian_thermal_variance_into(
            context.physics.mass_kg,
            particle_index,
            values[:count, noise.temperature_K],
            workspace.thermal_variance_m2_s2[:count],
            thermal_status,
        )
    for row in range(count):
        invalid = not (
            np.isfinite(rate[row])
            and rate[row] > 0.0
            and np.isfinite(charge_rate[row])
            and np.isfinite(derivative[row])
            and derivative[row] <= 0.0
        )
        for component in range(target.shape[1]):
            invalid = invalid or not (
                np.isfinite(target[row, component]) and np.isfinite(additive[row, component])
            )
        if status[row] == NUMERICAL_STATUS_OK and (
            thermal_status[row] != NUMERICAL_STATUS_OK or invalid
        ):
            status[row] = PHYSICS_NUMERICAL_FAILURE


class _LocalCertificateWorkspace(NamedTuple):
    position_lower_m: np.ndarray
    position_upper_m: np.ndarray
    velocity_lower_m_s: np.ndarray
    velocity_upper_m_s: np.ndarray
    acceleration_abs_upper_m_s2: np.ndarray
    applicable: np.ndarray
    status: np.ndarray
    primitive_lower: np.ndarray
    primitive_upper: np.ndarray

    @staticmethod
    def allocation_layout(
        capacity: int, axisymmetric_rz: bool, state_dimension: int = 2, stage_components: int = 0
    ) -> tuple[tuple[tuple[int, ...], str], ...]:
        """Declare the owned numeric columns, excluding borrowed stage arrays."""
        box_capacity = capacity if axisymmetric_rz or state_dimension == 3 else 0
        velocity_capacity = capacity if axisymmetric_rz else 0
        return (
            ((box_capacity, 2), "<f8"),
            ((box_capacity, 2), "<f8"),
            ((velocity_capacity, 2), "<f8"),
            ((velocity_capacity, 2), "<f8"),
            ((capacity, state_dimension), "<f8"),
            ((capacity,), "?"),
            ((capacity,), "<u1"),
            ((capacity, stage_components), "<f8"),
            ((capacity, stage_components), "<f8"),
        )

    @classmethod
    def bytes_for(
        cls,
        capacity: int,
        axisymmetric_rz: bool,
        state_dimension: int = 2,
        stage_components: int = 0,
    ) -> int:
        return sum(
            math.prod(shape) * np.dtype(dtype).itemsize
            for shape, dtype in cls.allocation_layout(
                capacity, axisymmetric_rz, state_dimension, stage_components
            )
        )


def stage_workspace_bytes(
    fields: PreparedFieldSet,
    *,
    stage_evaluation: bool,
    dense_rk4: bool,
    exact_motion: bool,
    stochastic: bool,
    local_ranges: bool,
    axisymmetric_rz: bool,
    state_dimension: int = 2,
    stage_components: int | None = None,
) -> int:
    # A no-force exact path has no stage evaluation; a constant-force exact
    # specialization still owns its compact stage bank.
    if not stage_evaluation:
        return 0
    rz = axisymmetric_rz
    advance = (
        Rk4AdvanceWorkspace.bytes_for(1, state_dimension)
        if dense_rk4
        else StageAdvanceWorkspace.bytes_for(1, state_dimension)
        if exact_motion
        else RelaxationAdvanceWorkspace.bytes_for(1, state_dimension)
    )
    revolved = state_dimension == 3
    if revolved and stage_components is None:
        raise ValueError("XYZ memory planning requires the resolved physical stage-pack width")
    stage_components = 0 if not revolved or stage_components is None else stage_components
    stage = (
        _NumericStageWorkspace.bytes_for(1, rz, revolved, stage_components)
        + np.dtype("<u1").itemsize  # Borrowed incoming status belongs to physics scratch.
        + _GlobalCertificateWorkspace.bytes_for(1, state_dimension)
        + advance
        + _LangevinCoefficientWorkspace.bytes_for(int(stochastic))
    )
    if local_ranges:
        components = int(fields.numeric_context.component_offsets[-1])
        packed = NumericFieldRangeWorkspace.bytes_for(
            1, components, 0
        ) - NumericFieldRangeWorkspace.bytes_for(1, 0, 0)
        stage += packed + _LocalCertificateWorkspace.bytes_for(
            1, rz, state_dimension, stage_components
        )
    return int(stage)


@njit(cache=True, fastmath=False, nogil=True, error_model="numpy")
def _local_primitive_ranges_into(
    context: _NumericStageContext,
    time_lower_s: np.ndarray,
    time_upper_s: np.ndarray,
    position_lower_m: np.ndarray,
    position_upper_m: np.ndarray,
    velocity_lower_m_s: np.ndarray,
    velocity_upper_m_s: np.ndarray,
    field_range: NumericFieldRangeWorkspace,
    workspace: _LocalCertificateWorkspace,
) -> tuple[np.ndarray, np.ndarray]:
    """Compose signed coordinate boxes and packed field ranges in reusable slots."""

    count = position_lower_m.shape[0]
    position_lower, position_upper = position_lower_m, position_upper_m
    velocity_lower, velocity_upper = velocity_lower_m_s, velocity_upper_m_s
    if context.axisymmetric_rz:
        position_lower, position_upper = (
            workspace.position_lower_m[:count],
            workspace.position_upper_m[:count],
        )
        velocity_lower, velocity_upper = (
            workspace.velocity_lower_m_s[:count],
            workspace.velocity_upper_m_s[:count],
        )
        canonicalize_rz_velocity_enclosure_into(
            position_lower_m,
            position_upper_m,
            velocity_lower_m_s,
            velocity_upper_m_s,
            velocity_lower,
            velocity_upper,
        )
        canonicalize_rz_enclosure_into(
            position_lower_m, position_upper_m, position_lower, position_upper
        )
    elif context.revolved:
        position_lower, position_upper = (
            workspace.position_lower_m[:count],
            workspace.position_upper_m[:count],
        )
        xyz_enclosure_to_rz_into(position_lower_m, position_upper_m, position_lower, position_upper)
    local_prepared_field_ranges_into(
        context.fields, position_lower, position_upper, time_lower_s, time_upper_s, field_range
    )
    if context.revolved:
        rz_primitive_ranges_to_xyz_into(
            field_range.packed_lower[:count],
            field_range.packed_upper[:count],
            context.primitive_stage_bindings,
            workspace.primitive_lower[:count],
            workspace.primitive_upper[:count],
        )
    return velocity_lower, velocity_upper


@njit(cache=True, fastmath=False, nogil=True, error_model="numpy")
def _local_certificate_into(
    context: _NumericStageContext,
    acceleration_context: AccelerationBoundContext,
    particle_index: np.ndarray,
    time_lower_s: np.ndarray,
    time_upper_s: np.ndarray,
    position_lower_m: np.ndarray,
    position_upper_m: np.ndarray,
    velocity_lower_m_s: np.ndarray,
    velocity_upper_m_s: np.ndarray,
    charge_lower_number: np.ndarray,
    charge_upper_number: np.ndarray,
    field_range: NumericFieldRangeWorkspace,
    workspace: _LocalCertificateWorkspace,
    bound_additive: bool,
) -> None:
    """Evaluate the sole field/physics owners without dictionaries or row gathers."""

    velocity_lower, velocity_upper = _local_primitive_ranges_into(
        context,
        time_lower_s,
        time_upper_s,
        position_lower_m,
        position_upper_m,
        velocity_lower_m_s,
        velocity_upper_m_s,
        field_range,
        workspace,
    )
    count = particle_index.size
    available = field_range.range_available[:count]
    applicable, status = workspace.applicable[:count], workspace.status[:count]
    lower = (
        workspace.primitive_lower[:count] if context.revolved else field_range.packed_lower[:count]
    )
    upper = (
        workspace.primitive_upper[:count] if context.revolved else field_range.packed_upper[:count]
    )
    if bound_additive:
        local_additive_acceleration_abs_upper_into(
            context.physics,
            acceleration_context,
            particle_index,
            velocity_lower,
            velocity_upper,
            charge_lower_number,
            charge_upper_number,
            lower,
            upper,
            available,
            workspace.acceleration_abs_upper_m_s2[:count],
            applicable,
            status,
        )
    else:
        if context.fields.field_count == 0:
            available.fill(True)
        evaluate_local_continuous_applicability_into(
            context.physics,
            particle_index,
            velocity_lower,
            velocity_upper,
            charge_lower_number,
            charge_upper_number,
            lower,
            upper,
            available,
            applicable,
            status,
        )


@njit(cache=True, fastmath=False, nogil=True, error_model="numpy")
def _global_applicability_into(
    context: ContinuousApplicabilityContext,
    particle_index: np.ndarray,
    velocity_lower_m_s: np.ndarray,
    velocity_upper_m_s: np.ndarray,
    charge_lower_number: np.ndarray,
    charge_upper_number: np.ndarray,
    workspace: _GlobalCertificateWorkspace,
) -> None:
    """Compose all global model gates and the charge invariant in one call."""

    count = particle_index.size
    velocity_abs = workspace.velocity_abs_upper_m_s[:count]
    for row in range(count):
        for component in range(velocity_lower_m_s.shape[1]):
            velocity_abs[row, component] = np.maximum(
                abs(velocity_lower_m_s[row, component]), abs(velocity_upper_m_s[row, component])
            )
    applicable, status = workspace.applicable[:count], workspace.status[:count]
    evaluate_continuous_applicability_into(
        context, particle_index, velocity_abs, applicable, status
    )
    charge_interval_inside_prepared_invariant_into(
        context, charge_lower_number, charge_upper_number, applicable, status
    )


@dataclass(slots=True)
class StageDynamics:
    """Compose one resolved physics plan over shared stage field samples."""

    runtime: PhysicsRuntime
    fields: PreparedFieldSet
    motion: MotionMap
    last_field_cell: np.ndarray | None
    field_workspace: FieldWorkspace = dataclass_field(metadata={"process_private": True})
    physics_workspace: PhysicsRuntimeWorkspace = dataclass_field(metadata={"process_private": True})
    native_context: _NumericStageContext = dataclass_field(init=False)
    native_workspace: _NumericStageWorkspace = dataclass_field(
        init=False, metadata={"process_private": True}
    )
    native_rk4_workspace: Rk4AdvanceWorkspace | None = dataclass_field(
        default=None, metadata={"process_private": True}
    )
    native_stage_advance_workspace: StageAdvanceWorkspace | None = dataclass_field(
        default=None, metadata={"process_private": True}
    )
    native_relaxation_workspace: RelaxationAdvanceWorkspace | None = dataclass_field(
        default=None, metadata={"process_private": True}
    )
    field_range_workspace: NumericFieldRangeWorkspace | None = dataclass_field(
        default=None, metadata={"process_private": True}
    )
    global_certificate_workspace: _GlobalCertificateWorkspace = dataclass_field(
        init=False, metadata={"process_private": True}
    )
    local_certificate_workspace: _LocalCertificateWorkspace = dataclass_field(
        init=False, metadata={"process_private": True}
    )
    langevin_coefficient_workspace: _LangevinCoefficientWorkspace = dataclass_field(
        init=False, metadata={"process_private": True}
    )

    @property
    def private_workspaces(self) -> tuple[object, ...]:
        return tuple(
            getattr(self, item.name)
            for item in dataclass_fields(self)
            if item.metadata.get("process_private")
        )

    def __post_init__(self) -> None:
        capacity = self.field_workspace.capacity
        dimension = self.motion.state_dimension
        stage_components = (
            self.runtime.native_context.bindings.primitive_rules.size if self.motion.revolved else 0
        )
        self.global_certificate_workspace = _GlobalCertificateWorkspace(
            *(
                np.empty(shape, dtype=dtype)
                for shape, dtype in _GlobalCertificateWorkspace.allocation_layout(
                    capacity, dimension
                )
            )
        )
        local_capacity = (
            self.field_range_workspace.range_available.size
            if self.field_range_workspace is not None
            else 0
        )
        axisymmetric_rz = self.motion.meridional_axis
        self.local_certificate_workspace = _LocalCertificateWorkspace(
            *(
                np.empty(shape, dtype=dtype)
                for shape, dtype in _LocalCertificateWorkspace.allocation_layout(
                    local_capacity, axisymmetric_rz, dimension, stage_components
                )
            )
        )
        langevin_capacity = capacity if self.runtime.native_context.noise.code != NOISE_NONE else 0
        self.langevin_coefficient_workspace = _LangevinCoefficientWorkspace(
            *(
                np.empty(shape, dtype=dtype)
                for shape, dtype in _LangevinCoefficientWorkspace.allocation_layout(
                    langevin_capacity
                )
            )
        )
        self.native_context = _NumericStageContext(
            self.fields.numeric_context,
            self.runtime.native_context,
            axisymmetric_rz,
            (np.empty(0, dtype="<i8") if self.last_field_cell is None else self.last_field_cell),
            self.motion.revolved,
            self.runtime.primitive_stage_bindings,
        )
        self.native_workspace = _NumericStageWorkspace(
            self.field_workspace.numeric,
            self.physics_workspace.numeric_outputs(capacity),
            self.physics_workspace.incoming_status,
            *(
                np.empty(shape, dtype=dtype)
                for shape, dtype in _NumericStageWorkspace.allocation_layout(
                    capacity, axisymmetric_rz, self.motion.revolved, stage_components
                )
            ),
        )

    @property
    def native_stage_evaluator(self) -> Callable:
        return _native_stage_evaluator

    @property
    def native_relaxation_stage_evaluator(self) -> Callable:
        return _native_relaxation_stage_evaluator

    def prepare_advance_workspaces(self, *, dense_enabled: bool, exact_enabled: bool) -> None:
        """Allocate the numerical advance scratch from the already planned stage capacity."""

        capacity = self.field_workspace.capacity
        if dense_enabled:
            self.native_rk4_workspace = allocate_rk4_advance_workspace(
                capacity, state_dimension=self.motion.state_dimension
            )
        elif exact_enabled:
            self.native_stage_advance_workspace = allocate_stage_advance_workspace(
                capacity, state_dimension=self.motion.state_dimension
            )
        else:
            self.native_relaxation_workspace = allocate_relaxation_advance_workspace(
                capacity, state_dimension=self.motion.state_dimension
            )

    def invalidate_field_cell(self, particle_index: np.ndarray) -> None:
        """Discard location hints after a discontinuous topology transfer."""

        if self.last_field_cell is not None:
            self.last_field_cell[particle_index] = -1

    def __call__(
        self,
        particle_index: np.ndarray,
        time_s: np.ndarray,
        position_m: np.ndarray,
        velocity_m_s: np.ndarray,
        charge_number: np.ndarray,
    ) -> DynamicsEvaluation:
        """Return stage views borrowed until the next dynamics evaluation."""

        evaluation, sampled, radial_sign, numerical_status = self._evaluate_stage(
            particle_index,
            time_s,
            position_m,
            velocity_m_s,
            charge_number,
        )
        acceleration = (
            evaluation.acceleration_m_s2
            if radial_sign is None
            else rz_canonical_vector_to_signed(evaluation.acceleration_m_s2, radial_sign)
        )
        return DynamicsEvaluation(
            acceleration_m_s2=acceleration,
            charge_rate_number_s=evaluation.charge_rate_number_s,
            support_inside=sampled.support_inside,
            applicability_inside=evaluation.applicable,
            numerical_status=numerical_status,
            field_cell_id=sampled.cell_id,
        )

    def evaluate_relaxation(
        self,
        particle_index: np.ndarray,
        time_s: np.ndarray,
        position_m: np.ndarray,
        velocity_m_s: np.ndarray,
        charge_number: np.ndarray,
    ) -> RelaxationEvaluation:
        """Return stage views borrowed until the next dynamics evaluation."""

        evaluation, sampled, radial_sign, numerical_status = self._evaluate_stage(
            particle_index,
            time_s,
            position_m,
            velocity_m_s,
            charge_number,
        )
        target_velocity = evaluation.target_velocity_m_s
        additive_acceleration = evaluation.additive_acceleration_m_s2
        if radial_sign is not None:
            target_velocity = rz_canonical_vector_to_signed(target_velocity, radial_sign)
            additive_acceleration = rz_canonical_vector_to_signed(
                additive_acceleration,
                radial_sign,
            )
        return RelaxationEvaluation(
            linear_drag_rate_s_inv=evaluation.linear_drag_rate_s_inv,
            target_velocity_m_s=target_velocity,
            additive_acceleration_m_s2=additive_acceleration,
            charge_rate_number_s=evaluation.charge_rate_number_s,
            charge_rate_derivative_s_inv=evaluation.charge_rate_derivative_s_inv,
            support_inside=sampled.support_inside,
            applicability_inside=evaluation.applicable,
            numerical_status=numerical_status,
            field_cell_id=sampled.cell_id,
        )

    def evaluate_langevin_coefficients(
        self,
        particle_index: np.ndarray,
        time_s: np.ndarray,
        position_m: np.ndarray,
        velocity_m_s: np.ndarray,
        charge_number: np.ndarray,
    ) -> _LangevinCoefficients:
        """Sample and freeze the one supported Brownian model at a macro root."""

        count = particle_index.size
        workspace = self.langevin_coefficient_workspace
        if count > workspace.numerical_status.size:
            raise EngineError("Langevin coefficients exceed their planned slab capacity")
        _evaluate_langevin_coefficients_into(
            self.native_context,
            self.native_workspace,
            particle_index,
            time_s,
            position_m,
            velocity_m_s,
            charge_number,
            workspace,
        )
        stage = self.native_workspace
        return _LangevinCoefficients(
            drag_rate_s_inv=stage.physics.linear_drag_rate_s_inv[:count].copy(),
            equilibrium_velocity_m_s=stage.physics.target_velocity_m_s[:count].copy(),
            additive_acceleration_m_s2=stage.physics.additive_acceleration_m_s2[:count].copy(),
            charge_affine_rate_number_s=stage.physics.charge_rate_number_s[:count].copy(),
            charge_rate_derivative_s_inv=stage.physics.charge_rate_derivative_s_inv[:count].copy(),
            thermal_velocity_variance_m2_s2=workspace.thermal_variance_m2_s2[:count].copy(),
            support_inside=stage.fields.support_inside[:count].copy(),
            applicability_inside=stage.physics.applicable[:count].copy(),
            numerical_status=stage.fields.numerical_status[:count].copy(),
            field_cell_id=stage.fields.cell_id[:count].copy(),
        )

    def _evaluate_stage(
        self,
        particle_index: np.ndarray,
        time_s: np.ndarray,
        position_m: np.ndarray,
        velocity_m_s: np.ndarray,
        charge_number: np.ndarray,
    ) -> tuple[PhysicsRuntimeEvaluation, FieldBatch, np.ndarray | None, np.ndarray]:
        """Sample one stage once and retain the signed-chart transform."""

        count = int(particle_index.size)
        if time_s.shape != (count,):
            raise PhysicsEvaluationError("stage times must have shape [N]")
        _evaluate_prepared_stage_into(
            self.native_context,
            self.native_workspace,
            particle_index,
            time_s,
            position_m,
            velocity_m_s,
            charge_number,
        )
        sampled = self.field_workspace.batch(count)
        return (
            self.physics_workspace.evaluation(count),
            sampled,
            (
                self.native_workspace.radial_sign[:count]
                if self.native_context.axisymmetric_rz
                else None
            ),
            self.field_workspace.numerical_status[:count],
        )

    def commit_field_cell(
        self,
        particle_index: np.ndarray,
        field_cell_id: np.ndarray | None,
    ) -> None:
        """Commit the search hint only after the corresponding state is accepted."""

        if self.last_field_cell is None or field_cell_id is None:
            return
        self.last_field_cell[particle_index] = field_cell_id

    def acceleration_abs_upper(
        self,
        particle_index: np.ndarray,
        velocity_abs_upper_m_s: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Bound every configured acceleration component for an RK stage box."""

        count = particle_index.size
        workspace = self.global_certificate_workspace
        if count > workspace.status.size:
            raise EngineError("acceleration certificate exceeds its planned slab capacity")
        workspace.status[:count].fill(NUMERICAL_STATUS_OK)
        acceleration_abs_upper_into(
            self.runtime.native_acceleration_bound_context,
            particle_index,
            velocity_abs_upper_m_s,
            workspace.acceleration_abs_upper_m_s2[:count],
            workspace.status[:count],
            True,
        )
        return (
            workspace.acceleration_abs_upper_m_s2[:count].copy(),
            workspace.status[:count].copy(),
        )

    def continuous_applicability_batch(
        self,
        particle_index: np.ndarray,
        velocity_abs_upper_m_s: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return path applicability plus one row-local numerical status column."""

        return self.runtime.continuous_applicability_batch(
            particle_index,
            velocity_abs_upper_m_s,
        )

    def global_continuous_applicability_batch(
        self,
        particle_index: np.ndarray,
        velocity_lower_m_s: np.ndarray,
        velocity_upper_m_s: np.ndarray,
        charge_lower_number: np.ndarray,
        charge_upper_number: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Try the prepared run-global applicability certificate cheaply."""

        count = particle_index.size
        workspace = self.global_certificate_workspace
        if count > workspace.applicable.size:
            raise EngineError("global applicability certificate exceeds its planned slab capacity")
        _global_applicability_into(
            self.runtime.native_applicability_context,
            particle_index,
            velocity_lower_m_s,
            velocity_upper_m_s,
            charge_lower_number,
            charge_upper_number,
            workspace,
        )
        # The host controller may retain a verdict while a later certificate
        # reuses its slot. Native callers use the workspace directly.
        return workspace.applicable[:count].copy(), workspace.status[:count].copy()

    def prepared_charge_invariant_interval(
        self,
        reference_charge_number: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Expose the runtime-owned invariant used by continuous path proofs."""

        return self.runtime.prepared_charge_invariant_interval(reference_charge_number)

    def local_continuous_applicability_batch(
        self,
        particle_index: np.ndarray,
        time_lower_s: np.ndarray,
        time_upper_s: np.ndarray,
        position_lower_m: np.ndarray,
        position_upper_m: np.ndarray,
        velocity_lower_m_s: np.ndarray,
        velocity_upper_m_s: np.ndarray,
        charge_lower_number: np.ndarray,
        charge_upper_number: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Certify one signed local path box using field-cell primitive ranges."""

        count = particle_index.size
        field_range = self.field_range_workspace
        workspace = self.local_certificate_workspace
        if field_range is None or count > workspace.applicable.size:
            raise EngineError("local applicability exceeds its planned slab capacity")
        _local_certificate_into(
            self.native_context,
            self.runtime.native_acceleration_bound_context,
            particle_index,
            time_lower_s,
            time_upper_s,
            position_lower_m,
            position_upper_m,
            velocity_lower_m_s,
            velocity_upper_m_s,
            charge_lower_number,
            charge_upper_number,
            field_range,
            workspace,
            False,
        )
        return (
            workspace.applicable[:count].copy(),
            workspace.status[:count].copy(),
            field_range.range_available[:count].copy(),
        )

    def local_additive_acceleration_abs_upper_batch(
        self,
        particle_index: np.ndarray,
        time_lower_s: np.ndarray,
        time_upper_s: np.ndarray,
        position_lower_m: np.ndarray,
        position_upper_m: np.ndarray,
        velocity_lower_m_s: np.ndarray,
        velocity_upper_m_s: np.ndarray,
        charge_lower_number: np.ndarray,
        charge_upper_number: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Bound midpoint force over one local predictor enclosure."""

        count = particle_index.size
        field_range = self.field_range_workspace
        workspace = self.local_certificate_workspace
        if field_range is None or count > workspace.applicable.size:
            raise EngineError("local acceleration certificate exceeds its planned slab capacity")
        _local_certificate_into(
            self.native_context,
            self.runtime.native_acceleration_bound_context,
            particle_index,
            time_lower_s,
            time_upper_s,
            position_lower_m,
            position_upper_m,
            velocity_lower_m_s,
            velocity_upper_m_s,
            charge_lower_number,
            charge_upper_number,
            field_range,
            workspace,
            True,
        )
        return (
            workspace.acceleration_abs_upper_m_s2[:count].copy(),
            workspace.applicable[:count].copy(),
            workspace.status[:count].copy(),
            field_range.range_available[:count].copy(),
        )

    def linear_relaxation_abs_bounds(
        self,
        particle_index: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return the prepared bounds consumed by the exponential enclosure."""

        bounds = self.runtime.linear_relaxation_abs_bounds(particle_index)
        return (
            bounds.rate_upper_s_inv,
            bounds.target_velocity_abs_upper_m_s,
        )

    def additive_acceleration_abs_upper(
        self,
        particle_index: np.ndarray,
        velocity_abs_upper_m_s: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Bound non-drag acceleration for an exponential stage velocity box."""

        return self.runtime.additive_acceleration_abs_upper_batch(
            particle_index,
            velocity_abs_upper_m_s,
        )
