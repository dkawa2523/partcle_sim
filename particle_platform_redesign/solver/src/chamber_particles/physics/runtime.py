"""Small deterministic physics runtime over sampled primitive values."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import NamedTuple, cast

import numpy as np
from numba import njit
from numpy.typing import NDArray

from ..coordinates import (
    AZIMUTHAL_COEFFICIENT_MAP,
    rz_primitive_pack_to_xyz_into,
    rz_primitive_ranges_to_xyz_into,
)
from ..numerical_status import (
    INTEGRATOR_ACCURACY_FAILURE,
    NUMERICAL_STATUS_OK,
    PHYSICS_NUMERICAL_FAILURE,
)
from .catalog import (
    PRESCRIBED_ROTATIONAL_LIFT_3D_REVISION,
    AggregateRelativeDriftChargePlan,
    BarnesCollisionlessIonDragPlan,
    ChargePlan,
    CoordinateSystem,
    DragPlan,
    ElectricFieldDirectedImageIonDragPlan,
    EpsteinDragPlan,
    FiniteSpeedEpsteinDragPlan,
    IonDragPlan,
    LiftPlan,
    PhysicsPlan,
    PlasmaContinuousChargePlan,
    PrescribedChargePolynomialIonDragPlan,
    PrescribedExponentialLinearChargePlan,
    PrescribedForceDiffusionNoisePlan,
    PrescribedLinearFrictionPlan,
    PrescribedRotationalLiftPlan,
    QuasistaticSphericalDielectrophoresisPlan,
    RarefiedVorticityLiftPlan,
    RelativeFlowScreenedIonDragPlan,
    RequiredField,
    SaffmanLiftPlan,
    StokesCunninghamDragPlan,
    TalbotThermophoresisPlan,
    ThermophoresisPlan,
    WaldmannGallisThermophoresisPlan,
)
from .charge import (
    OML_MAX_ION_DRIFT_RATIO,
    OML_MAX_RADIUS_OVER_DEBYE,
    AggregateChargeBounds,
    OmlChargeBounds,
    PrescribedChargeBounds,
    aggregate_relative_drift_global_bounds,
    aggregate_relative_drift_three_current_global_bounds,
    oml_shifted_maxwellian_global_bounds,
    oml_stationary_global_bounds,
    prescribed_exponential_linear_global_bounds,
)
from .compiled import (
    CHARGE_AGGREGATE_RELATIVE_DRIFT_REGULARIZED_THREE_CURRENT,
    CHARGE_AGGREGATE_RELATIVE_DRIFT_REGULARIZED_TWO_CURRENT,
    CHARGE_FIXED,
    CHARGE_OML_SHIFTED_MAXWELLIAN_SINGLE_ION_NEGATIVE_DEBYE_HUCKEL,
    CHARGE_OML_STATIONARY_MAXWELLIAN_DEBYE_HUCKEL,
    CHARGE_PRESCRIBED_EXPONENTIAL_LINEAR,
    DRAG_EPSTEIN,
    DRAG_EPSTEIN_FINITE_SPEED,
    DRAG_NONE,
    DRAG_PRESCRIBED_LINEAR,
    DRAG_STOKES_CUNNINGHAM,
    ERROR_CHARGE_INVARIANT,
    ION_DRAG_BARNES_COLLISIONLESS_EFFECTIVE_SPEED,
    ION_DRAG_ELECTRIC_FIELD_DIRECTED_IMAGE,
    ION_DRAG_NONE,
    ION_DRAG_PRESCRIBED_POLYNOMIAL,
    ION_DRAG_RELATIVE_FLOW_SCREENED,
    LIFT_NONE,
    LIFT_PRESCRIBED_ROTATIONAL,
    LIFT_RAREFIED_VORTICITY_RZ,
    LIFT_SAFFMAN_RZ,
    LIFT_SAFFMAN_XY,
    NOISE_FDT,
    NOISE_NONE,
    NOISE_PRESCRIBED_FORCE,
    THERMOPHORESIS_NONE,
    THERMOPHORESIS_TALBOT,
    THERMOPHORESIS_WALDMANN_GALLIS,
    ApplicabilityProofCodes,
    NoiseStageBindings,
    PhysicsNumericContext,
    PhysicsNumericOutputs,
    PhysicsStageBindings,
    PrescribedPhysicsBindings,
    _ChargeStageBindings,
    _IonDragStageBindings,
    _LiftStageBindings,
    _ThermophoresisStageBindings,
    evaluate_physics_tile_into,
)
from .forces import (
    BOLTZMANN_J_K,
    CONTINUOUS_APPLICABILITY_NUMERICAL_FAILURE,
    CONTINUOUS_APPLICABILITY_OK,
    ELEMENTARY_CHARGE_C,
    EPSTEIN_MIN_LAMBDA_OVER_RADIUS,
    ION_DRAG_MAX_SCALE_OVER_DEBYE,
    ION_DRAG_MIN_MEAN_FREE_PATH_OVER_DEBYE,
    RAREFIED_VORTICITY_LIFT_MIN_MEAN_FREE_PATH_OVER_RADIUS,
    SAFFMAN_MAX_MEAN_FREE_PATH_OVER_RADIUS,
    SAFFMAN_MAX_SHEAR_REYNOLDS,
    SAFFMAN_MAX_SLIP_REYNOLDS,
    SAFFMAN_MAX_SLIP_TO_SQRT_SHEAR_REYNOLDS,
    STOKES_CUNNINGHAM_MAX_KNUDSEN_RADIUS,
    STOKES_CUNNINGHAM_MAX_REYNOLDS,
    STOKES_CUNNINGHAM_MIN_KNUDSEN_RADIUS,
    VACUUM_PERMITTIVITY_F_M,
    WALDMANN_GALLIS_MIN_MEAN_FREE_PATH_OVER_RADIUS,
    PhysicsEvaluationError,
    _continuous_mean_thermal_speed_lower,
    _continuous_velocity_is_finite,
    _drift_continuous_applicability_row,
    _epstein_continuous_applicability_row,
    _epstein_continuous_speed_limit,
    _has_finite_negative_velocity,
    _outward_relative_speed,
    _relative_speed_continuous_applicability_row,
    _saffman_continuous_applicability_row,
    _stokes_continuous_applicability_row,
    add_electric_coulomb_acceleration,
    add_gravity_buoyancy_acceleration,
    add_quasistatic_spherical_dep_acceleration,
    barnes_collisionless_global_bounds,
    electric_acceleration_abs_upper,
    electric_field_directed_image_ion_drag_global_bound,
    epstein_finite_speed_factors,
    epstein_rate_s_inv,
    gravity_buoyancy_acceleration_abs_upper,
    quasistatic_spherical_dep_acceleration_abs_upper,
    rarefied_vorticity_lift_global_bounds,
    relative_flow_screened_ion_drag_global_bound,
    relative_flow_screened_ion_drag_local_bound_row,
    saffman_lift_global_bounds,
    stokes_cunningham_rate_upper_s_inv,
    talbot_thermophoresis_global_bounds,
    velocity_acceleration_abs_upper_row,
    waldmann_gallis_global_bounds,
)

type FloatArray = NDArray[np.float64]
type BoolArray = NDArray[np.bool_]
type Int64Array = NDArray[np.int64]
type UInt8Array = NDArray[np.uint8]

# Local certificates combine at most a few dozen elementary float64
# operations.  One nextafter after a compound expression is not sufficient to
# cover their accumulated rounding.  This factor matches the established
# global-bound convention and is applied before the final directed rounding.
_LOCAL_BOUND_ROUNDOFF_FACTOR = 1.0 + 64.0 * np.finfo(np.float64).eps

# These codes name mathematical certificates, not stage arithmetic implementations.
_PROOF_NONE = 0
_PROOF_DRAG_EPSTEIN = 101
_PROOF_DRAG_FINITE = 102
_PROOF_DRAG_STOKES = 103
_PROOF_DRAG_PRESCRIBED = 104
_PROOF_CHARGE_OML = 201
_PROOF_CHARGE_SHIFTED = 202
_PROOF_CHARGE_TWO = 203
_PROOF_CHARGE_THREE = 204
_PROOF_CHARGE_PRESCRIBED = 205
_PROOF_THERMO_WALDMANN = 301
_PROOF_THERMO_TALBOT = 302
_PROOF_ION_BARNES = 401
_PROOF_ION_RELATIVE = 402
_PROOF_ION_IMAGE = 403
_PROOF_ION_PRESCRIBED = 404
_PROOF_LIFT_RAREFIED = 501
_PROOF_LIFT_SAFFMAN = 502
_PROOF_LIFT_PRESCRIBED = 504

PHYSICS_RUNTIME_REVISION = "record_bound_physics_runtime_v27"

_EMPTY_VECTOR = np.empty((0, 2), dtype=np.float64)
_EMPTY_BOUND_SCALAR = np.empty(0, dtype=np.float64)
_EMPTY_BOUND_APPLICABLE = np.empty(0, dtype=np.bool_)
_EMPTY_BOUND_SCALAR.setflags(write=False)
_EMPTY_BOUND_APPLICABLE.setflags(write=False)
_MOTION_LIFT_VECTOR = "@motion_lift_vector"


@dataclass(frozen=True, slots=True)
class PrimitiveRange:
    """Canonical component extrema and an optional exact constant value."""

    lower: FloatArray
    upper: FloatArray
    constant: FloatArray | None


@dataclass(frozen=True, slots=True)
class LocalPrimitiveRange:
    """Per-path component extrema supplied by the field owner."""

    lower: FloatArray
    upper: FloatArray


@dataclass(frozen=True, slots=True)
class PhysicsRuntimeEvaluation:
    """Combined contribution at one integrator stage."""

    acceleration_m_s2: FloatArray
    charge_rate_number_s: FloatArray
    charge_rate_derivative_s_inv: FloatArray
    applicable: BoolArray
    linear_drag_rate_s_inv: FloatArray
    target_velocity_m_s: FloatArray
    additive_acceleration_m_s2: FloatArray


@dataclass(slots=True)
class PhysicsRuntimeWorkspace:
    """Reusable output columns for one physics stage slab."""

    acceleration_m_s2: FloatArray
    charge_rate_number_s: FloatArray
    charge_rate_derivative_s_inv: FloatArray
    applicable: BoolArray
    linear_drag_rate_s_inv: FloatArray
    target_velocity_m_s: FloatArray
    additive_acceleration_m_s2: FloatArray
    error_code: UInt8Array
    sampled_primitive_values: FloatArray
    incoming_status: UInt8Array

    @classmethod
    def allocate(cls, capacity: int, state_dimension: int = 2) -> PhysicsRuntimeWorkspace:
        """Allocate the exact output columns for a bounded slab."""

        if capacity < 0:
            raise ValueError("physics workspace capacity must be nonnegative")
        if state_dimension not in (2, 3):
            raise ValueError("physics workspace state dimension must be two or three")
        return cls(
            np.empty((capacity, state_dimension), dtype=np.float64),
            np.empty(capacity, dtype=np.float64),
            np.empty(capacity, dtype=np.float64),
            np.empty(capacity, dtype=np.bool_),
            np.empty(capacity, dtype=np.float64),
            np.empty((capacity, state_dimension), dtype=np.float64),
            np.empty((capacity, state_dimension), dtype=np.float64),
            np.empty(capacity, dtype=np.uint8),
            np.empty((capacity, 0), dtype=np.float64),
            np.empty(capacity, dtype=np.uint8),
        )

    def primitive_values(self, count: int, components: int) -> FloatArray:
        """Reuse a bounded primitive matrix for callers at the Python boundary."""

        if self.sampled_primitive_values.shape[1] != components:
            self.sampled_primitive_values = np.empty((self.capacity, components), dtype=np.float64)
        return self.sampled_primitive_values[:count]

    def numeric_outputs(self, count: int) -> PhysicsNumericOutputs:
        """Pass filled-prefix views directly to the native owner."""

        value = self.evaluation(count)
        return PhysicsNumericOutputs(
            value.acceleration_m_s2,
            value.charge_rate_number_s,
            value.charge_rate_derivative_s_inv,
            value.applicable,
            value.linear_drag_rate_s_inv,
            value.target_velocity_m_s,
            value.additive_acceleration_m_s2,
        )

    @property
    def capacity(self) -> int:
        """Return the number of particle rows owned by the workspace."""

        return int(self.charge_rate_number_s.size)

    def evaluation(self, count: int) -> PhysicsRuntimeEvaluation:
        """Expose only the filled prefix without copying numerical payload."""

        if count < 0 or count > self.capacity:
            raise ValueError("physics workspace does not cover the requested rows")
        return PhysicsRuntimeEvaluation(
            self.acceleration_m_s2[:count],
            self.charge_rate_number_s[:count],
            self.charge_rate_derivative_s_inv[:count],
            self.applicable[:count],
            self.linear_drag_rate_s_inv[:count],
            self.target_velocity_m_s[:count],
            self.additive_acceleration_m_s2[:count],
        )


@dataclass(frozen=True, slots=True)
class LinearRelaxationAbsBounds:
    """Particle-row bounds needed to enclose an exponential proposal."""

    rate_upper_s_inv: FloatArray
    target_velocity_abs_upper_m_s: FloatArray


@dataclass(frozen=True, slots=True)
class _EpsteinBounds:
    rate_upper_s_inv: FloatArray
    target_velocity_abs_upper_m_s: FloatArray
    temperature_lower_K: float
    mean_free_path_lower_m: float
    velocity_lipschitz_upper_s_inv: float


@dataclass(frozen=True, slots=True)
class _StokesCunninghamBounds:
    rate_upper_s_inv: FloatArray
    target_velocity_abs_upper_m_s: FloatArray
    density_upper_kg_m3: float
    dynamic_viscosity_lower_Pa_s: float
    mean_free_path_lower_m: float
    mean_free_path_upper_m: float


@dataclass(frozen=True, slots=True)
class _PrescribedDragBounds:
    rate_upper_s_inv: FloatArray
    target_velocity_abs_upper_m_s: FloatArray


type _DragBounds = _EpsteinBounds | _StokesCunninghamBounds | _PrescribedDragBounds


@dataclass(frozen=True, slots=True)
class _OmlRuntimeBounds:
    model: OmlChargeBounds
    positive_ion_velocity_abs_upper_m_s: FloatArray
    positive_ion_temperature_lower_K: float


@dataclass(frozen=True, slots=True)
class _AggregateChargeRuntimeBounds:
    model: AggregateChargeBounds
    positive_ion_velocity_abs_upper_m_s: FloatArray
    negative_ion_velocity_abs_upper_m_s: FloatArray


@dataclass(frozen=True, slots=True)
class _PrescribedChargeRuntimeBounds:
    model: PrescribedChargeBounds


type _ChargeRuntimeBounds = (
    _OmlRuntimeBounds | _AggregateChargeRuntimeBounds | _PrescribedChargeRuntimeBounds
)


_NO_CHARGE_STAGE_INPUTS = _ChargeStageBindings(
    CHARGE_FIXED,
    -1,
    -1,
    -1,
    -1,
    -1,
    1.0,
    OML_MAX_ION_DRIFT_RATIO,
    -1,
    -1,
    -1,
    -1,
    -1,
    -1,
    -1,
    -1,
    1.0,
    -math.inf,
    math.inf,
)


@dataclass(frozen=True, slots=True)
class _BarnesIonDragBounds:
    static_applicable: BoolArray
    positive_ion_velocity_abs_upper_m_s: FloatArray
    positive_ion_temperature_lower_K: float


@dataclass(frozen=True, slots=True)
class _RelativeFlowScreenedIonDragBounds:
    positive_ion_velocity_abs_upper_m_s: FloatArray


type _IonDragRuntimeBounds = _BarnesIonDragBounds | _RelativeFlowScreenedIonDragBounds


@dataclass(frozen=True, slots=True)
class _WaldmannGallisBounds:
    static_applicable: BoolArray
    gas_velocity_abs_upper_m_s: FloatArray
    gas_temperature_lower_K: float


@dataclass(frozen=True, slots=True)
class _TalbotBounds:
    static_applicable: BoolArray


type _ThermophoresisRuntimeBounds = _WaldmannGallisBounds | _TalbotBounds


@dataclass(frozen=True, slots=True)
class _RarefiedVorticityLiftBounds:
    """Prepared high-Kn certificate and cross-velocity acceleration bound."""

    coupling_rate_abs_upper_s_inv: FloatArray
    gas_velocity_abs_upper_m_s: FloatArray
    static_applicable: BoolArray


@dataclass(frozen=True, slots=True)
class _SaffmanLiftBounds:
    """Prepared coupling and continuum/creeping applicability bounds."""

    coupling_rate_abs_upper_s_inv: FloatArray
    gas_velocity_abs_upper_m_s: FloatArray
    shear_reynolds_lower: FloatArray
    shear_reynolds_upper: FloatArray
    static_applicable: BoolArray
    gas_density_upper_kg_m3: float
    gas_dynamic_viscosity_lower_Pa_s: float


@dataclass(frozen=True, slots=True)
class _PrescribedLiftBounds:
    coupling_rate_abs_upper_s_inv: FloatArray
    gas_velocity_abs_upper_m_s: FloatArray
    static_applicable: BoolArray


type _LiftRuntimeBounds = _RarefiedVorticityLiftBounds | _SaffmanLiftBounds | _PrescribedLiftBounds


_NO_THERMOPHORESIS_STAGE_INPUTS = _ThermophoresisStageBindings(
    THERMOPHORESIS_NONE, -1, -1, -1, -1, 1.0, 1.0, -1, -1, -1, -1, 1.0, 1.0, 1.0, 1.0
)


_NO_LIFT_STAGE_INPUTS = _LiftStageBindings(LIFT_NONE, -1, -1, -1, -1, -1, 1.0)


_NO_ION_DRAG_STAGE_INPUTS = _IonDragStageBindings(
    ION_DRAG_NONE, -1, -1, -1, -1, -1, -1, 1.0, 1.0, -1, -1, -1, -1, -1, 1.0
)


class AccelerationBoundContext(NamedTuple):
    """Borrow prepared arrays; native enclosure passes never gather resident rows."""

    external_abs_upper_m_s2: FloatArray
    local_base_abs_upper_m_s2: FloatArray
    local_available: bool
    drag_rate_upper_s_inv: FloatArray
    drag_target_abs_upper_m_s: FloatArray
    lift_rate_upper_s_inv: FloatArray
    lift_target_abs_upper_m_s: FloatArray


class _DragApplicabilityContext(NamedTuple):
    code: int
    flow_abs_upper_m_s: FloatArray
    speed_limit_m_s: float
    mean_free_path_lower_m: float
    mean_free_path_upper_m: float
    density_upper_kg_m3: float
    viscosity_lower_Pa_s: float


class _ChargeApplicabilityContext(NamedTuple):
    code: int
    positive_flow_abs_upper_m_s: FloatArray
    negative_flow_abs_upper_m_s: FloatArray
    thermal_speed_lower_m_s: float
    debye_length_lower_m: float
    maximum_drift_or_speed: float
    charge_number_lower: float
    charge_number_upper: float


class _ThermophoresisApplicabilityContext(NamedTuple):
    code: int
    static_applicable: BoolArray
    flow_abs_upper_m_s: FloatArray
    thermal_speed_lower_m_s: float
    maximum_speed_ratio: float


class _IonDragApplicabilityContext(NamedTuple):
    code: int
    static_applicable: BoolArray
    flow_abs_upper_m_s: FloatArray
    thermal_speed_lower_m_s: float
    maximum_drift_or_speed: float


class _LiftApplicabilityContext(NamedTuple):
    code: int
    static_applicable: BoolArray
    flow_abs_upper_m_s: FloatArray
    density_upper_kg_m3: float
    viscosity_lower_Pa_s: float
    shear_reynolds_lower: FloatArray
    shear_reynolds_upper: FloatArray


class ContinuousApplicabilityContext(NamedTuple):
    """Closed prepared bounds, sharing their resident arrays without copies."""

    drag_diameter_m: FloatArray
    electrostatic_radius_m: FloatArray
    drag: _DragApplicabilityContext
    charge: _ChargeApplicabilityContext
    thermophoresis: _ThermophoresisApplicabilityContext
    ion_drag: _IonDragApplicabilityContext
    lift: _LiftApplicabilityContext
    reject_negative_velocity: bool


@dataclass(frozen=True, slots=True)
class PreparedPhysicsCertificates:
    """One prepared result joins stage identity to bounds and path-proof inputs.

    Local/constant None means no such certificate is available. An absent
    family guard is distinct from a zero force; some reference models need no
    extra applicability gate. Directed rounding stays with each proof owner.
    """

    charge_bounds: _ChargeRuntimeBounds | None
    drag_bounds: _DragBounds | None
    thermophoresis_bounds: _ThermophoresisRuntimeBounds | None
    ion_drag_bounds: _IonDragRuntimeBounds | None
    lift_bounds: _LiftRuntimeBounds | None
    external_acceleration_abs_upper_m_s2: FloatArray
    localizable_external_base_abs_upper_m_s2: FloatArray | None
    constant_acceleration_m_s2: FloatArray | None
    local_applicability_offsets: frozenset[int]
    local_additive_offsets: frozenset[int]
    globally_bounded_force_categories: frozenset[str]


@dataclass(frozen=True, slots=True)
class PhysicsRuntime:
    """Evaluate one resolved plan without locating fields or changing state."""

    primitive_packing: tuple[tuple[str, int, int], ...]
    mass_kg: FloatArray
    drag_diameter_m: FloatArray
    electrostatic_radius_m: FloatArray
    displaced_volume_m3: FloatArray
    certificates: PreparedPhysicsCertificates
    native_context: PhysicsNumericContext
    native_applicability_context: ContinuousApplicabilityContext
    native_acceleration_bound_context: AccelerationBoundContext
    state_dimension: int
    stage_primitive_packing: tuple[tuple[str, int, int], ...]
    primitive_stage_bindings: Int64Array

    @property
    def charge_bounds(self) -> _ChargeRuntimeBounds | None:
        return self.certificates.charge_bounds

    @property
    def drag_bounds(self) -> _DragBounds | None:
        return self.certificates.drag_bounds

    @property
    def thermophoresis_bounds(self) -> _ThermophoresisRuntimeBounds | None:
        return self.certificates.thermophoresis_bounds

    @property
    def ion_drag_bounds(self) -> _IonDragRuntimeBounds | None:
        return self.certificates.ion_drag_bounds

    @property
    def lift_bounds(self) -> _LiftRuntimeBounds | None:
        return self.certificates.lift_bounds

    @property
    def external_acceleration_abs_upper_m_s2(self) -> FloatArray:
        return self.certificates.external_acceleration_abs_upper_m_s2

    @property
    def localizable_external_base_abs_upper_m_s2(self) -> FloatArray | None:
        return self.certificates.localizable_external_base_abs_upper_m_s2

    @property
    def constant_acceleration_m_s2(self) -> FloatArray | None:
        return self.certificates.constant_acceleration_m_s2

    def brownian_thermal_velocity_variance(
        self,
        particle_index: Int64Array,
        sampled_values: Mapping[str, FloatArray],
    ) -> FloatArray:
        """Return the selected noise model's scalar joint-OU velocity variance."""

        result, status = self.brownian_thermal_velocity_variance_batch(
            particle_index,
            sampled_values,
        )
        if bool((status != NUMERICAL_STATUS_OK).any()):
            raise PhysicsEvaluationError(
                "Brownian thermal velocity variance must be finite and positive"
            )
        return result

    def brownian_thermal_velocity_variance_batch(
        self,
        particle_index: Int64Array,
        sampled_values: Mapping[str, FloatArray],
    ) -> tuple[FloatArray, UInt8Array]:
        """Return the selected variance and particle-local numerical status.

        Shape/schema errors remain run-fatal.  A sampled value or arithmetic
        result that is invalid for only one row is represented by the shared
        numerical-status vocabulary so a valid neighbour can continue.
        """

        noise = self.native_context.noise
        if noise.code == NOISE_NONE:
            raise PhysicsEvaluationError(
                "Brownian thermal variance requires resolved inertial Langevin noise"
            )
        indices = np.asarray(particle_index, dtype=np.int64)
        if indices.ndim != 1:
            raise PhysicsEvaluationError("physics particle indices must have shape [N]")
        if bool((indices < 0).any() or (indices >= self.mass_kg.size).any()):
            raise PhysicsEvaluationError("physics particle indices are outside resident state")
        count = int(indices.size)
        status = np.full(count, NUMERICAL_STATUS_OK, dtype=np.uint8)
        result = np.empty(count, dtype=np.float64)
        if noise.code == NOISE_PRESCRIBED_FORCE:
            diffusion = self._sampled_scalar(sampled_values, noise.diffusion_N2_s, count)
            friction = self._sampled_scalar(sampled_values, noise.friction_kg_s, count)
            prescribed_force_variance_into(
                self.mass_kg, indices, friction, diffusion, result, status
            )
            return result, status
        if noise.code != NOISE_FDT:
            raise PhysicsEvaluationError("unresolved Brownian variance family")
        temperature = self._sampled_scalar(sampled_values, noise.temperature_K, count)
        brownian_thermal_variance_into(self.mass_kg, indices, temperature, result, status)
        return result, status

    def _sampled_scalar(
        self, sampled_values: Mapping[str, FloatArray], offset: int, count: int
    ) -> FloatArray:
        for name, start, width in self.stage_primitive_packing:
            if start == offset and width == 1:
                value = sampled_values.get(name)
                if value is None or value.shape != (count, 1):
                    raise PhysicsEvaluationError(f"sampled field {name!r} has an invalid shape")
                return value[:, 0]
        raise PhysicsEvaluationError("noise scalar binding was not resolved")

    def evaluate(
        self,
        particle_index: Int64Array,
        velocity_m_s: FloatArray,
        charge_number: FloatArray,
        sampled_values: Mapping[str, FloatArray],
        workspace: PhysicsRuntimeWorkspace | None = None,
        *,
        position_m: FloatArray | None = None,
    ) -> PhysicsRuntimeEvaluation:
        """Combine charge, drag, optional lift, and the remaining additive forces."""

        evaluation, numerical_status = self.evaluate_batch(
            particle_index,
            velocity_m_s,
            charge_number,
            sampled_values,
            workspace=workspace,
            position_m=position_m,
        )
        if bool(np.any(numerical_status != NUMERICAL_STATUS_OK)):
            raise PhysicsEvaluationError("combined physics acceleration is not finite")
        return evaluation

    def evaluate_batch(
        self,
        particle_index: Int64Array,
        velocity_m_s: FloatArray,
        charge_number: FloatArray,
        sampled_values: Mapping[str, FloatArray],
        numerical_status: UInt8Array | None = None,
        workspace: PhysicsRuntimeWorkspace | None = None,
        *,
        position_m: FloatArray | None = None,
    ) -> tuple[PhysicsRuntimeEvaluation, UInt8Array]:
        """Pack the Python boundary once and enter the one prepared native physics pass."""

        indices = np.asarray(particle_index, dtype=np.int64)
        velocity = np.asarray(velocity_m_s, dtype=np.float64)
        charge = np.asarray(charge_number, dtype=np.float64)
        count = int(indices.size)
        if (
            indices.ndim != 1
            or velocity.shape != (count, self.state_dimension)
            or charge.shape != (count,)
        ):
            raise PhysicsEvaluationError("physics stage state has an invalid shape")
        if bool((indices < 0).any() or (indices >= self.mass_kg.size).any()):
            raise PhysicsEvaluationError("physics particle indices are outside resident state")
        stage_workspace = (
            PhysicsRuntimeWorkspace.allocate(count, self.state_dimension)
            if workspace is None
            else workspace
        )
        evaluation = stage_workspace.evaluation(count)
        values = stage_workspace.primitive_values(
            count, self.native_context.bindings.primitive_rules.size
        )
        input_values = (
            np.empty((count, sum(width for _, _, width in self.primitive_packing)))
            if self.state_dimension == 3
            else values
        )
        for name, offset, width in self.primitive_packing:
            value = sampled_values.get(name)
            if value is None or value.shape != (count, width):
                raise PhysicsEvaluationError(f"sampled field {name!r} has an invalid shape")
            input_values[:, offset : offset + width] = value
        if self.state_dimension == 3:
            if position_m is None or position_m.shape != (count, 3):
                raise PhysicsEvaluationError("XYZ physics requires the actual XYZ stage positions")
            rz_primitive_pack_to_xyz_into(
                input_values, position_m, self.primitive_stage_bindings, values
            )
        error_code = stage_workspace.error_code[:count]
        error_code[:] = _initial_numerical_status(numerical_status, count)
        evaluate_prepared_physics_into(
            self.native_context,
            indices,
            velocity,
            charge,
            values,
            stage_workspace.numeric_outputs(count),
            error_code,
            stage_workspace.incoming_status[:count],
        )
        return evaluation, error_code

    def linear_relaxation_abs_bounds(
        self,
        particle_index: Int64Array,
    ) -> LinearRelaxationAbsBounds:
        """Return prepared coefficient bounds for selected resident rows."""

        indices = np.asarray(particle_index, dtype=np.int64)
        if indices.ndim != 1 or bool((indices < 0).any() or (indices >= self.mass_kg.size).any()):
            raise PhysicsEvaluationError("physics particle indices are outside resident state")
        count = int(indices.size)
        rate_upper = np.empty(count, dtype=np.float64)
        target_abs_upper = np.empty((count, self.state_dimension), dtype=np.float64)
        linear_relaxation_abs_bounds_into(
            self.native_acceleration_bound_context, indices, rate_upper, target_abs_upper
        )
        return LinearRelaxationAbsBounds(rate_upper, target_abs_upper)

    def additive_acceleration_abs_upper(
        self,
        particle_index: Int64Array,
        velocity_abs_upper_m_s: FloatArray,
    ) -> FloatArray:
        """Bound all non-drag acceleration over a component velocity box."""

        result, numerical_status = self.additive_acceleration_abs_upper_batch(
            particle_index,
            velocity_abs_upper_m_s,
        )
        if bool(np.any(numerical_status != NUMERICAL_STATUS_OK)):
            raise PhysicsEvaluationError("additive acceleration bound is not finite")
        return result

    def additive_acceleration_abs_upper_batch(
        self,
        particle_index: Int64Array,
        velocity_abs_upper_m_s: FloatArray,
        numerical_status: UInt8Array | None = None,
    ) -> tuple[FloatArray, UInt8Array]:
        """Bound non-drag acceleration while preserving row-local failures."""

        indices = np.asarray(particle_index, dtype=np.int64)
        velocity = np.asarray(velocity_abs_upper_m_s, dtype=np.float64)
        count = int(indices.size)
        if indices.ndim != 1 or velocity.shape != (count, self.state_dimension):
            raise PhysicsEvaluationError("additive acceleration bound state has an invalid shape")
        if bool((indices < 0).any() or (indices >= self.mass_kg.size).any()):
            raise PhysicsEvaluationError("physics particle indices are outside resident state")
        status = _initial_numerical_status(numerical_status, count)
        _validate_bound_velocity(self.native_acceleration_bound_context, velocity, False)
        result = np.empty((count, self.state_dimension), dtype=np.float64)
        acceleration_abs_upper_into(
            self.native_acceleration_bound_context, indices, velocity, result, status, False
        )
        return result, status

    def local_additive_acceleration_abs_upper_batch(
        self,
        particle_index: Int64Array,
        velocity_lower_m_s: FloatArray,
        velocity_upper_m_s: FloatArray,
        charge_lower_number: FloatArray,
        charge_upper_number: FloatArray,
        primitive_ranges: Mapping[str, LocalPrimitiveRange],
    ) -> tuple[FloatArray, BoolArray, UInt8Array]:
        """Bound midpoint additive acceleration over one local state box.

        The compact local path is available only when every charge-dependent
        force has a local interval implementation.  Other additive terms keep
        their prepared run-global bound, so this method never weakens an
        existing certificate.
        """

        indices = np.asarray(particle_index, dtype=np.int64)
        velocity_lower = np.asarray(velocity_lower_m_s, dtype=np.float64)
        velocity_upper = np.asarray(velocity_upper_m_s, dtype=np.float64)
        charge_lower = np.asarray(charge_lower_number, dtype=np.float64)
        charge_upper = np.asarray(charge_upper_number, dtype=np.float64)
        count = int(indices.size)
        if (
            indices.ndim != 1
            or velocity_lower.shape != (count, self.state_dimension)
            or velocity_upper.shape != (count, self.state_dimension)
            or charge_lower.shape != (count,)
            or charge_upper.shape != (count,)
        ):
            raise PhysicsEvaluationError("local additive-acceleration state has an invalid shape")
        if bool((indices < 0).any() or (indices >= self.mass_kg.size).any()):
            raise PhysicsEvaluationError(
                "local additive-acceleration particle indices are outside resident state"
            )
        if self.localizable_external_base_abs_upper_m_s2 is None:
            raise PhysicsEvaluationError(
                "selected charge-dependent forces have no local acceleration certificate"
            )
        lower, upper = _pack_local_ranges(self, primitive_ranges, count, True)
        result = np.empty((count, self.state_dimension), dtype=np.float64)
        applicable = np.empty(count, dtype=np.bool_)
        status = np.empty(count, dtype=np.uint8)
        local_additive_acceleration_abs_upper_into(
            self.native_context,
            self.native_acceleration_bound_context,
            indices,
            velocity_lower,
            velocity_upper,
            charge_lower,
            charge_upper,
            lower,
            upper,
            np.ones(count, dtype=np.bool_),
            result,
            applicable,
            status,
        )
        return result, applicable, status

    def acceleration_abs_upper(
        self,
        particle_index: Int64Array,
        velocity_abs_upper_m_s: FloatArray,
    ) -> FloatArray:
        """Bound every configured acceleration component for an RK stage box."""

        result, numerical_status = self.acceleration_abs_upper_batch(
            particle_index,
            velocity_abs_upper_m_s,
        )
        if bool(np.any(numerical_status != NUMERICAL_STATUS_OK)):
            raise PhysicsEvaluationError("combined acceleration bound is not finite")
        return result

    def acceleration_abs_upper_batch(
        self,
        particle_index: Int64Array,
        velocity_abs_upper_m_s: FloatArray,
        numerical_status: UInt8Array | None = None,
    ) -> tuple[FloatArray, UInt8Array]:
        """Bound acceleration while preserving row-local numerical failures."""

        indices = np.asarray(particle_index, dtype=np.int64)
        velocity = np.asarray(velocity_abs_upper_m_s, dtype=np.float64)
        count = int(indices.size)
        if indices.ndim != 1 or velocity.shape != (count, self.state_dimension):
            raise PhysicsEvaluationError("acceleration bound state has an invalid shape")
        if bool((indices < 0).any() or (indices >= self.mass_kg.size).any()):
            raise PhysicsEvaluationError("physics particle indices are outside resident state")
        _validate_bound_velocity(self.native_acceleration_bound_context, velocity, True)
        result = np.empty((count, self.state_dimension), dtype=np.float64)
        status = _initial_numerical_status(numerical_status, count)
        acceleration_abs_upper_into(
            self.native_acceleration_bound_context, indices, velocity, result, status, True
        )
        return result, status

    def continuous_applicability(
        self,
        particle_index: Int64Array,
        velocity_abs_upper_m_s: FloatArray,
    ) -> BoolArray:
        """Certify every velocity-dependent model over one path enclosure."""

        applicable, status = self.continuous_applicability_batch(
            particle_index,
            velocity_abs_upper_m_s,
        )
        if bool(np.any(status != CONTINUOUS_APPLICABILITY_OK)):
            raise PhysicsEvaluationError("continuous applicability bound is not finite")
        return applicable

    def continuous_applicability_batch(
        self,
        particle_index: Int64Array,
        velocity_abs_upper_m_s: FloatArray,
    ) -> tuple[BoolArray, UInt8Array]:
        """Return applicability and row-local numerical status without retrying rows."""

        indices = np.asarray(particle_index, dtype=np.int64)
        velocity = np.asarray(velocity_abs_upper_m_s, dtype=np.float64)
        count = int(indices.size)
        if indices.ndim != 1 or velocity.shape != (count, self.state_dimension):
            raise PhysicsEvaluationError("continuous applicability state has an invalid shape")
        if bool((indices < 0).any() or (indices >= self.mass_kg.size).any()):
            raise PhysicsEvaluationError(
                "continuous applicability particle indices are outside resident state"
            )

        applicable = np.empty(count, dtype=np.bool_)
        status = np.empty(count, dtype=np.uint8)
        evaluate_continuous_applicability_into(
            self.native_applicability_context,
            indices,
            velocity,
            applicable,
            status,
        )
        return applicable, status

    def charge_interval_inside_prepared_invariant(
        self,
        charge_lower_number: FloatArray,
        charge_upper_number: FloatArray,
    ) -> tuple[BoolArray, UInt8Array]:
        """Certify a dense charge interval against the prepared model domain."""

        lower = np.asarray(charge_lower_number, dtype=np.float64)
        upper = np.asarray(charge_upper_number, dtype=np.float64)
        if lower.ndim != 1 or upper.shape != lower.shape:
            raise PhysicsEvaluationError("charge interval must have matching shape [N]")
        status = np.full(lower.size, CONTINUOUS_APPLICABILITY_OK, dtype=np.uint8)
        certified = np.ones(lower.size, dtype=np.bool_)
        charge_interval_inside_prepared_invariant_into(
            self.native_applicability_context,
            lower,
            upper,
            certified,
            status,
        )
        return certified, status

    def prepared_charge_invariant_interval(
        self,
        reference_charge_number: FloatArray,
    ) -> tuple[FloatArray, FloatArray]:
        """Return the conservative charge range valid for every shortened path.

        Continuous-charge preparation proves one forward-invariant interval
        over all admitted primitives.  A case without continuous charging
        retains its reference charge exactly.
        """

        reference = np.asarray(reference_charge_number, dtype=np.float64)
        if reference.ndim != 1 or not bool(np.isfinite(reference).all()):
            raise PhysicsEvaluationError("reference charge must be one finite column")
        return _ion_drag_charge_interval(reference, self.charge_bounds)

    def local_continuous_applicability_batch(
        self,
        particle_index: Int64Array,
        velocity_lower_m_s: FloatArray,
        velocity_upper_m_s: FloatArray,
        charge_lower_number: FloatArray,
        charge_upper_number: FloatArray,
        primitive_ranges: Mapping[str, LocalPrimitiveRange],
    ) -> tuple[BoolArray, UInt8Array]:
        """Certify model applicability over one signed local path box.

        A false verdict means only that the supplied interval is not proven
        safe.  The engine owns subdivision and distinguishes that outcome from
        an actual invalid stage or dense-path sample.
        """

        indices = np.asarray(particle_index, dtype=np.int64)
        velocity_lower = np.asarray(velocity_lower_m_s, dtype=np.float64)
        velocity_upper = np.asarray(velocity_upper_m_s, dtype=np.float64)
        charge_lower = np.asarray(charge_lower_number, dtype=np.float64)
        charge_upper = np.asarray(charge_upper_number, dtype=np.float64)
        count = int(indices.size)
        if (
            indices.ndim != 1
            or velocity_lower.shape != (count, self.state_dimension)
            or velocity_upper.shape != (count, self.state_dimension)
            or charge_lower.shape != (count,)
            or charge_upper.shape != (count,)
        ):
            raise PhysicsEvaluationError("local applicability state has an invalid shape")
        if bool((indices < 0).any() or (indices >= self.mass_kg.size).any()):
            raise PhysicsEvaluationError(
                "local applicability particle indices are outside resident state"
            )
        lower, upper = _pack_local_ranges(self, primitive_ranges, count, False)
        certified = np.empty(count, dtype=np.bool_)
        status = np.empty(count, dtype=np.uint8)
        evaluate_local_continuous_applicability_into(
            self.native_context,
            indices,
            velocity_lower,
            velocity_upper,
            charge_lower,
            charge_upper,
            lower,
            upper,
            np.ones(count, dtype=np.bool_),
            certified,
            status,
        )
        return certified, status

    def maximum_dt_over_tau(self, dt_s: float) -> float:
        """Return the prepared explicit-RK stiffness measure."""

        if not math.isfinite(dt_s) or dt_s <= 0.0:
            raise PhysicsEvaluationError("dt_s must be positive and finite")
        if self.drag_bounds is None:
            return 0.0
        bounds = self.drag_bounds
        maximum_rate = float(np.max(bounds.rate_upper_s_inv))
        if isinstance(bounds, _EpsteinBounds):
            maximum_rate = bounds.velocity_lipschitz_upper_s_inv
        result = dt_s * maximum_rate
        if not math.isfinite(result):
            raise PhysicsEvaluationError("linear-drag dt/tau bound is not finite")
        return result

    def maximum_dt_charge_lipschitz(self, dt_s: float) -> float:
        """Return the run-wide explicit charge stiffness certificate ``dt*L_Z``."""

        if not math.isfinite(dt_s) or dt_s <= 0.0:
            raise PhysicsEvaluationError("dt_s must be positive and finite")
        if self.charge_bounds is None:
            return 0.0
        result = dt_s * self.charge_bounds.model.charge_rate_derivative_abs_upper_s_inv
        if not math.isfinite(result):
            raise PhysicsEvaluationError("continuous-charge dt*L_Z bound is not finite")
        return result

    @property
    def maximum_charge_rate_abs_number_s(self) -> float:
        """Return the prepared run-wide ``abs(dZ/dt)`` upper bound."""

        if self.charge_bounds is None:
            return 0.0
        return self.charge_bounds.model.charge_rate_abs_upper_number_s

    @property
    def bound_array_nbytes(self) -> int:
        """Bytes owned by prepared runtime bounds for engine memory accounting."""

        total = int(self.external_acceleration_abs_upper_m_s2.nbytes)
        if self.localizable_external_base_abs_upper_m_s2 is not None:
            total += int(self.localizable_external_base_abs_upper_m_s2.nbytes)
        if self.drag_bounds is not None:
            total += int(self.drag_bounds.rate_upper_s_inv.nbytes)
            total += int(self.drag_bounds.target_velocity_abs_upper_m_s.nbytes)
        if self.charge_bounds is not None and not isinstance(
            self.charge_bounds, _PrescribedChargeRuntimeBounds
        ):
            total += int(self.charge_bounds.positive_ion_velocity_abs_upper_m_s.nbytes)
            if isinstance(self.charge_bounds, _AggregateChargeRuntimeBounds):
                total += int(self.charge_bounds.negative_ion_velocity_abs_upper_m_s.nbytes)
            total += 9 * np.dtype(np.float64).itemsize
        if isinstance(self.charge_bounds, _PrescribedChargeRuntimeBounds):
            total += 4 * np.dtype(np.float64).itemsize
        if self.thermophoresis_bounds is not None:
            total += int(self.thermophoresis_bounds.static_applicable.nbytes)
            if isinstance(self.thermophoresis_bounds, _WaldmannGallisBounds):
                total += int(self.thermophoresis_bounds.gas_velocity_abs_upper_m_s.nbytes)
                total += np.dtype(np.float64).itemsize
        if self.ion_drag_bounds is not None:
            total += int(self.ion_drag_bounds.positive_ion_velocity_abs_upper_m_s.nbytes)
            if isinstance(self.ion_drag_bounds, _BarnesIonDragBounds):
                total += int(self.ion_drag_bounds.static_applicable.nbytes)
                total += np.dtype(np.float64).itemsize
        if self.lift_bounds is not None:
            total += int(self.lift_bounds.coupling_rate_abs_upper_s_inv.nbytes)
            total += int(self.lift_bounds.gas_velocity_abs_upper_m_s.nbytes)
            total += int(self.lift_bounds.static_applicable.nbytes)
            if isinstance(self.lift_bounds, _SaffmanLiftBounds):
                total += int(self.lift_bounds.shear_reynolds_lower.nbytes)
                total += int(self.lift_bounds.shear_reynolds_upper.nbytes)
        if self.constant_acceleration_m_s2 is not None:
            total += int(self.constant_acceleration_m_s2.nbytes)
        return (
            total
            + int(self.native_context.bindings.primitive_rules.nbytes)
            + int(self.primitive_stage_bindings.nbytes)
        )


def _validate_bound_velocity(
    context: AccelerationBoundContext, velocity: FloatArray, include_drag: bool
) -> None:
    """Reject malformed finite negative magnitude bounds at the host boundary."""

    if context.lift_rate_upper_s_inv.size or (include_drag and context.drag_rate_upper_s_inv.size):
        if _has_finite_negative_velocity(velocity):
            raise PhysicsEvaluationError("velocity_abs_upper_m_s must be nonnegative")


@njit(cache=True, fastmath=False, error_model="numpy")
def linear_relaxation_abs_bounds_into(
    context: AccelerationBoundContext,
    indices: Int64Array,
    rate_upper: FloatArray,
    target_upper: FloatArray,
) -> None:
    """Copy prepared coefficients into caller-owned filled-prefix columns."""

    for row in range(indices.size):
        rate_upper[row] = 0.0
        for component in range(target_upper.shape[1]):
            target_upper[row, component] = 0.0
        if context.drag_rate_upper_s_inv.size:
            rate_upper[row] = context.drag_rate_upper_s_inv[indices[row]]
            for component in range(target_upper.shape[1]):
                target_upper[row, component] = context.drag_target_abs_upper_m_s[component]


@njit(cache=True, fastmath=False, error_model="numpy")
def acceleration_abs_upper_into(
    context: AccelerationBoundContext,
    indices: Int64Array,
    velocity: FloatArray,
    result: FloatArray,
    status: UInt8Array,
    include_drag: bool,
) -> None:
    """Compose the same additive-then-drag bounds without transient arrays."""

    for row in range(indices.size):
        particle = indices[row]
        if result.shape[1] == 3:
            _xyz_acceleration_bound_row(
                context, particle, velocity, row, result, status, include_drag
            )
            continue
        value_x = context.external_abs_upper_m_s2[particle, 0]
        value_y = context.external_abs_upper_m_s2[particle, 1]
        if context.lift_rate_upper_s_inv.size:
            lift_x, lift_y, status[row] = velocity_acceleration_abs_upper_row(
                context.lift_rate_upper_s_inv[particle],
                context.lift_target_abs_upper_m_s[0],
                context.lift_target_abs_upper_m_s[1],
                velocity[row, 0],
                velocity[row, 1],
                True,
                status[row],
            )
            value_x = np.nextafter(value_x + lift_x, np.inf)
            value_y = np.nextafter(value_y + lift_y, np.inf)
        value_x, value_y, status[row] = _finish_acceleration_bound_row(
            value_x, value_y, status[row]
        )
        if include_drag and context.drag_rate_upper_s_inv.size:
            drag_x, drag_y, status[row] = velocity_acceleration_abs_upper_row(
                context.drag_rate_upper_s_inv[particle],
                context.drag_target_abs_upper_m_s[0],
                context.drag_target_abs_upper_m_s[1],
                velocity[row, 0],
                velocity[row, 1],
                False,
                status[row],
            )
            value_x = np.nextafter(value_x + drag_x, np.inf)
            value_y = np.nextafter(value_y + drag_y, np.inf)
        result[row, 0], result[row, 1], status[row] = _finish_acceleration_bound_row(
            value_x, value_y, status[row]
        )


@njit(cache=True, fastmath=False, error_model="numpy")
def _xyz_acceleration_bound_row(
    context: AccelerationBoundContext,
    particle: int,
    velocity: FloatArray,
    row: int,
    result: FloatArray,
    status: UInt8Array,
    include_drag: bool,
) -> None:
    """Three-component envelope; a cross force is bounded by rate times slip norm."""
    lift_upper = 0.0
    if context.lift_rate_upper_s_inv.size:
        slip_norm = 0.0
        for component in range(3):
            slip_upper = np.nextafter(
                context.lift_target_abs_upper_m_s[component] + velocity[row, component], np.inf
            )
            slip_norm = np.nextafter(math.hypot(slip_norm, slip_upper), np.inf)
        lift_upper = _local_nonnegative_upper(context.lift_rate_upper_s_inv[particle] * slip_norm)
    for component in range(3):
        value = context.external_abs_upper_m_s2[particle, component]
        if context.lift_rate_upper_s_inv.size:
            value = np.nextafter(value + lift_upper, np.inf)
        if include_drag and context.drag_rate_upper_s_inv.size:
            slip = np.nextafter(
                context.drag_target_abs_upper_m_s[component] + velocity[row, component], np.inf
            )
            value = np.nextafter(
                value + _local_nonnegative_upper(context.drag_rate_upper_s_inv[particle] * slip),
                np.inf,
            )
        if not math.isfinite(value) or value < 0.0:
            status[row] = PHYSICS_NUMERICAL_FAILURE
        result[row, component] = 0.0 if status[row] != NUMERICAL_STATUS_OK else value


@njit(cache=True, fastmath=False, error_model="numpy")
def _finish_acceleration_bound_row(
    x: float, y: float, incoming_status: int | np.uint8
) -> tuple[float, float, int]:
    status = int(incoming_status)
    if status == NUMERICAL_STATUS_OK and not (
        math.isfinite(x) and math.isfinite(y) and x >= 0.0 and y >= 0.0
    ):
        status = int(PHYSICS_NUMERICAL_FAILURE)
    if status != NUMERICAL_STATUS_OK:
        x, y = 0.0, 0.0
    return x, y, status


def _charge_stage_bindings(
    plan: ChargePlan | None, bounds: _ChargeRuntimeBounds | None, sampled_values: Mapping[str, int]
) -> _ChargeStageBindings:
    """Bind the selected charge revision to one stage's sampled primitives."""
    if plan is None:
        if bounds is not None:
            raise PhysicsEvaluationError("continuous charge bounds do not match the resolved model")
        return _NO_CHARGE_STAGE_INPUTS
    if bounds is None:
        raise PhysicsEvaluationError("continuous charge bounds were not prepared")
    if isinstance(plan, PrescribedExponentialLinearChargePlan):
        return _NO_CHARGE_STAGE_INPUTS._replace(
            code=CHARGE_PRESCRIBED_EXPONENTIAL_LINEAR,
            charge_number_lower=bounds.model.charge_number_lower,
            charge_number_upper=bounds.model.charge_number_upper,
        )
    electron_density = _primitive_binding(sampled_values, plan.electron_number_density_field)
    ion_density = _primitive_binding(sampled_values, plan.positive_ion_number_density_field)
    ion_velocity = _primitive_binding(sampled_values, plan.positive_ion_velocity_field)
    charge_lower = bounds.model.charge_number_lower
    charge_upper = bounds.model.charge_number_upper
    if isinstance(plan, PlasmaContinuousChargePlan):
        charge_code, maximum_drift_ratio = _charge_kernel_selection(plan)
        electron_temperature = _primitive_binding(sampled_values, plan.electron_temperature_field)
        ion_temperature = _primitive_binding(sampled_values, plan.positive_ion_temperature_field)
        return _ChargeStageBindings(
            charge_code,
            electron_density,
            ion_density,
            electron_temperature,
            ion_temperature,
            ion_velocity,
            plan.positive_ion_mass_kg,
            maximum_drift_ratio,
            -1,
            -1,
            -1,
            -1,
            -1,
            -1,
            -1,
            -1,
            1.0,
            charge_lower,
            charge_upper,
        )
    charge_code, maximum_relative_speed = _charge_kernel_selection(plan)
    electron_voltage = _primitive_binding(sampled_values, plan.electron_thermal_voltage_field)
    ion_voltage = _primitive_binding(sampled_values, plan.positive_ion_thermal_voltage_field)
    ion_mass = _primitive_binding(sampled_values, plan.effective_positive_ion_mass_field)
    negative_density = -1
    negative_voltage = -1
    negative_velocity = -1
    negative_mass = -1
    if plan.has_negative_ion_current:
        negative_density = _primitive_binding(
            sampled_values, cast(str, plan.negative_ion_number_density_field)
        )
        negative_voltage = _primitive_binding(
            sampled_values, cast(str, plan.negative_ion_thermal_voltage_field)
        )
        negative_velocity = _primitive_binding(
            sampled_values, cast(str, plan.negative_ion_velocity_field)
        )
        negative_mass = _primitive_binding(
            sampled_values, cast(str, plan.effective_negative_ion_mass_field)
        )
    screening_length = _primitive_binding(sampled_values, plan.screening_length_field)
    return _ChargeStageBindings(
        charge_code,
        electron_density,
        ion_density,
        -1,
        -1,
        ion_velocity,
        1.0,
        OML_MAX_ION_DRIFT_RATIO,
        electron_voltage,
        ion_voltage,
        ion_mass,
        negative_density,
        negative_voltage,
        negative_velocity,
        negative_mass,
        screening_length,
        maximum_relative_speed,
        charge_lower,
        charge_upper,
    )


def _thermophoresis_stage_bindings(
    plan: ThermophoresisPlan | None, sampled_values: Mapping[str, int]
) -> _ThermophoresisStageBindings:
    """Bind the model's own roles; composition checks own shared-background equality."""
    if plan is None:
        return _NO_THERMOPHORESIS_STAGE_INPUTS
    if isinstance(plan, TalbotThermophoresisPlan):
        return _ThermophoresisStageBindings(
            THERMOPHORESIS_TALBOT,
            -1,
            _primitive_binding(sampled_values, plan.gas_temperature_field),
            -1,
            _primitive_binding(sampled_values, plan.gas_mean_free_path_field),
            1.0,
            1.0,
            _primitive_binding(sampled_values, plan.gas_temperature_gradient_field),
            _primitive_binding(sampled_values, plan.gas_density_field),
            _primitive_binding(sampled_values, plan.gas_dynamic_viscosity_field),
            _primitive_binding(sampled_values, plan.gas_thermal_conductivity_field),
            plan.particle_thermal_conductivity_W_m_K,
            plan.thermal_slip_coefficient,
            plan.momentum_exchange_coefficient,
            plan.thermal_exchange_coefficient,
        )
    return _ThermophoresisStageBindings(
        THERMOPHORESIS_WALDMANN_GALLIS,
        _primitive_binding(sampled_values, plan.gas_velocity_field),
        _primitive_binding(sampled_values, plan.gas_temperature_field),
        _primitive_binding(sampled_values, plan.gas_translational_heat_flux_field),
        _primitive_binding(sampled_values, plan.gas_mean_free_path_field),
        plan.gas_molecular_mass_kg,
        plan.maximum_speed_ratio,
        -1,
        -1,
        -1,
        -1,
        1.0,
        1.0,
        1.0,
        1.0,
    )


def _lift_stage_bindings(
    plan: LiftPlan | None, sampled_values: Mapping[str, int]
) -> _LiftStageBindings:
    """Bind lift's declared primitives independently of enabled neighbour models."""
    if plan is None:
        return _NO_LIFT_STAGE_INPUTS
    if isinstance(plan, PrescribedRotationalLiftPlan):
        return _NO_LIFT_STAGE_INPUTS._replace(
            code=LIFT_PRESCRIBED_ROTATIONAL,
            gas_velocity_m_s=_primitive_binding(sampled_values, plan.gas_velocity_field),
        )
    if isinstance(plan, SaffmanLiftPlan):
        code = LIFT_SAFFMAN_XY if plan.coordinate_system == "cartesian_xy" else LIFT_SAFFMAN_RZ
        viscosity = _primitive_binding(sampled_values, plan.gas_dynamic_viscosity_field)
        vorticity = _primitive_binding(sampled_values, plan.out_of_plane_gas_vorticity_field)
        coefficient = 1.0
    else:
        code = LIFT_RAREFIED_VORTICITY_RZ
        viscosity = -1
        vorticity = _primitive_binding(sampled_values, plan.azimuthal_gas_vorticity_field)
        coefficient = plan.lift_coefficient
    return _LiftStageBindings(
        code,
        _primitive_binding(sampled_values, plan.gas_velocity_field),
        _primitive_binding(sampled_values, plan.gas_density_field),
        _primitive_binding(sampled_values, plan.gas_mean_free_path_field),
        viscosity,
        vorticity,
        coefficient,
    )


def _dielectrophoresis_stage_bindings(
    plan: QuasistaticSphericalDielectrophoresisPlan | None, sampled_values: Mapping[str, int]
) -> tuple[bool, int, float, float]:
    """Bind the optional DEP field and its resolved material constants."""
    if plan is None:
        return (False, -1, 1.0, 0.0)
    gradient = _primitive_binding(sampled_values, plan.gradient_mean_e_squared_field)
    return (True, gradient, plan.medium_relative_permittivity, plan.real_clausius_mossotti_factor)


def _ion_drag_stage_bindings(
    plan: IonDragPlan | None, sampled_values: Mapping[str, int]
) -> _IonDragStageBindings:
    """Bind each ion model's roles directly from the shared primitive table."""
    if plan is None:
        return _NO_ION_DRAG_STAGE_INPUTS
    if isinstance(plan, PrescribedChargePolynomialIonDragPlan):
        return _NO_ION_DRAG_STAGE_INPUTS._replace(code=ION_DRAG_PRESCRIBED_POLYNOMIAL)
    if isinstance(plan, BarnesCollisionlessIonDragPlan):
        return _IonDragStageBindings(
            ION_DRAG_BARNES_COLLISIONLESS_EFFECTIVE_SPEED,
            _primitive_binding(sampled_values, plan.electron_number_density_field),
            _primitive_binding(sampled_values, plan.positive_ion_number_density_field),
            _primitive_binding(sampled_values, plan.electron_temperature_field),
            _primitive_binding(sampled_values, plan.positive_ion_temperature_field),
            _primitive_binding(sampled_values, plan.positive_ion_velocity_field),
            _primitive_binding(sampled_values, plan.ion_neutral_mean_free_path_field),
            plan.positive_ion_mass_kg,
            plan.maximum_ion_drift_ratio,
            -1,
            -1,
            -1,
            -1,
            -1,
            1.0,
        )
    is_relative = isinstance(plan, RelativeFlowScreenedIonDragPlan)
    return _IonDragStageBindings(
        ION_DRAG_RELATIVE_FLOW_SCREENED if is_relative else ION_DRAG_ELECTRIC_FIELD_DIRECTED_IMAGE,
        -1,
        _primitive_binding(sampled_values, plan.positive_ion_number_density_field),
        -1,
        -1,
        _primitive_binding(sampled_values, plan.positive_ion_velocity_field),
        _primitive_binding(sampled_values, plan.ion_neutral_mean_free_path_field)
        if is_relative
        else -1,
        1.0,
        1.0,
        _primitive_binding(sampled_values, plan.electron_thermal_voltage_field)
        if not is_relative
        else -1,
        _primitive_binding(sampled_values, plan.positive_ion_thermal_voltage_field),
        _primitive_binding(sampled_values, plan.effective_positive_ion_mass_field),
        _primitive_binding(sampled_values, plan.screening_length_field),
        _primitive_binding(sampled_values, plan.electric_field) if not is_relative else -1,
        plan.maximum_relative_ion_speed_m_s if is_relative else 1.0,
    )


def _charge_kernel_selection(
    plan: PlasmaContinuousChargePlan | AggregateRelativeDriftChargePlan,
) -> tuple[int, float]:
    """Resolve one catalog-validated charge revision for the compiled pass."""

    if isinstance(plan, AggregateRelativeDriftChargePlan):
        if plan.revision == "aggregate_relative_drift_regularized_two_current_v1":
            code = CHARGE_AGGREGATE_RELATIVE_DRIFT_REGULARIZED_TWO_CURRENT
        elif plan.revision == "aggregate_relative_drift_regularized_three_current_v1":
            code = CHARGE_AGGREGATE_RELATIVE_DRIFT_REGULARIZED_THREE_CURRENT
        else:
            raise PhysicsEvaluationError("aggregate charge revision was not resolved")
        return code, plan.maximum_relative_ion_speed_m_s
    if plan.revision == "oml_stationary_maxwellian_debye_huckel_v1":
        return CHARGE_OML_STATIONARY_MAXWELLIAN_DEBYE_HUCKEL, OML_MAX_ION_DRIFT_RATIO
    if plan.revision == "oml_shifted_maxwellian_single_ion_negative_debye_huckel_v1":
        if plan.maximum_ion_drift_ratio is None:
            raise PhysicsEvaluationError("shifted-Maxwellian OML drift bound was not resolved")
        return (
            CHARGE_OML_SHIFTED_MAXWELLIAN_SINGLE_ION_NEGATIVE_DEBYE_HUCKEL,
            plan.maximum_ion_drift_ratio,
        )
    raise PhysicsEvaluationError("continuous charge revision was not resolved")


def _certificate_offsets(
    plan: PhysicsPlan, offsets: Mapping[str, int], role: str
) -> frozenset[int]:
    """Resolve declared model roles once, alongside the corresponding stage table."""
    return frozenset(
        offsets[dict(model.field_names)[parameter]]
        for model in plan.selected_models
        for parameter in getattr(model.descriptor.certificates, role)
    )


def _pack_local_ranges(
    runtime: PhysicsRuntime,
    ranges: Mapping[str, LocalPrimitiveRange],
    count: int,
    additive: bool,
) -> tuple[FloatArray, FloatArray]:
    """Pack only selected certificate primitives at the validating Python boundary."""

    bindings = runtime.native_context.bindings
    required = (
        runtime.certificates.local_additive_offsets
        if additive
        else runtime.certificates.local_applicability_offsets
    )
    lower = np.zeros((count, bindings.primitive_rules.size), dtype=np.float64)
    upper = np.zeros_like(lower)
    input_lower = (
        np.zeros((count, sum(width for _, _, width in runtime.primitive_packing)))
        if runtime.state_dimension == 3
        else lower
    )
    input_upper = np.zeros_like(input_lower) if runtime.state_dimension == 3 else upper
    stage_offsets = {name: offset for name, offset, _ in runtime.stage_primitive_packing}
    for name, offset, width in runtime.primitive_packing:
        if stage_offsets[name] in required:
            value = ranges.get(name)
            if value is None:
                raise PhysicsEvaluationError(f"local primitive range {name!r} is missing")
            lo, hi = (
                np.asarray(value.lower, dtype=np.float64),
                np.asarray(value.upper, dtype=np.float64),
            )
            if lo.shape != (count, width) or hi.shape != (count, width):
                raise PhysicsEvaluationError(f"local primitive range {name!r} has an invalid shape")
            input_lower[:, offset : offset + width], input_upper[:, offset : offset + width] = (
                lo,
                hi,
            )
    if runtime.state_dimension == 3:
        rz_primitive_ranges_to_xyz_into(
            input_lower, input_upper, runtime.primitive_stage_bindings, lower, upper
        )
    return lower, upper


@njit(cache=True, fastmath=False, error_model="numpy")
def _local_positive_lower(value: float) -> float:
    return np.nextafter(value / _LOCAL_BOUND_ROUNDOFF_FACTOR, 0.0)


@njit(cache=True, fastmath=False, error_model="numpy")
def _local_nonnegative_upper(value: float) -> float:
    return np.nextafter(value * _LOCAL_BOUND_ROUNDOFF_FACTOR, np.inf)


@njit(cache=True, fastmath=False, error_model="numpy")
def _local_positive_scale_ratios_are_finite(
    scale: float, first_ratio: float, second_ratio: float
) -> bool:
    return (
        math.isfinite(scale)
        and scale > 0.0
        and math.isfinite(first_ratio)
        and math.isfinite(second_ratio)
    )


@njit(cache=True, fastmath=False, error_model="numpy")
def _local_scalar_range_row(
    lower: FloatArray,
    upper: FloatArray,
    row: int,
    offset: int,
    positive: bool,
) -> tuple[float, float]:
    """One schema check for the local primitive endpoints actually used."""

    lo, hi = lower[row, offset], upper[row, offset]
    if not (math.isfinite(lo) and math.isfinite(hi)):
        raise PhysicsEvaluationError("local primitive range is not finite")
    if lo > hi:
        raise PhysicsEvaluationError("local primitive range is reversed")
    if positive and lo <= 0.0:
        raise PhysicsEvaluationError("local primitive range must be positive")
    return lo, hi


@njit(cache=True, fastmath=False, error_model="numpy")
def _local_relative_speed_row(
    lower: FloatArray,
    upper: FloatArray,
    row: int,
    offset: int,
    velocity_lower: FloatArray,
    velocity_upper: FloatArray,
) -> tuple[float, bool]:
    component_x = _local_relative_component_row(
        lower, upper, row, offset, velocity_lower, velocity_upper, 0
    )
    component_y = _local_relative_component_row(
        lower, upper, row, offset, velocity_lower, velocity_upper, 1
    )
    speed = math.hypot(component_x, component_y)
    numerical = math.isfinite(component_x) and math.isfinite(component_y)
    if velocity_lower.shape[1] == 3:
        component_z = _local_relative_component_row(
            lower, upper, row, offset, velocity_lower, velocity_upper, 2
        )
        speed = np.nextafter(math.hypot(speed, component_z), np.inf)
        numerical = numerical and math.isfinite(component_z)
    speed = _local_nonnegative_upper(speed)
    return speed, numerical and math.isfinite(speed)


@njit(cache=True, fastmath=False, error_model="numpy")
def _local_relative_component_row(
    lower: FloatArray,
    upper: FloatArray,
    row: int,
    offset: int,
    velocity_lower: FloatArray,
    velocity_upper: FloatArray,
    component: int,
) -> float:
    target_lo, target_hi = _local_scalar_range_row(lower, upper, row, offset + component, False)
    return np.nextafter(
        max(
            abs(velocity_lower[row, component] - target_hi),
            abs(velocity_upper[row, component] - target_lo),
        ),
        np.inf,
    )


@njit(cache=True, fastmath=False, error_model="numpy")
def _local_drag_applicability_row(
    context: PhysicsNumericContext,
    particle: int,
    row: int,
    velocity_lower: FloatArray,
    velocity_upper: FloatArray,
    lower: FloatArray,
    upper: FloatArray,
) -> tuple[bool, bool]:
    proof = context.proofs.drag
    model = context.bindings
    if proof in (_PROOF_NONE, _PROOF_DRAG_PRESCRIBED):
        return True, True
    speed, numerical = _local_relative_speed_row(
        lower, upper, row, model.gas_velocity, velocity_lower, velocity_upper
    )
    diameter = context.drag_diameter_m[particle]
    mean_free_path_lo, mean_free_path_hi = _local_scalar_range_row(
        lower, upper, row, model.gas_mean_free_path, True
    )
    if proof == _PROOF_DRAG_STOKES:
        _, density_hi = _local_scalar_range_row(lower, upper, row, model.gas_density, True)
        viscosity_lo, _ = _local_scalar_range_row(lower, upper, row, model.gas_viscosity, True)
        kn_lo = _local_positive_lower(2.0 * mean_free_path_lo / diameter)
        kn_hi = _local_nonnegative_upper(2.0 * mean_free_path_hi / diameter)
        reynolds_hi = _local_nonnegative_upper(density_hi * diameter * speed / viscosity_lo)
        numerical = (
            numerical
            and math.isfinite(kn_lo)
            and math.isfinite(kn_hi)
            and math.isfinite(reynolds_hi)
        )
        certified = (
            kn_lo >= STOKES_CUNNINGHAM_MIN_KNUDSEN_RADIUS
            and kn_hi <= STOKES_CUNNINGHAM_MAX_KNUDSEN_RADIUS
            and reynolds_hi <= STOKES_CUNNINGHAM_MAX_REYNOLDS
        )
        return certified and numerical, numerical
    if proof not in (_PROOF_DRAG_EPSTEIN, _PROOF_DRAG_FINITE):
        raise PhysicsEvaluationError("unresolved drag applicability proof")
    temperature_lo, _ = _local_scalar_range_row(lower, upper, row, model.gas_temperature, True)
    thermal_factor = 8.0 / math.pi if proof == _PROOF_DRAG_EPSTEIN else 2.0
    thermal_lo = _local_positive_lower(
        np.sqrt(thermal_factor * BOLTZMANN_J_K * temperature_lo / model.gas_molecular_mass_kg)
    )
    kn_lo = _local_positive_lower(mean_free_path_lo / (0.5 * diameter))
    speed_ratio = _local_nonnegative_upper(speed / thermal_lo)
    numerical = numerical and _local_positive_scale_ratios_are_finite(
        thermal_lo, kn_lo, speed_ratio
    )
    certified = (
        kn_lo >= EPSTEIN_MIN_LAMBDA_OVER_RADIUS and speed_ratio <= model.epstein_maximum_speed_ratio
    )
    return certified and numerical, numerical


@njit(cache=True, fastmath=False, error_model="numpy")
def _local_charge_applicability_row(
    context: PhysicsNumericContext,
    particle: int,
    row: int,
    velocity_lower: FloatArray,
    velocity_upper: FloatArray,
    lower: FloatArray,
    upper: FloatArray,
) -> tuple[bool, bool]:
    proof = context.proofs.charge
    model = context.bindings.charge_inputs
    if proof in (_PROOF_NONE, _PROOF_CHARGE_PRESCRIBED):
        return True, True
    speed, numerical = _local_relative_speed_row(
        lower, upper, row, model.positive_ion_velocity_m_s, velocity_lower, velocity_upper
    )
    if proof == _PROOF_CHARGE_TWO or proof == _PROOF_CHARGE_THREE:
        certified = speed <= model.aggregate_maximum_relative_ion_speed_m_s
        if proof == _PROOF_CHARGE_THREE:
            negative_speed, negative_numerical = _local_relative_speed_row(
                lower,
                upper,
                row,
                model.aggregate_negative_ion_velocity_m_s,
                velocity_lower,
                velocity_upper,
            )
            certified = (
                certified and negative_speed <= model.aggregate_maximum_relative_ion_speed_m_s
            )
            numerical = numerical and negative_numerical
        return certified and numerical, numerical
    if proof not in (_PROOF_CHARGE_OML, _PROOF_CHARGE_SHIFTED):
        raise PhysicsEvaluationError("unresolved charge applicability proof")
    _, electron_density_hi = _local_scalar_range_row(
        lower, upper, row, model.electron_density_m3, True
    )
    _, ion_density_hi = _local_scalar_range_row(
        lower, upper, row, model.positive_ion_density_m3, True
    )
    electron_temperature_lo, _ = _local_scalar_range_row(
        lower, upper, row, model.electron_temperature_K, True
    )
    ion_temperature_lo, _ = _local_scalar_range_row(
        lower, upper, row, model.positive_ion_temperature_K, True
    )
    inverse_debye_square_hi = _local_nonnegative_upper(
        ELEMENTARY_CHARGE_C**2
        / (VACUUM_PERMITTIVITY_F_M * BOLTZMANN_J_K)
        * (electron_density_hi / electron_temperature_lo + ion_density_hi / ion_temperature_lo)
    )
    debye_lo = _local_positive_lower(1.0 / np.sqrt(inverse_debye_square_hi))
    radius_ratio = _local_nonnegative_upper(context.electrostatic_radius_m[particle] / debye_lo)
    thermal_lo = _local_positive_lower(
        np.sqrt(8.0 * BOLTZMANN_J_K * ion_temperature_lo / (math.pi * model.positive_ion_mass_kg))
    )
    drift_ratio = _local_nonnegative_upper(speed / thermal_lo)
    numerical = (
        numerical
        and _local_positive_scale_ratios_are_finite(debye_lo, radius_ratio, drift_ratio)
        and math.isfinite(thermal_lo)
        and thermal_lo > 0.0
    )
    return (
        numerical
        and radius_ratio <= OML_MAX_RADIUS_OVER_DEBYE
        and drift_ratio <= model.maximum_ion_drift_ratio,
        numerical,
    )


@njit(cache=True, fastmath=False, error_model="numpy")
def _local_thermophoresis_applicability_row(
    context: PhysicsNumericContext,
    particle: int,
    row: int,
    velocity_lower: FloatArray,
    velocity_upper: FloatArray,
    lower: FloatArray,
    upper: FloatArray,
) -> tuple[bool, bool]:
    proof = context.proofs.thermophoresis
    model = context.bindings.thermophoresis_inputs
    if proof == _PROOF_NONE:
        return True, True
    if proof == _PROOF_THERMO_TALBOT:
        for offset in (
            model.gas_temperature_K,
            model.gas_density_kg_m3,
            model.gas_dynamic_viscosity_Pa_s,
            model.gas_thermal_conductivity_W_m_K,
            model.gas_mean_free_path_m,
        ):
            _local_scalar_range_row(lower, upper, row, offset, True)
        _local_scalar_range_row(lower, upper, row, model.gas_temperature_gradient_K_m, False)
        _local_scalar_range_row(lower, upper, row, model.gas_temperature_gradient_K_m + 1, False)
        return True, True
    if proof != _PROOF_THERMO_WALDMANN:
        raise PhysicsEvaluationError("unresolved thermophoresis applicability proof")
    speed, numerical = _local_relative_speed_row(
        lower, upper, row, model.gas_velocity_m_s, velocity_lower, velocity_upper
    )
    temperature_lo, _ = _local_scalar_range_row(lower, upper, row, model.gas_temperature_K, True)
    mean_free_path_lo, _ = _local_scalar_range_row(
        lower, upper, row, model.gas_mean_free_path_m, True
    )
    thermal_lo = _local_positive_lower(
        np.sqrt(8.0 * BOLTZMANN_J_K * temperature_lo / (math.pi * model.gas_molecular_mass_kg))
    )
    kn_lo = _local_positive_lower(mean_free_path_lo / (0.5 * context.drag_diameter_m[particle]))
    speed_ratio = _local_nonnegative_upper(speed / thermal_lo)
    numerical = numerical and _local_positive_scale_ratios_are_finite(
        thermal_lo, kn_lo, speed_ratio
    )
    return (
        numerical
        and kn_lo >= WALDMANN_GALLIS_MIN_MEAN_FREE_PATH_OVER_RADIUS
        and speed_ratio <= model.maximum_speed_ratio,
        numerical,
    )


@njit(cache=True, fastmath=False, error_model="numpy")
def _local_barnes_static_applicability_row(
    model: _IonDragStageBindings,
    radius: float,
    charge_lo: float,
    charge_hi: float,
    temperature_lo: float,
    temperature_hi: float,
    row: int,
    lower: FloatArray,
    upper: FloatArray,
) -> tuple[bool, bool]:
    electron_density_lo, electron_density_hi = _local_scalar_range_row(
        lower, upper, row, model.electron_density_m3, True
    )
    ion_density_lo, ion_density_hi = _local_scalar_range_row(
        lower, upper, row, model.positive_ion_density_m3, True
    )
    electron_temperature_lo, electron_temperature_hi = _local_scalar_range_row(
        lower, upper, row, model.electron_temperature_K, True
    )
    mean_free_path_lo, _ = _local_scalar_range_row(
        lower, upper, row, model.ion_neutral_mean_free_path_m, True
    )
    inverse_hi = _local_nonnegative_upper(
        ELEMENTARY_CHARGE_C**2
        / (VACUUM_PERMITTIVITY_F_M * BOLTZMANN_J_K)
        * (electron_density_hi / electron_temperature_lo + ion_density_hi / temperature_lo)
    )
    inverse_lo = _local_positive_lower(
        ELEMENTARY_CHARGE_C**2
        / (VACUUM_PERMITTIVITY_F_M * BOLTZMANN_J_K)
        * (electron_density_lo / electron_temperature_hi + ion_density_lo / temperature_hi)
    )
    debye_lo = _local_positive_lower(1.0 / np.sqrt(inverse_hi))
    debye_hi = _local_nonnegative_upper(1.0 / np.sqrt(inverse_lo))
    thermal_lo = _local_positive_lower(
        np.sqrt(8.0 * BOLTZMANN_J_K * temperature_lo / (math.pi * model.positive_ion_mass_kg))
    )
    charge_abs_hi = max(abs(charge_lo), abs(charge_hi))
    orbital_hi = _local_nonnegative_upper(
        charge_abs_hi
        * ELEMENTARY_CHARGE_C**2
        / (4.0 * math.pi * VACUUM_PERMITTIVITY_F_M * model.positive_ion_mass_kg * thermal_lo**2)
    )
    capacitance_lo = _local_positive_lower(
        4.0 * math.pi * VACUUM_PERMITTIVITY_F_M * radius * (1.0 + radius / debye_hi)
    )
    potential_hi = _local_nonnegative_upper(charge_abs_hi * ELEMENTARY_CHARGE_C / capacitance_lo)
    collection_square_hi = _local_nonnegative_upper(
        radius**2
        * (
            1.0
            + 2.0
            * ELEMENTARY_CHARGE_C
            * potential_hi
            / (model.positive_ion_mass_kg * thermal_lo**2)
        )
    )
    collection_hi = _local_nonnegative_upper(np.sqrt(collection_square_hi))
    coulomb_ratio_lo = _local_positive_lower(
        _local_positive_lower(debye_lo**2)
        / _local_nonnegative_upper(collection_square_hi + orbital_hi**2)
    )
    coulomb_log_lo = np.nextafter(0.5 * np.log(coulomb_ratio_lo), -np.inf)
    numerical = _barnes_local_scales_are_finite(
        debye_lo, debye_hi, thermal_lo, orbital_hi, collection_hi, coulomb_log_lo
    )
    certified = charge_hi <= 0.0
    certified = (
        certified and _local_nonnegative_upper(radius / debye_lo) <= ION_DRAG_MAX_SCALE_OVER_DEBYE
    )
    certified = (
        certified
        and _local_nonnegative_upper(orbital_hi / debye_lo) <= ION_DRAG_MAX_SCALE_OVER_DEBYE
    )
    certified = (
        certified
        and _local_nonnegative_upper(collection_hi / debye_lo) <= ION_DRAG_MAX_SCALE_OVER_DEBYE
    )
    certified = (
        certified
        and _local_positive_lower(mean_free_path_lo / debye_hi)
        >= ION_DRAG_MIN_MEAN_FREE_PATH_OVER_DEBYE
        and coulomb_log_lo > 0.0
    )
    return certified and numerical, numerical


@njit(cache=True, fastmath=False, error_model="numpy")
def _barnes_local_scales_are_finite(
    debye_lo: float,
    debye_hi: float,
    thermal_lo: float,
    orbital_hi: float,
    collection_hi: float,
    coulomb_log_lo: float,
) -> bool:
    return (
        math.isfinite(debye_lo)
        and debye_lo > 0.0
        and math.isfinite(debye_hi)
        and debye_hi > 0.0
        and math.isfinite(thermal_lo)
        and thermal_lo > 0.0
        and math.isfinite(orbital_hi)
        and orbital_hi >= 0.0
        and math.isfinite(collection_hi)
        and collection_hi >= 0.0
        and math.isfinite(coulomb_log_lo)
    )


@njit(cache=True, fastmath=False, error_model="numpy")
def _local_ion_drag_applicability_row(
    context: PhysicsNumericContext,
    particle: int,
    row: int,
    velocity_lower: FloatArray,
    velocity_upper: FloatArray,
    charge_lower: FloatArray,
    charge_upper: FloatArray,
    lower: FloatArray,
    upper: FloatArray,
) -> tuple[bool, bool]:
    proof = context.proofs.ion_drag
    model = context.bindings.ion_drag_inputs
    if proof in (
        _PROOF_NONE,
        _PROOF_ION_IMAGE,
        _PROOF_ION_PRESCRIBED,
    ):
        return True, True
    speed, numerical = _local_relative_speed_row(
        lower, upper, row, model.positive_ion_velocity_m_s, velocity_lower, velocity_upper
    )
    if proof == _PROOF_ION_RELATIVE:
        return numerical and speed <= model.maximum_relative_ion_speed_m_s, numerical
    if proof != _PROOF_ION_BARNES:
        raise PhysicsEvaluationError("unresolved ion applicability proof")
    temperature_lo, temperature_hi = _local_scalar_range_row(
        lower, upper, row, model.positive_ion_temperature_K, True
    )
    thermal_lo = _local_positive_lower(
        np.sqrt(8.0 * BOLTZMANN_J_K * temperature_lo / (math.pi * model.positive_ion_mass_kg))
    )
    drift_ratio = _local_nonnegative_upper(speed / thermal_lo)
    numerical = (
        numerical and math.isfinite(thermal_lo) and thermal_lo > 0.0 and math.isfinite(drift_ratio)
    )
    certified, static_numerical = _local_barnes_static_applicability_row(
        model,
        context.electrostatic_radius_m[particle],
        charge_lower[row],
        charge_upper[row],
        temperature_lo,
        temperature_hi,
        row,
        lower,
        upper,
    )
    return (
        certified and numerical and drift_ratio <= model.maximum_ion_drift_ratio,
        numerical and static_numerical,
    )


@njit(cache=True, fastmath=False, error_model="numpy")
def _interval_absolute_lower(lower: float, upper: float) -> float:
    if lower > 0.0:
        return lower
    if upper < 0.0:
        return -upper
    return 0.0


@njit(cache=True, fastmath=False, error_model="numpy")
def _local_lift_applicability_row(
    context: PhysicsNumericContext,
    particle: int,
    row: int,
    velocity_lower: FloatArray,
    velocity_upper: FloatArray,
    lower: FloatArray,
    upper: FloatArray,
) -> tuple[bool, bool]:
    proof = context.proofs.lift
    model = context.bindings.lift_inputs
    if proof in (_PROOF_NONE, _PROOF_LIFT_PRESCRIBED):
        return True, True
    radius = 0.5 * context.drag_diameter_m[particle]
    mean_free_path_lo, mean_free_path_hi = _local_scalar_range_row(
        lower, upper, row, model.gas_mean_free_path_m, True
    )
    if proof == _PROOF_LIFT_RAREFIED:
        kn_lo = _local_positive_lower(mean_free_path_lo / radius)
        numerical = math.isfinite(kn_lo)
        return (
            numerical and kn_lo >= RAREFIED_VORTICITY_LIFT_MIN_MEAN_FREE_PATH_OVER_RADIUS,
            numerical,
        )
    if proof != _PROOF_LIFT_SAFFMAN:
        raise PhysicsEvaluationError("unresolved lift applicability proof")
    speed, numerical = _local_relative_speed_row(
        lower, upper, row, model.gas_velocity_m_s, velocity_lower, velocity_upper
    )
    density_lo, density_hi = _local_scalar_range_row(
        lower, upper, row, model.gas_density_kg_m3, True
    )
    viscosity_lo, viscosity_hi = _local_scalar_range_row(
        lower, upper, row, model.gas_dynamic_viscosity_Pa_s, True
    )
    omega_lo, omega_hi = _local_scalar_range_row(
        lower, upper, row, model.azimuthal_gas_vorticity_s_inv, False
    )
    omega_abs_hi = max(abs(omega_lo), abs(omega_hi))
    omega_abs_lo = _interval_absolute_lower(omega_lo, omega_hi)
    kn_hi = _local_nonnegative_upper(mean_free_path_hi / radius)
    slip_reynolds = _local_nonnegative_upper(density_hi * radius * speed / viscosity_lo)
    shear_hi = _local_nonnegative_upper(density_hi * radius**2 * omega_abs_hi / viscosity_lo)
    shear_lo = np.nextafter(
        density_lo * radius**2 * omega_abs_lo / viscosity_hi / _LOCAL_BOUND_ROUNDOFF_FACTOR, 0.0
    )
    numerical = (
        numerical
        and math.isfinite(kn_hi)
        and math.isfinite(slip_reynolds)
        and math.isfinite(shear_lo)
        and math.isfinite(shear_hi)
    )
    certified = (
        kn_hi <= SAFFMAN_MAX_MEAN_FREE_PATH_OVER_RADIUS
        and slip_reynolds <= SAFFMAN_MAX_SLIP_REYNOLDS
        and shear_hi <= SAFFMAN_MAX_SHEAR_REYNOLDS
    )
    certified = certified and (
        omega_abs_hi == 0.0
        or slip_reynolds <= SAFFMAN_MAX_SLIP_TO_SQRT_SHEAR_REYNOLDS * np.sqrt(shear_lo)
    )
    return certified and numerical, numerical


@njit(cache=True, fastmath=False, error_model="numpy")
def _local_state_box_is_finite(
    row: int,
    velocity_lower: FloatArray,
    velocity_upper: FloatArray,
    charge_lower: FloatArray,
    charge_upper: FloatArray,
) -> bool:
    valid = (
        math.isfinite(charge_lower[row])
        and math.isfinite(charge_upper[row])
        and charge_lower[row] <= charge_upper[row]
    )
    for component in range(velocity_lower.shape[1]):
        valid = (
            valid
            and math.isfinite(velocity_lower[row, component])
            and math.isfinite(velocity_upper[row, component])
            and velocity_lower[row, component] <= velocity_upper[row, component]
        )
    return valid


@njit(cache=True, fastmath=False, error_model="numpy")
def evaluate_local_continuous_applicability_into(
    context: PhysicsNumericContext,
    indices: Int64Array,
    velocity_lower: FloatArray,
    velocity_upper: FloatArray,
    charge_lower: FloatArray,
    charge_upper: FloatArray,
    lower: FloatArray,
    upper: FloatArray,
    available: BoolArray,
    certified: BoolArray,
    status: UInt8Array,
) -> None:
    """Certify available signed boxes; absent field ranges never read placeholders."""

    for row in range(indices.size):
        certified[row], status[row] = False, CONTINUOUS_APPLICABILITY_OK
        if not available[row]:
            continue
        particle = indices[row]
        numerical = _local_state_box_is_finite(
            row, velocity_lower, velocity_upper, charge_lower, charge_upper
        )
        model = context.bindings.charge_inputs
        verdict = numerical
        if model.code != CHARGE_FIXED:
            verdict = (
                verdict
                and charge_lower[row] >= model.charge_number_lower
                and charge_upper[row] <= model.charge_number_upper
            )
        model_results = (
            _local_drag_applicability_row(
                context, particle, row, velocity_lower, velocity_upper, lower, upper
            ),
            _local_charge_applicability_row(
                context, particle, row, velocity_lower, velocity_upper, lower, upper
            ),
            _local_thermophoresis_applicability_row(
                context, particle, row, velocity_lower, velocity_upper, lower, upper
            ),
            _local_ion_drag_applicability_row(
                context,
                particle,
                row,
                velocity_lower,
                velocity_upper,
                charge_lower,
                charge_upper,
                lower,
                upper,
            ),
            _local_lift_applicability_row(
                context, particle, row, velocity_lower, velocity_upper, lower, upper
            ),
        )
        for model_verdict, model_numerical in model_results:
            verdict = verdict and model_verdict
            numerical = numerical and model_numerical
        if not numerical:
            status[row] = CONTINUOUS_APPLICABILITY_NUMERICAL_FAILURE
        certified[row] = verdict and numerical


@njit(cache=True, fastmath=False, error_model="numpy")
def _local_ion_acceleration_bound_row(
    context: PhysicsNumericContext,
    particle: int,
    row: int,
    velocity_lower: FloatArray,
    velocity_upper: FloatArray,
    charge_lower: FloatArray,
    charge_upper: FloatArray,
    lower: FloatArray,
    upper: FloatArray,
) -> tuple[float, float, bool]:
    model = context.bindings.ion_drag_inputs
    _, density_hi = _local_scalar_range_row(lower, upper, row, model.positive_ion_density_m3, True)
    voltage_lo, voltage_hi = _local_scalar_range_row(
        lower, upper, row, model.positive_ion_thermal_voltage_V, True
    )
    ion_x_lo, ion_x_hi = _local_scalar_range_row(
        lower, upper, row, model.positive_ion_velocity_m_s, False
    )
    ion_y_lo, ion_y_hi = _local_scalar_range_row(
        lower, upper, row, model.positive_ion_velocity_m_s + 1, False
    )
    ion_mass_lo, ion_mass_hi = _local_scalar_range_row(
        lower, upper, row, model.effective_positive_ion_mass_kg, True
    )
    _, screening_hi = _local_scalar_range_row(lower, upper, row, model.screening_length_m, True)
    _, mean_free_path_hi = _local_scalar_range_row(
        lower, upper, row, model.ion_neutral_mean_free_path_m, True
    )
    if not _local_state_box_is_finite(
        row, velocity_lower, velocity_upper, charge_lower, charge_upper
    ):
        raise PhysicsEvaluationError("local ion-drag state bounds must be finite and ordered")
    return relative_flow_screened_ion_drag_local_bound_row(
        context.mass_kg[particle],
        context.electrostatic_radius_m[particle],
        charge_lower[row],
        charge_upper[row],
        velocity_lower[row, 0],
        velocity_lower[row, 1],
        velocity_upper[row, 0],
        velocity_upper[row, 1],
        density_hi,
        voltage_lo,
        voltage_hi,
        ion_x_lo,
        ion_y_lo,
        ion_x_hi,
        ion_y_hi,
        ion_mass_lo,
        ion_mass_hi,
        screening_hi,
        mean_free_path_hi,
        model.maximum_relative_ion_speed_m_s,
    )


@njit(cache=True, fastmath=False, error_model="numpy")
def _local_electric_acceleration_bound_row(
    context: PhysicsNumericContext,
    particle: int,
    row: int,
    charge_lower: FloatArray,
    charge_upper: FloatArray,
    lower: FloatArray,
    upper: FloatArray,
) -> tuple[float, float]:
    offset = context.bindings.electric_field
    field_x_lo, field_x_hi = _local_scalar_range_row(lower, upper, row, offset, False)
    field_y_lo, field_y_hi = _local_scalar_range_row(lower, upper, row, offset + 1, False)
    field_x_hi = _local_nonnegative_upper(max(abs(field_x_lo), abs(field_x_hi)))
    field_y_hi = _local_nonnegative_upper(max(abs(field_y_lo), abs(field_y_hi)))
    charge_hi = _local_nonnegative_upper(max(abs(charge_lower[row]), abs(charge_upper[row])))
    charge_hi = min(charge_hi, context.bindings.electric_maximum_abs_charge)
    x_hi = _local_nonnegative_upper(
        charge_hi * ELEMENTARY_CHARGE_C * field_x_hi / context.mass_kg[particle]
    )
    y_hi = _local_nonnegative_upper(
        charge_hi * ELEMENTARY_CHARGE_C * field_y_hi / context.mass_kg[particle]
    )
    return x_hi, y_hi


@njit(cache=True, fastmath=False, error_model="numpy")
def local_additive_acceleration_abs_upper_into(
    context: PhysicsNumericContext,
    bounds: AccelerationBoundContext,
    indices: Int64Array,
    velocity_lower: FloatArray,
    velocity_upper: FloatArray,
    charge_lower: FloatArray,
    charge_upper: FloatArray,
    lower: FloatArray,
    upper: FloatArray,
    available: BoolArray,
    result: FloatArray,
    applicable: BoolArray,
    status: UInt8Array,
) -> None:
    """Select the closed planar or Cartesian certificate for the actual motion width."""
    if not bounds.local_available:
        raise PhysicsEvaluationError(
            "selected charge-dependent forces have no local acceleration certificate"
        )
    if result.shape[1] == 3:
        for row in range(indices.size):
            _local_xyz_additive_bound_row(
                context,
                bounds,
                indices[row],
                row,
                velocity_lower,
                velocity_upper,
                charge_lower,
                charge_upper,
                lower,
                upper,
                available,
                result,
                applicable,
                status,
            )
        return
    _local_planar_additive_acceleration_abs_upper_into(
        context,
        bounds,
        indices,
        velocity_lower,
        velocity_upper,
        charge_lower,
        charge_upper,
        lower,
        upper,
        available,
        result,
        applicable,
        status,
    )


@njit(cache=True, fastmath=False, error_model="numpy")
def _local_planar_additive_acceleration_abs_upper_into(
    context: PhysicsNumericContext,
    bounds: AccelerationBoundContext,
    indices: Int64Array,
    velocity_lower: FloatArray,
    velocity_upper: FloatArray,
    charge_lower: FloatArray,
    charge_upper: FloatArray,
    lower: FloatArray,
    upper: FloatArray,
    available: BoolArray,
    result: FloatArray,
    applicable: BoolArray,
    status: UInt8Array,
) -> None:
    """The existing signed XY/RZ enclosure with its original arithmetic order."""
    for row in range(indices.size):
        result[row, 0], result[row, 1] = 0.0, 0.0
        applicable[row], status[row] = False, CONTINUOUS_APPLICABILITY_OK
        if not available[row]:
            continue
        particle = indices[row]
        numerical = _local_state_box_is_finite(
            row, velocity_lower, velocity_upper, charge_lower, charge_upper
        )
        verdict = numerical
        x_hi, y_hi = (
            bounds.local_base_abs_upper_m_s2[particle, 0],
            bounds.local_base_abs_upper_m_s2[particle, 1],
        )
        if context.bindings.electric_enabled:
            electric_x, electric_y = _local_electric_acceleration_bound_row(
                context, particle, row, charge_lower, charge_upper, lower, upper
            )
            x_hi, y_hi = (
                np.nextafter(x_hi + electric_x, np.inf),
                np.nextafter(y_hi + electric_y, np.inf),
            )
        if context.bindings.ion_drag_inputs.code == ION_DRAG_RELATIVE_FLOW_SCREENED:
            ion_x, ion_y, ion_applicable = _local_ion_acceleration_bound_row(
                context,
                particle,
                row,
                velocity_lower,
                velocity_upper,
                charge_lower,
                charge_upper,
                lower,
                upper,
            )
            verdict = verdict and ion_applicable
            x_hi, y_hi = np.nextafter(x_hi + ion_x, np.inf), np.nextafter(y_hi + ion_y, np.inf)
        if bounds.lift_rate_upper_s_inv.size:
            lift_x, lift_y, lift_status = velocity_acceleration_abs_upper_row(
                bounds.lift_rate_upper_s_inv[particle],
                bounds.lift_target_abs_upper_m_s[0],
                bounds.lift_target_abs_upper_m_s[1],
                max(abs(velocity_lower[row, 0]), abs(velocity_upper[row, 0])),
                max(abs(velocity_lower[row, 1]), abs(velocity_upper[row, 1])),
                True,
                NUMERICAL_STATUS_OK,
            )
            numerical = numerical and lift_status == NUMERICAL_STATUS_OK
            x_hi, y_hi = np.nextafter(x_hi + lift_x, np.inf), np.nextafter(y_hi + lift_y, np.inf)
        numerical = (
            numerical
            and math.isfinite(x_hi)
            and math.isfinite(y_hi)
            and x_hi >= 0.0
            and y_hi >= 0.0
        )
        if not numerical:
            status[row] = CONTINUOUS_APPLICABILITY_NUMERICAL_FAILURE
            x_hi, y_hi = 0.0, 0.0
        result[row, 0], result[row, 1], applicable[row] = x_hi, y_hi, verdict and numerical


@njit(cache=True, fastmath=False, error_model="numpy")
def _local_xyz_additive_bound_row(
    context: PhysicsNumericContext,
    bounds: AccelerationBoundContext,
    particle: int,
    row: int,
    velocity_lower: FloatArray,
    velocity_upper: FloatArray,
    charge_lower: FloatArray,
    charge_upper: FloatArray,
    lower: FloatArray,
    upper: FloatArray,
    available: BoolArray,
    result: FloatArray,
    applicable: BoolArray,
    status: UInt8Array,
) -> None:
    """Local XYZ enclosure over supported force families, with all axes accounted."""
    for component in range(3):
        result[row, component] = 0.0
    applicable[row], status[row] = False, CONTINUOUS_APPLICABILITY_OK
    if not available[row]:
        return
    if context.bindings.ion_drag_inputs.code == ION_DRAG_RELATIVE_FLOW_SCREENED:
        raise PhysicsEvaluationError("screened kinetic ion drag has no XYZ local certificate")
    numerical = _local_state_box_is_finite(
        row, velocity_lower, velocity_upper, charge_lower, charge_upper
    )
    lift_upper = 0.0
    if bounds.lift_rate_upper_s_inv.size:
        slip_upper = 0.0
        for component in range(3):
            value = max(abs(velocity_lower[row, component]), abs(velocity_upper[row, component]))
            slip_upper = np.nextafter(
                math.hypot(
                    slip_upper,
                    np.nextafter(value + bounds.lift_target_abs_upper_m_s[component], np.inf),
                ),
                np.inf,
            )
        lift_upper = _local_nonnegative_upper(bounds.lift_rate_upper_s_inv[particle] * slip_upper)
    for component in range(3):
        value = bounds.local_base_abs_upper_m_s2[particle, component]
        if context.bindings.electric_enabled:
            offset = context.bindings.electric_field + component
            lo, hi = _local_scalar_range_row(lower, upper, row, offset, False)
            field_upper = _local_nonnegative_upper(max(abs(lo), abs(hi)))
            charge_upper_abs = min(
                _local_nonnegative_upper(max(abs(charge_lower[row]), abs(charge_upper[row]))),
                context.bindings.electric_maximum_abs_charge,
            )
            electric = _local_nonnegative_upper(
                charge_upper_abs * ELEMENTARY_CHARGE_C * field_upper / context.mass_kg[particle]
            )
            value = np.nextafter(value + electric, np.inf)
        if bounds.lift_rate_upper_s_inv.size:
            value = np.nextafter(value + lift_upper, np.inf)
        numerical = numerical and math.isfinite(value) and value >= 0.0
        result[row, component] = value
    applicable[row] = numerical
    if not numerical:
        status[row] = CONTINUOUS_APPLICABILITY_NUMERICAL_FAILURE
        for component in range(3):
            result[row, component] = 0.0


def _prepare_primitive_ranges(
    plan: PhysicsPlan, primitive_ranges: Mapping[str, PrimitiveRange]
) -> dict[str, PrimitiveRange]:
    """Resolve value certificates before validating and deriving model bounds."""
    result: dict[str, PrimitiveRange] = {}
    for requirement in plan.required_fields:
        value = _primitive_range(primitive_ranges, requirement.name, len(requirement.components))
        # A constant zero remains zero under the supported finite weighted
        # interpolation. Positive constants still need the outward enclosure
        # because the weights need not sum to bitwise one.
        if requirement.value_constraint == "nonnegative" and value.constant is not None:
            zero = value.constant == 0.0
            value = PrimitiveRange(
                np.where(zero, 0.0, value.lower),
                np.where(zero, 0.0, value.upper),
                value.constant,
            )
        if requirement.value_constraint == "positive" and bool((value.lower <= 0.0).any()):
            raise PhysicsEvaluationError(f"primitive {requirement.name!r} must be positive")
        if requirement.value_constraint == "nonnegative" and bool((value.lower < 0.0).any()):
            raise PhysicsEvaluationError(f"primitive {requirement.name!r} must be nonnegative")
        result[requirement.name] = value
    return result


def _complete_force_bound_coverage(
    plan: PhysicsPlan,
    globally_bounded: set[str],
    drag_bounds: _DragBounds | None,
    lift_bounds: _LiftRuntimeBounds | None,
) -> frozenset[str]:
    """Require an actual bound for every selected force before publishing certificates."""
    if drag_bounds is not None:
        globally_bounded.add("drag")
    if lift_bounds is not None:
        globally_bounded.add("lift")
    missing_bounds = {
        model.descriptor.category
        for model in plan.selected_models
        if model.descriptor.category not in ("charge", "noise")
    } - globally_bounded
    if missing_bounds:
        raise PhysicsEvaluationError(
            f"selected forces have no prepared global bound: {sorted(missing_bounds)}"
        )
    return frozenset(globally_bounded)


def prepare_physics_runtime(
    *,
    plan: PhysicsPlan,
    coordinate_system: CoordinateSystem,
    mass_kg: FloatArray,
    drag_diameter_m: FloatArray,
    electrostatic_radius_m: FloatArray,
    displaced_volume_m3: FloatArray,
    charge_number: FloatArray,
    primitive_ranges: Mapping[str, PrimitiveRange],
) -> PhysicsRuntime:
    """Prepare model bounds and exact certificates from primitive extrema."""

    count = _particle_count(
        mass_kg,
        drag_diameter_m,
        electrostatic_radius_m,
        displaced_volume_m3,
        charge_number,
    )
    if bool((mass_kg <= 0.0).any() or (drag_diameter_m <= 0.0).any()):
        raise PhysicsEvaluationError("particle mass and drag diameter must be positive")
    if bool((electrostatic_radius_m < 0.0).any() or (displaced_volume_m3 < 0.0).any()):
        raise PhysicsEvaluationError(
            "particle electrostatic radius and displaced volume must be nonnegative"
        )
    _require_reference_particle_properties(
        plan, mass_kg, drag_diameter_m, electrostatic_radius_m, displaced_volume_m3
    )
    primitive_ranges = _prepare_primitive_ranges(plan, primitive_ranges)

    charge_bounds = _prepare_charge_bounds(
        plan,
        charge_number,
        electrostatic_radius_m,
        primitive_ranges,
    )
    drag_bounds = _prepare_drag_bounds(
        plan,
        mass_kg,
        drag_diameter_m,
        primitive_ranges,
    )
    thermophoresis_bounds, thermophoresis_acceleration_bound = _prepare_thermophoresis_bounds(
        plan,
        mass_kg,
        drag_diameter_m,
        primitive_ranges,
    )
    ion_drag_bounds, ion_drag_acceleration_bound = _prepare_ion_drag_bounds(
        plan,
        mass_kg,
        electrostatic_radius_m,
        charge_number,
        charge_bounds,
        primitive_ranges,
    )
    dielectrophoresis_acceleration_bound = _prepare_dielectrophoresis_acceleration_bound(
        plan.dielectrophoresis,
        mass_kg,
        electrostatic_radius_m,
        primitive_ranges,
    )
    lift_bounds = _prepare_lift_bounds(
        plan.lift,
        mass_kg,
        drag_diameter_m,
        primitive_ranges,
    )
    external, globally_bounded = _prepare_external_acceleration_bound(
        plan,
        mass_kg,
        displaced_volume_m3,
        charge_number,
        charge_bounds,
        ion_drag_acceleration_bound,
        thermophoresis_acceleration_bound,
        dielectrophoresis_acceleration_bound,
        primitive_ranges,
    )
    globally_bounded = _complete_force_bound_coverage(
        plan, globally_bounded, drag_bounds, lift_bounds
    )
    localizable_external_base = _prepare_localizable_external_base(
        plan,
        mass_kg,
        displaced_volume_m3,
        thermophoresis_acceleration_bound,
        dielectrophoresis_acceleration_bound,
        primitive_ranges,
    )
    constant = _constant_acceleration(
        plan,
        coordinate_system,
        count,
        mass_kg,
        electrostatic_radius_m,
        displaced_volume_m3,
        charge_number,
        primitive_ranges,
    )
    external.setflags(write=False)
    if localizable_external_base is not None:
        localizable_external_base.setflags(write=False)
    if constant is not None:
        constant.setflags(write=False)
    packing, stage_packing, stage_map, stage_plan = _prepare_stage_primitive_layout(plan)
    applicability_bounds = (
        drag_bounds,
        charge_bounds,
        thermophoresis_bounds,
        ion_drag_bounds,
        lift_bounds,
    )
    if plan.state_dimension == 3:
        (
            drag_bounds,
            charge_bounds,
            thermophoresis_bounds,
            ion_drag_bounds,
            lift_bounds,
            external,
            localizable_external_base,
        ) = _map_xyz_prepared_bounds(
            drag_bounds,
            charge_bounds,
            thermophoresis_bounds,
            ion_drag_bounds,
            lift_bounds,
            external,
            localizable_external_base,
        )
    stage_bindings, local_applicability_offsets, local_additive_offsets = (
        _prepare_physics_stage_bindings(stage_plan, charge_bounds)
    )
    native_context = PhysicsNumericContext(
        mass_kg,
        drag_diameter_m,
        electrostatic_radius_m,
        displaced_volume_m3,
        stage_bindings,
        _prepare_noise_stage_bindings(plan, stage_bindings),
        _prepare_applicability_proof_codes(plan, stage_bindings),
    )
    native_applicability_context = _prepare_continuous_applicability_context(
        native_context,
        plan,
        *applicability_bounds,
    )
    native_acceleration_bound_context = AccelerationBoundContext(
        external,
        _EMPTY_VECTOR if localizable_external_base is None else localizable_external_base,
        localizable_external_base is not None,
        _EMPTY_BOUND_SCALAR if drag_bounds is None else drag_bounds.rate_upper_s_inv,
        _EMPTY_BOUND_SCALAR if drag_bounds is None else drag_bounds.target_velocity_abs_upper_m_s,
        _EMPTY_BOUND_SCALAR if lift_bounds is None else lift_bounds.coupling_rate_abs_upper_s_inv,
        _EMPTY_BOUND_SCALAR if lift_bounds is None else lift_bounds.gas_velocity_abs_upper_m_s,
    )
    return PhysicsRuntime(
        packing,
        mass_kg,
        drag_diameter_m,
        electrostatic_radius_m,
        displaced_volume_m3,
        PreparedPhysicsCertificates(
            charge_bounds,
            drag_bounds,
            thermophoresis_bounds,
            ion_drag_bounds,
            lift_bounds,
            external,
            localizable_external_base,
            constant,
            local_applicability_offsets,
            local_additive_offsets,
            globally_bounded,
        ),
        native_context,
        native_applicability_context,
        native_acceleration_bound_context,
        plan.state_dimension,
        stage_packing,
        stage_map,
    )


def _map_xyz_prepared_bounds(
    drag_bounds: _DragBounds | None,
    charge_bounds: _ChargeRuntimeBounds | None,
    thermophoresis_bounds: _ThermophoresisRuntimeBounds | None,
    ion_drag_bounds: _IonDragRuntimeBounds | None,
    lift_bounds: _LiftRuntimeBounds | None,
    external: FloatArray,
    localizable_external_base: FloatArray | None,
) -> tuple[
    _DragBounds | None,
    _ChargeRuntimeBounds | None,
    _ThermophoresisRuntimeBounds | None,
    _IonDragRuntimeBounds | None,
    _LiftRuntimeBounds | None,
    FloatArray,
    FloatArray | None,
]:
    """Map existing RZ envelope facts into all three physical Cartesian components."""
    if drag_bounds is not None:
        drag_bounds = replace(
            drag_bounds,
            target_velocity_abs_upper_m_s=_xyz_abs_envelope(
                drag_bounds.target_velocity_abs_upper_m_s
            ),
        )
    if isinstance(charge_bounds, _OmlRuntimeBounds):
        charge_bounds = replace(
            charge_bounds,
            positive_ion_velocity_abs_upper_m_s=_xyz_abs_envelope(
                charge_bounds.positive_ion_velocity_abs_upper_m_s
            ),
        )
    elif isinstance(charge_bounds, _AggregateChargeRuntimeBounds):
        charge_bounds = replace(
            charge_bounds,
            positive_ion_velocity_abs_upper_m_s=_xyz_abs_envelope(
                charge_bounds.positive_ion_velocity_abs_upper_m_s
            ),
            negative_ion_velocity_abs_upper_m_s=_xyz_abs_envelope(
                charge_bounds.negative_ion_velocity_abs_upper_m_s
            ),
        )
    if isinstance(thermophoresis_bounds, _WaldmannGallisBounds):
        thermophoresis_bounds = replace(
            thermophoresis_bounds,
            gas_velocity_abs_upper_m_s=_xyz_abs_envelope(
                thermophoresis_bounds.gas_velocity_abs_upper_m_s
            ),
        )
    if ion_drag_bounds is not None:
        ion_drag_bounds = replace(
            ion_drag_bounds,
            positive_ion_velocity_abs_upper_m_s=_xyz_abs_envelope(
                ion_drag_bounds.positive_ion_velocity_abs_upper_m_s
            ),
        )
    if lift_bounds is not None:
        lift_bounds = replace(
            lift_bounds,
            gas_velocity_abs_upper_m_s=_xyz_abs_envelope(lift_bounds.gas_velocity_abs_upper_m_s),
        )
    external = _xyz_abs_envelope(external)
    if localizable_external_base is not None:
        localizable_external_base = _xyz_abs_envelope(localizable_external_base)
    return (
        drag_bounds,
        charge_bounds,
        thermophoresis_bounds,
        ion_drag_bounds,
        lift_bounds,
        external,
        localizable_external_base,
    )


def _xyz_abs_envelope(rz: FloatArray) -> FloatArray:
    """Rotate a nonnegative RZ component envelope over the full azimuth."""
    if rz.size == 0:
        return rz
    result = np.stack((rz[..., 0], rz[..., 0], rz[..., 1]), axis=-1)
    result.setflags(write=False)
    return result


def _prepare_stage_primitive_layout(
    plan: PhysicsPlan,
) -> tuple[
    tuple[tuple[str, int, int], ...], tuple[tuple[str, int, int], ...], Int64Array, PhysicsPlan
]:
    """Resolve the two actual packs; no field sampler or runtime registry is added."""
    input_packing: list[tuple[str, int, int]] = []
    stage_packing: list[tuple[str, int, int]] = []
    bindings: list[tuple[int, int, int]] = []
    requirements = []
    input_offset = stage_offset = 0
    for item in plan.required_fields:
        width = len(item.components)
        vector_xyz = plan.state_dimension == 3 and width == 2
        stage_width = 3 if vector_xyz else width
        input_packing.append((item.name, input_offset, width))
        stage_packing.append((item.name, stage_offset, stage_width))
        bindings.append((input_offset, stage_offset, width))
        requirements.append(
            replace(item, components=("x", "y", "z"), stored_basis="cartesian_xyz")
            if vector_xyz
            else item
        )
        input_offset += width
        stage_offset += stage_width
    if plan.state_dimension == 3 and isinstance(plan.lift, PrescribedRotationalLiftPlan):
        name = plan.lift.rotation_coefficient_field
        source_offset = next(offset for field, offset, _ in input_packing if field == name)
        unit = next(item.unit for item in plan.required_fields if item.name == name)
        bindings.append((source_offset, stage_offset, AZIMUTHAL_COEFFICIENT_MAP))
        requirements.append(
            RequiredField(_MOTION_LIFT_VECTOR, unit, ("x", "y", "z"), "cartesian_xyz")
        )
        stage_packing.append((_MOTION_LIFT_VECTOR, stage_offset, 3))
    table = np.asarray(bindings if plan.state_dimension == 3 else [], dtype=np.int64).reshape(
        (-1, 3)
    )
    table.setflags(write=False)
    return (
        tuple(input_packing),
        tuple(stage_packing),
        table,
        replace(plan, required_fields=tuple(requirements)) if plan.state_dimension == 3 else plan,
    )


def _require_reference_particle_properties(
    plan: PhysicsPlan,
    mass: FloatArray,
    diameter: FloatArray,
    radius: FloatArray,
    volume: FloatArray,
) -> None:
    """Reject coefficients produced for a different homogeneous particle cohort."""

    for model in (plan.charge, plan.drag, plan.noise, plan.ion_drag, plan.lift):
        if isinstance(
            model,
            (
                PrescribedExponentialLinearChargePlan,
                PrescribedLinearFrictionPlan,
                PrescribedForceDiffusionNoisePlan,
                PrescribedChargePolynomialIonDragPlan,
                PrescribedRotationalLiftPlan,
            ),
        ):
            bound = model.particle_properties
            actual = (mass, diameter, radius, volume)
            expected = (
                bound.mass_kg,
                bound.drag_diameter_m,
                bound.electrostatic_radius_m,
                bound.displaced_volume_m3,
            )
            if any(
                not bool(np.all(values == value))
                for values, value in zip(actual, expected, strict=True)
            ):
                raise PhysicsEvaluationError(
                    "prescribed coefficients do not match the source particle_properties"
                )


def _prepare_continuous_applicability_context(
    native: PhysicsNumericContext,
    plan: PhysicsPlan,
    drag: _DragBounds | None,
    charge: _ChargeRuntimeBounds | None,
    thermophoresis: _ThermophoresisRuntimeBounds | None,
    ion_drag: _IonDragRuntimeBounds | None,
    lift: _LiftRuntimeBounds | None,
) -> ContinuousApplicabilityContext:
    """Resolve all family gates once, retaining each prepared bound's owner."""

    bindings = native.proofs
    return ContinuousApplicabilityContext(
        native.drag_diameter_m,
        native.electrostatic_radius_m,
        _prepare_drag_applicability_context(plan.drag, drag, bindings.drag),
        _prepare_charge_applicability_context(plan.charge, charge, bindings.charge),
        _prepare_thermophoresis_applicability_context(
            plan.thermophoresis,
            thermophoresis,
            bindings.thermophoresis,
        ),
        _prepare_ion_drag_applicability_context(
            plan.ion_drag,
            ion_drag,
            bindings.ion_drag,
        ),
        _prepare_lift_applicability_context(plan.lift, lift, bindings.lift),
        bindings.drag != _PROOF_NONE
        or bindings.ion_drag
        in (
            _PROOF_ION_BARNES,
            _PROOF_ION_RELATIVE,
        )
        or bindings.lift in (_PROOF_LIFT_SAFFMAN, _PROOF_LIFT_SAFFMAN),
    )


def _prepare_drag_applicability_context(
    plan: DragPlan | None,
    bounds: _DragBounds | None,
    code: int,
) -> _DragApplicabilityContext:
    if plan is None and bounds is None and code == _PROOF_NONE:
        return _DragApplicabilityContext(code, _EMPTY_BOUND_SCALAR, 0.0, 0.0, 0.0, 0.0, 0.0)
    if isinstance(plan, PrescribedLinearFrictionPlan) and isinstance(bounds, _PrescribedDragBounds):
        return _DragApplicabilityContext(
            code, bounds.target_velocity_abs_upper_m_s, 0.0, 0.0, 0.0, 0.0, 0.0
        )
    if isinstance(plan, EpsteinDragPlan | FiniteSpeedEpsteinDragPlan) and isinstance(
        bounds, _EpsteinBounds
    ):
        factor = 8.0 / math.pi if isinstance(plan, EpsteinDragPlan) else 2.0
        limit = _epstein_continuous_speed_limit(
            factor,
            bounds.temperature_lower_K,
            plan.gas_molecular_mass_kg,
            plan.maximum_speed_ratio,
        )
        return _DragApplicabilityContext(
            code,
            bounds.target_velocity_abs_upper_m_s,
            limit,
            bounds.mean_free_path_lower_m,
            bounds.mean_free_path_lower_m,
            0.0,
            0.0,
        )
    if isinstance(plan, StokesCunninghamDragPlan) and isinstance(bounds, _StokesCunninghamBounds):
        return _DragApplicabilityContext(
            code,
            bounds.target_velocity_abs_upper_m_s,
            0.0,
            bounds.mean_free_path_lower_m,
            bounds.mean_free_path_upper_m,
            bounds.density_upper_kg_m3,
            bounds.dynamic_viscosity_lower_Pa_s,
        )
    raise PhysicsEvaluationError("drag applicability bounds do not match the resolved model")


def _prepare_charge_applicability_context(
    plan: ChargePlan | None,
    bounds: _ChargeRuntimeBounds | None,
    code: int,
) -> _ChargeApplicabilityContext:
    if isinstance(plan, PrescribedExponentialLinearChargePlan) and isinstance(
        bounds, _PrescribedChargeRuntimeBounds
    ):
        return _ChargeApplicabilityContext(
            code,
            _EMPTY_BOUND_SCALAR,
            _EMPTY_BOUND_SCALAR,
            0.0,
            0.0,
            0.0,
            bounds.model.charge_number_lower,
            bounds.model.charge_number_upper,
        )
    if plan is None and bounds is None and code == _PROOF_NONE:
        return _ChargeApplicabilityContext(
            code,
            _EMPTY_BOUND_SCALAR,
            _EMPTY_BOUND_SCALAR,
            0.0,
            0.0,
            0.0,
            -math.inf,
            math.inf,
        )
    if isinstance(plan, AggregateRelativeDriftChargePlan) and isinstance(
        bounds, _AggregateChargeRuntimeBounds
    ):
        negative_flow = (
            bounds.negative_ion_velocity_abs_upper_m_s
            if plan.has_negative_ion_current
            else _EMPTY_BOUND_SCALAR
        )
        return _ChargeApplicabilityContext(
            code,
            bounds.positive_ion_velocity_abs_upper_m_s,
            negative_flow,
            0.0,
            0.0,
            plan.maximum_relative_ion_speed_m_s,
            bounds.model.charge_number_lower,
            bounds.model.charge_number_upper,
        )
    if isinstance(plan, PlasmaContinuousChargePlan) and isinstance(bounds, _OmlRuntimeBounds):
        _, drift_limit = _charge_kernel_selection(plan)
        return _ChargeApplicabilityContext(
            code,
            bounds.positive_ion_velocity_abs_upper_m_s,
            _EMPTY_BOUND_SCALAR,
            _continuous_mean_thermal_speed_lower(
                bounds.positive_ion_temperature_lower_K,
                plan.positive_ion_mass_kg,
            ),
            bounds.model.debye_length_lower_m,
            drift_limit,
            bounds.model.charge_number_lower,
            bounds.model.charge_number_upper,
        )
    raise PhysicsEvaluationError("continuous charge bounds do not match the resolved revision")


def _prepare_thermophoresis_applicability_context(
    plan: ThermophoresisPlan | None,
    bounds: _ThermophoresisRuntimeBounds | None,
    code: int,
) -> _ThermophoresisApplicabilityContext:
    if plan is None and bounds is None and code == _PROOF_NONE:
        return _ThermophoresisApplicabilityContext(
            code,
            _EMPTY_BOUND_APPLICABLE,
            _EMPTY_BOUND_SCALAR,
            0.0,
            0.0,
        )
    if isinstance(plan, TalbotThermophoresisPlan) and isinstance(bounds, _TalbotBounds):
        return _ThermophoresisApplicabilityContext(
            code,
            bounds.static_applicable,
            _EMPTY_BOUND_SCALAR,
            0.0,
            0.0,
        )
    if isinstance(plan, WaldmannGallisThermophoresisPlan) and isinstance(
        bounds, _WaldmannGallisBounds
    ):
        return _ThermophoresisApplicabilityContext(
            code,
            bounds.static_applicable,
            bounds.gas_velocity_abs_upper_m_s,
            _continuous_mean_thermal_speed_lower(
                bounds.gas_temperature_lower_K, plan.gas_molecular_mass_kg
            ),
            plan.maximum_speed_ratio,
        )
    raise PhysicsEvaluationError(
        "thermophoresis applicability bounds do not match the resolved revision"
    )


def _prepare_ion_drag_applicability_context(
    plan: IonDragPlan | None,
    bounds: _IonDragRuntimeBounds | None,
    code: int,
) -> _IonDragApplicabilityContext:
    if isinstance(plan, PrescribedChargePolynomialIonDragPlan) and bounds is None:
        return _IonDragApplicabilityContext(
            code, _EMPTY_BOUND_APPLICABLE, _EMPTY_BOUND_SCALAR, 0.0, 0.0
        )
    if (plan is None or isinstance(plan, ElectricFieldDirectedImageIonDragPlan)) and bounds is None:
        return _IonDragApplicabilityContext(
            code,
            _EMPTY_BOUND_APPLICABLE,
            _EMPTY_BOUND_SCALAR,
            0.0,
            0.0,
        )
    if isinstance(plan, BarnesCollisionlessIonDragPlan) and isinstance(
        bounds, _BarnesIonDragBounds
    ):
        return _IonDragApplicabilityContext(
            code,
            bounds.static_applicable,
            bounds.positive_ion_velocity_abs_upper_m_s,
            _continuous_mean_thermal_speed_lower(
                bounds.positive_ion_temperature_lower_K,
                plan.positive_ion_mass_kg,
            ),
            plan.maximum_ion_drift_ratio,
        )
    if isinstance(plan, RelativeFlowScreenedIonDragPlan) and isinstance(
        bounds, _RelativeFlowScreenedIonDragBounds
    ):
        return _IonDragApplicabilityContext(
            code,
            _EMPTY_BOUND_APPLICABLE,
            bounds.positive_ion_velocity_abs_upper_m_s,
            0.0,
            plan.maximum_relative_ion_speed_m_s,
        )
    raise PhysicsEvaluationError("ion-drag applicability bounds do not match the revision")


def _prepare_lift_applicability_context(
    plan: LiftPlan | None,
    bounds: _LiftRuntimeBounds | None,
    code: int,
) -> _LiftApplicabilityContext:
    if isinstance(plan, PrescribedRotationalLiftPlan) and isinstance(bounds, _PrescribedLiftBounds):
        return _LiftApplicabilityContext(
            code,
            bounds.static_applicable,
            bounds.gas_velocity_abs_upper_m_s,
            0.0,
            0.0,
            _EMPTY_BOUND_SCALAR,
            _EMPTY_BOUND_SCALAR,
        )
    if plan is None and bounds is None and code == _PROOF_NONE:
        return _LiftApplicabilityContext(
            code,
            _EMPTY_BOUND_APPLICABLE,
            _EMPTY_BOUND_SCALAR,
            0.0,
            0.0,
            _EMPTY_BOUND_SCALAR,
            _EMPTY_BOUND_SCALAR,
        )
    if isinstance(plan, SaffmanLiftPlan) and isinstance(bounds, _SaffmanLiftBounds):
        return _LiftApplicabilityContext(
            code,
            bounds.static_applicable,
            bounds.gas_velocity_abs_upper_m_s,
            bounds.gas_density_upper_kg_m3,
            bounds.gas_dynamic_viscosity_lower_Pa_s,
            bounds.shear_reynolds_lower,
            bounds.shear_reynolds_upper,
        )
    if isinstance(plan, RarefiedVorticityLiftPlan) and isinstance(
        bounds, _RarefiedVorticityLiftBounds
    ):
        return _LiftApplicabilityContext(
            code,
            bounds.static_applicable,
            bounds.gas_velocity_abs_upper_m_s,
            0.0,
            0.0,
            _EMPTY_BOUND_SCALAR,
            _EMPTY_BOUND_SCALAR,
        )
    raise PhysicsEvaluationError("lift applicability bounds do not match the revision")


@njit(cache=True, fastmath=False, parallel=False, error_model="numpy")
def _drag_continuous_applicability_row(
    bounds: _DragApplicabilityContext,
    diameter: float,
    vx: float,
    vy: float,
) -> tuple[bool, np.uint8]:
    if bounds.code == _PROOF_DRAG_PRESCRIBED:
        valid = _continuous_velocity_is_finite(vx, vy) and vx >= 0.0 and vy >= 0.0
        return (
            valid,
            CONTINUOUS_APPLICABILITY_OK if valid else CONTINUOUS_APPLICABILITY_NUMERICAL_FAILURE,
        )
    if bounds.code == _PROOF_NONE:
        return True, CONTINUOUS_APPLICABILITY_OK
    ux, uy = bounds.flow_abs_upper_m_s[0], bounds.flow_abs_upper_m_s[1]
    if bounds.code == _PROOF_DRAG_STOKES:
        return _stokes_continuous_applicability_row(
            diameter,
            vx,
            vy,
            ux,
            uy,
            bounds.density_upper_kg_m3,
            bounds.viscosity_lower_Pa_s,
            bounds.mean_free_path_lower_m,
            bounds.mean_free_path_upper_m,
        )
    if bounds.code not in (_PROOF_DRAG_EPSTEIN, _PROOF_DRAG_FINITE):
        raise PhysicsEvaluationError("unresolved continuous drag proof")
    return _epstein_continuous_applicability_row(
        diameter,
        vx,
        vy,
        ux,
        uy,
        bounds.mean_free_path_lower_m,
        bounds.speed_limit_m_s,
    )


@njit(cache=True, fastmath=False, parallel=False, error_model="numpy")
def _aggregate_charge_continuous_applicability_row(
    vx: float,
    vy: float,
    ux: float,
    uy: float,
    speed_limit: float,
) -> tuple[bool, np.uint8]:
    applicable, status = _relative_speed_continuous_applicability_row(vx, vy, ux, uy, speed_limit)
    valid = (
        vx >= 0.0
        and vy >= 0.0
        and math.isfinite(ux)
        and math.isfinite(uy)
        and ux >= 0.0
        and uy >= 0.0
    )
    if not valid:
        return False, CONTINUOUS_APPLICABILITY_NUMERICAL_FAILURE
    return applicable, status


@njit(cache=True, fastmath=False, error_model="numpy")
def _oml_continuous_numerical_values_are_valid(
    radius: float,
    vx: float,
    vy: float,
    radius_ratio: float,
    drift_ratio: float,
) -> bool:
    return (
        math.isfinite(radius)
        and radius > 0.0
        and _continuous_velocity_is_finite(vx, vy)
        and vx >= 0.0
        and vy >= 0.0
        and math.isfinite(radius_ratio)
        and math.isfinite(drift_ratio)
    )


@njit(cache=True, fastmath=False, parallel=False, error_model="numpy")
def _charge_continuous_applicability_row(
    bounds: _ChargeApplicabilityContext,
    radius: float,
    vx: float,
    vy: float,
) -> tuple[bool, np.uint8]:
    if bounds.code in (_PROOF_NONE, _PROOF_CHARGE_PRESCRIBED):
        return True, CONTINUOUS_APPLICABILITY_OK
    ux, uy = bounds.positive_flow_abs_upper_m_s[0], bounds.positive_flow_abs_upper_m_s[1]
    if bounds.code in (
        _PROOF_CHARGE_TWO,
        _PROOF_CHARGE_THREE,
    ):
        applicable, status = _aggregate_charge_continuous_applicability_row(
            vx,
            vy,
            ux,
            uy,
            bounds.maximum_drift_or_speed,
        )
        if bounds.code == _PROOF_CHARGE_THREE:
            flow = bounds.negative_flow_abs_upper_m_s
            negative_applicable, negative_status = _aggregate_charge_continuous_applicability_row(
                vx,
                vy,
                flow[0],
                flow[1],
                bounds.maximum_drift_or_speed,
            )
            applicable = applicable and negative_applicable
            if negative_status != CONTINUOUS_APPLICABILITY_OK:
                status = CONTINUOUS_APPLICABILITY_NUMERICAL_FAILURE
        return applicable, status
    if bounds.code not in (_PROOF_CHARGE_OML, _PROOF_CHARGE_SHIFTED):
        raise PhysicsEvaluationError("unresolved continuous charge proof")
    radius_ratio = np.nextafter(radius / bounds.debye_length_lower_m, np.inf)
    speed = _outward_relative_speed(vx, vy, ux, uy)
    drift_ratio = np.nextafter(speed / bounds.thermal_speed_lower_m_s, np.inf)
    numerical_ok = _oml_continuous_numerical_values_are_valid(
        radius, vx, vy, radius_ratio, drift_ratio
    )
    status = (
        CONTINUOUS_APPLICABILITY_OK if numerical_ok else CONTINUOUS_APPLICABILITY_NUMERICAL_FAILURE
    )
    return (
        numerical_ok
        and radius_ratio <= OML_MAX_RADIUS_OVER_DEBYE
        and drift_ratio <= bounds.maximum_drift_or_speed
    ), status


@njit(cache=True, fastmath=False, parallel=False, error_model="numpy")
def _thermophoresis_continuous_applicability_row(
    bounds: _ThermophoresisApplicabilityContext,
    particle: int,
    vx: float,
    vy: float,
) -> tuple[bool, np.uint8]:
    if bounds.code == _PROOF_NONE:
        return True, CONTINUOUS_APPLICABILITY_OK
    if bounds.code == _PROOF_THERMO_TALBOT:
        return bounds.static_applicable[particle], CONTINUOUS_APPLICABILITY_OK
    if bounds.code != _PROOF_THERMO_WALDMANN:
        raise PhysicsEvaluationError("unresolved continuous thermophoresis proof")
    flow = bounds.flow_abs_upper_m_s
    return _drift_continuous_applicability_row(
        bounds.static_applicable[particle],
        vx,
        vy,
        flow[0],
        flow[1],
        bounds.thermal_speed_lower_m_s,
        bounds.maximum_speed_ratio,
    )


@njit(cache=True, fastmath=False, parallel=False, error_model="numpy")
def _ion_drag_continuous_applicability_row(
    bounds: _IonDragApplicabilityContext,
    particle: int,
    vx: float,
    vy: float,
) -> tuple[bool, np.uint8]:
    if bounds.code in (
        _PROOF_NONE,
        _PROOF_ION_IMAGE,
        _PROOF_ION_PRESCRIBED,
    ):
        return True, CONTINUOUS_APPLICABILITY_OK
    flow = bounds.flow_abs_upper_m_s
    if bounds.code == _PROOF_ION_RELATIVE:
        return _relative_speed_continuous_applicability_row(
            vx,
            vy,
            flow[0],
            flow[1],
            bounds.maximum_drift_or_speed,
        )
    if bounds.code != _PROOF_ION_BARNES:
        raise PhysicsEvaluationError("unresolved continuous ion proof")
    return _drift_continuous_applicability_row(
        bounds.static_applicable[particle],
        vx,
        vy,
        flow[0],
        flow[1],
        bounds.thermal_speed_lower_m_s,
        bounds.maximum_drift_or_speed,
    )


@njit(cache=True, fastmath=False, parallel=False, error_model="numpy")
def _lift_continuous_applicability_row(
    bounds: _LiftApplicabilityContext,
    particle: int,
    diameter: float,
    vx: float,
    vy: float,
) -> tuple[bool, np.uint8]:
    if bounds.code == _PROOF_NONE:
        return True, CONTINUOUS_APPLICABILITY_OK
    if bounds.code in (_PROOF_LIFT_RAREFIED, _PROOF_LIFT_PRESCRIBED):
        valid = _continuous_velocity_is_finite(vx, vy) and vx >= 0.0 and vy >= 0.0
        status = (
            CONTINUOUS_APPLICABILITY_OK if valid else CONTINUOUS_APPLICABILITY_NUMERICAL_FAILURE
        )
        return bounds.static_applicable[particle] and valid, status
    if bounds.code != _PROOF_LIFT_SAFFMAN:
        raise PhysicsEvaluationError("unresolved continuous lift proof")
    flow = bounds.flow_abs_upper_m_s
    return _saffman_continuous_applicability_row(
        bounds.static_applicable[particle],
        diameter,
        vx,
        vy,
        flow[0],
        flow[1],
        bounds.density_upper_kg_m3,
        bounds.viscosity_lower_Pa_s,
        bounds.shear_reynolds_lower[particle],
        bounds.shear_reynolds_upper[particle],
    )


@njit(cache=True, fastmath=False, parallel=False, error_model="numpy")
def evaluate_continuous_applicability_into(
    context: ContinuousApplicabilityContext,
    particle_index: Int64Array,
    velocity_abs_upper_m_s: FloatArray,
    applicable: BoolArray,
    status: UInt8Array,
) -> None:
    """Write one merged family verdict directly, without gathers or allocations."""

    count = particle_index.size
    if context.reject_negative_velocity and _has_finite_negative_velocity(velocity_abs_upper_m_s):
        raise PhysicsEvaluationError("velocity_abs_upper_m_s must be nonnegative")
    for row in range(count):
        particle = particle_index[row]
        vx, vy = velocity_abs_upper_m_s[row, 0], velocity_abs_upper_m_s[row, 1]
        if velocity_abs_upper_m_s.shape[1] == 3:
            # RZ speed certificates use a bound on the transverse magnitude,
            # never a projection of the actual physical stage velocity.
            vx = np.nextafter(math.hypot(vx, vy) * _LOCAL_BOUND_ROUNDOFF_FACTOR, np.inf)
            vy = velocity_abs_upper_m_s[row, 2]
        diameter = context.drag_diameter_m[particle]
        drag_app, row_status = _drag_continuous_applicability_row(context.drag, diameter, vx, vy)
        charge_app, charge_status = _charge_continuous_applicability_row(
            context.charge,
            context.electrostatic_radius_m[particle],
            vx,
            vy,
        )
        thermal_app, thermal_status = _thermophoresis_continuous_applicability_row(
            context.thermophoresis,
            particle,
            vx,
            vy,
        )
        ion_app, ion_status = _ion_drag_continuous_applicability_row(
            context.ion_drag, particle, vx, vy
        )
        lift_app, lift_status = _lift_continuous_applicability_row(
            context.lift, particle, diameter, vx, vy
        )
        applicable[row] = drag_app and charge_app and thermal_app and ion_app and lift_app
        if row_status == CONTINUOUS_APPLICABILITY_OK:
            row_status = charge_status
        if row_status == CONTINUOUS_APPLICABILITY_OK:
            row_status = thermal_status
        if row_status == CONTINUOUS_APPLICABILITY_OK:
            row_status = ion_status
        if row_status == CONTINUOUS_APPLICABILITY_OK:
            row_status = lift_status
        status[row] = row_status


@njit(cache=True, fastmath=False, parallel=False, error_model="numpy")
def charge_interval_inside_prepared_invariant_into(
    context: ContinuousApplicabilityContext,
    charge_lower_number: FloatArray,
    charge_upper_number: FloatArray,
    applicable: BoolArray,
    status: UInt8Array,
) -> None:
    """Merge ordered finite charge intervals and retain any preceding failure."""

    bounds = context.charge
    for row in range(charge_lower_number.size):
        lower, upper = charge_lower_number[row], charge_upper_number[row]
        finite_ordered = math.isfinite(lower) and math.isfinite(upper) and lower <= upper
        if not finite_ordered and status[row] == CONTINUOUS_APPLICABILITY_OK:
            status[row] = CONTINUOUS_APPLICABILITY_NUMERICAL_FAILURE
        inside = finite_ordered
        if bounds.code != _PROOF_NONE:
            inside = (
                inside
                and lower >= bounds.charge_number_lower
                and upper <= bounds.charge_number_upper
            )
        applicable[row] = applicable[row] and inside and status[row] == CONTINUOUS_APPLICABILITY_OK


def _prepare_charge_bounds(
    plan: PhysicsPlan,
    charge_number: FloatArray,
    electrostatic_radius_m: FloatArray,
    ranges: Mapping[str, PrimitiveRange],
) -> _ChargeRuntimeBounds | None:
    charge = plan.charge
    if charge is None:
        return None
    if isinstance(charge, PrescribedExponentialLinearChargePlan):
        return _prepare_prescribed_charge_bounds(charge, charge_number, ranges)
    electron_density = _positive_scalar_range(ranges, charge.electron_number_density_field)
    ion_density = _positive_scalar_range(ranges, charge.positive_ion_number_density_field)
    ion_velocity = _primitive_range(ranges, charge.positive_ion_velocity_field, 2)
    ion_velocity_abs_upper = np.nextafter(
        np.maximum(np.abs(ion_velocity.lower), np.abs(ion_velocity.upper)),
        np.inf,
    )
    _freeze(ion_velocity_abs_upper)
    common_arguments = {
        "initial_charge_number": charge_number,
        "electrostatic_radius_m": electrostatic_radius_m,
        "electron_number_density_lower_m3": float(electron_density.lower[0]),
        "electron_number_density_upper_m3": float(electron_density.upper[0]),
        "positive_ion_number_density_lower_m3": float(ion_density.lower[0]),
        "positive_ion_number_density_upper_m3": float(ion_density.upper[0]),
    }
    if isinstance(charge, AggregateRelativeDriftChargePlan):
        electron_voltage = _positive_scalar_range(ranges, charge.electron_thermal_voltage_field)
        ion_voltage = _positive_scalar_range(ranges, charge.positive_ion_thermal_voltage_field)
        ion_mass = _positive_scalar_range(ranges, charge.effective_positive_ion_mass_field)
        screening_length = _positive_scalar_range(ranges, charge.screening_length_field)
        aggregate_arguments = {
            **common_arguments,
            "electron_thermal_voltage_lower_V": float(electron_voltage.lower[0]),
            "electron_thermal_voltage_upper_V": float(electron_voltage.upper[0]),
            "positive_ion_thermal_voltage_lower_V": float(ion_voltage.lower[0]),
            "positive_ion_thermal_voltage_upper_V": float(ion_voltage.upper[0]),
            "effective_positive_ion_mass_lower_kg": float(ion_mass.lower[0]),
            "effective_positive_ion_mass_upper_kg": float(ion_mass.upper[0]),
            "screening_length_lower_m": float(screening_length.lower[0]),
            "screening_length_upper_m": float(screening_length.upper[0]),
            "maximum_relative_ion_speed_m_s": charge.maximum_relative_ion_speed_m_s,
        }
        if not charge.has_negative_ion_current:
            bounds = aggregate_relative_drift_global_bounds(**aggregate_arguments)
            return _AggregateChargeRuntimeBounds(
                bounds,
                ion_velocity_abs_upper,
                _EMPTY_VECTOR,
            )
        negative_density = _primitive_range(
            ranges, cast(str, charge.negative_ion_number_density_field), 1
        )
        negative_voltage = _positive_scalar_range(
            ranges, cast(str, charge.negative_ion_thermal_voltage_field)
        )
        negative_mass = _positive_scalar_range(
            ranges, cast(str, charge.effective_negative_ion_mass_field)
        )
        negative_velocity = _primitive_range(
            ranges, cast(str, charge.negative_ion_velocity_field), 2
        )
        negative_velocity_abs_upper = np.nextafter(
            np.maximum(np.abs(negative_velocity.lower), np.abs(negative_velocity.upper)),
            np.inf,
        )
        _freeze(negative_velocity_abs_upper)
        bounds = aggregate_relative_drift_three_current_global_bounds(
            **aggregate_arguments,
            negative_ion_number_density_lower_m3=float(negative_density.lower[0]),
            negative_ion_number_density_upper_m3=float(negative_density.upper[0]),
            negative_ion_thermal_voltage_lower_V=float(negative_voltage.lower[0]),
            negative_ion_thermal_voltage_upper_V=float(negative_voltage.upper[0]),
            effective_negative_ion_mass_lower_kg=float(negative_mass.lower[0]),
            effective_negative_ion_mass_upper_kg=float(negative_mass.upper[0]),
        )
        return _AggregateChargeRuntimeBounds(
            bounds,
            ion_velocity_abs_upper,
            negative_velocity_abs_upper,
        )

    electron_temperature = _positive_scalar_range(ranges, charge.electron_temperature_field)
    ion_temperature = _positive_scalar_range(ranges, charge.positive_ion_temperature_field)
    bound_arguments = {
        **common_arguments,
        "electron_temperature_lower_K": float(electron_temperature.lower[0]),
        "electron_temperature_upper_K": float(electron_temperature.upper[0]),
        "positive_ion_temperature_lower_K": float(ion_temperature.lower[0]),
        "positive_ion_temperature_upper_K": float(ion_temperature.upper[0]),
        "positive_ion_mass_kg": charge.positive_ion_mass_kg,
    }
    if charge.revision == "oml_stationary_maxwellian_debye_huckel_v1":
        bounds = oml_stationary_global_bounds(**bound_arguments)
    elif charge.revision == "oml_shifted_maxwellian_single_ion_negative_debye_huckel_v1":
        if charge.maximum_ion_drift_ratio is None:
            raise PhysicsEvaluationError("shifted-Maxwellian OML drift bound was not resolved")
        bounds = oml_shifted_maxwellian_global_bounds(
            **bound_arguments,
            maximum_ion_drift_ratio=charge.maximum_ion_drift_ratio,
        )
    else:
        raise PhysicsEvaluationError("continuous charge revision was not resolved")
    return _OmlRuntimeBounds(
        bounds,
        ion_velocity_abs_upper,
        float(ion_temperature.lower[0]),
    )


def _prepare_prescribed_charge_bounds(
    model: PrescribedExponentialLinearChargePlan,
    charge_number: FloatArray,
    ranges: Mapping[str, PrimitiveRange],
) -> _PrescribedChargeRuntimeBounds:
    values = [
        _primitive_range(ranges, name, 1)
        for name in (
            model.electron_exponent_offset_field,
            model.electron_charge_slope_field,
            model.ion_rate_field,
            model.ion_charge_slope_field,
        )
    ]
    intervals = [(float(value.lower[0]), float(value.upper[0])) for value in values]
    bound = prescribed_exponential_linear_global_bounds(
        charge_number, model.electron_rate_reference_number_s, *intervals
    )
    return _PrescribedChargeRuntimeBounds(bound)


def _prepare_drag_bounds(
    plan: PhysicsPlan,
    mass_kg: FloatArray,
    drag_diameter_m: FloatArray,
    ranges: Mapping[str, PrimitiveRange],
) -> _DragBounds | None:
    drag = plan.drag
    if drag is None:
        return None
    if isinstance(drag, PrescribedLinearFrictionPlan):
        beta = _positive_scalar_range(ranges, drag.friction_coefficient_field)
        velocity = _primitive_range(ranges, drag.gas_velocity_field, 2)
        rate = np.nextafter(float(beta.upper[0]) / mass_kg * _LOCAL_BOUND_ROUNDOFF_FACTOR, np.inf)
        target = np.nextafter(np.maximum(np.abs(velocity.lower), np.abs(velocity.upper)), np.inf)
        if not bool(np.isfinite(rate).all()):
            raise PhysicsEvaluationError("prescribed friction rate bound is not finite")
        _freeze(rate, target)
        return _PrescribedDragBounds(rate, target)
    velocity = _primitive_range(ranges, drag.gas_velocity_field, 2)
    target_abs = np.nextafter(np.maximum(np.abs(velocity.lower), np.abs(velocity.upper)), np.inf)

    if isinstance(drag, EpsteinDragPlan):
        density = _positive_scalar_range(ranges, drag.gas_density_field)
        temperature = _positive_scalar_range(ranges, drag.gas_temperature_field)
        mean_free_path = _positive_scalar_range(ranges, drag.gas_mean_free_path_field)
        count = int(mass_kg.size)
        rate, _, _ = epstein_rate_s_inv(
            mass_kg=mass_kg,
            drag_diameter_m=drag_diameter_m,
            gas_density_kg_m3=np.full(count, float(density.upper[0]), dtype=np.float64),
            gas_temperature_K=np.full(count, float(temperature.upper[0]), dtype=np.float64),
            gas_molecular_mass_kg=drag.gas_molecular_mass_kg,
            delta=drag.delta,
        )
        rate = np.nextafter(rate, np.inf)
        _freeze(rate, target_abs)
        return _EpsteinBounds(
            rate,
            target_abs,
            float(temperature.lower[0]),
            float(mean_free_path.lower[0]),
            float(np.max(rate)),
        )

    if isinstance(drag, FiniteSpeedEpsteinDragPlan):
        density = _positive_scalar_range(ranges, drag.gas_density_field)
        temperature = _positive_scalar_range(ranges, drag.gas_temperature_field)
        mean_free_path = _positive_scalar_range(ranges, drag.gas_mean_free_path_field)
        count = int(mass_kg.size)
        base_rate, _, _ = epstein_rate_s_inv(
            mass_kg=mass_kg,
            drag_diameter_m=drag_diameter_m,
            gas_density_kg_m3=np.full(count, float(density.upper[0]), dtype=np.float64),
            gas_temperature_K=np.full(count, float(temperature.upper[0]), dtype=np.float64),
            gas_molecular_mass_kg=drag.gas_molecular_mass_kg,
            delta=1.0,
        )
        specular_rate, specular_lipschitz = epstein_finite_speed_factors(
            np.asarray([drag.maximum_speed_ratio], dtype=np.float64)
        )
        diffuse_factor = drag.diffuse_reflection_fraction * math.pi / 8.0
        with np.errstate(over="ignore", invalid="ignore"):
            rate = np.nextafter(
                base_rate * np.nextafter(specular_rate[0] + diffuse_factor, np.inf),
                np.inf,
            )
            lipschitz = np.nextafter(
                float(np.max(base_rate))
                * np.nextafter(specular_lipschitz[0] + diffuse_factor, np.inf),
                np.inf,
            )
        if not bool(np.isfinite(rate).all()) or not math.isfinite(lipschitz):
            raise PhysicsEvaluationError("finite-speed Epstein global bound is not finite")
        _freeze(rate, target_abs)
        return _EpsteinBounds(
            rate,
            target_abs,
            float(temperature.lower[0]),
            float(mean_free_path.lower[0]),
            lipschitz,
        )

    viscosity = _positive_scalar_range(ranges, drag.gas_dynamic_viscosity_field)
    mean_free_path = _positive_scalar_range(ranges, drag.gas_mean_free_path_field)
    density = _positive_scalar_range(ranges, drag.gas_density_field)
    rate = stokes_cunningham_rate_upper_s_inv(
        mass_kg=mass_kg,
        drag_diameter_m=drag_diameter_m,
        gas_dynamic_viscosity_upper_Pa_s=float(viscosity.upper[0]),
        gas_mean_free_path_lower_m=float(mean_free_path.lower[0]),
    )
    _freeze(rate, target_abs)
    return _StokesCunninghamBounds(
        rate,
        target_abs,
        float(density.upper[0]),
        float(viscosity.lower[0]),
        float(mean_free_path.lower[0]),
        float(mean_free_path.upper[0]),
    )


def _prepare_thermophoresis_bounds(
    plan: PhysicsPlan,
    mass_kg: FloatArray,
    drag_diameter_m: FloatArray,
    ranges: Mapping[str, PrimitiveRange],
) -> tuple[_ThermophoresisRuntimeBounds | None, FloatArray | None]:
    thermophoresis = plan.thermophoresis
    if thermophoresis is None:
        return None, None
    if isinstance(thermophoresis, TalbotThermophoresisPlan):
        temperature = _positive_scalar_range(ranges, thermophoresis.gas_temperature_field)
        gradient = _primitive_range(ranges, thermophoresis.gas_temperature_gradient_field, 2)
        density = _positive_scalar_range(ranges, thermophoresis.gas_density_field)
        viscosity = _positive_scalar_range(ranges, thermophoresis.gas_dynamic_viscosity_field)
        conductivity = _positive_scalar_range(ranges, thermophoresis.gas_thermal_conductivity_field)
        mean_free_path = _positive_scalar_range(ranges, thermophoresis.gas_mean_free_path_field)
        gradient_abs_upper = np.nextafter(
            np.maximum(np.abs(gradient.lower), np.abs(gradient.upper)), np.inf
        )
        prepared = talbot_thermophoresis_global_bounds(
            mass_kg=mass_kg,
            drag_diameter_m=drag_diameter_m,
            gas_temperature_lower_K=float(temperature.lower[0]),
            gas_temperature_gradient_abs_upper_K_m=gradient_abs_upper,
            gas_dynamic_viscosity_upper_Pa_s=float(viscosity.upper[0]),
            gas_density_lower_kg_m3=float(density.lower[0]),
            gas_thermal_conductivity_lower_W_m_K=float(conductivity.lower[0]),
            gas_thermal_conductivity_upper_W_m_K=float(conductivity.upper[0]),
            gas_mean_free_path_lower_m=float(mean_free_path.lower[0]),
            gas_mean_free_path_upper_m=float(mean_free_path.upper[0]),
            particle_thermal_conductivity_W_m_K=(
                thermophoresis.particle_thermal_conductivity_W_m_K
            ),
            thermal_slip_coefficient=thermophoresis.thermal_slip_coefficient,
            momentum_exchange_coefficient=thermophoresis.momentum_exchange_coefficient,
            thermal_exchange_coefficient=thermophoresis.thermal_exchange_coefficient,
        )
        prepared.static_applicable.setflags(write=False)
        return _TalbotBounds(prepared.static_applicable), prepared.acceleration_abs_upper_m_s2
    gas_velocity = _primitive_range(ranges, thermophoresis.gas_velocity_field, 2)
    temperature = _positive_scalar_range(ranges, thermophoresis.gas_temperature_field)
    heat_flux = _primitive_range(
        ranges,
        thermophoresis.gas_translational_heat_flux_field,
        2,
    )
    mean_free_path = _positive_scalar_range(
        ranges,
        thermophoresis.gas_mean_free_path_field,
    )
    heat_flux_abs_upper = np.nextafter(
        np.maximum(np.abs(heat_flux.lower), np.abs(heat_flux.upper)),
        np.inf,
    )
    prepared = waldmann_gallis_global_bounds(
        mass_kg=mass_kg,
        drag_diameter_m=drag_diameter_m,
        gas_temperature_lower_K=float(temperature.lower[0]),
        gas_translational_heat_flux_abs_upper_W_m2=heat_flux_abs_upper,
        gas_mean_free_path_lower_m=float(mean_free_path.lower[0]),
        gas_molecular_mass_kg=thermophoresis.gas_molecular_mass_kg,
    )
    gas_velocity_abs_upper = np.nextafter(
        np.maximum(np.abs(gas_velocity.lower), np.abs(gas_velocity.upper)),
        np.inf,
    )
    prepared.static_applicable.setflags(write=False)
    _freeze(gas_velocity_abs_upper)
    return (
        _WaldmannGallisBounds(
            prepared.static_applicable,
            gas_velocity_abs_upper,
            float(temperature.lower[0]),
        ),
        prepared.acceleration_abs_upper_m_s2,
    )


def _prepare_ion_drag_bounds(
    plan: PhysicsPlan,
    mass_kg: FloatArray,
    electrostatic_radius_m: FloatArray,
    charge_number: FloatArray,
    charge_bounds: _ChargeRuntimeBounds | None,
    ranges: Mapping[str, PrimitiveRange],
) -> tuple[_IonDragRuntimeBounds | None, FloatArray | None]:
    ion_drag = plan.ion_drag
    if ion_drag is None:
        return None, None
    charge_lower, charge_upper = _ion_drag_charge_interval(charge_number, charge_bounds)
    if isinstance(ion_drag, PrescribedChargePolynomialIonDragPlan):
        coefficients = [
            _primitive_range(ranges, name, 2)
            for name in (
                ion_drag.constant_force_field,
                ion_drag.linear_charge_force_field,
                ion_drag.quadratic_charge_force_field,
            )
        ]
        bounds = [np.maximum(np.abs(value.lower), np.abs(value.upper)) for value in coefficients]
        z = np.maximum(np.abs(charge_lower), np.abs(charge_upper))[:, None]
        with np.errstate(over="ignore", invalid="ignore"):
            acceleration = (bounds[0] + z * bounds[1] + z * z * bounds[2]) / mass_kg[:, None]
            acceleration = np.nextafter(acceleration * _LOCAL_BOUND_ROUNDOFF_FACTOR, np.inf)
        if not bool(np.isfinite(acceleration).all()):
            raise PhysicsEvaluationError("prescribed ion force bound is not finite")
        return None, acceleration
    if isinstance(ion_drag, BarnesCollisionlessIonDragPlan):
        return _prepare_barnes_ion_drag_bounds(
            ion_drag,
            mass_kg,
            electrostatic_radius_m,
            charge_lower,
            charge_upper,
            ranges,
        )
    ion_density = _positive_scalar_range(
        ranges,
        ion_drag.positive_ion_number_density_field,
    )
    ion_voltage = _positive_scalar_range(
        ranges,
        ion_drag.positive_ion_thermal_voltage_field,
    )
    ion_velocity = _primitive_range(ranges, ion_drag.positive_ion_velocity_field, 2)
    ion_velocity_abs_upper = np.nextafter(
        np.maximum(np.abs(ion_velocity.lower), np.abs(ion_velocity.upper)),
        np.inf,
    )
    ion_mass = _positive_scalar_range(ranges, ion_drag.effective_positive_ion_mass_field)
    if isinstance(ion_drag, RelativeFlowScreenedIonDragPlan):
        screening = _positive_scalar_range(ranges, ion_drag.screening_length_field)
        mean_free_path = _positive_scalar_range(
            ranges,
            ion_drag.ion_neutral_mean_free_path_field,
        )
        acceleration = relative_flow_screened_ion_drag_global_bound(
            mass_kg=mass_kg,
            electrostatic_radius_m=electrostatic_radius_m,
            charge_number_lower=charge_lower,
            charge_number_upper=charge_upper,
            positive_ion_number_density_upper_m3=float(ion_density.upper[0]),
            positive_ion_thermal_voltage_lower_V=float(ion_voltage.lower[0]),
            positive_ion_thermal_voltage_upper_V=float(ion_voltage.upper[0]),
            effective_positive_ion_mass_lower_kg=float(ion_mass.lower[0]),
            effective_positive_ion_mass_upper_kg=float(ion_mass.upper[0]),
            screening_length_upper_m=float(screening.upper[0]),
            ion_neutral_mean_free_path_upper_m=float(mean_free_path.upper[0]),
            maximum_relative_ion_speed_m_s=ion_drag.maximum_relative_ion_speed_m_s,
        )
        _freeze(ion_velocity_abs_upper)
        return _RelativeFlowScreenedIonDragBounds(ion_velocity_abs_upper), acceleration

    electron_voltage = _positive_scalar_range(
        ranges,
        ion_drag.electron_thermal_voltage_field,
    )
    acceleration = electric_field_directed_image_ion_drag_global_bound(
        mass_kg=mass_kg,
        electrostatic_radius_m=electrostatic_radius_m,
        charge_number_lower=charge_lower,
        charge_number_upper=charge_upper,
        positive_ion_number_density_lower_m3=float(ion_density.lower[0]),
        positive_ion_number_density_upper_m3=float(ion_density.upper[0]),
        electron_thermal_voltage_upper_V=float(electron_voltage.upper[0]),
        positive_ion_thermal_voltage_lower_V=float(ion_voltage.lower[0]),
        positive_ion_thermal_voltage_upper_V=float(ion_voltage.upper[0]),
        positive_ion_velocity_abs_upper_m_s=ion_velocity_abs_upper,
        effective_positive_ion_mass_lower_kg=float(ion_mass.lower[0]),
        effective_positive_ion_mass_upper_kg=float(ion_mass.upper[0]),
    )
    return None, acceleration


def _ion_drag_charge_interval(
    charge_number: FloatArray,
    charge_bounds: _ChargeRuntimeBounds | None,
) -> tuple[FloatArray, FloatArray]:
    if charge_bounds is None:
        return charge_number, charge_number
    count = int(charge_number.size)
    return (
        np.full(count, charge_bounds.model.charge_number_lower, dtype=np.float64),
        np.full(count, charge_bounds.model.charge_number_upper, dtype=np.float64),
    )


def _prepare_barnes_ion_drag_bounds(
    ion_drag: BarnesCollisionlessIonDragPlan,
    mass_kg: FloatArray,
    electrostatic_radius_m: FloatArray,
    charge_lower: FloatArray,
    charge_upper: FloatArray,
    ranges: Mapping[str, PrimitiveRange],
) -> tuple[_BarnesIonDragBounds, FloatArray]:
    electron_density = _positive_scalar_range(
        ranges,
        ion_drag.electron_number_density_field,
    )
    ion_density = _positive_scalar_range(
        ranges,
        ion_drag.positive_ion_number_density_field,
    )
    electron_temperature = _positive_scalar_range(
        ranges,
        ion_drag.electron_temperature_field,
    )
    ion_temperature = _positive_scalar_range(
        ranges,
        ion_drag.positive_ion_temperature_field,
    )
    ion_velocity = _primitive_range(ranges, ion_drag.positive_ion_velocity_field, 2)
    mean_free_path = _positive_scalar_range(
        ranges,
        ion_drag.ion_neutral_mean_free_path_field,
    )
    prepared = barnes_collisionless_global_bounds(
        mass_kg=mass_kg,
        electrostatic_radius_m=electrostatic_radius_m,
        charge_number_lower=charge_lower,
        charge_number_upper=charge_upper,
        electron_number_density_lower_m3=float(electron_density.lower[0]),
        electron_number_density_upper_m3=float(electron_density.upper[0]),
        positive_ion_number_density_lower_m3=float(ion_density.lower[0]),
        positive_ion_number_density_upper_m3=float(ion_density.upper[0]),
        electron_temperature_lower_K=float(electron_temperature.lower[0]),
        electron_temperature_upper_K=float(electron_temperature.upper[0]),
        positive_ion_temperature_lower_K=float(ion_temperature.lower[0]),
        positive_ion_temperature_upper_K=float(ion_temperature.upper[0]),
        ion_neutral_mean_free_path_lower_m=float(mean_free_path.lower[0]),
        positive_ion_mass_kg=ion_drag.positive_ion_mass_kg,
        maximum_ion_drift_ratio=ion_drag.maximum_ion_drift_ratio,
    )
    ion_velocity_abs_upper = np.nextafter(
        np.maximum(np.abs(ion_velocity.lower), np.abs(ion_velocity.upper)),
        np.inf,
    )
    prepared.static_applicable.setflags(write=False)
    _freeze(ion_velocity_abs_upper)
    return (
        _BarnesIonDragBounds(
            prepared.static_applicable,
            ion_velocity_abs_upper,
            prepared.positive_ion_temperature_lower_K,
        ),
        prepared.acceleration_abs_upper_m_s2,
    )


def _prepare_dielectrophoresis_acceleration_bound(
    dielectrophoresis: QuasistaticSphericalDielectrophoresisPlan | None,
    mass_kg: FloatArray,
    electrostatic_radius_m: FloatArray,
    ranges: Mapping[str, PrimitiveRange],
) -> FloatArray | None:
    if dielectrophoresis is None:
        return None
    # A derived radius can round to the immediate float64 successor of the
    # independently serialized certified cap.  Treat that single successor as
    # the cap's outward-rounded representation; any larger value remains an
    # applicability error.
    certified_radius_upper_m = math.nextafter(
        dielectrophoresis.maximum_point_dipole_radius_m,
        math.inf,
    )
    if bool((electrostatic_radius_m > certified_radius_upper_m).any()):
        raise PhysicsEvaluationError(
            "DEP electrostatic radius exceeds maximum_point_dipole_radius_m"
        )
    gradient = _primitive_range(
        ranges,
        dielectrophoresis.gradient_mean_e_squared_field,
        2,
    )
    gradient_abs_upper = np.nextafter(
        np.maximum(np.abs(gradient.lower), np.abs(gradient.upper)),
        np.inf,
    )
    return quasistatic_spherical_dep_acceleration_abs_upper(
        mass_kg=mass_kg,
        electrostatic_radius_m=electrostatic_radius_m,
        gradient_mean_e_squared_abs_upper_V2_m3=gradient_abs_upper,
        medium_relative_permittivity=dielectrophoresis.medium_relative_permittivity,
        real_clausius_mossotti_factor=(dielectrophoresis.real_clausius_mossotti_factor),
    )


def _prepare_lift_bounds(
    lift: LiftPlan | None,
    mass_kg: FloatArray,
    drag_diameter_m: FloatArray,
    ranges: Mapping[str, PrimitiveRange],
) -> _LiftRuntimeBounds | None:
    if lift is None:
        return None
    if isinstance(lift, PrescribedRotationalLiftPlan):
        rotation = _primitive_range(ranges, lift.rotation_coefficient_field, 1)
        velocity = _primitive_range(ranges, lift.gas_velocity_field, 2)
        rate = np.nextafter(
            max(abs(rotation.lower[0]), abs(rotation.upper[0]))
            / mass_kg
            * _LOCAL_BOUND_ROUNDOFF_FACTOR,
            np.inf,
        )
        target = np.nextafter(np.maximum(np.abs(velocity.lower), np.abs(velocity.upper)), np.inf)
        if not bool(np.isfinite(rate).all()):
            raise PhysicsEvaluationError("prescribed rotation rate bound is not finite")
        applicable = np.ones(mass_kg.size, dtype=np.bool_)
        _freeze(rate, target)
        applicable.setflags(write=False)
        return _PrescribedLiftBounds(rate, target, applicable)
    if isinstance(lift, SaffmanLiftPlan):
        gas_velocity = _primitive_range(ranges, lift.gas_velocity_field, 2)
        gas_density = _positive_scalar_range(ranges, lift.gas_density_field)
        viscosity = _positive_scalar_range(ranges, lift.gas_dynamic_viscosity_field)
        mean_free_path = _positive_scalar_range(ranges, lift.gas_mean_free_path_field)
        vorticity = _primitive_range(ranges, lift.out_of_plane_gas_vorticity_field, 1)
        gas_velocity_abs_upper = np.nextafter(
            np.maximum(np.abs(gas_velocity.lower), np.abs(gas_velocity.upper)), np.inf
        )
        vorticity_abs_upper_raw = float(max(abs(vorticity.lower[0]), abs(vorticity.upper[0])))
        vorticity_abs_upper = (
            0.0
            if vorticity_abs_upper_raw == 0.0
            else math.nextafter(vorticity_abs_upper_raw, math.inf)
        )
        if vorticity.lower[0] > 0.0:
            vorticity_abs_lower = math.nextafter(float(vorticity.lower[0]), 0.0)
        elif vorticity.upper[0] < 0.0:
            vorticity_abs_lower = math.nextafter(float(abs(vorticity.upper[0])), 0.0)
        else:
            vorticity_abs_lower = 0.0
        prepared = saffman_lift_global_bounds(
            mass_kg=mass_kg,
            drag_diameter_m=drag_diameter_m,
            gas_density_lower_kg_m3=float(gas_density.lower[0]),
            gas_density_upper_kg_m3=float(gas_density.upper[0]),
            gas_dynamic_viscosity_lower_Pa_s=float(viscosity.lower[0]),
            gas_dynamic_viscosity_upper_Pa_s=float(viscosity.upper[0]),
            gas_mean_free_path_upper_m=float(mean_free_path.upper[0]),
            out_of_plane_gas_vorticity_abs_lower_s_inv=vorticity_abs_lower,
            out_of_plane_gas_vorticity_abs_upper_s_inv=vorticity_abs_upper,
            gas_velocity_abs_upper_m_s=gas_velocity_abs_upper,
        )
        _freeze(
            prepared.coupling_rate_abs_upper_s_inv,
            prepared.gas_velocity_abs_upper_m_s,
            prepared.shear_reynolds_lower,
            prepared.shear_reynolds_upper,
        )
        prepared.static_applicable.setflags(write=False)
        return _SaffmanLiftBounds(
            prepared.coupling_rate_abs_upper_s_inv,
            prepared.gas_velocity_abs_upper_m_s,
            prepared.shear_reynolds_lower,
            prepared.shear_reynolds_upper,
            prepared.static_applicable,
            float(gas_density.upper[0]),
            float(viscosity.lower[0]),
        )
    gas_velocity = _primitive_range(ranges, lift.gas_velocity_field, 2)
    gas_density = _positive_scalar_range(ranges, lift.gas_density_field)
    mean_free_path = _positive_scalar_range(ranges, lift.gas_mean_free_path_field)
    vorticity = _primitive_range(ranges, lift.azimuthal_gas_vorticity_field, 1)
    gas_velocity_abs_upper = np.nextafter(
        np.maximum(np.abs(gas_velocity.lower), np.abs(gas_velocity.upper)),
        np.inf,
    )
    vorticity_abs_upper = math.nextafter(
        float(max(abs(vorticity.lower[0]), abs(vorticity.upper[0]))),
        math.inf,
    )
    prepared = rarefied_vorticity_lift_global_bounds(
        mass_kg=mass_kg,
        drag_diameter_m=drag_diameter_m,
        gas_density_upper_kg_m3=float(gas_density.upper[0]),
        gas_mean_free_path_lower_m=float(mean_free_path.lower[0]),
        gas_mean_free_path_upper_m=float(mean_free_path.upper[0]),
        azimuthal_gas_vorticity_abs_upper_s_inv=vorticity_abs_upper,
        gas_velocity_abs_upper_m_s=gas_velocity_abs_upper,
        lift_coefficient=lift.lift_coefficient,
    )
    _freeze(
        prepared.coupling_rate_abs_upper_s_inv,
        prepared.gas_velocity_abs_upper_m_s,
    )
    prepared.static_applicable.setflags(write=False)
    return _RarefiedVorticityLiftBounds(
        prepared.coupling_rate_abs_upper_s_inv,
        prepared.gas_velocity_abs_upper_m_s,
        prepared.static_applicable,
    )


def _prepare_external_acceleration_bound(
    plan: PhysicsPlan,
    mass_kg: FloatArray,
    displaced_volume_m3: FloatArray,
    charge_number: FloatArray,
    charge_bounds: _ChargeRuntimeBounds | None,
    ion_drag_acceleration_abs_upper_m_s2: FloatArray | None,
    thermophoresis_acceleration_abs_upper_m_s2: FloatArray | None,
    dielectrophoresis_acceleration_abs_upper_m_s2: FloatArray | None,
    ranges: Mapping[str, PrimitiveRange],
) -> tuple[FloatArray, set[str]]:
    external = np.zeros((mass_kg.size, 2), dtype=np.float64)
    proven: set[str] = set()
    electric = plan.electric
    if electric is not None:
        field = _primitive_range(ranges, electric.electric_field, 2)
        field_abs = np.nextafter(np.maximum(np.abs(field.lower), np.abs(field.upper)), np.inf)
        electric_charge = charge_number
        if charge_bounds is not None:
            maximum_abs_charge = max(
                abs(charge_bounds.model.charge_number_lower),
                abs(charge_bounds.model.charge_number_upper),
            )
            electric_charge = np.full(charge_number.size, maximum_abs_charge, dtype=np.float64)
        if electric.maximum_abs_charge_number is not None:
            electric_charge = np.clip(
                electric_charge,
                -electric.maximum_abs_charge_number,
                electric.maximum_abs_charge_number,
            )
        contribution = electric_acceleration_abs_upper(
            charge_number=electric_charge,
            mass_kg=mass_kg,
            electric_field_abs_upper_V_m=field_abs,
        )
        external = np.nextafter(external + contribution, np.inf)
        proven.add("electric")
    gravity = plan.gravity_buoyancy
    if gravity is not None:
        density = _positive_scalar_range(ranges, gravity.gas_density_field)
        contribution = gravity_buoyancy_acceleration_abs_upper(
            mass_kg=mass_kg,
            displaced_volume_m3=displaced_volume_m3,
            gas_density_lower_kg_m3=float(density.lower[0]),
            gas_density_upper_kg_m3=float(density.upper[0]),
            gravity_m_s2=_gravity_rz_components(gravity.gravity_m_s2),
        )
        external = np.nextafter(external + contribution, np.inf)
        proven.add("gravity_buoyancy")
    if ion_drag_acceleration_abs_upper_m_s2 is not None:
        external = np.nextafter(external + ion_drag_acceleration_abs_upper_m_s2, np.inf)
        proven.add("ion_drag")
    if thermophoresis_acceleration_abs_upper_m_s2 is not None:
        external = np.nextafter(
            external + thermophoresis_acceleration_abs_upper_m_s2,
            np.inf,
        )
        proven.add("thermophoresis")
    if dielectrophoresis_acceleration_abs_upper_m_s2 is not None:
        external = np.nextafter(
            external + dielectrophoresis_acceleration_abs_upper_m_s2,
            np.inf,
        )
        proven.add("dielectrophoresis")
    if not bool(np.isfinite(external).all()):
        raise PhysicsEvaluationError("force enclosure contains a non-finite bound")
    return external, proven


def _gravity_rz_components(vector: tuple[float, ...]) -> tuple[float, float]:
    """RZ certificate for the explicitly axial Cartesian XYZ gravity profile."""
    return (0.0, vector[2]) if len(vector) == 3 else (vector[0], vector[1])


def _prepare_localizable_external_base(
    plan: PhysicsPlan,
    mass_kg: FloatArray,
    displaced_volume_m3: FloatArray,
    thermophoresis_acceleration_abs_upper_m_s2: FloatArray | None,
    dielectrophoresis_acceleration_abs_upper_m_s2: FloatArray | None,
    ranges: Mapping[str, PrimitiveRange],
) -> FloatArray | None:
    """Prepare force terms unchanged by local charge/ion-flow tightening."""

    ion_drag = plan.ion_drag
    localizable = ion_drag is None or isinstance(ion_drag, RelativeFlowScreenedIonDragPlan)
    if not localizable or (plan.electric is None and ion_drag is None):
        return None
    result = np.zeros((mass_kg.size, 2), dtype=np.float64)
    gravity = plan.gravity_buoyancy
    if gravity is not None:
        density = _positive_scalar_range(ranges, gravity.gas_density_field)
        contribution = gravity_buoyancy_acceleration_abs_upper(
            mass_kg=mass_kg,
            displaced_volume_m3=displaced_volume_m3,
            gas_density_lower_kg_m3=float(density.lower[0]),
            gas_density_upper_kg_m3=float(density.upper[0]),
            gravity_m_s2=_gravity_rz_components(gravity.gravity_m_s2),
        )
        result = np.nextafter(result + contribution, np.inf)
    if thermophoresis_acceleration_abs_upper_m_s2 is not None:
        result = np.nextafter(
            result + thermophoresis_acceleration_abs_upper_m_s2,
            np.inf,
        )
    if dielectrophoresis_acceleration_abs_upper_m_s2 is not None:
        result = np.nextafter(
            result + dielectrophoresis_acceleration_abs_upper_m_s2,
            np.inf,
        )
    if not bool(np.isfinite(result).all()):
        raise PhysicsEvaluationError("localizable force base contains a non-finite bound")
    return result


def _constant_acceleration(
    plan: PhysicsPlan,
    coordinate_system: CoordinateSystem,
    count: int,
    mass_kg: FloatArray,
    electrostatic_radius_m: FloatArray,
    displaced_volume_m3: FloatArray,
    charge_number: FloatArray,
    ranges: Mapping[str, PrimitiveRange],
) -> FloatArray | None:
    """Prove a truly Cartesian-constant sum before selecting an exact proposal."""
    if coordinate_system != "cartesian_xy":
        if plan.state_dimension != 3 or not _constant_axial_rz_inputs(plan, ranges):
            return None
    components = _constant_acceleration_components(
        plan, count, mass_kg, electrostatic_radius_m, displaced_volume_m3, charge_number, ranges
    )
    if components is None or plan.state_dimension == 2:
        return components
    result = np.zeros((count, 3), dtype=np.float64)
    result[:, 2] = components[:, 1]
    return result


def _constant_axial_rz_inputs(plan: PhysicsPlan, ranges: Mapping[str, PrimitiveRange]) -> bool:
    """A constant nonzero radial field rotates, even when its nodal values agree."""
    vector_names = []
    if plan.electric is not None:
        vector_names.append(plan.electric.electric_field)
    if plan.dielectrophoresis is not None:
        vector_names.append(plan.dielectrophoresis.gradient_mean_e_squared_field)
    for name in vector_names:
        constant = ranges[name].constant
        if constant is None or constant[0] != 0.0:
            return False
    return True


def _constant_acceleration_components(
    plan: PhysicsPlan,
    count: int,
    mass_kg: FloatArray,
    electrostatic_radius_m: FloatArray,
    displaced_volume_m3: FloatArray,
    charge_number: FloatArray,
    ranges: Mapping[str, PrimitiveRange],
) -> FloatArray | None:
    if (
        plan.evolves_continuous_state
        or not plan.has_force
        or not all(
            model.descriptor.certificates.constant_acceleration for model in plan.selected_models
        )
    ):
        return None
    acceleration = np.zeros((count, 2), dtype=np.float64)
    proven = {"charge"}
    dielectrophoresis = plan.dielectrophoresis
    if dielectrophoresis is not None:
        gradient = _primitive_range(
            ranges,
            dielectrophoresis.gradient_mean_e_squared_field,
            2,
        ).constant
        if gradient is None:
            return None
        add_quasistatic_spherical_dep_acceleration(
            acceleration,
            mass_kg=mass_kg,
            electrostatic_radius_m=electrostatic_radius_m,
            gradient_mean_e_squared_V2_m3=np.broadcast_to(gradient, (count, 2)),
            medium_relative_permittivity=dielectrophoresis.medium_relative_permittivity,
            real_clausius_mossotti_factor=(dielectrophoresis.real_clausius_mossotti_factor),
        )
        proven.add("dielectrophoresis")
    electric = plan.electric
    if electric is not None:
        field = _primitive_range(ranges, electric.electric_field, 2).constant
        if field is None:
            return None
        add_electric_coulomb_acceleration(
            acceleration,
            charge_number=(
                charge_number
                if electric.maximum_abs_charge_number is None
                else np.clip(
                    charge_number,
                    -electric.maximum_abs_charge_number,
                    electric.maximum_abs_charge_number,
                )
            ),
            mass_kg=mass_kg,
            electric_field_V_m=np.broadcast_to(field, (count, 2)),
        )
        proven.add("electric")
    gravity = plan.gravity_buoyancy
    if gravity is not None:
        density = _positive_scalar_range(ranges, gravity.gas_density_field).constant
        if density is None:
            return None
        add_gravity_buoyancy_acceleration(
            acceleration,
            mass_kg=mass_kg,
            displaced_volume_m3=displaced_volume_m3,
            gas_density_kg_m3=np.full(count, float(density[0]), dtype=np.float64),
            gravity_m_s2=_gravity_rz_components(gravity.gravity_m_s2),
        )
        proven.add("gravity_buoyancy")
    if any(model.descriptor.category not in proven for model in plan.selected_models):
        return None
    return acceleration


def _initial_numerical_status(value: UInt8Array | None, count: int) -> UInt8Array:
    if value is None:
        return np.full(count, NUMERICAL_STATUS_OK, dtype=np.uint8)
    status = np.asarray(value)
    if status.shape != (count,) or status.dtype != np.uint8:
        raise PhysicsEvaluationError(
            "physics numerical status must be a uint8 array with shape [N]"
        )
    return status.copy()


def _primitive_range(
    ranges: Mapping[str, PrimitiveRange],
    name: str,
    component_count: int,
) -> PrimitiveRange:
    value = ranges.get(name)
    if value is None:
        raise PhysicsEvaluationError(f"primitive extrema for {name!r} were not prepared")
    if value.lower.shape != (component_count,) or value.upper.shape != (component_count,):
        raise PhysicsEvaluationError(f"primitive extrema for {name!r} have an invalid shape")
    if not bool(np.isfinite(value.lower).all() and np.isfinite(value.upper).all()):
        raise PhysicsEvaluationError(f"primitive extrema for {name!r} must be finite")
    if bool((value.lower > value.upper).any()):
        raise PhysicsEvaluationError(f"primitive extrema for {name!r} are reversed")
    if value.constant is not None:
        if value.constant.shape != (component_count,) or not bool(
            np.isfinite(value.constant).all()
        ):
            raise PhysicsEvaluationError(f"constant primitive {name!r} has an invalid value")
    return value


def _positive_scalar_range(
    ranges: Mapping[str, PrimitiveRange],
    name: str,
) -> PrimitiveRange:
    value = _primitive_range(ranges, name, 1)
    if float(value.lower[0]) <= 0.0:
        raise PhysicsEvaluationError(
            f"primitive {name!r} cannot be certified positive after interpolation roundoff"
        )
    return value


def _particle_count(first: FloatArray, *rest: FloatArray) -> int:
    if first.ndim != 1 or not bool(np.isfinite(first).all()):
        raise PhysicsEvaluationError("particle scalar inputs must be finite one-dimensional arrays")
    count = int(first.size)
    if any(value.shape != (count,) or not bool(np.isfinite(value).all()) for value in rest):
        raise PhysicsEvaluationError("particle scalar inputs must have matching finite shape [N]")
    return count


def _freeze(*arrays: FloatArray) -> None:
    for value in arrays:
        value.setflags(write=False)


def _prepare_applicability_proof_codes(
    plan: PhysicsPlan, stage: PhysicsStageBindings
) -> ApplicabilityProofCodes:
    """Every supported revision explicitly chooses a proof; new stage codes do not inherit one."""
    revisions = {
        item.descriptor.category: item.descriptor.revision for item in plan.selected_models
    }
    declarations = {
        "drag": {
            "epstein_linear_v1": (DRAG_EPSTEIN, _PROOF_DRAG_EPSTEIN),
            "epstein_linear_effective_gas_sensitivity_v1": (DRAG_EPSTEIN, _PROOF_DRAG_EPSTEIN),
            "epstein_finite_speed_maxwell_mixed_equal_temperature_v1": (
                DRAG_EPSTEIN_FINITE_SPEED,
                _PROOF_DRAG_FINITE,
            ),
            "stokes_cunningham_allen_raabe_air_v1": (DRAG_STOKES_CUNNINGHAM, _PROOF_DRAG_STOKES),
            "prescribed_linear_friction_v1": (DRAG_PRESCRIBED_LINEAR, _PROOF_DRAG_PRESCRIBED),
        },
        "charge": {
            "fixed_charge_v1": (CHARGE_FIXED, _PROOF_NONE),
            "oml_stationary_maxwellian_debye_huckel_v1": (
                CHARGE_OML_STATIONARY_MAXWELLIAN_DEBYE_HUCKEL,
                _PROOF_CHARGE_OML,
            ),
            "oml_shifted_maxwellian_single_ion_negative_debye_huckel_v1": (
                CHARGE_OML_SHIFTED_MAXWELLIAN_SINGLE_ION_NEGATIVE_DEBYE_HUCKEL,
                _PROOF_CHARGE_SHIFTED,
            ),
            "aggregate_relative_drift_regularized_two_current_v1": (
                CHARGE_AGGREGATE_RELATIVE_DRIFT_REGULARIZED_TWO_CURRENT,
                _PROOF_CHARGE_TWO,
            ),
            "aggregate_relative_drift_regularized_three_current_v1": (
                CHARGE_AGGREGATE_RELATIVE_DRIFT_REGULARIZED_THREE_CURRENT,
                _PROOF_CHARGE_THREE,
            ),
            "prescribed_exponential_linear_collection_v1": (
                CHARGE_PRESCRIBED_EXPONENTIAL_LINEAR,
                _PROOF_CHARGE_PRESCRIBED,
            ),
        },
        "thermophoresis": {
            "waldmann_gallis_free_molecular_single_species_heat_flux_v1": (
                THERMOPHORESIS_WALDMANN_GALLIS,
                _PROOF_THERMO_WALDMANN,
            ),
            "waldmann_gallis_free_molecular_effective_gas_heat_flux_sensitivity_v1": (
                THERMOPHORESIS_WALDMANN_GALLIS,
                _PROOF_THERMO_WALDMANN,
            ),
            "talbot_cross_regime_radius_knudsen_v1": (THERMOPHORESIS_TALBOT, _PROOF_THERMO_TALBOT),
        },
        "ion_drag": {
            "barnes_collisionless_effective_speed_single_positive_ion_negative_debye_huckel_v1": (
                ION_DRAG_BARNES_COLLISIONLESS_EFFECTIVE_SPEED,
                _PROOF_ION_BARNES,
            ),
            "relative_flow_screened_collection_orbital_aggregate_ion_v1": (
                ION_DRAG_RELATIVE_FLOW_SCREENED,
                _PROOF_ION_RELATIVE,
            ),
            "electric_field_directed_image_orbital_sensitivity_v1": (
                ION_DRAG_ELECTRIC_FIELD_DIRECTED_IMAGE,
                _PROOF_ION_IMAGE,
            ),
            "prescribed_charge_polynomial_v1": (
                ION_DRAG_PRESCRIBED_POLYNOMIAL,
                _PROOF_ION_PRESCRIBED,
            ),
        },
        "lift": {
            "rarefied_vorticity_sensitivity_rz_v1": (
                LIFT_RAREFIED_VORTICITY_RZ,
                _PROOF_LIFT_RAREFIED,
            ),
            "saffman_unbounded_creeping_shear_v1": (stage.lift_inputs.code, _PROOF_LIFT_SAFFMAN),
            "prescribed_rotational_lift_v1": (LIFT_PRESCRIBED_ROTATIONAL, _PROOF_LIFT_PRESCRIBED),
            PRESCRIBED_ROTATIONAL_LIFT_3D_REVISION: (
                LIFT_PRESCRIBED_ROTATIONAL,
                _PROOF_LIFT_PRESCRIBED,
            ),
        },
    }
    stage_codes = (
        stage.drag_code,
        stage.charge_inputs.code,
        stage.thermophoresis_inputs.code,
        stage.ion_drag_inputs.code,
        stage.lift_inputs.code,
    )
    proofs = []
    for (category, choices), actual in zip(declarations.items(), stage_codes, strict=True):
        revision = revisions.get(category)
        if revision is None:
            expected, proof = 0, _PROOF_NONE
        elif revision in choices:
            expected, proof = choices[revision]
        else:
            raise PhysicsEvaluationError(
                f"no applicability proof declared for {category}:{revision}"
            )
        if actual != expected or (
            category == "lift"
            and proof == _PROOF_LIFT_SAFFMAN
            and actual not in (LIFT_SAFFMAN_XY, LIFT_SAFFMAN_RZ)
        ):
            raise PhysicsEvaluationError(f"{category} stage and applicability proof disagree")
        proofs.append(proof)
    return ApplicabilityProofCodes(*proofs)


def _prepare_noise_stage_bindings(
    plan: PhysicsPlan, bindings: PhysicsStageBindings
) -> NoiseStageBindings:
    """Seal the already validated noise/drag composition before numerical dispatch."""
    if plan.noise is None:
        return NoiseStageBindings(NOISE_NONE, -1, -1, -1)
    if isinstance(plan.noise, PrescribedForceDiffusionNoisePlan):
        if not isinstance(plan.drag, PrescribedLinearFrictionPlan):
            raise PhysicsEvaluationError("prescribed force diffusion lost its friction model")
        return NoiseStageBindings(
            NOISE_PRESCRIBED_FORCE,
            -1,
            bindings.prescribed.friction,
            bindings.prescribed.force_diffusion,
        )
    if not isinstance(plan.drag, EpsteinDragPlan):
        raise PhysicsEvaluationError("FDT noise lost its linear Epstein model")
    return NoiseStageBindings(NOISE_FDT, bindings.gas_temperature, -1, -1)


def _prepare_physics_stage_bindings(
    plan: PhysicsPlan,
    charge_bounds: _ChargeRuntimeBounds | None,
) -> tuple[PhysicsStageBindings, frozenset[int], frozenset[int]]:
    """Resolve catalog branches once; no sampled-stage arithmetic is performed here."""

    sampled_values: dict[str, int] = {}
    rules: list[int] = []
    for item in plan.required_fields:
        sampled_values[item.name] = len(rules)
        rules.extend(
            [{"finite": 0, "positive": 1, "nonnegative": 2}[item.value_constraint]]
            * len(item.components)
        )
    charge_plan = plan.charge
    charge_inputs = _charge_stage_bindings(charge_plan, charge_bounds, sampled_values)
    drag = plan.drag
    drag_code = DRAG_NONE
    gas_velocity = -1
    gas_density = -1
    gas_temperature = -1
    gas_viscosity = -1
    gas_mean_free_path = -1
    gas_molecular_mass_kg = 1.0
    epstein_delta = 1.0
    epstein_diffuse_reflection_fraction = 0.0
    epstein_maximum_speed_ratio = 1.0
    if isinstance(drag, EpsteinDragPlan):
        drag_code = DRAG_EPSTEIN
        gas_velocity = _primitive_binding(sampled_values, drag.gas_velocity_field)
        gas_density = _primitive_binding(sampled_values, drag.gas_density_field)
        gas_temperature = _primitive_binding(sampled_values, drag.gas_temperature_field)
        gas_mean_free_path = _primitive_binding(sampled_values, drag.gas_mean_free_path_field)
        gas_molecular_mass_kg = drag.gas_molecular_mass_kg
        epstein_delta = drag.delta
        epstein_maximum_speed_ratio = drag.maximum_speed_ratio
    elif isinstance(drag, FiniteSpeedEpsteinDragPlan):
        drag_code = DRAG_EPSTEIN_FINITE_SPEED
        gas_velocity = _primitive_binding(sampled_values, drag.gas_velocity_field)
        gas_density = _primitive_binding(sampled_values, drag.gas_density_field)
        gas_temperature = _primitive_binding(sampled_values, drag.gas_temperature_field)
        gas_mean_free_path = _primitive_binding(sampled_values, drag.gas_mean_free_path_field)
        gas_molecular_mass_kg = drag.gas_molecular_mass_kg
        epstein_diffuse_reflection_fraction = drag.diffuse_reflection_fraction
        epstein_maximum_speed_ratio = drag.maximum_speed_ratio
    elif isinstance(drag, StokesCunninghamDragPlan):
        drag_code = DRAG_STOKES_CUNNINGHAM
        gas_velocity = _primitive_binding(sampled_values, drag.gas_velocity_field)
        gas_density = _primitive_binding(sampled_values, drag.gas_density_field)
        gas_viscosity = _primitive_binding(sampled_values, drag.gas_dynamic_viscosity_field)
        gas_mean_free_path = _primitive_binding(sampled_values, drag.gas_mean_free_path_field)
    elif isinstance(drag, PrescribedLinearFrictionPlan):
        drag_code = DRAG_PRESCRIBED_LINEAR
        gas_velocity = _primitive_binding(sampled_values, drag.gas_velocity_field)
    thermophoresis_inputs = _thermophoresis_stage_bindings(plan.thermophoresis, sampled_values)
    electric = plan.electric
    image_ion_drag = plan.ion_drag
    image_electric_field = (
        image_ion_drag.electric_field
        if isinstance(image_ion_drag, ElectricFieldDirectedImageIonDragPlan)
        else None
    )
    electric_field_name = electric.electric_field if electric is not None else image_electric_field
    electric_field = (
        -1
        if electric_field_name is None
        else _primitive_binding(sampled_values, electric_field_name)
    )
    ion_drag_inputs = _ion_drag_stage_bindings(plan.ion_drag, sampled_values)
    (
        dep_enabled,
        dep_gradient_mean_e_squared,
        dep_medium_relative_permittivity,
        dep_real_clausius_mossotti_factor,
    ) = _dielectrophoresis_stage_bindings(plan.dielectrophoresis, sampled_values)
    lift_inputs = _lift_stage_bindings(plan.lift, sampled_values)
    gravity = plan.gravity_buoyancy
    gravity_density = (
        -1 if gravity is None else _primitive_binding(sampled_values, gravity.gas_density_field)
    )
    gravity_vector = (0.0, 0.0) if gravity is None else gravity.gravity_m_s2
    if plan.state_dimension == 3:
        gravity_vector = (
            (0.0, 0.0, 0.0)
            if gravity is None
            else (gravity.gravity_m_s2[0], gravity.gravity_m_s2[1], gravity.gravity_m_s2[2])
        )
    else:
        gravity_vector = (gravity_vector[0], gravity_vector[1], 0.0)
    prescribed = _prepare_prescribed_stage_bindings(plan, sampled_values)
    primitive_rules = _freeze_primitive_rules(rules)
    bindings = PhysicsStageBindings(
        charge_inputs,
        drag_code,
        gas_velocity,
        gas_density,
        gas_temperature,
        gas_viscosity,
        gas_mean_free_path,
        gas_molecular_mass_kg,
        epstein_delta,
        epstein_diffuse_reflection_fraction,
        epstein_maximum_speed_ratio,
        thermophoresis_inputs,
        electric is not None,
        electric_field,
        ion_drag_inputs,
        dep_enabled,
        dep_gradient_mean_e_squared,
        dep_medium_relative_permittivity,
        dep_real_clausius_mossotti_factor,
        lift_inputs,
        gravity is not None,
        gravity_density,
        gravity_vector,
        primitive_rules,
        prescribed,
        math.inf
        if electric is None or electric.maximum_abs_charge_number is None
        else electric.maximum_abs_charge_number,
        sampled_values.get(_MOTION_LIFT_VECTOR, -1),
    )
    return (
        bindings,
        _certificate_offsets(plan, sampled_values, "local_applicability_fields"),
        _certificate_offsets(plan, sampled_values, "local_additive_fields"),
    )


def _prepare_prescribed_stage_bindings(
    plan: PhysicsPlan, offsets: Mapping[str, int]
) -> PrescribedPhysicsBindings:
    friction, diffusion, reference, offset, alpha, ion, beta = -1, -1, 0.0, -1, -1, -1, -1
    constant, linear, quadratic, rotation = -1, -1, -1, -1
    if isinstance(plan.drag, PrescribedLinearFrictionPlan):
        friction = offsets[plan.drag.friction_coefficient_field]
    if isinstance(plan.noise, PrescribedForceDiffusionNoisePlan):
        diffusion = offsets[plan.noise.force_spectral_density_field]
    if isinstance(plan.charge, PrescribedExponentialLinearChargePlan):
        reference = plan.charge.electron_rate_reference_number_s
        offset = offsets[plan.charge.electron_exponent_offset_field]
        alpha = offsets[plan.charge.electron_charge_slope_field]
        ion = offsets[plan.charge.ion_rate_field]
        beta = offsets[plan.charge.ion_charge_slope_field]
    if isinstance(plan.ion_drag, PrescribedChargePolynomialIonDragPlan):
        constant = offsets[plan.ion_drag.constant_force_field]
        linear = offsets[plan.ion_drag.linear_charge_force_field]
        quadratic = offsets[plan.ion_drag.quadratic_charge_force_field]
    if isinstance(plan.lift, PrescribedRotationalLiftPlan):
        rotation = offsets[plan.lift.rotation_coefficient_field]
    return PrescribedPhysicsBindings(
        friction,
        diffusion,
        reference,
        offset,
        alpha,
        ion,
        beta,
        constant,
        linear,
        quadratic,
        rotation,
    )


def _freeze_primitive_rules(rules: list[int]) -> NDArray[np.int8]:
    result = np.asarray(rules, dtype=np.int8)
    result.setflags(write=False)
    return result


def _primitive_binding(bindings: Mapping[str, int], name: str) -> int:
    """Look up a validated required primitive while preparing the model table."""

    return bindings[name]


@njit(cache=True, fastmath=False, nogil=True, error_model="numpy")
def evaluate_prepared_physics_into(
    context: PhysicsNumericContext,
    particle_index: Int64Array,
    velocity_m_s: FloatArray,
    charge_number: FloatArray,
    sampled_values: FloatArray,
    outputs: PhysicsNumericOutputs,
    error_code: UInt8Array,
    incoming_status: UInt8Array,
) -> None:
    """Bind sampled columns and evaluate the existing force kernel in one native call."""

    bindings = context.bindings
    _validate_stage_rows_into(
        velocity_m_s, charge_number, sampled_values, bindings.primitive_rules, error_code
    )
    for row in range(particle_index.size):
        incoming_status[row] = error_code[row]
    evaluate_physics_tile_into(
        context, particle_index, velocity_m_s, charge_number, sampled_values, outputs, error_code
    )
    # Raw physics codes overlap the shared status vocabulary; normalize only
    # rows that entered the force kernel without a field/state failure.
    for row in range(particle_index.size):
        if incoming_status[row] != NUMERICAL_STATUS_OK:
            continue
        code = error_code[row]
        if code == ERROR_CHARGE_INVARIANT:
            error_code[row] = INTEGRATOR_ACCURACY_FAILURE
        elif code != NUMERICAL_STATUS_OK:
            error_code[row] = PHYSICS_NUMERICAL_FAILURE


@njit(cache=True, fastmath=False, nogil=True, error_model="numpy")
def _validate_stage_rows_into(
    velocity_m_s: FloatArray,
    charge_number: FloatArray,
    sampled_values: FloatArray,
    primitive_rules: NDArray[np.int8],
    status: UInt8Array,
) -> None:
    """Row-local arithmetic checks on already validated primitive/state shapes."""

    for row in range(charge_number.size):
        if status[row] != NUMERICAL_STATUS_OK:
            continue
        valid = np.isfinite(charge_number[row])
        for component in range(velocity_m_s.shape[1]):
            valid = valid and np.isfinite(velocity_m_s[row, component])
        for column in range(primitive_rules.size):
            value = sampled_values[row, column]
            rule = primitive_rules[column]
            valid = (
                valid
                and np.isfinite(value)
                and (rule != 1 or value > 0.0)
                and (rule != 2 or value >= 0.0)
            )
        if not valid:
            status[row] = PHYSICS_NUMERICAL_FAILURE


@njit(cache=True, fastmath=False, nogil=True, error_model="numpy")
def brownian_thermal_variance_into(
    mass_kg: FloatArray,
    particle_index: Int64Array,
    temperature_K: FloatArray,
    variance_m2_s2: FloatArray,
    numerical_status: UInt8Array,
) -> None:
    """Evaluate FDT variance with one first-failure-preserving native row pass."""

    for row in range(particle_index.size):
        temperature = temperature_K[row]
        value = BOLTZMANN_J_K * temperature / mass_kg[particle_index[row]]
        valid = np.isfinite(temperature) and temperature > 0.0
        valid = valid and np.isfinite(value) and value > 0.0
        if not valid and numerical_status[row] == NUMERICAL_STATUS_OK:
            numerical_status[row] = PHYSICS_NUMERICAL_FAILURE
        variance_m2_s2[row] = value if numerical_status[row] == NUMERICAL_STATUS_OK else 0.0


@njit(cache=True, fastmath=False, nogil=True, error_model="numpy")
def prescribed_force_variance_into(
    mass_kg: FloatArray,
    particle_index: Int64Array,
    friction_kg_s: FloatArray,
    diffusion_N2_s: FloatArray,
    variance_m2_s2: FloatArray,
    numerical_status: UInt8Array,
) -> None:
    """Convert an independent white-force spectral density to the joint OU variance."""

    for row in range(particle_index.size):
        beta, diffusion = friction_kg_s[row], diffusion_N2_s[row]
        mass = mass_kg[particle_index[row]]
        value = (diffusion / beta) / (2.0 * mass)
        valid = np.isfinite(beta) and beta > 0.0 and np.isfinite(diffusion) and diffusion > 0.0
        valid = valid and np.isfinite(value) and value > 0.0
        if not valid and numerical_status[row] == NUMERICAL_STATUS_OK:
            numerical_status[row] = PHYSICS_NUMERICAL_FAILURE
        variance_m2_s2[row] = value if numerical_status[row] == NUMERICAL_STATUS_OK else 0.0
