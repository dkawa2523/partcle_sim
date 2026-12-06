"""Numba particle loop for the resolved deterministic physics catalog."""

from __future__ import annotations

import math
from typing import NamedTuple

import numpy as np
from numba import njit
from numpy.typing import NDArray

from .charge import (
    OML_MAX_ION_DRIFT_RATIO,
    OML_MAX_RADIUS_OVER_DEBYE,
    _aggregate_negative_ion_collection_row,
    aggregate_collection_row,
    aggregate_point_parameters_row,
    oml_point_parameters_row,
    oml_shifted_collection_row,
    oml_stationary_collection_row,
    prescribed_collection_row,
    shifted_maxwellian_ion_factors_row,
)
from .forces import (
    BOLTZMANN_J_K,
    ERROR_ACCELERATION,
    ERROR_DERIVED_VALUE,
    ERROR_NONE,
    ERROR_RATE,
    ION_DRAG_MAX_SCALE_OVER_DEBYE,
    ION_DRAG_MIN_MEAN_FREE_PATH_OVER_DEBYE,
    RAREFIED_VORTICITY_LIFT_MIN_MEAN_FREE_PATH_OVER_RADIUS,
    SAFFMAN_MAX_MEAN_FREE_PATH_OVER_RADIUS,
    SAFFMAN_MAX_SHEAR_REYNOLDS,
    SAFFMAN_MAX_SLIP_REYNOLDS,
    SAFFMAN_MAX_SLIP_TO_SQRT_SHEAR_REYNOLDS,
    WALDMANN_GALLIS_MIN_MEAN_FREE_PATH_OVER_RADIUS,
    _epstein_drag_row,
    _epstein_finite_speed_drag_row,
    _stokes_cunningham_drag_row,
    barnes_point_row,
    electric_coulomb_acceleration_component,
    gravity_buoyancy_factor,
    image_ion_point_row,
    quasistatic_spherical_dep_factor,
    rarefied_lift_factors_row,
    relative_ion_point_row,
    saffman_factors_row,
    talbot_factor_row,
    waldmann_factors_row,
)

type FloatArray = NDArray[np.float64]
type BoolArray = NDArray[np.bool_]
type Int64Array = NDArray[np.int64]
type UInt8Array = NDArray[np.uint8]

DRAG_NONE = 0
DRAG_EPSTEIN = 1
DRAG_STOKES_CUNNINGHAM = 2
DRAG_EPSTEIN_FINITE_SPEED = 3
DRAG_PRESCRIBED_LINEAR = 4

CHARGE_FIXED = 0
CHARGE_OML_STATIONARY_MAXWELLIAN_DEBYE_HUCKEL = 1
CHARGE_OML_SHIFTED_MAXWELLIAN_SINGLE_ION_NEGATIVE_DEBYE_HUCKEL = 2
CHARGE_AGGREGATE_RELATIVE_DRIFT_REGULARIZED_TWO_CURRENT = 3
CHARGE_AGGREGATE_RELATIVE_DRIFT_REGULARIZED_THREE_CURRENT = 4
CHARGE_PRESCRIBED_EXPONENTIAL_LINEAR = 5

ION_DRAG_NONE = 0
ION_DRAG_BARNES_COLLISIONLESS_EFFECTIVE_SPEED = 1
ION_DRAG_RELATIVE_FLOW_SCREENED = 2
ION_DRAG_ELECTRIC_FIELD_DIRECTED_IMAGE = 3
ION_DRAG_PRESCRIBED_POLYNOMIAL = 4

THERMOPHORESIS_NONE = 0
THERMOPHORESIS_WALDMANN_GALLIS = 1
THERMOPHORESIS_TALBOT = 2

LIFT_NONE = 0
LIFT_RAREFIED_VORTICITY_RZ = 1
LIFT_SAFFMAN_XY = 2
LIFT_SAFFMAN_RZ = 3
LIFT_PRESCRIBED_ROTATIONAL = 4

ERROR_CHARGE_INVARIANT = 4


class PrescribedPhysicsBindings(NamedTuple):
    """Prepared column offsets into the existing sampled primitive slab."""

    friction: int
    force_diffusion: int
    electron_reference: float
    electron_offset: int
    electron_slope: int
    ion_rate: int
    ion_slope: int
    ion_constant: int
    ion_linear: int
    ion_quadratic: int
    rotation: int


class _ChargeStageBindings(NamedTuple):
    """Resolved sampled inputs for one compiled continuous-charge pass."""

    code: int
    electron_density_m3: int
    positive_ion_density_m3: int
    electron_temperature_K: int
    positive_ion_temperature_K: int
    positive_ion_velocity_m_s: int
    positive_ion_mass_kg: float
    maximum_ion_drift_ratio: float
    aggregate_electron_thermal_voltage_V: int
    aggregate_positive_ion_thermal_voltage_V: int
    aggregate_effective_positive_ion_mass_kg: int
    aggregate_negative_ion_number_density_m3: int
    aggregate_negative_ion_thermal_voltage_V: int
    aggregate_negative_ion_velocity_m_s: int
    aggregate_effective_negative_ion_mass_kg: int
    aggregate_screening_length_m: int
    aggregate_maximum_relative_ion_speed_m_s: float
    charge_number_lower: float
    charge_number_upper: float


class _ThermophoresisStageBindings(NamedTuple):
    """Sampled neutral-gas inputs for the selected thermophoresis revision."""

    code: int
    gas_velocity_m_s: int
    gas_temperature_K: int
    gas_translational_heat_flux_W_m2: int
    gas_mean_free_path_m: int
    gas_molecular_mass_kg: float
    maximum_speed_ratio: float
    gas_temperature_gradient_K_m: int
    gas_density_kg_m3: int
    gas_dynamic_viscosity_Pa_s: int
    gas_thermal_conductivity_W_m_K: int
    particle_thermal_conductivity_W_m_K: float
    thermal_slip_coefficient: float
    momentum_exchange_coefficient: float
    thermal_exchange_coefficient: float


class _LiftStageBindings(NamedTuple):
    """Sampled neutral-gas inputs for the selected lift revision."""

    code: int
    gas_velocity_m_s: int
    gas_density_kg_m3: int
    gas_mean_free_path_m: int
    gas_dynamic_viscosity_Pa_s: int
    azimuthal_gas_vorticity_s_inv: int
    lift_coefficient: float


class _IonDragStageBindings(NamedTuple):
    """Sampled inputs for one selected ion-drag revision."""

    code: int
    electron_density_m3: int
    positive_ion_density_m3: int
    electron_temperature_K: int
    positive_ion_temperature_K: int
    positive_ion_velocity_m_s: int
    ion_neutral_mean_free_path_m: int
    positive_ion_mass_kg: float
    maximum_ion_drift_ratio: float
    electron_thermal_voltage_V: int
    positive_ion_thermal_voltage_V: int
    effective_positive_ion_mass_kg: int
    screening_length_m: int
    electric_field_V_m: int
    maximum_relative_ion_speed_m_s: float


class PhysicsStageBindings(NamedTuple):
    """Closed numeric projection of the resolved catalog; primitive offsets are prepare-only."""

    charge_inputs: _ChargeStageBindings
    drag_code: int
    gas_velocity: int
    gas_density: int
    gas_temperature: int
    gas_viscosity: int
    gas_mean_free_path: int
    gas_molecular_mass_kg: float
    epstein_delta: float
    epstein_diffuse_reflection_fraction: float
    epstein_maximum_speed_ratio: float
    thermophoresis_inputs: _ThermophoresisStageBindings
    electric_enabled: bool
    electric_field: int
    ion_drag_inputs: _IonDragStageBindings
    dep_enabled: bool
    dep_gradient_mean_e_squared: int
    dep_medium_relative_permittivity: float
    dep_real_clausius_mossotti_factor: float
    lift_inputs: _LiftStageBindings
    gravity_enabled: bool
    gravity_density: int
    gravity_vector: tuple[float, float, float]
    primitive_rules: NDArray[np.int8]
    prescribed: PrescribedPhysicsBindings
    electric_maximum_abs_charge: float
    lift_vector: int


NOISE_NONE = 0
NOISE_FDT = 1
NOISE_PRESCRIBED_FORCE = 2


class ApplicabilityProofCodes(NamedTuple):
    """Closed proof-family codes, separate from the arithmetic stage selectors."""

    drag: int
    charge: int
    thermophoresis: int
    ion_drag: int
    lift: int


class NoiseStageBindings(NamedTuple):
    """Closed noise family and its own scalar primitive offsets."""

    code: int
    temperature_K: int
    friction_kg_s: int
    diffusion_N2_s: int


class PhysicsNumericContext(NamedTuple):
    """Read-only resident model arrays and one closed stage binding table."""

    mass_kg: FloatArray
    drag_diameter_m: FloatArray
    electrostatic_radius_m: FloatArray
    displaced_volume_m3: FloatArray
    bindings: PhysicsStageBindings
    noise: NoiseStageBindings
    proofs: ApplicabilityProofCodes


class PhysicsNumericOutputs(NamedTuple):
    """Slot-owned outputs passed across the native stage boundary."""

    acceleration_m_s2: FloatArray
    charge_rate_number_s: FloatArray
    charge_rate_derivative_s_inv: FloatArray
    applicable: BoolArray
    linear_drag_rate_s_inv: FloatArray
    target_velocity_m_s: FloatArray
    additive_acceleration_m_s2: FloatArray


@njit(cache=True, fastmath=False, nogil=True, error_model="numpy")
def _primitive_scalar(values: FloatArray, offset: int) -> FloatArray:
    return values.reshape(values.size)[:0] if offset < 0 else values[:, offset]


@njit(cache=True, fastmath=False, nogil=True, error_model="numpy")
def _primitive_vector(values: FloatArray, offset: int, dimension: int = 2) -> FloatArray:
    return values[:0, :dimension] if offset < 0 else values[:, offset : offset + dimension]


@njit(inline="always", fastmath=False, error_model="numpy")
def _vector_z(values: FloatArray, row: int) -> float:
    return values[row, 2] if values.shape[1] == 3 else 0.0


@njit(cache=True, fastmath=False, parallel=False, nogil=True, error_model="numpy")
def evaluate_physics_tile_into(
    context: PhysicsNumericContext,
    particle_index: Int64Array,
    velocity_m_s: FloatArray,
    charge_number: FloatArray,
    sampled_values: FloatArray,
    outputs: PhysicsNumericOutputs,
    error_code: UInt8Array,
) -> None:
    """Evaluate the fixed record into disjoint row buffers in the existing contribution order."""
    bindings = context.bindings
    dimension = velocity_m_s.shape[1]
    mass_kg = context.mass_kg
    drag_diameter_m = context.drag_diameter_m
    electrostatic_radius_m = context.electrostatic_radius_m
    displaced_volume_m3 = context.displaced_volume_m3
    charge_code = bindings.charge_inputs.code
    electron_number_density_m3 = _primitive_scalar(
        sampled_values, bindings.charge_inputs.electron_density_m3
    )
    positive_ion_number_density_m3 = _primitive_scalar(
        sampled_values, bindings.charge_inputs.positive_ion_density_m3
    )
    electron_temperature_K = _primitive_scalar(
        sampled_values, bindings.charge_inputs.electron_temperature_K
    )
    positive_ion_temperature_K = _primitive_scalar(
        sampled_values, bindings.charge_inputs.positive_ion_temperature_K
    )
    positive_ion_velocity_m_s = _primitive_vector(
        sampled_values, bindings.charge_inputs.positive_ion_velocity_m_s, dimension
    )
    positive_ion_mass_kg = bindings.charge_inputs.positive_ion_mass_kg
    maximum_ion_drift_ratio = bindings.charge_inputs.maximum_ion_drift_ratio
    aggregate_electron_thermal_voltage_V = _primitive_scalar(
        sampled_values, bindings.charge_inputs.aggregate_electron_thermal_voltage_V
    )
    aggregate_positive_ion_thermal_voltage_V = _primitive_scalar(
        sampled_values, bindings.charge_inputs.aggregate_positive_ion_thermal_voltage_V
    )
    aggregate_effective_positive_ion_mass_kg = _primitive_scalar(
        sampled_values, bindings.charge_inputs.aggregate_effective_positive_ion_mass_kg
    )
    aggregate_negative_ion_number_density_m3 = _primitive_scalar(
        sampled_values, bindings.charge_inputs.aggregate_negative_ion_number_density_m3
    )
    aggregate_negative_ion_thermal_voltage_V = _primitive_scalar(
        sampled_values, bindings.charge_inputs.aggregate_negative_ion_thermal_voltage_V
    )
    aggregate_negative_ion_velocity_m_s = _primitive_vector(
        sampled_values, bindings.charge_inputs.aggregate_negative_ion_velocity_m_s, dimension
    )
    aggregate_effective_negative_ion_mass_kg = _primitive_scalar(
        sampled_values, bindings.charge_inputs.aggregate_effective_negative_ion_mass_kg
    )
    aggregate_screening_length_m = _primitive_scalar(
        sampled_values, bindings.charge_inputs.aggregate_screening_length_m
    )
    aggregate_maximum_relative_ion_speed_m_s = (
        bindings.charge_inputs.aggregate_maximum_relative_ion_speed_m_s
    )
    charge_number_lower = bindings.charge_inputs.charge_number_lower
    charge_number_upper = bindings.charge_inputs.charge_number_upper
    drag_code = bindings.drag_code
    gas_velocity_m_s = _primitive_vector(sampled_values, bindings.gas_velocity, dimension)
    gas_density_kg_m3 = _primitive_scalar(sampled_values, bindings.gas_density)
    gas_temperature_K = _primitive_scalar(sampled_values, bindings.gas_temperature)
    gas_dynamic_viscosity_Pa_s = _primitive_scalar(sampled_values, bindings.gas_viscosity)
    gas_mean_free_path_m = _primitive_scalar(sampled_values, bindings.gas_mean_free_path)
    gas_molecular_mass_kg = bindings.gas_molecular_mass_kg
    epstein_delta = bindings.epstein_delta
    epstein_diffuse_reflection_fraction = bindings.epstein_diffuse_reflection_fraction
    epstein_maximum_speed_ratio = bindings.epstein_maximum_speed_ratio
    thermophoresis_code = bindings.thermophoresis_inputs.code
    thermophoresis_gas_velocity_m_s = _primitive_vector(
        sampled_values, bindings.thermophoresis_inputs.gas_velocity_m_s, dimension
    )
    thermophoresis_gas_temperature_K = _primitive_scalar(
        sampled_values, bindings.thermophoresis_inputs.gas_temperature_K
    )
    thermophoresis_gas_translational_heat_flux_W_m2 = _primitive_vector(
        sampled_values, bindings.thermophoresis_inputs.gas_translational_heat_flux_W_m2, dimension
    )
    thermophoresis_gas_mean_free_path_m = _primitive_scalar(
        sampled_values, bindings.thermophoresis_inputs.gas_mean_free_path_m
    )
    thermophoresis_gas_molecular_mass_kg = bindings.thermophoresis_inputs.gas_molecular_mass_kg
    thermophoresis_maximum_speed_ratio = bindings.thermophoresis_inputs.maximum_speed_ratio
    thermophoresis_gas_temperature_gradient_K_m = _primitive_vector(
        sampled_values, bindings.thermophoresis_inputs.gas_temperature_gradient_K_m, dimension
    )
    thermophoresis_gas_density_kg_m3 = _primitive_scalar(
        sampled_values, bindings.thermophoresis_inputs.gas_density_kg_m3
    )
    thermophoresis_gas_dynamic_viscosity_Pa_s = _primitive_scalar(
        sampled_values, bindings.thermophoresis_inputs.gas_dynamic_viscosity_Pa_s
    )
    thermophoresis_gas_thermal_conductivity_W_m_K = _primitive_scalar(
        sampled_values, bindings.thermophoresis_inputs.gas_thermal_conductivity_W_m_K
    )
    thermophoresis_particle_thermal_conductivity_W_m_K = (
        bindings.thermophoresis_inputs.particle_thermal_conductivity_W_m_K
    )
    thermophoresis_thermal_slip_coefficient = (
        bindings.thermophoresis_inputs.thermal_slip_coefficient
    )
    thermophoresis_momentum_exchange_coefficient = (
        bindings.thermophoresis_inputs.momentum_exchange_coefficient
    )
    thermophoresis_thermal_exchange_coefficient = (
        bindings.thermophoresis_inputs.thermal_exchange_coefficient
    )
    ion_drag_code = bindings.ion_drag_inputs.code
    ion_drag_electron_number_density_m3 = _primitive_scalar(
        sampled_values, bindings.ion_drag_inputs.electron_density_m3
    )
    ion_drag_positive_ion_number_density_m3 = _primitive_scalar(
        sampled_values, bindings.ion_drag_inputs.positive_ion_density_m3
    )
    ion_drag_electron_temperature_K = _primitive_scalar(
        sampled_values, bindings.ion_drag_inputs.electron_temperature_K
    )
    ion_drag_positive_ion_temperature_K = _primitive_scalar(
        sampled_values, bindings.ion_drag_inputs.positive_ion_temperature_K
    )
    ion_drag_positive_ion_velocity_m_s = _primitive_vector(
        sampled_values, bindings.ion_drag_inputs.positive_ion_velocity_m_s, dimension
    )
    ion_neutral_mean_free_path_m = _primitive_scalar(
        sampled_values, bindings.ion_drag_inputs.ion_neutral_mean_free_path_m
    )
    ion_drag_positive_ion_mass_kg = bindings.ion_drag_inputs.positive_ion_mass_kg
    ion_drag_maximum_ion_drift_ratio = bindings.ion_drag_inputs.maximum_ion_drift_ratio
    ion_drag_electron_thermal_voltage_V = _primitive_scalar(
        sampled_values, bindings.ion_drag_inputs.electron_thermal_voltage_V
    )
    ion_drag_positive_ion_thermal_voltage_V = _primitive_scalar(
        sampled_values, bindings.ion_drag_inputs.positive_ion_thermal_voltage_V
    )
    ion_drag_effective_positive_ion_mass_kg = _primitive_scalar(
        sampled_values, bindings.ion_drag_inputs.effective_positive_ion_mass_kg
    )
    ion_drag_screening_length_m = _primitive_scalar(
        sampled_values, bindings.ion_drag_inputs.screening_length_m
    )
    ion_drag_electric_field_V_m = _primitive_vector(
        sampled_values, bindings.ion_drag_inputs.electric_field_V_m, dimension
    )
    ion_drag_maximum_relative_ion_speed_m_s = (
        bindings.ion_drag_inputs.maximum_relative_ion_speed_m_s
    )
    dielectrophoresis_enabled = bindings.dep_enabled
    gradient_mean_e_squared_V2_m3 = _primitive_vector(
        sampled_values, bindings.dep_gradient_mean_e_squared, dimension
    )
    dep_medium_relative_permittivity = bindings.dep_medium_relative_permittivity
    dep_real_clausius_mossotti_factor = bindings.dep_real_clausius_mossotti_factor
    lift_code = bindings.lift_inputs.code
    lift_gas_velocity_m_s = _primitive_vector(
        sampled_values, bindings.lift_inputs.gas_velocity_m_s, dimension
    )
    lift_gas_density_kg_m3 = _primitive_scalar(
        sampled_values, bindings.lift_inputs.gas_density_kg_m3
    )
    lift_gas_mean_free_path_m = _primitive_scalar(
        sampled_values, bindings.lift_inputs.gas_mean_free_path_m
    )
    lift_gas_dynamic_viscosity_Pa_s = _primitive_scalar(
        sampled_values, bindings.lift_inputs.gas_dynamic_viscosity_Pa_s
    )
    lift_azimuthal_gas_vorticity_s_inv = _primitive_scalar(
        sampled_values, bindings.lift_inputs.azimuthal_gas_vorticity_s_inv
    )
    lift_coefficient = bindings.lift_inputs.lift_coefficient
    electric_enabled = bindings.electric_enabled
    electric_field_V_m = _primitive_vector(sampled_values, bindings.electric_field, dimension)
    gravity_enabled = bindings.gravity_enabled
    gravity_density_kg_m3 = _primitive_scalar(sampled_values, bindings.gravity_density)
    gravity_x_m_s2 = bindings.gravity_vector[0]
    gravity_y_m_s2 = bindings.gravity_vector[1]
    acceleration = outputs.acceleration_m_s2
    charge_rate = outputs.charge_rate_number_s
    charge_rate_derivative = outputs.charge_rate_derivative_s_inv
    applicable = outputs.applicable
    linear_drag_rate = outputs.linear_drag_rate_s_inv
    target_velocity = outputs.target_velocity_m_s
    additive_acceleration = outputs.additive_acceleration_m_s2
    prescribed = bindings.prescribed
    prescribed_values = sampled_values
    electric_maximum_abs_charge = bindings.electric_maximum_abs_charge

    for row in range(particle_index.size):
        prior_error = error_code[row]
        resident = particle_index[row]
        mass = mass_kg[resident]
        diameter = drag_diameter_m[resident]
        velocity_x = velocity_m_s[row, 0]
        velocity_y = velocity_m_s[row, 1]
        velocity_z = _vector_z(velocity_m_s, row)
        charge_rate[row] = 0.0
        charge_rate_derivative[row] = 0.0
        applicable[row] = True
        linear_drag_rate[row] = 0.0
        for component in range(dimension):
            acceleration[row, component] = 0.0
            target_velocity[row, component] = 0.0
            additive_acceleration[row, component] = 0.0
        if prior_error != ERROR_NONE:
            continue

        (
            row_charge_rate,
            row_charge_rate_derivative,
            charge_applicable,
            charge_error,
        ) = _charge_row(
            charge_code,
            charge_number[row],
            charge_number_lower,
            charge_number_upper,
            electrostatic_radius_m[resident],
            electron_number_density_m3,
            positive_ion_number_density_m3,
            electron_temperature_K,
            positive_ion_temperature_K,
            positive_ion_velocity_m_s,
            positive_ion_mass_kg,
            maximum_ion_drift_ratio,
            aggregate_electron_thermal_voltage_V,
            aggregate_positive_ion_thermal_voltage_V,
            aggregate_effective_positive_ion_mass_kg,
            aggregate_negative_ion_number_density_m3,
            aggregate_negative_ion_thermal_voltage_V,
            aggregate_negative_ion_velocity_m_s,
            aggregate_effective_negative_ion_mass_kg,
            aggregate_screening_length_m,
            aggregate_maximum_relative_ion_speed_m_s,
            velocity_x,
            velocity_y,
            row,
            prescribed,
            prescribed_values,
            velocity_z,
        )
        charge_rate[row] = row_charge_rate
        charge_rate_derivative[row] = row_charge_rate_derivative
        applicable[row] = charge_applicable
        error_code[row] = charge_error
        if charge_error != ERROR_NONE:
            continue

        _, _, rate, row_applicable, row_error = _drag_row(
            drag_code,
            mass,
            diameter,
            velocity_x,
            velocity_y,
            gas_velocity_m_s,
            gas_density_kg_m3,
            gas_temperature_K,
            gas_dynamic_viscosity_Pa_s,
            gas_mean_free_path_m,
            gas_molecular_mass_kg,
            epstein_delta,
            epstein_diffuse_reflection_fraction,
            epstein_maximum_speed_ratio,
            row,
            prescribed_values,
            prescribed.friction,
            velocity_z,
        )
        linear_drag_rate[row] = rate
        applicable[row] = applicable[row] and row_applicable
        error_code[row] = row_error
        if row_error != ERROR_NONE:
            continue
        if drag_code != DRAG_NONE:
            for component in range(dimension):
                target_velocity[row, component] = gas_velocity_m_s[row, component]
                acceleration[row, component] = (
                    gas_velocity_m_s[row, component] - velocity_m_s[row, component]
                ) * rate

        thermophoresis_x, thermophoresis_y, thermophoresis_z, row_applicable = _thermophoresis_row(
            thermophoresis_code,
            mass,
            diameter,
            velocity_x,
            velocity_y,
            thermophoresis_gas_velocity_m_s,
            thermophoresis_gas_temperature_K,
            thermophoresis_gas_translational_heat_flux_W_m2,
            thermophoresis_gas_mean_free_path_m,
            thermophoresis_gas_molecular_mass_kg,
            thermophoresis_maximum_speed_ratio,
            thermophoresis_gas_temperature_gradient_K_m,
            thermophoresis_gas_density_kg_m3,
            thermophoresis_gas_dynamic_viscosity_Pa_s,
            thermophoresis_gas_thermal_conductivity_W_m_K,
            thermophoresis_particle_thermal_conductivity_W_m_K,
            thermophoresis_thermal_slip_coefficient,
            thermophoresis_momentum_exchange_coefficient,
            thermophoresis_thermal_exchange_coefficient,
            row,
            velocity_z,
        )
        applicable[row] = applicable[row] and row_applicable
        _accumulate_force_row(outputs, row, thermophoresis_x, thermophoresis_y, thermophoresis_z)

        ion_drag_x, ion_drag_y, row_applicable, row_error = _ion_drag_row(
            ion_drag_code,
            mass,
            electrostatic_radius_m[resident],
            charge_number[row],
            velocity_x,
            velocity_y,
            ion_drag_electron_number_density_m3,
            ion_drag_positive_ion_number_density_m3,
            ion_drag_electron_temperature_K,
            ion_drag_positive_ion_temperature_K,
            ion_drag_positive_ion_velocity_m_s,
            ion_neutral_mean_free_path_m,
            ion_drag_positive_ion_mass_kg,
            ion_drag_maximum_ion_drift_ratio,
            ion_drag_electron_thermal_voltage_V,
            ion_drag_positive_ion_thermal_voltage_V,
            ion_drag_effective_positive_ion_mass_kg,
            ion_drag_screening_length_m,
            ion_drag_electric_field_V_m,
            ion_drag_maximum_relative_ion_speed_m_s,
            row,
            prescribed,
            prescribed_values,
        )
        applicable[row] = applicable[row] and row_applicable
        error_code[row] = row_error
        ion_drag_z = _ion_drag_z_row(
            ion_drag_code, dimension, prescribed, prescribed_values, charge_number[row], mass, row
        )
        _accumulate_force_row(outputs, row, ion_drag_x, ion_drag_y, ion_drag_z)

        dep_x, dep_y, dep_z = _dielectrophoresis_row(
            dielectrophoresis_enabled,
            mass,
            electrostatic_radius_m[resident],
            gradient_mean_e_squared_V2_m3,
            dep_medium_relative_permittivity,
            dep_real_clausius_mossotti_factor,
            row,
        )
        _accumulate_force_row(outputs, row, dep_x, dep_y, dep_z)

        if dimension == 3:
            lift_x, lift_y, lift_z, row_applicable = _axisymmetric_xyz_lift_row(
                lift_code,
                mass,
                velocity_m_s,
                lift_gas_velocity_m_s,
                prescribed_values,
                bindings.lift_vector,
                row,
            )
        else:
            lift_x, lift_y, row_applicable = _lift_row(
                lift_code,
                mass,
                diameter,
                velocity_x,
                velocity_y,
                lift_gas_velocity_m_s,
                lift_gas_density_kg_m3,
                lift_gas_mean_free_path_m,
                lift_gas_dynamic_viscosity_Pa_s,
                lift_azimuthal_gas_vorticity_s_inv,
                lift_coefficient,
                row,
                prescribed_values,
                prescribed.rotation,
            )
            lift_z = 0.0
        applicable[row] = applicable[row] and row_applicable
        _accumulate_force_row(outputs, row, lift_x, lift_y, lift_z)

        electric_x, electric_y, electric_z = _electric_row(
            electric_enabled,
            charge_number[row],
            mass,
            electric_field_V_m,
            row,
            electric_maximum_abs_charge,
        )
        _accumulate_force_row(outputs, row, electric_x, electric_y, electric_z)

        gravity_x, gravity_y, gravity_z = _gravity_buoyancy_row(
            gravity_enabled,
            mass,
            displaced_volume_m3[resident],
            gravity_density_kg_m3,
            gravity_x_m_s2,
            gravity_y_m_s2,
            row,
            bindings.gravity_vector[2],
        )
        _accumulate_force_row(outputs, row, gravity_x, gravity_y, gravity_z)
        _finish_physics_row(outputs, row, error_code)


@njit(inline="always", fastmath=False, parallel=False, error_model="numpy")
def _accumulate_force_row(
    outputs: PhysicsNumericOutputs, row: int, x: float, y: float, z: float
) -> None:
    """Append one contribution in catalog order in every physical component."""
    vector = (x, y, z)
    for component in range(outputs.acceleration_m_s2.shape[1]):
        outputs.additive_acceleration_m_s2[row, component] += vector[component]
        outputs.acceleration_m_s2[row, component] += vector[component]


@njit(inline="always", fastmath=False, error_model="numpy")
def _finish_physics_row(outputs: PhysicsNumericOutputs, row: int, errors: UInt8Array) -> None:
    valid = True
    for component in range(outputs.acceleration_m_s2.shape[1]):
        valid = (
            valid
            and math.isfinite(outputs.acceleration_m_s2[row, component])
            and math.isfinite(outputs.additive_acceleration_m_s2[row, component])
        )
    if not valid:
        errors[row] = ERROR_ACCELERATION
        for component in range(outputs.acceleration_m_s2.shape[1]):
            outputs.acceleration_m_s2[row, component] = 0.0
            outputs.additive_acceleration_m_s2[row, component] = 0.0


@njit(inline="always", fastmath=False, error_model="numpy")
def _ion_drag_z_row(
    code: int,
    dimension: int,
    model: PrescribedPhysicsBindings,
    values: FloatArray,
    charge: float,
    mass: float,
    row: int,
) -> float:
    if dimension == 2 or code == ION_DRAG_NONE:
        return 0.0
    if code == ION_DRAG_PRESCRIBED_POLYNOMIAL:
        return _prescribed_ion_component(model, values, charge, mass, row, 2)
    return math.nan  # A missing XYZ model cannot silently become a zero contribution.


@njit(inline="always", fastmath=False, parallel=False, error_model="numpy")
def _charge_row(
    charge_code: int,
    charge_number: float,
    charge_number_lower: float,
    charge_number_upper: float,
    radius_m: float,
    electron_density_m3: FloatArray,
    ion_density_m3: FloatArray,
    electron_temperature_K: FloatArray,
    ion_temperature_K: FloatArray,
    ion_velocity_m_s: FloatArray,
    ion_mass_kg: float,
    maximum_ion_drift_ratio: float,
    aggregate_electron_thermal_voltage_V: FloatArray,
    aggregate_ion_thermal_voltage_V: FloatArray,
    aggregate_effective_ion_mass_kg: FloatArray,
    aggregate_negative_ion_density_m3: FloatArray,
    aggregate_negative_ion_thermal_voltage_V: FloatArray,
    aggregate_negative_ion_velocity_m_s: FloatArray,
    aggregate_effective_negative_ion_mass_kg: FloatArray,
    aggregate_screening_length_m: FloatArray,
    aggregate_maximum_relative_ion_speed_m_s: float,
    velocity_x_m_s: float,
    velocity_y_m_s: float,
    row: int,
    prescribed: PrescribedPhysicsBindings,
    prescribed_values: FloatArray,
    velocity_z_m_s: float = 0.0,
) -> tuple[float, float, bool, int]:
    """Dispatch the selected continuous-charge revision for one row."""

    if charge_code == CHARGE_FIXED:
        return 0.0, 0.0, True, ERROR_NONE
    if charge_number < charge_number_lower or charge_number > charge_number_upper:
        return 0.0, 0.0, True, ERROR_CHARGE_INVARIANT
    if charge_code == CHARGE_PRESCRIBED_EXPONENTIAL_LINEAR:
        return _prescribed_charge_row(charge_number, prescribed, prescribed_values, row)
    if charge_code == CHARGE_OML_STATIONARY_MAXWELLIAN_DEBYE_HUCKEL:
        return _oml_charge_row(
            charge_number,
            radius_m,
            electron_density_m3[row],
            ion_density_m3[row],
            electron_temperature_K[row],
            ion_temperature_K[row],
            velocity_x_m_s,
            velocity_y_m_s,
            ion_velocity_m_s[row, 0],
            ion_velocity_m_s[row, 1],
            ion_mass_kg,
            _vector_z(ion_velocity_m_s, row) - velocity_z_m_s,
        )
    if charge_code == CHARGE_OML_SHIFTED_MAXWELLIAN_SINGLE_ION_NEGATIVE_DEBYE_HUCKEL:
        return _oml_shifted_charge_row(
            charge_number,
            radius_m,
            electron_density_m3[row],
            ion_density_m3[row],
            electron_temperature_K[row],
            ion_temperature_K[row],
            velocity_x_m_s,
            velocity_y_m_s,
            ion_velocity_m_s[row, 0],
            ion_velocity_m_s[row, 1],
            ion_mass_kg,
            maximum_ion_drift_ratio,
            _vector_z(ion_velocity_m_s, row) - velocity_z_m_s,
        )
    if charge_code == CHARGE_AGGREGATE_RELATIVE_DRIFT_REGULARIZED_TWO_CURRENT:
        return _aggregate_relative_drift_charge_row(
            charge_number,
            radius_m,
            electron_density_m3[row],
            ion_density_m3[row],
            aggregate_electron_thermal_voltage_V[row],
            aggregate_ion_thermal_voltage_V[row],
            velocity_x_m_s,
            velocity_y_m_s,
            ion_velocity_m_s[row, 0],
            ion_velocity_m_s[row, 1],
            aggregate_effective_ion_mass_kg[row],
            aggregate_screening_length_m[row],
            aggregate_maximum_relative_ion_speed_m_s,
            _vector_z(ion_velocity_m_s, row) - velocity_z_m_s,
        )
    if charge_code == CHARGE_AGGREGATE_RELATIVE_DRIFT_REGULARIZED_THREE_CURRENT:
        return _aggregate_relative_drift_three_current_charge_row(
            charge_number,
            radius_m,
            electron_density_m3[row],
            ion_density_m3[row],
            aggregate_negative_ion_density_m3[row],
            aggregate_electron_thermal_voltage_V[row],
            aggregate_ion_thermal_voltage_V[row],
            aggregate_negative_ion_thermal_voltage_V[row],
            velocity_x_m_s,
            velocity_y_m_s,
            ion_velocity_m_s[row, 0],
            ion_velocity_m_s[row, 1],
            aggregate_negative_ion_velocity_m_s[row, 0],
            aggregate_negative_ion_velocity_m_s[row, 1],
            aggregate_effective_ion_mass_kg[row],
            aggregate_effective_negative_ion_mass_kg[row],
            aggregate_screening_length_m[row],
            aggregate_maximum_relative_ion_speed_m_s,
            _vector_z(ion_velocity_m_s, row) - velocity_z_m_s,
            _vector_z(aggregate_negative_ion_velocity_m_s, row) - velocity_z_m_s,
        )
    return 0.0, 0.0, True, ERROR_DERIVED_VALUE


@njit(inline="always", fastmath=False, parallel=False, error_model="numpy")
def _prescribed_charge_row(
    charge: float, model: PrescribedPhysicsBindings, values: FloatArray, row: int
) -> tuple[float, float, bool, int]:
    ion = values[row, model.ion_rate]
    beta = values[row, model.ion_slope]
    alpha = values[row, model.electron_slope]
    rate, derivative = prescribed_collection_row(
        charge,
        model.electron_reference,
        values[row, model.electron_offset],
        alpha,
        ion,
        beta,
    )
    finite = math.isfinite(rate) and math.isfinite(derivative) and derivative <= 0.0
    finite = finite and ion >= 0.0 and alpha >= 0.0 and beta >= 0.0
    return rate, derivative, True, ERROR_NONE if finite else ERROR_RATE


@njit(inline="always", fastmath=False, parallel=False, error_model="numpy")
def _drag_row(
    drag_code: int,
    mass_kg: float,
    diameter_m: float,
    velocity_x_m_s: float,
    velocity_y_m_s: float,
    gas_velocity_m_s: FloatArray,
    gas_density_kg_m3: FloatArray,
    gas_temperature_K: FloatArray,
    gas_dynamic_viscosity_Pa_s: FloatArray,
    gas_mean_free_path_m: FloatArray,
    gas_molecular_mass_kg: float,
    epstein_delta: float,
    epstein_diffuse_reflection_fraction: float,
    epstein_maximum_speed_ratio: float,
    row: int,
    prescribed_values: FloatArray,
    friction_offset: int,
    velocity_z_m_s: float = 0.0,
) -> tuple[float, float, float, bool, int]:
    """Dispatch the selected drag law for one row."""

    if drag_code == DRAG_PRESCRIBED_LINEAR:
        rate = prescribed_values[row, friction_offset] / mass_kg
        ax = rate * (gas_velocity_m_s[row, 0] - velocity_x_m_s)
        ay = rate * (gas_velocity_m_s[row, 1] - velocity_y_m_s)
        error = (
            ERROR_NONE
            if math.isfinite(rate) and rate > 0.0 and math.isfinite(ax) and math.isfinite(ay)
            else ERROR_RATE
        )
        return ax, ay, rate, True, error
    if drag_code == DRAG_EPSTEIN:
        return _epstein_drag_row(
            mass_kg,
            diameter_m,
            velocity_x_m_s,
            velocity_y_m_s,
            gas_velocity_m_s[row, 0],
            gas_velocity_m_s[row, 1],
            gas_density_kg_m3[row],
            gas_temperature_K[row],
            gas_mean_free_path_m[row],
            gas_molecular_mass_kg,
            epstein_delta,
            epstein_maximum_speed_ratio,
            velocity_z_m_s,
            gas_velocity_m_s[row, 2] if gas_velocity_m_s.shape[1] == 3 else 0.0,
        )
    if drag_code == DRAG_STOKES_CUNNINGHAM:
        return _stokes_cunningham_drag_row(
            mass_kg,
            diameter_m,
            velocity_x_m_s,
            velocity_y_m_s,
            gas_velocity_m_s[row, 0],
            gas_velocity_m_s[row, 1],
            gas_density_kg_m3[row],
            gas_dynamic_viscosity_Pa_s[row],
            gas_mean_free_path_m[row],
            velocity_z_m_s,
            gas_velocity_m_s[row, 2] if gas_velocity_m_s.shape[1] == 3 else 0.0,
        )
    if drag_code == DRAG_EPSTEIN_FINITE_SPEED:
        return _epstein_finite_speed_drag_row(
            mass_kg,
            diameter_m,
            velocity_x_m_s,
            velocity_y_m_s,
            gas_velocity_m_s[row, 0],
            gas_velocity_m_s[row, 1],
            gas_density_kg_m3[row],
            gas_temperature_K[row],
            gas_mean_free_path_m[row],
            gas_molecular_mass_kg,
            epstein_diffuse_reflection_fraction,
            epstein_maximum_speed_ratio,
            velocity_z_m_s,
            gas_velocity_m_s[row, 2] if gas_velocity_m_s.shape[1] == 3 else 0.0,
        )
    if drag_code == DRAG_NONE:
        return 0.0, 0.0, 0.0, True, ERROR_NONE
    return 0.0, 0.0, 0.0, True, ERROR_DERIVED_VALUE


@njit(inline="always", fastmath=False, parallel=False, error_model="numpy")
def _thermophoresis_row(
    thermophoresis_code: int,
    particle_mass_kg: float,
    particle_diameter_m: float,
    velocity_x_m_s: float,
    velocity_y_m_s: float,
    gas_velocity_m_s: FloatArray,
    gas_temperature_K: FloatArray,
    gas_translational_heat_flux_W_m2: FloatArray,
    gas_mean_free_path_m: FloatArray,
    gas_molecular_mass_kg: float,
    maximum_speed_ratio: float,
    gas_temperature_gradient_K_m: FloatArray,
    gas_density_kg_m3: FloatArray,
    gas_dynamic_viscosity_Pa_s: FloatArray,
    gas_thermal_conductivity_W_m_K: FloatArray,
    particle_thermal_conductivity_W_m_K: float,
    thermal_slip_coefficient: float,
    momentum_exchange_coefficient: float,
    thermal_exchange_coefficient: float,
    row: int,
    velocity_z_m_s: float = 0.0,
) -> tuple[float, float, float, bool]:
    """Evaluate the selected thermophoresis revision for one stage row."""

    if thermophoresis_code == THERMOPHORESIS_NONE:
        return 0.0, 0.0, 0.0, True
    if thermophoresis_code == THERMOPHORESIS_TALBOT:
        return _talbot_thermophoresis_row(
            particle_mass_kg,
            particle_diameter_m,
            gas_temperature_K[row],
            gas_temperature_gradient_K_m[row, 0],
            gas_temperature_gradient_K_m[row, 1],
            gas_density_kg_m3[row],
            gas_dynamic_viscosity_Pa_s[row],
            gas_thermal_conductivity_W_m_K[row],
            gas_mean_free_path_m[row],
            particle_thermal_conductivity_W_m_K,
            thermal_slip_coefficient,
            momentum_exchange_coefficient,
            thermal_exchange_coefficient,
            _vector_z(gas_temperature_gradient_K_m, row),
        )
    if thermophoresis_code != THERMOPHORESIS_WALDMANN_GALLIS:
        return math.nan, math.nan, math.nan, False
    factor, mean_thermal_speed, mean_free_path_over_radius, relative_speed_ratio, radius_m = (
        waldmann_factors_row(
            particle_mass_kg,
            particle_diameter_m,
            gas_temperature_K[row],
            gas_mean_free_path_m[row],
            gas_molecular_mass_kg,
            gas_velocity_m_s[row, 0],
            gas_velocity_m_s[row, 1],
            velocity_x_m_s,
            velocity_y_m_s,
            _vector_z(gas_velocity_m_s, row) - velocity_z_m_s,
        )
    )
    acceleration_x = factor * gas_translational_heat_flux_W_m2[row, 0]
    acceleration_y = factor * gas_translational_heat_flux_W_m2[row, 1]
    acceleration_z = factor * _vector_z(gas_translational_heat_flux_W_m2, row)
    derived = (
        radius_m,
        mean_thermal_speed,
        factor,
        acceleration_x,
        acceleration_y,
        acceleration_z,
        relative_speed_ratio,
        mean_free_path_over_radius,
    )
    for value in derived:
        if not math.isfinite(value):
            return math.nan, math.nan, math.nan, False
    applicable = (
        mean_free_path_over_radius >= WALDMANN_GALLIS_MIN_MEAN_FREE_PATH_OVER_RADIUS
        and relative_speed_ratio <= maximum_speed_ratio
    )
    return acceleration_x, acceleration_y, acceleration_z, applicable


@njit(inline="always", fastmath=False, parallel=False, error_model="numpy")
def _talbot_thermophoresis_row(
    particle_mass_kg: float,
    particle_diameter_m: float,
    gas_temperature_K: float,
    temperature_gradient_x_K_m: float,
    temperature_gradient_y_K_m: float,
    gas_density_kg_m3: float,
    gas_dynamic_viscosity_Pa_s: float,
    gas_thermal_conductivity_W_m_K: float,
    gas_mean_free_path_m: float,
    particle_thermal_conductivity_W_m_K: float,
    thermal_slip_coefficient: float,
    momentum_exchange_coefficient: float,
    thermal_exchange_coefficient: float,
    temperature_gradient_z_K_m: float = 0.0,
) -> tuple[float, float, float, bool]:
    """Evaluate the radius-Knudsen Talbot revision for one row."""

    factor, knudsen_radius, conductivity_ratio, correction = talbot_factor_row(
        particle_mass_kg,
        particle_diameter_m,
        gas_temperature_K,
        gas_density_kg_m3,
        gas_dynamic_viscosity_Pa_s,
        gas_thermal_conductivity_W_m_K,
        gas_mean_free_path_m,
        particle_thermal_conductivity_W_m_K,
        thermal_slip_coefficient,
        momentum_exchange_coefficient,
        thermal_exchange_coefficient,
    )
    acceleration_x = factor * temperature_gradient_x_K_m
    acceleration_y = factor * temperature_gradient_y_K_m
    acceleration_z = factor * temperature_gradient_z_K_m
    derived = (
        knudsen_radius,
        conductivity_ratio,
        correction,
        factor,
        acceleration_x,
        acceleration_y,
        acceleration_z,
    )
    for value in derived:
        if not math.isfinite(value):
            return math.nan, math.nan, math.nan, False
    return acceleration_x, acceleration_y, acceleration_z, True


@njit(inline="always", fastmath=False, parallel=False, error_model="numpy")
def _dielectrophoresis_row(
    enabled: bool,
    particle_mass_kg: float,
    particle_radius_m: float,
    gradient_mean_e_squared_V2_m3: FloatArray,
    medium_relative_permittivity: float,
    real_clausius_mossotti_factor: float,
    row: int,
) -> tuple[float, float, float]:
    """Evaluate the selected quasistatic spherical DEP contribution."""

    if not enabled:
        return 0.0, 0.0, 0.0
    factor = quasistatic_spherical_dep_factor(
        particle_mass_kg,
        particle_radius_m,
        medium_relative_permittivity,
        real_clausius_mossotti_factor,
    )
    return (
        factor * gradient_mean_e_squared_V2_m3[row, 0],
        factor * gradient_mean_e_squared_V2_m3[row, 1],
        factor * _vector_z(gradient_mean_e_squared_V2_m3, row),
    )


@njit(inline="always", fastmath=False, error_model="numpy")
def _axisymmetric_xyz_lift_row(
    code: int,
    mass: float,
    velocity: FloatArray,
    gas_velocity: FloatArray,
    values: FloatArray,
    rotation_vector_offset: int,
    row: int,
) -> tuple[float, float, float, bool]:
    """The explicit axisymmetric revision is (c e_theta) cross (u-v), divided by m."""
    if code == LIFT_NONE:
        return 0.0, 0.0, 0.0, True
    if code != LIFT_PRESCRIBED_ROTATIONAL or rotation_vector_offset < 0:
        return math.nan, math.nan, math.nan, False
    cx = values[row, rotation_vector_offset] / mass
    cy = values[row, rotation_vector_offset + 1] / mass
    cz = values[row, rotation_vector_offset + 2] / mass
    wx = gas_velocity[row, 0] - velocity[row, 0]
    wy = gas_velocity[row, 1] - velocity[row, 1]
    wz = gas_velocity[row, 2] - velocity[row, 2]
    ax, ay, az = cy * wz - cz * wy, cz * wx - cx * wz, cx * wy - cy * wx
    return ax, ay, az, math.isfinite(ax) and math.isfinite(ay) and math.isfinite(az)


@njit(inline="always", fastmath=False, error_model="numpy")
def _prescribed_ion_component(
    model: PrescribedPhysicsBindings,
    values: FloatArray,
    charge: float,
    mass: float,
    row: int,
    component: int,
) -> float:
    return (
        values[row, model.ion_constant + component]
        + charge * values[row, model.ion_linear + component]
        + charge * charge * values[row, model.ion_quadratic + component]
    ) / mass


@njit(inline="always", fastmath=False, parallel=False, error_model="numpy")
def _lift_row(
    lift_code: int,
    particle_mass_kg: float,
    particle_diameter_m: float,
    velocity_r_m_s: float,
    velocity_z_m_s: float,
    gas_velocity_m_s: FloatArray,
    gas_density_kg_m3: FloatArray,
    gas_mean_free_path_m: FloatArray,
    gas_dynamic_viscosity_Pa_s: FloatArray,
    azimuthal_gas_vorticity_s_inv: FloatArray,
    lift_coefficient: float,
    row: int,
    prescribed_values: FloatArray,
    rotation_offset: int,
) -> tuple[float, float, bool]:
    """Evaluate the selected planar lift revision for one row."""

    if lift_code == LIFT_NONE:
        return 0.0, 0.0, True
    if lift_code == LIFT_PRESCRIBED_ROTATIONAL:
        rate = prescribed_values[row, rotation_offset] / particle_mass_kg
        ax = rate * (gas_velocity_m_s[row, 1] - velocity_z_m_s)
        ay = -rate * (gas_velocity_m_s[row, 0] - velocity_r_m_s)
        return ax, ay, math.isfinite(ax) and math.isfinite(ay)
    if lift_code == LIFT_SAFFMAN_XY or lift_code == LIFT_SAFFMAN_RZ:
        return _saffman_lift_row(
            lift_code,
            particle_mass_kg,
            particle_diameter_m,
            velocity_r_m_s,
            velocity_z_m_s,
            gas_velocity_m_s[row, 0],
            gas_velocity_m_s[row, 1],
            gas_density_kg_m3[row],
            gas_dynamic_viscosity_Pa_s[row],
            gas_mean_free_path_m[row],
            azimuthal_gas_vorticity_s_inv[row],
        )
    if lift_code != LIFT_RAREFIED_VORTICITY_RZ:
        return math.nan, math.nan, False
    coupling_rate, mean_free_path_over_radius, radius_m = rarefied_lift_factors_row(
        particle_mass_kg,
        particle_diameter_m,
        gas_density_kg_m3[row],
        gas_mean_free_path_m[row],
        azimuthal_gas_vorticity_s_inv[row],
        lift_coefficient,
    )
    relative_r = gas_velocity_m_s[row, 0] - velocity_r_m_s
    relative_z = gas_velocity_m_s[row, 1] - velocity_z_m_s
    acceleration_r = coupling_rate * relative_z
    acceleration_z = -coupling_rate * relative_r
    derived = (
        radius_m,
        coupling_rate,
        acceleration_r,
        acceleration_z,
        mean_free_path_over_radius,
    )
    for value in derived:
        if not math.isfinite(value):
            return math.nan, math.nan, False
    return (
        acceleration_r,
        acceleration_z,
        mean_free_path_over_radius >= RAREFIED_VORTICITY_LIFT_MIN_MEAN_FREE_PATH_OVER_RADIUS,
    )


@njit(inline="always", fastmath=False, parallel=False, error_model="numpy")
def _saffman_lift_row(
    lift_code: int,
    particle_mass_kg: float,
    particle_diameter_m: float,
    velocity_x_m_s: float,
    velocity_y_m_s: float,
    gas_velocity_x_m_s: float,
    gas_velocity_y_m_s: float,
    gas_density_kg_m3: float,
    gas_dynamic_viscosity_Pa_s: float,
    gas_mean_free_path_m: float,
    out_of_plane_gas_vorticity_s_inv: float,
) -> tuple[float, float, bool]:
    """Evaluate Saffman's unbounded creeping-flow formula without epsilon floors."""

    coupling_rate, signed_coupling, mean_free_path_over_radius, slip_reynolds, shear_reynolds = (
        saffman_factors_row(
            particle_mass_kg,
            particle_diameter_m,
            velocity_x_m_s,
            velocity_y_m_s,
            gas_velocity_x_m_s,
            gas_velocity_y_m_s,
            gas_density_kg_m3,
            gas_dynamic_viscosity_Pa_s,
            gas_mean_free_path_m,
            out_of_plane_gas_vorticity_s_inv,
        )
    )
    slip_x = gas_velocity_x_m_s - velocity_x_m_s
    slip_y = gas_velocity_y_m_s - velocity_y_m_s
    omega_abs = abs(out_of_plane_gas_vorticity_s_inv)
    if lift_code == LIFT_SAFFMAN_XY:
        acceleration_x = signed_coupling * slip_y
        acceleration_y = -signed_coupling * slip_x
    else:
        acceleration_x = -signed_coupling * slip_y
        acceleration_y = signed_coupling * slip_x
    derived = (
        coupling_rate,
        acceleration_x,
        acceleration_y,
        mean_free_path_over_radius,
        slip_reynolds,
        shear_reynolds,
    )
    for value in derived:
        if not math.isfinite(value):
            return math.nan, math.nan, False
    applicable = mean_free_path_over_radius <= SAFFMAN_MAX_MEAN_FREE_PATH_OVER_RADIUS
    applicable = applicable and slip_reynolds <= SAFFMAN_MAX_SLIP_REYNOLDS
    applicable = applicable and shear_reynolds <= SAFFMAN_MAX_SHEAR_REYNOLDS
    applicable = applicable and (
        omega_abs == 0.0
        or slip_reynolds <= SAFFMAN_MAX_SLIP_TO_SQRT_SHEAR_REYNOLDS * math.sqrt(shear_reynolds)
    )
    return acceleration_x, acceleration_y, applicable


@njit(inline="always", fastmath=False, parallel=False, error_model="numpy")
def _electric_row(
    enabled: bool,
    charge_number: float,
    particle_mass_kg: float,
    electric_field_V_m: FloatArray,
    row: int,
    maximum_abs_charge: float,
) -> tuple[float, float, float]:
    """Evaluate the optional Coulomb contribution for one row."""

    if not enabled:
        return 0.0, 0.0, 0.0
    capped_charge = min(max(charge_number, -maximum_abs_charge), maximum_abs_charge)
    return (
        electric_coulomb_acceleration_component(
            capped_charge, particle_mass_kg, electric_field_V_m[row, 0]
        ),
        electric_coulomb_acceleration_component(
            capped_charge, particle_mass_kg, electric_field_V_m[row, 1]
        ),
        electric_coulomb_acceleration_component(
            capped_charge, particle_mass_kg, _vector_z(electric_field_V_m, row)
        ),
    )


@njit(inline="always", fastmath=False, parallel=False, error_model="numpy")
def _gravity_buoyancy_row(
    enabled: bool,
    particle_mass_kg: float,
    displaced_volume_m3: float,
    gas_density_kg_m3: FloatArray,
    gravity_x_m_s2: float,
    gravity_y_m_s2: float,
    row: int,
    gravity_z_m_s2: float = 0.0,
) -> tuple[float, float, float]:
    """Evaluate the optional gravity/buoyancy contribution for one row."""

    if not enabled:
        return 0.0, 0.0, 0.0
    buoyancy_factor = gravity_buoyancy_factor(
        particle_mass_kg, displaced_volume_m3, gas_density_kg_m3[row]
    )
    return (
        buoyancy_factor * gravity_x_m_s2,
        buoyancy_factor * gravity_y_m_s2,
        buoyancy_factor * gravity_z_m_s2,
    )


@njit(inline="always", fastmath=False, parallel=False, error_model="numpy")
def _ion_drag_row(
    ion_drag_code: int,
    particle_mass_kg: float,
    particle_radius_m: float,
    charge_number: float,
    velocity_x_m_s: float,
    velocity_y_m_s: float,
    electron_density_m3: FloatArray,
    ion_density_m3: FloatArray,
    electron_temperature_K: FloatArray,
    ion_temperature_K: FloatArray,
    ion_velocity_m_s: FloatArray,
    ion_neutral_mean_free_path_m: FloatArray,
    ion_mass_kg: float,
    maximum_ion_drift_ratio: float,
    electron_thermal_voltage_V: FloatArray,
    positive_ion_thermal_voltage_V: FloatArray,
    effective_positive_ion_mass_kg: FloatArray,
    screening_length_m: FloatArray,
    electric_field_V_m: FloatArray,
    maximum_relative_ion_speed_m_s: float,
    row: int,
    prescribed: PrescribedPhysicsBindings,
    prescribed_values: FloatArray,
) -> tuple[float, float, bool, int]:
    """Evaluate the selected ion-drag revision for one stage row."""

    if ion_drag_code == ION_DRAG_NONE:
        return 0.0, 0.0, True, ERROR_NONE
    if ion_drag_code == ION_DRAG_PRESCRIBED_POLYNOMIAL:
        ax = _prescribed_ion_component(
            prescribed, prescribed_values, charge_number, particle_mass_kg, row, 0
        )
        ay = _prescribed_ion_component(
            prescribed, prescribed_values, charge_number, particle_mass_kg, row, 1
        )
        error = ERROR_NONE if math.isfinite(ax) and math.isfinite(ay) else ERROR_ACCELERATION
        return ax, ay, True, error
    if ion_drag_code == ION_DRAG_RELATIVE_FLOW_SCREENED:
        return _relative_flow_screened_ion_drag_row(
            particle_mass_kg,
            particle_radius_m,
            charge_number,
            velocity_x_m_s,
            velocity_y_m_s,
            ion_density_m3,
            positive_ion_thermal_voltage_V,
            ion_velocity_m_s,
            effective_positive_ion_mass_kg,
            screening_length_m,
            ion_neutral_mean_free_path_m,
            maximum_relative_ion_speed_m_s,
            row,
        )
    if ion_drag_code == ION_DRAG_ELECTRIC_FIELD_DIRECTED_IMAGE:
        return _electric_field_directed_image_ion_drag_row(
            particle_mass_kg,
            particle_radius_m,
            charge_number,
            ion_density_m3,
            electron_thermal_voltage_V,
            positive_ion_thermal_voltage_V,
            ion_velocity_m_s,
            effective_positive_ion_mass_kg,
            screening_length_m,
            electric_field_V_m,
            row,
        )
    if ion_drag_code != ION_DRAG_BARNES_COLLISIONLESS_EFFECTIVE_SPEED:
        return 0.0, 0.0, True, ERROR_DERIVED_VALUE
    return _barnes_collisionless_ion_drag_row(
        particle_mass_kg,
        particle_radius_m,
        charge_number,
        velocity_x_m_s,
        velocity_y_m_s,
        electron_density_m3,
        ion_density_m3,
        electron_temperature_K,
        ion_temperature_K,
        ion_velocity_m_s,
        ion_neutral_mean_free_path_m,
        ion_mass_kg,
        maximum_ion_drift_ratio,
        row,
    )


@njit(inline="always", fastmath=False, parallel=False, error_model="numpy")
def _barnes_collisionless_ion_drag_row(
    particle_mass_kg: float,
    particle_radius_m: float,
    charge_number: float,
    velocity_x_m_s: float,
    velocity_y_m_s: float,
    electron_density_m3: FloatArray,
    ion_density_m3: FloatArray,
    electron_temperature_K: FloatArray,
    ion_temperature_K: FloatArray,
    ion_velocity_m_s: FloatArray,
    ion_neutral_mean_free_path_m: FloatArray,
    ion_mass_kg: float,
    maximum_ion_drift_ratio: float,
    row: int,
) -> tuple[float, float, bool, int]:
    if charge_number > 0.0:
        return 0.0, 0.0, False, ERROR_NONE

    (
        debye_length,
        effective_speed,
        capacitance,
        surface_potential,
        orbital_impact,
        collection_square,
        collection_impact,
        coulomb_logarithm,
        acceleration_x,
        acceleration_y,
        ion_drift_ratio,
        _collection_cross_section,
        _orbital_cross_section,
    ) = barnes_point_row(
        particle_mass_kg,
        particle_radius_m,
        charge_number,
        velocity_x_m_s,
        velocity_y_m_s,
        electron_density_m3[row],
        ion_density_m3[row],
        electron_temperature_K[row],
        ion_temperature_K[row],
        ion_velocity_m_s[row, 0],
        ion_velocity_m_s[row, 1],
        ion_neutral_mean_free_path_m[row],
        ion_mass_kg,
        maximum_ion_drift_ratio,
    )
    derived = (
        debye_length,
        effective_speed,
        capacitance,
        surface_potential,
        orbital_impact,
        collection_square,
        collection_impact,
        coulomb_logarithm,
        acceleration_x,
        acceleration_y,
        ion_drift_ratio,
    )
    for value in derived:
        if not math.isfinite(value):
            return 0.0, 0.0, True, ERROR_DERIVED_VALUE
    applicable = (
        surface_potential <= 0.0
        and particle_radius_m / debye_length <= ION_DRAG_MAX_SCALE_OVER_DEBYE
        and orbital_impact / debye_length <= ION_DRAG_MAX_SCALE_OVER_DEBYE
        and collection_impact / debye_length <= ION_DRAG_MAX_SCALE_OVER_DEBYE
        and ion_neutral_mean_free_path_m[row] / debye_length
        >= ION_DRAG_MIN_MEAN_FREE_PATH_OVER_DEBYE
        and coulomb_logarithm > 0.0
        and ion_drift_ratio <= maximum_ion_drift_ratio
    )
    return acceleration_x, acceleration_y, applicable, ERROR_NONE


@njit(inline="always", fastmath=False, parallel=False, error_model="numpy")
def _relative_flow_screened_ion_drag_row(
    particle_mass_kg: float,
    particle_radius_m: float,
    charge_number: float,
    velocity_x_m_s: float,
    velocity_y_m_s: float,
    ion_density_m3: FloatArray,
    ion_thermal_voltage_V: FloatArray,
    ion_velocity_m_s: FloatArray,
    ion_mass_kg: FloatArray,
    screening_length_m: FloatArray,
    ion_neutral_mean_free_path_m: FloatArray,
    maximum_relative_ion_speed_m_s: float,
    row: int,
) -> tuple[float, float, bool, int]:
    (
        relative_speed,
        effective_speed,
        capacitance,
        surface_potential,
        screening_radius,
        orbital_impact,
        collection_square,
        coulomb_logarithm,
        acceleration_x,
        acceleration_y,
        _collection_cross_section,
        _orbital_cross_section,
    ) = relative_ion_point_row(
        particle_mass_kg,
        particle_radius_m,
        charge_number,
        velocity_x_m_s,
        velocity_y_m_s,
        ion_density_m3[row],
        ion_thermal_voltage_V[row],
        ion_velocity_m_s[row, 0],
        ion_velocity_m_s[row, 1],
        ion_mass_kg[row],
        screening_length_m[row],
        ion_neutral_mean_free_path_m[row],
        maximum_relative_ion_speed_m_s,
    )
    derived = (
        relative_speed,
        effective_speed,
        capacitance,
        surface_potential,
        screening_radius,
        orbital_impact,
        collection_square,
        coulomb_logarithm,
        acceleration_x,
        acceleration_y,
    )
    for value in derived:
        if not math.isfinite(value):
            return 0.0, 0.0, True, ERROR_DERIVED_VALUE
    return (
        acceleration_x,
        acceleration_y,
        relative_speed <= maximum_relative_ion_speed_m_s,
        ERROR_NONE,
    )


@njit(inline="always", fastmath=False, parallel=False, error_model="numpy")
def _electric_field_directed_image_ion_drag_row(
    particle_mass_kg: float,
    particle_radius_m: float,
    charge_number: float,
    ion_density_m3: FloatArray,
    electron_thermal_voltage_V: FloatArray,
    ion_thermal_voltage_V: FloatArray,
    ion_velocity_m_s: FloatArray,
    ion_mass_kg: FloatArray,
    screening_length_m: FloatArray,
    electric_field_V_m: FloatArray,
    row: int,
) -> tuple[float, float, bool, int]:
    (
        ion_speed,
        effective_speed,
        capacitance,
        surface_potential,
        collection_cross_section,
        image_impact,
        image_screening_length,
        image_logarithm,
        orbital_cross_section,
        acceleration_x,
        acceleration_y,
    ) = image_ion_point_row(
        particle_mass_kg,
        particle_radius_m,
        charge_number,
        ion_density_m3[row],
        electron_thermal_voltage_V[row],
        ion_thermal_voltage_V[row],
        ion_velocity_m_s[row, 0],
        ion_velocity_m_s[row, 1],
        ion_mass_kg[row],
        screening_length_m[row],
        electric_field_V_m[row, 0],
        electric_field_V_m[row, 1],
    )
    derived = (
        ion_speed,
        effective_speed,
        capacitance,
        surface_potential,
        collection_cross_section,
        image_impact,
        image_screening_length,
        image_logarithm,
        orbital_cross_section,
        acceleration_x,
        acceleration_y,
    )
    for value in derived:
        if not math.isfinite(value):
            return 0.0, 0.0, True, ERROR_DERIVED_VALUE
    return acceleration_x, acceleration_y, True, ERROR_NONE


@njit(inline="always", fastmath=False, parallel=False, error_model="numpy")
def _oml_charge_row(
    charge_number: float,
    radius_m: float,
    electron_density_m3: float,
    ion_density_m3: float,
    electron_temperature_K: float,
    ion_temperature_K: float,
    velocity_x_m_s: float,
    velocity_y_m_s: float,
    ion_velocity_x_m_s: float,
    ion_velocity_y_m_s: float,
    ion_mass_kg: float,
    relative_z_m_s: float = 0.0,
) -> tuple[float, float, bool, int]:
    """Evaluate the revision-1 OML rate and its local applicability gates."""

    (
        debye_length,
        capacitance,
        potential,
        electron_voltage,
        ion_voltage,
        electron_amplitude,
        ion_amplitude,
    ) = oml_point_parameters_row(
        charge_number,
        radius_m,
        electron_density_m3,
        ion_density_m3,
        electron_temperature_K,
        ion_temperature_K,
        ion_mass_kg,
    )
    electron_collection, ion_collection, charge_rate, rate_derivative = (
        oml_stationary_collection_row(
            potential,
            capacitance,
            electron_voltage,
            ion_voltage,
            electron_amplitude,
            ion_amplitude,
        )
    )

    relative_x = ion_velocity_x_m_s - velocity_x_m_s
    relative_y = ion_velocity_y_m_s - velocity_y_m_s
    ion_relative_speed = math.hypot(relative_x, relative_y)
    if relative_z_m_s != 0.0:
        ion_relative_speed = math.hypot(ion_relative_speed, relative_z_m_s)
    ion_mean_thermal_speed = math.sqrt(
        8.0 * BOLTZMANN_J_K * ion_temperature_K / (math.pi * ion_mass_kg)
    )
    radius_over_debye = radius_m / debye_length
    ion_drift_ratio = ion_relative_speed / ion_mean_thermal_speed
    if not _oml_derived_values_are_valid(
        debye_length,
        capacitance,
        potential,
        electron_voltage,
        ion_voltage,
        electron_amplitude,
        ion_amplitude,
        electron_collection,
        ion_collection,
        charge_rate,
        rate_derivative,
        radius_over_debye,
        ion_drift_ratio,
    ):
        return 0.0, 0.0, True, ERROR_DERIVED_VALUE
    applicable = (
        radius_over_debye <= OML_MAX_RADIUS_OVER_DEBYE
        and ion_drift_ratio <= OML_MAX_ION_DRIFT_RATIO
    )
    return charge_rate, rate_derivative, applicable, ERROR_NONE


@njit(inline="always", fastmath=False, parallel=False, error_model="numpy")
def _oml_shifted_charge_row(
    charge_number: float,
    radius_m: float,
    electron_density_m3: float,
    ion_density_m3: float,
    electron_temperature_K: float,
    ion_temperature_K: float,
    velocity_x_m_s: float,
    velocity_y_m_s: float,
    ion_velocity_x_m_s: float,
    ion_velocity_y_m_s: float,
    ion_mass_kg: float,
    maximum_ion_drift_ratio: float,
    relative_z_m_s: float = 0.0,
) -> tuple[float, float, bool, int]:
    """Evaluate negative-grain OML for one shifted-Maxwellian ion species."""

    (
        debye_length,
        capacitance,
        potential,
        electron_voltage,
        ion_voltage,
        electron_amplitude,
        ion_amplitude,
    ) = oml_point_parameters_row(
        charge_number,
        radius_m,
        electron_density_m3,
        ion_density_m3,
        electron_temperature_K,
        ion_temperature_K,
        ion_mass_kg,
    )
    relative_x = ion_velocity_x_m_s - velocity_x_m_s
    relative_y = ion_velocity_y_m_s - velocity_y_m_s
    ion_relative_speed = math.hypot(relative_x, relative_y)
    if relative_z_m_s != 0.0:
        ion_relative_speed = math.hypot(ion_relative_speed, relative_z_m_s)
    ion_mean_thermal_speed = math.sqrt(
        8.0 * BOLTZMANN_J_K * ion_temperature_K / (math.pi * ion_mass_kg)
    )
    ion_drift_ratio = ion_relative_speed / ion_mean_thermal_speed
    shift_ratio = ion_drift_ratio * math.sqrt(8.0 / math.pi)
    neutral_factor, attraction_factor = shifted_maxwellian_ion_factors_row(shift_ratio)
    electron_collection, ion_collection, charge_rate, rate_derivative = oml_shifted_collection_row(
        potential,
        capacitance,
        electron_voltage,
        ion_voltage,
        electron_amplitude,
        ion_amplitude,
        neutral_factor,
        attraction_factor,
    )
    radius_over_debye = radius_m / debye_length
    if potential > 0.0 or not _oml_derived_values_are_valid(
        debye_length,
        capacitance,
        potential,
        electron_voltage,
        ion_voltage,
        electron_amplitude,
        ion_amplitude,
        electron_collection,
        ion_collection,
        charge_rate,
        rate_derivative,
        radius_over_debye,
        ion_drift_ratio,
    ):
        return 0.0, 0.0, True, ERROR_DERIVED_VALUE
    applicable = (
        radius_over_debye <= OML_MAX_RADIUS_OVER_DEBYE
        and ion_drift_ratio <= maximum_ion_drift_ratio
        and ion_amplitude * neutral_factor <= electron_amplitude
    )
    return charge_rate, rate_derivative, applicable, ERROR_NONE


@njit(inline="always", fastmath=False, parallel=False, error_model="numpy")
def _aggregate_relative_drift_charge_row(
    charge_number: float,
    radius_m: float,
    electron_density_m3: float,
    ion_density_m3: float,
    electron_thermal_voltage_V: float,
    ion_thermal_voltage_V: float,
    velocity_x_m_s: float,
    velocity_y_m_s: float,
    ion_velocity_x_m_s: float,
    ion_velocity_y_m_s: float,
    effective_ion_mass_kg: float,
    screening_length_m: float,
    maximum_relative_ion_speed_m_s: float,
    relative_z_m_s: float = 0.0,
) -> tuple[float, float, bool, int]:
    """Evaluate the regularized aggregate two-current charge revision."""

    if not _aggregate_charge_inputs_are_valid(
        radius_m,
        electron_density_m3,
        ion_density_m3,
        electron_thermal_voltage_V,
        ion_thermal_voltage_V,
        effective_ion_mass_kg,
        screening_length_m,
        maximum_relative_ion_speed_m_s,
    ):
        return 0.0, 0.0, True, ERROR_DERIVED_VALUE

    (
        relative_speed,
        effective_speed,
        effective_ion_energy,
        effective_screening_length,
        capacitance,
        surface_potential,
        ion_amplitude,
        electron_amplitude,
    ) = aggregate_point_parameters_row(
        charge_number,
        radius_m,
        electron_density_m3,
        ion_density_m3,
        electron_thermal_voltage_V,
        ion_thermal_voltage_V,
        velocity_x_m_s,
        velocity_y_m_s,
        ion_velocity_x_m_s,
        ion_velocity_y_m_s,
        effective_ion_mass_kg,
        screening_length_m,
        relative_z_m_s,
    )
    ion_collection, electron_collection, charge_rate, rate_derivative = aggregate_collection_row(
        surface_potential,
        capacitance,
        electron_thermal_voltage_V,
        effective_ion_energy,
        ion_amplitude,
        electron_amplitude,
    )

    if not _aggregate_charge_derived_values_are_valid(
        relative_speed,
        effective_speed,
        effective_ion_energy,
        effective_screening_length,
        capacitance,
        surface_potential,
        ion_collection,
        electron_collection,
        charge_rate,
        rate_derivative,
    ):
        return 0.0, 0.0, True, ERROR_DERIVED_VALUE
    return (
        charge_rate,
        rate_derivative,
        relative_speed <= maximum_relative_ion_speed_m_s,
        ERROR_NONE,
    )


@njit(inline="always", fastmath=False, parallel=False, error_model="numpy")
def _aggregate_relative_drift_three_current_charge_row(
    charge_number: float,
    radius_m: float,
    electron_density_m3: float,
    positive_ion_density_m3: float,
    negative_ion_density_m3: float,
    electron_thermal_voltage_V: float,
    positive_ion_thermal_voltage_V: float,
    negative_ion_thermal_voltage_V: float,
    velocity_x_m_s: float,
    velocity_y_m_s: float,
    positive_ion_velocity_x_m_s: float,
    positive_ion_velocity_y_m_s: float,
    negative_ion_velocity_x_m_s: float,
    negative_ion_velocity_y_m_s: float,
    effective_positive_ion_mass_kg: float,
    effective_negative_ion_mass_kg: float,
    screening_length_m: float,
    maximum_relative_ion_speed_m_s: float,
    positive_relative_z_m_s: float = 0.0,
    negative_relative_z_m_s: float = 0.0,
) -> tuple[float, float, bool, int]:
    """Extend two-current charge by one aggregate negative-ion collection term."""

    base_rate, base_derivative, positive_applicable, error = _aggregate_relative_drift_charge_row(
        charge_number,
        radius_m,
        electron_density_m3,
        positive_ion_density_m3,
        electron_thermal_voltage_V,
        positive_ion_thermal_voltage_V,
        velocity_x_m_s,
        velocity_y_m_s,
        positive_ion_velocity_x_m_s,
        positive_ion_velocity_y_m_s,
        effective_positive_ion_mass_kg,
        screening_length_m,
        maximum_relative_ion_speed_m_s,
        positive_relative_z_m_s,
    )
    if error != ERROR_NONE:
        return 0.0, 0.0, True, error
    if not _aggregate_negative_ion_inputs_are_valid(
        negative_ion_density_m3,
        negative_ion_thermal_voltage_V,
        negative_ion_velocity_x_m_s,
        negative_ion_velocity_y_m_s,
        effective_negative_ion_mass_kg,
    ):
        return 0.0, 0.0, True, ERROR_DERIVED_VALUE
    collection, collection_derivative, relative_speed, _, _, valid = (
        _aggregate_negative_ion_collection_row(
            charge_number,
            radius_m,
            negative_ion_density_m3,
            negative_ion_thermal_voltage_V,
            velocity_x_m_s,
            velocity_y_m_s,
            negative_ion_velocity_x_m_s,
            negative_ion_velocity_y_m_s,
            effective_negative_ion_mass_kg,
            screening_length_m,
            negative_relative_z_m_s,
        )
    )
    if not valid:
        return 0.0, 0.0, True, ERROR_DERIVED_VALUE
    charge_rate = base_rate - collection
    rate_derivative = base_derivative - collection_derivative
    if (
        not math.isfinite(charge_rate)
        or not math.isfinite(rate_derivative)
        or rate_derivative >= 0.0
    ):
        return 0.0, 0.0, True, ERROR_DERIVED_VALUE
    return (
        charge_rate,
        rate_derivative,
        positive_applicable and relative_speed <= maximum_relative_ion_speed_m_s,
        ERROR_NONE,
    )


@njit(inline="always", fastmath=False, parallel=False, error_model="numpy")
def _aggregate_negative_ion_inputs_are_valid(
    density_m3: float,
    thermal_voltage_V: float,
    velocity_x_m_s: float,
    velocity_y_m_s: float,
    effective_mass_kg: float,
) -> bool:
    return (
        math.isfinite(density_m3)
        and density_m3 >= 0.0
        and math.isfinite(thermal_voltage_V)
        and thermal_voltage_V > 0.0
        and math.isfinite(velocity_x_m_s)
        and math.isfinite(velocity_y_m_s)
        and math.isfinite(effective_mass_kg)
        and effective_mass_kg > 0.0
    )


@njit(inline="always", fastmath=False, parallel=False, error_model="numpy")
def _aggregate_charge_inputs_are_valid(
    radius_m: float,
    electron_density_m3: float,
    ion_density_m3: float,
    electron_thermal_voltage_V: float,
    ion_thermal_voltage_V: float,
    effective_ion_mass_kg: float,
    screening_length_m: float,
    maximum_relative_ion_speed_m_s: float,
) -> bool:
    """Validate the positive scalar inputs owned by the aggregate revision."""

    positive_values = (
        radius_m,
        electron_density_m3,
        ion_density_m3,
        electron_thermal_voltage_V,
        ion_thermal_voltage_V,
        effective_ion_mass_kg,
        screening_length_m,
        maximum_relative_ion_speed_m_s,
    )
    for value in positive_values:
        if not math.isfinite(value) or value <= 0.0:
            return False
    return True


@njit(inline="always", fastmath=False, parallel=False, error_model="numpy")
def _aggregate_charge_derived_values_are_valid(
    relative_speed_m_s: float,
    effective_speed_m_s: float,
    effective_ion_energy_V: float,
    effective_screening_length_m: float,
    capacitance_F: float,
    surface_potential_V: float,
    ion_collection_number_s: float,
    electron_collection_number_s: float,
    charge_rate_number_s: float,
    charge_rate_derivative_s_inv: float,
) -> bool:
    """Validate the aggregate revision's derived scalar quantities."""

    positive_values = (
        effective_speed_m_s,
        effective_ion_energy_V,
        effective_screening_length_m,
        capacitance_F,
    )
    for value in positive_values:
        if not math.isfinite(value) or value <= 0.0:
            return False
    nonnegative_values = (
        relative_speed_m_s,
        ion_collection_number_s,
        electron_collection_number_s,
    )
    for value in nonnegative_values:
        if not math.isfinite(value) or value < 0.0:
            return False
    return (
        math.isfinite(surface_potential_V)
        and math.isfinite(charge_rate_number_s)
        and math.isfinite(charge_rate_derivative_s_inv)
        and charge_rate_derivative_s_inv < 0.0
    )


@njit(inline="always", fastmath=False, parallel=False, error_model="numpy")
def _oml_derived_values_are_valid(
    debye_length_m: float,
    capacitance_F: float,
    potential_V: float,
    electron_voltage_V: float,
    ion_voltage_V: float,
    electron_amplitude_number_s: float,
    ion_amplitude_number_s: float,
    electron_collection_number_s: float,
    ion_collection_number_s: float,
    charge_rate_number_s: float,
    charge_rate_derivative_s_inv: float,
    radius_over_debye: float,
    ion_drift_ratio: float,
) -> bool:
    positive_values = (
        debye_length_m,
        capacitance_F,
        electron_voltage_V,
        ion_voltage_V,
        electron_amplitude_number_s,
        ion_amplitude_number_s,
    )
    for value in positive_values:
        if not math.isfinite(value) or value <= 0.0:
            return False
    nonnegative_values = (electron_collection_number_s, ion_collection_number_s)
    for value in nonnegative_values:
        if not math.isfinite(value) or value < 0.0:
            return False
    finite_values = (
        potential_V,
        charge_rate_number_s,
        charge_rate_derivative_s_inv,
        radius_over_debye,
        ion_drift_ratio,
    )
    for value in finite_values:
        if not math.isfinite(value):
            return False
    return charge_rate_derivative_s_inv < 0.0
