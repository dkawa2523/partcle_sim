"""Pure vectorized force formulas over already sampled primitives."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal, cast

import numpy as np
from numba import njit
from numba.core.registry import CPUDispatcher
from numpy.typing import NDArray

from ..numerical_status import NUMERICAL_STATUS_OK, PHYSICS_NUMERICAL_FAILURE

type FloatArray = NDArray[np.float64]
type BoolArray = NDArray[np.bool_]
type UInt8Array = NDArray[np.uint8]

BOLTZMANN_J_K = 1.380649e-23
ELEMENTARY_CHARGE_C = 1.602176634e-19
VACUUM_PERMITTIVITY_F_M = 8.8541878128e-12
EPSTEIN_MIN_LAMBDA_OVER_RADIUS = 10.0
EPSTEIN_MAX_SPEED_OVER_MEAN_THERMAL = 0.1
EPSTEIN_FINITE_SPEED_SERIES_LIMIT = 0.1
STOKES_CUNNINGHAM_MIN_KNUDSEN_RADIUS = 0.03
STOKES_CUNNINGHAM_MAX_KNUDSEN_RADIUS = 7.2
STOKES_CUNNINGHAM_MAX_REYNOLDS = 0.1
ION_DRAG_MAX_SCALE_OVER_DEBYE = 0.1
ION_DRAG_MIN_MEAN_FREE_PATH_OVER_DEBYE = 10.0
AGGREGATE_ION_DRAG_RELATIVE_SPEED_REGULARIZATION_M_S = 1.0
AGGREGATE_ION_DRAG_CHARGE_SQUARE_REGULARIZATION = 1.0e-20
IMAGE_ION_DRAG_LOG_ARGUMENT_OFFSET = 1.0e-12
IMAGE_ION_DRAG_ELECTRIC_FIELD_SQUARE_FLOOR_V2_M2 = 1.0
WALDMANN_GALLIS_MIN_MEAN_FREE_PATH_OVER_RADIUS = 10.0
WALDMANN_GALLIS_MAX_SPEED_OVER_MEAN_THERMAL = 0.1
RAREFIED_VORTICITY_LIFT_MIN_MEAN_FREE_PATH_OVER_RADIUS = 10.0
SAFFMAN_MAX_MEAN_FREE_PATH_OVER_RADIUS = 0.1
SAFFMAN_MAX_SLIP_REYNOLDS = 0.1
SAFFMAN_MAX_SHEAR_REYNOLDS = 0.1
SAFFMAN_MAX_SLIP_TO_SQRT_SHEAR_REYNOLDS = 0.1
SAFFMAN_LIFT_COEFFICIENT = 6.46
_ALLEN_RAABE_A1 = 1.142
_ALLEN_RAABE_A2 = 0.558
_ALLEN_RAABE_A3 = 0.999
_BOUND_ROUNDOFF_FACTOR = 1.0 + 64.0 * np.finfo(np.float64).eps

CONTINUOUS_APPLICABILITY_OK = np.uint8(0)
CONTINUOUS_APPLICABILITY_NUMERICAL_FAILURE = np.uint8(1)


class PhysicsEvaluationError(ValueError):
    """A primitive or derived physics value cannot define a finite rate."""


@dataclass(frozen=True, slots=True)
class LinearRelaxation:
    """Instantaneous positive relaxation form and its applicability verdict."""

    rate_s_inv: FloatArray
    target_velocity_m_s: FloatArray
    applicable: NDArray[np.bool_]


@dataclass(frozen=True, slots=True)
class BarnesIonDragEvaluation:
    """Local acceleration and inspectable cross sections for Barnes ion drag."""

    acceleration_m_s2: FloatArray
    collection_cross_section_m2: FloatArray
    orbital_cross_section_m2: FloatArray
    debye_length_m: FloatArray
    surface_potential_V: FloatArray
    collection_impact_parameter_m: FloatArray
    orbital_impact_parameter_m: FloatArray
    coulomb_logarithm: FloatArray
    ion_drift_ratio: FloatArray
    applicable: BoolArray


@dataclass(frozen=True, slots=True)
class BarnesIonDragGlobalBounds:
    """Prepared per-particle enclosure and velocity-independent applicability."""

    acceleration_abs_upper_m_s2: FloatArray
    static_applicable: BoolArray
    debye_length_lower_m: float
    debye_length_upper_m: float
    positive_ion_temperature_lower_K: float


@dataclass(frozen=True, slots=True)
class RelativeFlowScreenedIonDragEvaluation:
    """Inspectable result of the aggregate relative-flow sensitivity revision."""

    acceleration_m_s2: FloatArray
    collection_cross_section_m2: FloatArray
    orbital_cross_section_m2: FloatArray
    screening_radius_m: FloatArray
    surface_potential_V: FloatArray
    effective_speed_m_s: FloatArray
    applicable: BoolArray


@dataclass(frozen=True, slots=True)
class ElectricFieldDirectedImageIonDragEvaluation:
    """Inspectable result of the electric-field-directed image sensitivity revision."""

    acceleration_m_s2: FloatArray
    collection_cross_section_m2: FloatArray
    orbital_cross_section_m2: FloatArray
    surface_potential_V: FloatArray
    ion_speed_m_s: FloatArray
    effective_speed_m_s: FloatArray
    applicable: BoolArray


@dataclass(frozen=True, slots=True)
class WaldmannGallisThermophoresisEvaluation:
    """Local acceleration and applicability of the heat-flux thermophoresis model."""

    acceleration_m_s2: FloatArray
    mean_thermal_speed_m_s: FloatArray
    mean_free_path_over_radius: FloatArray
    relative_speed_ratio: FloatArray
    applicable: BoolArray


@dataclass(frozen=True, slots=True)
class WaldmannGallisThermophoresisGlobalBounds:
    """Prepared component acceleration bound and particle-size applicability."""

    acceleration_abs_upper_m_s2: FloatArray
    static_applicable: BoolArray


@dataclass(frozen=True, slots=True)
class TalbotThermophoresisEvaluation:
    """Local acceleration and dimensionless groups for Talbot thermophoresis."""

    acceleration_m_s2: FloatArray
    knudsen_radius: FloatArray
    conductivity_ratio: FloatArray
    applicable: BoolArray


@dataclass(frozen=True, slots=True)
class TalbotThermophoresisGlobalBounds:
    """Prepared component acceleration bound for the wide-Knudsen Talbot model."""

    acceleration_abs_upper_m_s2: FloatArray
    static_applicable: BoolArray


@dataclass(frozen=True, slots=True)
class SaffmanLiftEvaluation:
    """Local Saffman acceleration and radius-based applicability groups."""

    acceleration_m_s2: FloatArray
    slip_reynolds_radius: FloatArray
    shear_reynolds_radius: FloatArray
    mean_free_path_over_radius: FloatArray
    applicable: BoolArray


@dataclass(frozen=True, slots=True)
class SaffmanLiftGlobalBounds:
    """Prepared acceleration coupling and static continuum/shear certificate."""

    coupling_rate_abs_upper_s_inv: FloatArray
    gas_velocity_abs_upper_m_s: FloatArray
    shear_reynolds_lower: FloatArray
    shear_reynolds_upper: FloatArray
    static_applicable: BoolArray


@dataclass(frozen=True, slots=True)
class RarefiedVorticityLiftEvaluation:
    """Local acceleration and applicability of the RZ lift sensitivity model."""

    acceleration_m_s2: FloatArray
    coupling_rate_s_inv: FloatArray
    mean_free_path_over_radius: FloatArray
    applicable: BoolArray


@dataclass(frozen=True, slots=True)
class RarefiedVorticityLiftGlobalBounds:
    """Prepared velocity-coupling and static-applicability bounds."""

    coupling_rate_abs_upper_s_inv: FloatArray
    gas_velocity_abs_upper_m_s: FloatArray
    static_applicable: BoolArray


def talbot_thermophoresis(
    *,
    mass_kg: FloatArray,
    drag_diameter_m: FloatArray,
    gas_temperature_K: FloatArray,
    gas_temperature_gradient_K_m: FloatArray,
    gas_dynamic_viscosity_Pa_s: FloatArray,
    gas_density_kg_m3: FloatArray,
    gas_thermal_conductivity_W_m_K: FloatArray,
    gas_mean_free_path_m: FloatArray,
    particle_thermal_conductivity_W_m_K: float,
    thermal_slip_coefficient: float,
    momentum_exchange_coefficient: float,
    thermal_exchange_coefficient: float,
) -> TalbotThermophoresisEvaluation:
    """Evaluate Talbot's cross-regime force with Kn = lambda / (drag diameter / 2)."""

    count = _common_count(
        mass_kg,
        drag_diameter_m,
        gas_temperature_K,
        gas_dynamic_viscosity_Pa_s,
        gas_density_kg_m3,
        gas_thermal_conductivity_W_m_K,
        gas_mean_free_path_m,
    )
    if gas_temperature_gradient_K_m.shape != (count, 2):
        raise PhysicsEvaluationError("Talbot temperature gradient must have shape [N, 2]")
    for value, name in (
        (mass_kg, "mass_kg"),
        (drag_diameter_m, "drag_diameter_m"),
        (gas_temperature_K, "gas_temperature"),
        (gas_dynamic_viscosity_Pa_s, "gas_dynamic_viscosity"),
        (gas_density_kg_m3, "gas_density"),
        (gas_thermal_conductivity_W_m_K, "gas_thermal_conductivity"),
        (gas_mean_free_path_m, "gas_mean_free_path"),
    ):
        _require_positive(value, name)
    _require_finite(gas_temperature_gradient_K_m, "gas_temperature_gradient")
    particle_conductivity = _finite_positive_scalar(
        particle_thermal_conductivity_W_m_K,
        "particle_thermal_conductivity_W_m_K",
    )
    thermal_slip = _finite_positive_scalar(
        thermal_slip_coefficient,
        "thermal_slip_coefficient",
    )
    momentum_exchange = _finite_positive_scalar(
        momentum_exchange_coefficient,
        "momentum_exchange_coefficient",
    )
    thermal_exchange = _finite_positive_scalar(
        thermal_exchange_coefficient,
        "thermal_exchange_coefficient",
    )

    knudsen_radius = np.empty(count, dtype=np.float64)
    conductivity_ratio = np.empty(count, dtype=np.float64)
    acceleration = np.empty((count, 2), dtype=np.float64)
    scalar = cast(CPUDispatcher, talbot_factor_row).py_func
    try:
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            for row in range(count):
                factor, knudsen_radius[row], conductivity_ratio[row], _ = scalar(
                    mass_kg[row],
                    drag_diameter_m[row],
                    gas_temperature_K[row],
                    gas_density_kg_m3[row],
                    gas_dynamic_viscosity_Pa_s[row],
                    gas_thermal_conductivity_W_m_K[row],
                    gas_mean_free_path_m[row],
                    particle_conductivity,
                    thermal_slip,
                    momentum_exchange,
                    thermal_exchange,
                )
                acceleration[row] = factor * gas_temperature_gradient_K_m[row]
    except PhysicsEvaluationError:
        raise
    except (ArithmeticError, ValueError) as error:
        raise PhysicsEvaluationError(
            "talbot thermophoresis produced a non-finite derived value"
        ) from error
    if not bool(
        np.isfinite(knudsen_radius).all()
        and np.isfinite(conductivity_ratio).all()
        and np.isfinite(acceleration).all()
    ):
        raise PhysicsEvaluationError("Talbot thermophoresis produced a non-finite value")
    return TalbotThermophoresisEvaluation(
        acceleration,
        knudsen_radius,
        conductivity_ratio,
        np.ones(count, dtype=np.bool_),
    )


def talbot_thermophoresis_global_bounds(
    *,
    mass_kg: FloatArray,
    drag_diameter_m: FloatArray,
    gas_temperature_lower_K: float,
    gas_temperature_gradient_abs_upper_K_m: FloatArray,
    gas_dynamic_viscosity_upper_Pa_s: float,
    gas_density_lower_kg_m3: float,
    gas_thermal_conductivity_lower_W_m_K: float,
    gas_thermal_conductivity_upper_W_m_K: float,
    gas_mean_free_path_lower_m: float,
    gas_mean_free_path_upper_m: float,
    particle_thermal_conductivity_W_m_K: float,
    thermal_slip_coefficient: float,
    momentum_exchange_coefficient: float,
    thermal_exchange_coefficient: float,
) -> TalbotThermophoresisGlobalBounds:
    """Enclose Talbot acceleration over independent primitive field bounds."""

    count = _common_count(mass_kg, drag_diameter_m)
    _require_positive(mass_kg, "mass_kg")
    _require_positive(drag_diameter_m, "drag_diameter_m")
    gradient = _component_abs_upper(
        gas_temperature_gradient_abs_upper_K_m,
        "gas_temperature_gradient_abs_upper_K_m",
    )
    temperature_lower = _finite_positive_scalar(
        gas_temperature_lower_K,
        "gas_temperature_lower_K",
    )
    viscosity_upper = _finite_positive_scalar(
        gas_dynamic_viscosity_upper_Pa_s,
        "gas_dynamic_viscosity_upper_Pa_s",
    )
    density_lower = _finite_positive_scalar(
        gas_density_lower_kg_m3,
        "gas_density_lower_kg_m3",
    )
    conductivity_lower = _finite_positive_scalar(
        gas_thermal_conductivity_lower_W_m_K,
        "gas_thermal_conductivity_lower_W_m_K",
    )
    conductivity_upper = _finite_positive_scalar(
        gas_thermal_conductivity_upper_W_m_K,
        "gas_thermal_conductivity_upper_W_m_K",
    )
    mean_free_path_lower = _finite_positive_scalar(
        gas_mean_free_path_lower_m,
        "gas_mean_free_path_lower_m",
    )
    mean_free_path_upper = _finite_positive_scalar(
        gas_mean_free_path_upper_m,
        "gas_mean_free_path_upper_m",
    )
    if conductivity_lower > conductivity_upper or mean_free_path_lower > mean_free_path_upper:
        raise PhysicsEvaluationError("Talbot primitive bounds are reversed")
    particle_conductivity = _finite_positive_scalar(
        particle_thermal_conductivity_W_m_K,
        "particle_thermal_conductivity_W_m_K",
    )
    thermal_slip = _finite_positive_scalar(
        thermal_slip_coefficient,
        "thermal_slip_coefficient",
    )
    momentum_exchange = _finite_positive_scalar(
        momentum_exchange_coefficient,
        "momentum_exchange_coefficient",
    )
    thermal_exchange = _finite_positive_scalar(
        thermal_exchange_coefficient,
        "thermal_exchange_coefficient",
    )

    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        knudsen_radius_lower = 2.0 * (mean_free_path_lower / drag_diameter_m)
        knudsen_radius_upper = 2.0 * (mean_free_path_upper / drag_diameter_m)
        ratio_lower = conductivity_lower / particle_conductivity
        ratio_upper = conductivity_upper / particle_conductivity
        correction_upper = thermal_slip * (ratio_upper + thermal_exchange * knudsen_radius_upper)
        correction_upper /= (1.0 + 3.0 * momentum_exchange * knudsen_radius_lower) * (
            1.0 + 2.0 * ratio_lower + 2.0 * thermal_exchange * knudsen_radius_lower
        )
        factor_upper = (
            6.0
            * math.pi
            * drag_diameter_m
            * viscosity_upper**2
            * correction_upper
            / (mass_kg * density_lower * temperature_lower)
        )
        acceleration_upper = factor_upper[:, None] * gradient[None, :]
    acceleration_bound = _outward_abs_upper(
        acceleration_upper,
        "Talbot thermophoresis acceleration bound",
    )
    return TalbotThermophoresisGlobalBounds(
        acceleration_bound,
        np.ones(count, dtype=np.bool_),
    )


def saffman_lift(
    *,
    mass_kg: FloatArray,
    drag_diameter_m: FloatArray,
    velocity_m_s: FloatArray,
    gas_velocity_m_s: FloatArray,
    gas_density_kg_m3: FloatArray,
    gas_dynamic_viscosity_Pa_s: FloatArray,
    gas_mean_free_path_m: FloatArray,
    out_of_plane_gas_vorticity_s_inv: FloatArray,
    coordinate_system: Literal["cartesian_xy", "axisymmetric_rz"],
) -> SaffmanLiftEvaluation:
    """Evaluate COMSOL's two-dimensional Saffman expression without a zero division."""

    count = _common_count(
        mass_kg,
        drag_diameter_m,
        gas_density_kg_m3,
        gas_dynamic_viscosity_Pa_s,
        gas_mean_free_path_m,
        out_of_plane_gas_vorticity_s_inv,
    )
    if velocity_m_s.shape != (count, 2) or gas_velocity_m_s.shape != (count, 2):
        raise PhysicsEvaluationError("Saffman lift vectors must have shape [N, 2]")
    for value, name in (
        (mass_kg, "mass_kg"),
        (drag_diameter_m, "drag_diameter_m"),
        (gas_density_kg_m3, "gas_density"),
        (gas_dynamic_viscosity_Pa_s, "gas_dynamic_viscosity"),
        (gas_mean_free_path_m, "gas_mean_free_path"),
    ):
        _require_positive(value, name)
    _require_finite(out_of_plane_gas_vorticity_s_inv, "out_of_plane_gas_vorticity")
    if not bool(np.isfinite(velocity_m_s).all() and np.isfinite(gas_velocity_m_s).all()):
        raise PhysicsEvaluationError("Saffman lift velocities must be finite")
    if coordinate_system not in ("cartesian_xy", "axisymmetric_rz"):
        raise PhysicsEvaluationError("unsupported Saffman coordinate system")

    coupling_rate = np.empty(count, dtype=np.float64)
    acceleration = np.empty((count, 2), dtype=np.float64)
    mean_free_path_over_radius = np.empty(count, dtype=np.float64)
    slip_reynolds = np.empty(count, dtype=np.float64)
    shear_reynolds = np.empty(count, dtype=np.float64)
    vorticity_abs = np.abs(out_of_plane_gas_vorticity_s_inv)
    scalar = cast(CPUDispatcher, saffman_factors_row).py_func
    try:
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            for row in range(count):
                (
                    coupling_rate[row],
                    signed,
                    mean_free_path_over_radius[row],
                    slip_reynolds[row],
                    shear_reynolds[row],
                ) = scalar(
                    mass_kg[row],
                    drag_diameter_m[row],
                    velocity_m_s[row, 0],
                    velocity_m_s[row, 1],
                    gas_velocity_m_s[row, 0],
                    gas_velocity_m_s[row, 1],
                    gas_density_kg_m3[row],
                    gas_dynamic_viscosity_Pa_s[row],
                    gas_mean_free_path_m[row],
                    out_of_plane_gas_vorticity_s_inv[row],
                )
                relative = gas_velocity_m_s[row] - velocity_m_s[row]
                if coordinate_system == "cartesian_xy":
                    acceleration[row] = signed * relative[1], -signed * relative[0]
                else:
                    acceleration[row] = -signed * relative[1], signed * relative[0]
    except PhysicsEvaluationError:
        raise
    except (ArithmeticError, ValueError) as error:
        raise PhysicsEvaluationError("saffman lift produced a non-finite derived value") from error
    if not bool(
        np.isfinite(acceleration).all()
        and np.isfinite(slip_reynolds).all()
        and np.isfinite(shear_reynolds).all()
        and np.isfinite(mean_free_path_over_radius).all()
    ):
        raise PhysicsEvaluationError("Saffman lift produced a non-finite value")
    applicable = (
        (mean_free_path_over_radius <= SAFFMAN_MAX_MEAN_FREE_PATH_OVER_RADIUS)
        & (slip_reynolds <= SAFFMAN_MAX_SLIP_REYNOLDS)
        & (shear_reynolds <= SAFFMAN_MAX_SHEAR_REYNOLDS)
        & (
            (vorticity_abs == 0.0)
            | (slip_reynolds <= SAFFMAN_MAX_SLIP_TO_SQRT_SHEAR_REYNOLDS * np.sqrt(shear_reynolds))
        )
    )
    return SaffmanLiftEvaluation(
        acceleration,
        slip_reynolds,
        shear_reynolds,
        mean_free_path_over_radius,
        applicable,
    )


def saffman_lift_global_bounds(
    *,
    mass_kg: FloatArray,
    drag_diameter_m: FloatArray,
    gas_density_lower_kg_m3: float,
    gas_density_upper_kg_m3: float,
    gas_dynamic_viscosity_lower_Pa_s: float,
    gas_dynamic_viscosity_upper_Pa_s: float,
    gas_mean_free_path_upper_m: float,
    out_of_plane_gas_vorticity_abs_lower_s_inv: float,
    out_of_plane_gas_vorticity_abs_upper_s_inv: float,
    gas_velocity_abs_upper_m_s: FloatArray,
) -> SaffmanLiftGlobalBounds:
    """Prepare the Saffman coupling bound and velocity-independent certificate."""

    _common_count(mass_kg, drag_diameter_m)
    _require_positive(mass_kg, "mass_kg")
    _require_positive(drag_diameter_m, "drag_diameter_m")
    density_lower = _finite_positive_scalar(
        gas_density_lower_kg_m3,
        "gas_density_lower_kg_m3",
    )
    density_upper = _finite_positive_scalar(
        gas_density_upper_kg_m3,
        "gas_density_upper_kg_m3",
    )
    if density_lower > density_upper:
        raise PhysicsEvaluationError("gas density bounds are reversed")
    viscosity_lower = _finite_positive_scalar(
        gas_dynamic_viscosity_lower_Pa_s,
        "gas_dynamic_viscosity_lower_Pa_s",
    )
    viscosity_upper = _finite_positive_scalar(
        gas_dynamic_viscosity_upper_Pa_s,
        "gas_dynamic_viscosity_upper_Pa_s",
    )
    if viscosity_lower > viscosity_upper:
        raise PhysicsEvaluationError("gas dynamic-viscosity bounds are reversed")
    mean_free_path_upper = _finite_positive_scalar(
        gas_mean_free_path_upper_m,
        "gas_mean_free_path_upper_m",
    )
    vorticity_lower = _finite_nonnegative_scalar(
        out_of_plane_gas_vorticity_abs_lower_s_inv,
        "out_of_plane_gas_vorticity_abs_lower_s_inv",
    )
    vorticity_upper = _finite_nonnegative_scalar(
        out_of_plane_gas_vorticity_abs_upper_s_inv,
        "out_of_plane_gas_vorticity_abs_upper_s_inv",
    )
    if vorticity_lower > vorticity_upper:
        raise PhysicsEvaluationError("gas-vorticity absolute bounds are reversed")
    gas_velocity_upper = _component_abs_upper(
        gas_velocity_abs_upper_m_s,
        "gas_velocity_abs_upper_m_s",
    )

    radius_m = 0.5 * drag_diameter_m
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        coupling_upper = (
            SAFFMAN_LIFT_COEFFICIENT
            * radius_m**2
            * np.sqrt(viscosity_upper * density_upper * vorticity_upper)
            / mass_kg
        )
        mean_free_path_over_radius_upper = mean_free_path_upper / radius_m
        shear_reynolds_upper = density_upper * radius_m**2 * vorticity_upper
        shear_reynolds_upper /= viscosity_lower
        shear_reynolds_lower = density_lower * radius_m**2 * vorticity_lower
        shear_reynolds_lower /= viscosity_upper
        shear_reynolds_lower = np.nextafter(
            shear_reynolds_lower / _BOUND_ROUNDOFF_FACTOR,
            0.0,
        )
    coupling_bound = _outward_abs_upper(coupling_upper, "Saffman coupling-rate bound")
    if not bool(
        np.isfinite(mean_free_path_over_radius_upper).all()
        and np.isfinite(shear_reynolds_upper).all()
        and np.isfinite(shear_reynolds_lower).all()
    ):
        raise PhysicsEvaluationError("Saffman applicability bound is not finite")
    static_applicable = (
        mean_free_path_over_radius_upper <= SAFFMAN_MAX_MEAN_FREE_PATH_OVER_RADIUS
    ) & (shear_reynolds_upper <= SAFFMAN_MAX_SHEAR_REYNOLDS)
    return SaffmanLiftGlobalBounds(
        coupling_bound,
        gas_velocity_upper,
        shear_reynolds_lower,
        shear_reynolds_upper,
        static_applicable,
    )


def saffman_lift_acceleration_abs_upper(
    *,
    coupling_rate_abs_upper_s_inv: FloatArray,
    gas_velocity_abs_upper_m_s: FloatArray,
    velocity_abs_upper_m_s: FloatArray,
) -> FloatArray:
    """Bound either two-dimensional Saffman orientation over a velocity box."""

    result, status = saffman_lift_acceleration_abs_upper_batch(
        coupling_rate_abs_upper_s_inv=coupling_rate_abs_upper_s_inv,
        gas_velocity_abs_upper_m_s=gas_velocity_abs_upper_m_s,
        velocity_abs_upper_m_s=velocity_abs_upper_m_s,
    )
    if bool(np.any(status != NUMERICAL_STATUS_OK)):
        raise PhysicsEvaluationError("Saffman lift bound is not finite")
    return result


@njit(cache=True, fastmath=False, error_model="numpy")
def velocity_acceleration_abs_upper_row(
    rate: float,
    target_x: float,
    target_y: float,
    velocity_x: float,
    velocity_y: float,
    cross: bool,
    incoming_status: int | np.uint8,
) -> tuple[float, float, int]:
    """One strict bound body for linear and cross-coupled velocity terms."""

    if (math.isfinite(velocity_x) and velocity_x < 0.0) or (
        math.isfinite(velocity_y) and velocity_y < 0.0
    ):
        raise PhysicsEvaluationError("velocity_abs_upper_m_s must be nonnegative")
    status = int(incoming_status)
    if status == NUMERICAL_STATUS_OK and not _continuous_velocity_is_finite(velocity_x, velocity_y):
        status = int(PHYSICS_NUMERICAL_FAILURE)
    if status != NUMERICAL_STATUS_OK:
        velocity_x, velocity_y = 0.0, 0.0
    relative_x = target_x + velocity_x
    relative_y = target_y + velocity_y
    if cross:
        relative_x = np.nextafter(relative_x, np.inf)
        relative_y = np.nextafter(relative_y, np.inf)
        relative_x, relative_y = relative_y, relative_x
    result_x = np.nextafter(rate * relative_x * _BOUND_ROUNDOFF_FACTOR, np.inf)
    result_y = np.nextafter(rate * relative_y * _BOUND_ROUNDOFF_FACTOR, np.inf)
    if status == NUMERICAL_STATUS_OK and not _continuous_velocity_is_finite(result_x, result_y):
        status = int(PHYSICS_NUMERICAL_FAILURE)
    if status != NUMERICAL_STATUS_OK:
        result_x, result_y = 0.0, 0.0
    return result_x, result_y, status


@njit(cache=True, fastmath=False, error_model="numpy")
def velocity_acceleration_abs_upper_into(
    rate: FloatArray,
    target: FloatArray,
    velocity: FloatArray,
    cross: bool,
    result: FloatArray,
    status: UInt8Array,
) -> None:
    """Fill caller-owned bound and preserve each incoming first failure."""

    for row in range(rate.size):
        result[row, 0], result[row, 1], status[row] = velocity_acceleration_abs_upper_row(
            rate[row],
            target[0],
            target[1],
            velocity[row, 0],
            velocity[row, 1],
            cross,
            status[row],
        )


def saffman_lift_acceleration_abs_upper_batch(
    *,
    coupling_rate_abs_upper_s_inv: FloatArray,
    gas_velocity_abs_upper_m_s: FloatArray,
    velocity_abs_upper_m_s: FloatArray,
    numerical_status: UInt8Array | None = None,
) -> tuple[FloatArray, UInt8Array]:
    """Bound Saffman cross-slip acceleration while localizing row failures."""

    count = _common_count(coupling_rate_abs_upper_s_inv)
    _require_nonnegative(coupling_rate_abs_upper_s_inv, "coupling_rate_abs_upper_s_inv")
    gas_velocity = _component_abs_upper(
        gas_velocity_abs_upper_m_s,
        "gas_velocity_abs_upper_m_s",
    )
    velocity, _ = _continuous_velocity_bound(velocity_abs_upper_m_s, count)
    status = _force_numerical_status(numerical_status, count)
    result = np.empty((count, 2), dtype=np.float64)
    velocity_acceleration_abs_upper_into(
        coupling_rate_abs_upper_s_inv, gas_velocity, velocity, True, result, status
    )
    return result, status


def saffman_lift_continuous_applicability_batch(
    *,
    static_applicable: BoolArray,
    drag_diameter_m: FloatArray,
    velocity_abs_upper_m_s: FloatArray,
    gas_velocity_abs_upper_m_s: FloatArray,
    gas_density_upper_kg_m3: float,
    gas_dynamic_viscosity_lower_Pa_s: float,
    shear_reynolds_lower: FloatArray,
    shear_reynolds_upper: FloatArray,
) -> tuple[BoolArray, UInt8Array]:
    """Certify the radius-based Saffman slip-Reynolds gate over a path box."""

    static = np.asarray(static_applicable, dtype=np.bool_)
    count = _common_count(drag_diameter_m)
    if static.shape != (count,):
        raise PhysicsEvaluationError("Saffman static applicability must have shape [N]")
    _require_positive(drag_diameter_m, "drag_diameter_m")
    velocity, _ = _continuous_velocity_bound(velocity_abs_upper_m_s, count)
    gas_velocity = _component_abs_upper(
        gas_velocity_abs_upper_m_s,
        "gas_velocity_abs_upper_m_s",
    )
    density_upper = _finite_positive_scalar(
        gas_density_upper_kg_m3,
        "gas_density_upper_kg_m3",
    )
    viscosity_lower = _finite_positive_scalar(
        gas_dynamic_viscosity_lower_Pa_s,
        "gas_dynamic_viscosity_lower_Pa_s",
    )
    shear_lower = np.asarray(shear_reynolds_lower, dtype=np.float64)
    shear_upper = np.asarray(shear_reynolds_upper, dtype=np.float64)
    if shear_lower.shape != (count,):
        raise PhysicsEvaluationError("Saffman shear-Reynolds lower bound must have shape [N]")
    if shear_upper.shape != (count,):
        raise PhysicsEvaluationError("Saffman shear-Reynolds upper bound must have shape [N]")
    _require_nonnegative(shear_lower, "shear_reynolds_lower")
    _require_nonnegative(shear_upper, "shear_reynolds_upper")
    applicable = np.empty(count, dtype=np.bool_)
    status = np.empty(count, dtype=np.uint8)
    _saffman_continuous_applicability_into(
        static,
        drag_diameter_m,
        velocity,
        gas_velocity,
        density_upper,
        viscosity_lower,
        shear_lower,
        shear_upper,
        applicable,
        status,
    )
    return applicable, status


def rarefied_vorticity_lift(
    *,
    mass_kg: FloatArray,
    drag_diameter_m: FloatArray,
    velocity_m_s: FloatArray,
    gas_velocity_m_s: FloatArray,
    gas_density_kg_m3: FloatArray,
    gas_mean_free_path_m: FloatArray,
    azimuthal_gas_vorticity_s_inv: FloatArray,
    lift_coefficient: float,
) -> RarefiedVorticityLiftEvaluation:
    """Evaluate the documented axisymmetric rarefied-vorticity sensitivity."""

    count = _common_count(
        mass_kg,
        drag_diameter_m,
        gas_density_kg_m3,
        gas_mean_free_path_m,
        azimuthal_gas_vorticity_s_inv,
    )
    if velocity_m_s.shape != (count, 2) or gas_velocity_m_s.shape != (count, 2):
        raise PhysicsEvaluationError("rarefied-vorticity lift vectors must have shape [N, 2]")
    _require_positive(mass_kg, "mass_kg")
    _require_positive(drag_diameter_m, "drag_diameter_m")
    _require_positive(gas_density_kg_m3, "gas_density")
    _require_positive(gas_mean_free_path_m, "gas_mean_free_path")
    _require_finite(azimuthal_gas_vorticity_s_inv, "azimuthal_gas_vorticity")
    coefficient = _finite_positive_scalar(lift_coefficient, "lift_coefficient")
    if not bool(np.isfinite(velocity_m_s).all() and np.isfinite(gas_velocity_m_s).all()):
        raise PhysicsEvaluationError("rarefied-vorticity lift velocities must be finite")

    coupling_rate = np.empty(count, dtype=np.float64)
    acceleration = np.empty((count, 2), dtype=np.float64)
    mean_free_path_over_radius = np.empty(count, dtype=np.float64)
    scalar = cast(CPUDispatcher, rarefied_lift_factors_row).py_func
    try:
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            for row in range(count):
                coupling_rate[row], mean_free_path_over_radius[row], _ = scalar(
                    mass_kg[row],
                    drag_diameter_m[row],
                    gas_density_kg_m3[row],
                    gas_mean_free_path_m[row],
                    azimuthal_gas_vorticity_s_inv[row],
                    coefficient,
                )
                relative = gas_velocity_m_s[row] - velocity_m_s[row]
                acceleration[row] = (
                    coupling_rate[row] * relative[1],
                    -coupling_rate[row] * relative[0],
                )
    except PhysicsEvaluationError:
        raise
    except (ArithmeticError, ValueError) as error:
        raise PhysicsEvaluationError(
            "rarefied vorticity lift produced a non-finite derived value"
        ) from error
    if not bool(
        np.isfinite(coupling_rate).all()
        and np.isfinite(acceleration).all()
        and np.isfinite(mean_free_path_over_radius).all()
    ):
        raise PhysicsEvaluationError("rarefied-vorticity lift produced a non-finite value")
    applicable = (
        mean_free_path_over_radius >= RAREFIED_VORTICITY_LIFT_MIN_MEAN_FREE_PATH_OVER_RADIUS
    )
    return RarefiedVorticityLiftEvaluation(
        acceleration,
        coupling_rate,
        mean_free_path_over_radius,
        applicable,
    )


def rarefied_vorticity_lift_global_bounds(
    *,
    mass_kg: FloatArray,
    drag_diameter_m: FloatArray,
    gas_density_upper_kg_m3: float,
    gas_mean_free_path_lower_m: float,
    gas_mean_free_path_upper_m: float,
    azimuthal_gas_vorticity_abs_upper_s_inv: float,
    gas_velocity_abs_upper_m_s: FloatArray,
    lift_coefficient: float,
) -> RarefiedVorticityLiftGlobalBounds:
    """Prepare a global cross-velocity bound and the high-Kn certificate."""

    _common_count(mass_kg, drag_diameter_m)
    _require_positive(mass_kg, "mass_kg")
    _require_positive(drag_diameter_m, "drag_diameter_m")
    density_upper = _finite_positive_scalar(
        gas_density_upper_kg_m3,
        "gas_density_upper_kg_m3",
    )
    mean_free_path_lower = _finite_positive_scalar(
        gas_mean_free_path_lower_m,
        "gas_mean_free_path_lower_m",
    )
    mean_free_path_upper = _finite_positive_scalar(
        gas_mean_free_path_upper_m,
        "gas_mean_free_path_upper_m",
    )
    if mean_free_path_lower > mean_free_path_upper:
        raise PhysicsEvaluationError("gas mean-free-path bounds are reversed")
    vorticity_upper = float(azimuthal_gas_vorticity_abs_upper_s_inv)
    if not math.isfinite(vorticity_upper) or vorticity_upper < 0.0:
        raise PhysicsEvaluationError(
            "azimuthal_gas_vorticity_abs_upper_s_inv must be finite and nonnegative"
        )
    gas_velocity_upper = _component_abs_upper(
        gas_velocity_abs_upper_m_s,
        "gas_velocity_abs_upper_m_s",
    )
    coefficient = _finite_positive_scalar(lift_coefficient, "lift_coefficient")

    radius_m = 0.5 * drag_diameter_m
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        coupling_upper = np.nextafter(
            coefficient
            * math.pi
            * density_upper
            * mean_free_path_upper
            * radius_m**2
            * vorticity_upper
            / mass_kg
            * _BOUND_ROUNDOFF_FACTOR,
            np.inf,
        )
        minimum_knudsen = np.nextafter(mean_free_path_lower / radius_m, -np.inf)
    if not bool(
        np.isfinite(coupling_upper).all()
        and (coupling_upper >= 0.0).all()
        and np.isfinite(minimum_knudsen).all()
    ):
        raise PhysicsEvaluationError("rarefied-vorticity lift global bound is not finite")
    return RarefiedVorticityLiftGlobalBounds(
        coupling_upper,
        gas_velocity_upper,
        minimum_knudsen >= RAREFIED_VORTICITY_LIFT_MIN_MEAN_FREE_PATH_OVER_RADIUS,
    )


def rarefied_vorticity_lift_acceleration_abs_upper(
    *,
    coupling_rate_abs_upper_s_inv: FloatArray,
    gas_velocity_abs_upper_m_s: FloatArray,
    velocity_abs_upper_m_s: FloatArray,
) -> FloatArray:
    """Bound the RZ lift acceleration over a component velocity box."""

    result, status = rarefied_vorticity_lift_acceleration_abs_upper_batch(
        coupling_rate_abs_upper_s_inv=coupling_rate_abs_upper_s_inv,
        gas_velocity_abs_upper_m_s=gas_velocity_abs_upper_m_s,
        velocity_abs_upper_m_s=velocity_abs_upper_m_s,
    )
    if bool(np.any(status != NUMERICAL_STATUS_OK)):
        raise PhysicsEvaluationError("rarefied-vorticity lift bound is not finite")
    return result


def rarefied_vorticity_lift_acceleration_abs_upper_batch(
    *,
    coupling_rate_abs_upper_s_inv: FloatArray,
    gas_velocity_abs_upper_m_s: FloatArray,
    velocity_abs_upper_m_s: FloatArray,
    numerical_status: UInt8Array | None = None,
) -> tuple[FloatArray, UInt8Array]:
    """Bound the cross-coupled lift while preserving row-local failures."""

    count = _common_count(coupling_rate_abs_upper_s_inv)
    _require_nonnegative(coupling_rate_abs_upper_s_inv, "coupling_rate_abs_upper_s_inv")
    gas_velocity = _component_abs_upper(
        gas_velocity_abs_upper_m_s,
        "gas_velocity_abs_upper_m_s",
    )
    velocity, _ = _continuous_velocity_bound(velocity_abs_upper_m_s, count)
    status = _force_numerical_status(numerical_status, count)
    result = np.empty((count, 2), dtype=np.float64)
    velocity_acceleration_abs_upper_into(
        coupling_rate_abs_upper_s_inv, gas_velocity, velocity, True, result, status
    )
    return result, status


def waldmann_gallis_thermophoresis(
    *,
    mass_kg: FloatArray,
    drag_diameter_m: FloatArray,
    velocity_m_s: FloatArray,
    gas_velocity_m_s: FloatArray,
    gas_temperature_K: FloatArray,
    gas_translational_heat_flux_W_m2: FloatArray,
    gas_mean_free_path_m: FloatArray,
    gas_molecular_mass_kg: float,
    maximum_speed_ratio: float = WALDMANN_GALLIS_MAX_SPEED_OVER_MEAN_THERMAL,
) -> WaldmannGallisThermophoresisEvaluation:
    """Evaluate the shared free-molecular heat-flux formula and declared gate."""

    count = _common_count(
        mass_kg,
        drag_diameter_m,
        gas_temperature_K,
        gas_mean_free_path_m,
    )
    if (
        velocity_m_s.shape != (count, 2)
        or gas_velocity_m_s.shape != (count, 2)
        or gas_translational_heat_flux_W_m2.shape != (count, 2)
    ):
        raise PhysicsEvaluationError("Waldmann--Gallis vector inputs must have shape [N, 2]")
    _require_positive(mass_kg, "mass_kg")
    _require_positive(drag_diameter_m, "drag_diameter_m")
    _require_positive(gas_temperature_K, "gas_temperature")
    _require_positive(gas_mean_free_path_m, "gas_mean_free_path")
    if not math.isfinite(gas_molecular_mass_kg) or gas_molecular_mass_kg <= 0.0:
        raise PhysicsEvaluationError("gas_molecular_mass_kg must be positive and finite")
    speed_ratio_limit = _sensitivity_maximum_speed_ratio(maximum_speed_ratio)
    _require_finite(velocity_m_s, "Waldmann--Gallis particle velocity")
    _require_finite(gas_velocity_m_s, "Waldmann--Gallis gas velocity")
    _require_finite(gas_translational_heat_flux_W_m2, "Waldmann--Gallis heat flux")

    acceleration_m_s2 = np.empty((count, 2), dtype=np.float64)
    mean_thermal_speed_m_s = np.empty(count, dtype=np.float64)
    mean_free_path_over_radius = np.empty(count, dtype=np.float64)
    relative_speed_ratio = np.empty(count, dtype=np.float64)
    scalar = cast(CPUDispatcher, waldmann_factors_row).py_func
    try:
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            for row in range(count):
                (
                    factor,
                    mean_thermal_speed_m_s[row],
                    mean_free_path_over_radius[row],
                    relative_speed_ratio[row],
                    _,
                ) = scalar(
                    mass_kg[row],
                    drag_diameter_m[row],
                    gas_temperature_K[row],
                    gas_mean_free_path_m[row],
                    gas_molecular_mass_kg,
                    gas_velocity_m_s[row, 0],
                    gas_velocity_m_s[row, 1],
                    velocity_m_s[row, 0],
                    velocity_m_s[row, 1],
                )
                acceleration_m_s2[row] = factor * gas_translational_heat_flux_W_m2[row]
    except PhysicsEvaluationError:
        raise
    except (ArithmeticError, ValueError) as error:
        raise PhysicsEvaluationError(
            "waldmann gallis thermophoresis produced a non-finite derived value"
        ) from error
    if not bool(
        np.isfinite(acceleration_m_s2).all()
        and np.isfinite(mean_thermal_speed_m_s).all()
        and np.isfinite(mean_free_path_over_radius).all()
        and np.isfinite(relative_speed_ratio).all()
    ):
        raise PhysicsEvaluationError(
            "Waldmann--Gallis evaluation produced a non-finite derived value"
        )
    applicable = (mean_free_path_over_radius >= WALDMANN_GALLIS_MIN_MEAN_FREE_PATH_OVER_RADIUS) & (
        relative_speed_ratio <= speed_ratio_limit
    )
    return WaldmannGallisThermophoresisEvaluation(
        acceleration_m_s2,
        mean_thermal_speed_m_s,
        mean_free_path_over_radius,
        relative_speed_ratio,
        applicable,
    )


def waldmann_gallis_global_bounds(
    *,
    mass_kg: FloatArray,
    drag_diameter_m: FloatArray,
    gas_temperature_lower_K: float,
    gas_translational_heat_flux_abs_upper_W_m2: FloatArray,
    gas_mean_free_path_lower_m: float,
    gas_molecular_mass_kg: float,
) -> WaldmannGallisThermophoresisGlobalBounds:
    """Enclose thermophoretic acceleration over declared primitive extrema."""

    _common_count(mass_kg, drag_diameter_m)
    _require_positive(mass_kg, "mass_kg")
    _require_positive(drag_diameter_m, "drag_diameter_m")
    heat_flux = np.asarray(
        gas_translational_heat_flux_abs_upper_W_m2,
        dtype=np.float64,
    )
    scalar_values = (
        gas_temperature_lower_K,
        gas_mean_free_path_lower_m,
        gas_molecular_mass_kg,
    )
    if (
        heat_flux.shape != (2,)
        or not bool(np.isfinite(heat_flux).all())
        or bool((heat_flux < 0.0).any())
        or any(not math.isfinite(value) or value <= 0.0 for value in scalar_values)
    ):
        raise PhysicsEvaluationError("Waldmann--Gallis global bounds are invalid")

    mean_thermal_speed_lower = math.nextafter(
        math.sqrt(
            8.0 * BOLTZMANN_J_K * gas_temperature_lower_K / (math.pi * gas_molecular_mass_kg)
        ),
        0.0,
    )
    radius_m = 0.5 * drag_diameter_m
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        factor = np.nextafter(
            (32.0 / 15.0) * radius_m * radius_m / (mass_kg * mean_thermal_speed_lower),
            np.inf,
        )
        acceleration_bound = np.nextafter(factor[:, None] * heat_flux[None, :], np.inf)
        minimum_knudsen = np.nextafter(
            gas_mean_free_path_lower_m / radius_m,
            -np.inf,
        )
    if not bool(
        np.isfinite(acceleration_bound).all()
        and (acceleration_bound >= 0.0).all()
        and np.isfinite(minimum_knudsen).all()
    ):
        raise PhysicsEvaluationError("Waldmann--Gallis global bound produced a non-finite value")
    return WaldmannGallisThermophoresisGlobalBounds(
        acceleration_bound,
        minimum_knudsen >= WALDMANN_GALLIS_MIN_MEAN_FREE_PATH_OVER_RADIUS,
    )


def waldmann_gallis_continuous_applicability_batch(
    *,
    static_applicable: BoolArray,
    velocity_abs_upper_m_s: FloatArray,
    gas_velocity_abs_upper_m_s: FloatArray,
    gas_temperature_lower_K: float,
    gas_molecular_mass_kg: float,
    maximum_speed_ratio: float = WALDMANN_GALLIS_MAX_SPEED_OVER_MEAN_THERMAL,
) -> tuple[BoolArray, UInt8Array]:
    """Certify the low-relative-drift gate over one velocity/path box."""

    static = np.asarray(static_applicable, dtype=np.bool_)
    if static.ndim != 1:
        raise PhysicsEvaluationError("Waldmann--Gallis static applicability must have shape [N]")
    count = int(static.size)
    velocity = np.asarray(velocity_abs_upper_m_s, dtype=np.float64)
    gas_velocity = np.asarray(gas_velocity_abs_upper_m_s, dtype=np.float64)
    status = np.full(count, CONTINUOUS_APPLICABILITY_OK, dtype=np.uint8)
    valid_scalar = (
        math.isfinite(gas_temperature_lower_K)
        and gas_temperature_lower_K > 0.0
        and math.isfinite(gas_molecular_mass_kg)
        and gas_molecular_mass_kg > 0.0
    )
    if velocity.shape != (count, 2) or gas_velocity.shape != (2,) or not valid_scalar:
        raise PhysicsEvaluationError("Waldmann--Gallis continuous applicability bounds are invalid")
    speed_ratio_limit = _sensitivity_maximum_speed_ratio(maximum_speed_ratio)
    thermal_lower = _continuous_mean_thermal_speed_lower(
        gas_temperature_lower_K,
        gas_molecular_mass_kg,
    )
    applicable = np.empty(count, dtype=np.bool_)
    _drift_continuous_applicability_into(
        static,
        velocity,
        gas_velocity,
        thermal_lower,
        speed_ratio_limit,
        applicable,
        status,
    )
    return applicable, status


def epstein_linear_relaxation(
    *,
    mass_kg: FloatArray,
    drag_diameter_m: FloatArray,
    velocity_m_s: FloatArray,
    gas_velocity_m_s: FloatArray,
    gas_density_kg_m3: FloatArray,
    gas_temperature_K: FloatArray,
    gas_mean_free_path_m: FloatArray,
    gas_molecular_mass_kg: float,
    delta: float,
    maximum_speed_ratio: float = EPSTEIN_MAX_SPEED_OVER_MEAN_THERMAL,
) -> LinearRelaxation:
    """Evaluate the shared linear-Epstein formula and declared applicability gate."""

    count = _common_count(
        mass_kg,
        drag_diameter_m,
        gas_density_kg_m3,
        gas_temperature_K,
        gas_mean_free_path_m,
    )
    if velocity_m_s.shape != (count, 2) or gas_velocity_m_s.shape != (count, 2):
        raise PhysicsEvaluationError("Epstein velocity inputs must have shape [N, 2]")
    rate_s_inv, mean_thermal_speed_m_s, radius_m = epstein_rate_s_inv(
        mass_kg=mass_kg,
        drag_diameter_m=drag_diameter_m,
        gas_density_kg_m3=gas_density_kg_m3,
        gas_temperature_K=gas_temperature_K,
        gas_molecular_mass_kg=gas_molecular_mass_kg,
        delta=delta,
    )
    _require_positive(gas_mean_free_path_m, "gas_mean_free_path")
    speed_ratio_limit = _sensitivity_maximum_speed_ratio(maximum_speed_ratio)
    if not bool(np.isfinite(velocity_m_s).all() and np.isfinite(gas_velocity_m_s).all()):
        raise PhysicsEvaluationError("Epstein velocity inputs must be finite")

    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        relative_speed_m_s = np.linalg.norm(gas_velocity_m_s - velocity_m_s, axis=1)
        lambda_over_radius = gas_mean_free_path_m / radius_m
        speed_ratio = relative_speed_m_s / mean_thermal_speed_m_s
    if not bool(
        np.isfinite(rate_s_inv).all()
        and np.isfinite(relative_speed_m_s).all()
        and np.isfinite(lambda_over_radius).all()
        and np.isfinite(speed_ratio).all()
    ):
        raise PhysicsEvaluationError("Epstein evaluation produced a non-finite derived value")
    applicable = (lambda_over_radius >= EPSTEIN_MIN_LAMBDA_OVER_RADIUS) & (
        speed_ratio <= speed_ratio_limit
    )
    return LinearRelaxation(rate_s_inv, gas_velocity_m_s, applicable)


def epstein_rate_s_inv(
    *,
    mass_kg: FloatArray,
    drag_diameter_m: FloatArray,
    gas_density_kg_m3: FloatArray,
    gas_temperature_K: FloatArray,
    gas_molecular_mass_kg: float,
    delta: float,
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Return the Epstein relaxation rate, mean thermal speed, and radius."""

    _common_count(mass_kg, drag_diameter_m, gas_density_kg_m3, gas_temperature_K)
    _require_positive(mass_kg, "mass_kg")
    _require_positive(drag_diameter_m, "drag_diameter_m")
    _require_positive(gas_density_kg_m3, "gas_density")
    _require_positive(gas_temperature_K, "gas_temperature")
    if not math.isfinite(gas_molecular_mass_kg) or gas_molecular_mass_kg <= 0.0:
        raise PhysicsEvaluationError("gas_molecular_mass_kg must be positive and finite")
    if not math.isfinite(delta) or delta <= 0.0:
        raise PhysicsEvaluationError("Epstein delta must be positive and finite")

    rate_s_inv = np.empty(mass_kg.size, dtype=np.float64)
    mean_thermal_speed_m_s = np.empty(mass_kg.size, dtype=np.float64)
    radius_m = np.empty(mass_kg.size, dtype=np.float64)
    scalar = cast(CPUDispatcher, epstein_rate_row).py_func
    try:
        with np.errstate(over="ignore", invalid="ignore", divide="ignore", under="ignore"):
            for row in range(mass_kg.size):
                rate_s_inv[row], mean_thermal_speed_m_s[row], radius_m[row] = scalar(
                    mass_kg[row],
                    drag_diameter_m[row],
                    gas_density_kg_m3[row],
                    gas_temperature_K[row],
                    gas_molecular_mass_kg,
                    delta,
                )
    except PhysicsEvaluationError:
        raise
    except (ArithmeticError, ValueError) as error:
        raise PhysicsEvaluationError(
            "epstein rate s inv produced a non-finite derived value"
        ) from error
    if not bool(
        np.isfinite(rate_s_inv).all()
        and np.isfinite(mean_thermal_speed_m_s).all()
        and np.isfinite(radius_m).all()
        and (rate_s_inv > 0.0).all()
        and (mean_thermal_speed_m_s > 0.0).all()
        and (radius_m > 0.0).all()
    ):
        raise PhysicsEvaluationError("Epstein rate is not finite and positive")
    return rate_s_inv, mean_thermal_speed_m_s, radius_m


def epstein_finite_speed_relaxation(
    *,
    mass_kg: FloatArray,
    drag_diameter_m: FloatArray,
    velocity_m_s: FloatArray,
    gas_velocity_m_s: FloatArray,
    gas_density_kg_m3: FloatArray,
    gas_temperature_K: FloatArray,
    gas_mean_free_path_m: FloatArray,
    gas_molecular_mass_kg: float,
    diffuse_reflection_fraction: float,
    maximum_speed_ratio: float,
) -> LinearRelaxation:
    """Evaluate the equal-temperature Maxwell mixed finite-speed sphere drag."""

    count = _common_count(
        mass_kg,
        drag_diameter_m,
        gas_density_kg_m3,
        gas_temperature_K,
        gas_mean_free_path_m,
    )
    if velocity_m_s.shape != (count, 2) or gas_velocity_m_s.shape != (count, 2):
        raise PhysicsEvaluationError("finite-speed Epstein velocity inputs must have shape [N, 2]")
    diffuse_fraction = _finite_nonnegative_scalar(
        diffuse_reflection_fraction,
        "diffuse_reflection_fraction",
    )
    if diffuse_fraction > 1.0:
        raise PhysicsEvaluationError("diffuse_reflection_fraction must be in [0, 1]")
    speed_ratio_limit = _finite_positive_scalar(maximum_speed_ratio, "maximum_speed_ratio")
    base_rate, _, radius_m = epstein_rate_s_inv(
        mass_kg=mass_kg,
        drag_diameter_m=drag_diameter_m,
        gas_density_kg_m3=gas_density_kg_m3,
        gas_temperature_K=gas_temperature_K,
        gas_molecular_mass_kg=gas_molecular_mass_kg,
        delta=1.0,
    )
    _require_positive(gas_mean_free_path_m, "gas_mean_free_path")
    if not bool(np.isfinite(velocity_m_s).all() and np.isfinite(gas_velocity_m_s).all()):
        raise PhysicsEvaluationError("finite-speed Epstein velocity inputs must be finite")

    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        relative_speed_m_s = np.linalg.norm(gas_velocity_m_s - velocity_m_s, axis=1)
        most_probable_speed_m_s = np.sqrt(
            2.0 * BOLTZMANN_J_K * gas_temperature_K / gas_molecular_mass_kg
        )
        speed_ratio = relative_speed_m_s / most_probable_speed_m_s
        lambda_over_radius = gas_mean_free_path_m / radius_m
    if not bool(
        np.isfinite(most_probable_speed_m_s).all()
        and np.isfinite(speed_ratio).all()
        and np.isfinite(lambda_over_radius).all()
    ):
        raise PhysicsEvaluationError(
            "finite-speed Epstein evaluation produced a non-finite derived value"
        )
    specular_factor, _ = epstein_finite_speed_factors(speed_ratio)
    with np.errstate(over="ignore", invalid="ignore"):
        rate_s_inv = base_rate * (specular_factor + diffuse_fraction * math.pi / 8.0)
    if not bool(np.isfinite(rate_s_inv).all() and (rate_s_inv > 0.0).all()):
        raise PhysicsEvaluationError("finite-speed Epstein rate is not finite and positive")
    applicable = (lambda_over_radius >= EPSTEIN_MIN_LAMBDA_OVER_RADIUS) & (
        speed_ratio <= speed_ratio_limit
    )
    return LinearRelaxation(rate_s_inv, gas_velocity_m_s, applicable)


@njit(inline="always", fastmath=False, parallel=False, error_model="numpy")
def epstein_finite_speed_factor_row(speed_ratio: float) -> float:
    if speed_ratio <= EPSTEIN_FINITE_SPEED_SERIES_LIMIT:
        square = speed_ratio * speed_ratio
        return 1.0 + square * (
            1.0 / 5.0 + square * (-1.0 / 70.0 + square * (1.0 / 630.0 - square / 5544.0))
        )
    inverse = 1.0 / speed_ratio
    inverse_square = inverse * inverse
    return 3.0 / 16.0 * (2.0 + inverse_square) * math.exp(
        -speed_ratio * speed_ratio
    ) + 3.0 * math.sqrt(math.pi) / 32.0 * speed_ratio * (
        4.0 + 4.0 * inverse_square - inverse_square * inverse_square
    ) * math.erf(speed_ratio)


def epstein_finite_speed_factors(speed_ratio: FloatArray) -> tuple[FloatArray, FloatArray]:
    """Return the specular rate factor and radial velocity-Jacobian factor."""

    ratio = np.asarray(speed_ratio, dtype=np.float64)
    if ratio.ndim != 1 or not bool(np.isfinite(ratio).all()) or bool((ratio < 0.0).any()):
        raise PhysicsEvaluationError(
            "finite-speed Epstein speed ratio must be finite and nonnegative"
        )
    rate_factor = np.empty_like(ratio)
    scalar_factor = cast(CPUDispatcher, epstein_finite_speed_factor_row).py_func
    for index, value in enumerate(ratio):
        rate_factor[index] = scalar_factor(float(value))
    radial_factor = np.empty_like(ratio)
    small = ratio <= EPSTEIN_FINITE_SPEED_SERIES_LIMIT
    square = ratio[small] * ratio[small]
    radial_factor[small] = 1.0 + square * (
        3.0 / 5.0 + square * (-1.0 / 14.0 + square * (1.0 / 90.0 - square / 616.0))
    )

    large = ~small
    if bool(large.any()):
        value = ratio[large]
        inverse = 1.0 / value
        inverse_square = inverse * inverse
        exponential = np.exp(-(value * value))
        error_function = np.asarray([math.erf(float(item)) for item in value], dtype=np.float64)
        radial_factor[large] = (
            3.0
            / 16.0
            * (
                (4.0 - 2.0 * inverse_square) * exponential
                + math.sqrt(math.pi)
                * value
                * (4.0 + inverse_square * inverse_square)
                * error_function
            )
        )
    if not bool(
        np.isfinite(rate_factor).all()
        and np.isfinite(radial_factor).all()
        and (rate_factor > 0.0).all()
        and (radial_factor > 0.0).all()
    ):
        raise PhysicsEvaluationError("finite-speed Epstein factor is not finite and positive")
    return rate_factor, radial_factor


def barnes_collisionless_ion_drag(
    *,
    mass_kg: FloatArray,
    electrostatic_radius_m: FloatArray,
    charge_number: FloatArray,
    velocity_m_s: FloatArray,
    electron_number_density_m3: FloatArray,
    positive_ion_number_density_m3: FloatArray,
    electron_temperature_K: FloatArray,
    positive_ion_temperature_K: FloatArray,
    positive_ion_velocity_m_s: FloatArray,
    ion_neutral_mean_free_path_m: FloatArray,
    positive_ion_mass_kg: float,
    maximum_ion_drift_ratio: float,
) -> BarnesIonDragEvaluation:
    """Evaluate the versioned collisionless Barnes effective-speed model."""

    count = _common_count(
        mass_kg,
        electrostatic_radius_m,
        charge_number,
        electron_number_density_m3,
        positive_ion_number_density_m3,
        electron_temperature_K,
        positive_ion_temperature_K,
        ion_neutral_mean_free_path_m,
    )
    if velocity_m_s.shape != (count, 2) or positive_ion_velocity_m_s.shape != (count, 2):
        raise PhysicsEvaluationError("Barnes ion-drag velocities must have shape [N, 2]")
    _require_positive(mass_kg, "mass_kg")
    _require_positive(electrostatic_radius_m, "electrostatic_radius_m")
    _require_finite(charge_number, "charge_number")
    _require_positive(electron_number_density_m3, "electron_number_density")
    _require_positive(positive_ion_number_density_m3, "positive_ion_number_density")
    _require_positive(electron_temperature_K, "electron_temperature")
    _require_positive(positive_ion_temperature_K, "positive_ion_temperature")
    _require_positive(ion_neutral_mean_free_path_m, "ion_neutral_mean_free_path")
    _require_finite(velocity_m_s, "velocity_m_s")
    _require_finite(positive_ion_velocity_m_s, "positive_ion_velocity_m_s")
    ion_mass = _finite_positive_scalar(positive_ion_mass_kg, "positive_ion_mass_kg")
    drift_limit = _finite_positive_scalar(
        maximum_ion_drift_ratio,
        "maximum_ion_drift_ratio",
    )

    points = np.empty((count, 13), dtype=np.float64)
    scalar = cast(CPUDispatcher, barnes_point_row).py_func
    try:
        with np.errstate(over="ignore", invalid="ignore", divide="ignore", under="ignore"):
            for row in range(count):
                points[row] = scalar(
                    mass_kg[row],
                    electrostatic_radius_m[row],
                    charge_number[row],
                    velocity_m_s[row, 0],
                    velocity_m_s[row, 1],
                    electron_number_density_m3[row],
                    positive_ion_number_density_m3[row],
                    electron_temperature_K[row],
                    positive_ion_temperature_K[row],
                    positive_ion_velocity_m_s[row, 0],
                    positive_ion_velocity_m_s[row, 1],
                    ion_neutral_mean_free_path_m[row],
                    ion_mass,
                    drift_limit,
                )
    except PhysicsEvaluationError:
        raise
    except (ArithmeticError, ValueError) as error:
        raise PhysicsEvaluationError(
            "barnes collisionless ion drag produced a non-finite derived value"
        ) from error
    (
        debye_length,
        _,
        _,
        surface_potential,
        orbital_impact_parameter,
        _,
        collection_impact_parameter,
        coulomb_logarithm,
        ax,
        ay,
        ion_drift_ratio,
        collection_cross_section,
        orbital_cross_section,
    ) = points.T
    acceleration = np.column_stack((ax, ay))
    radius_ratio = electrostatic_radius_m / debye_length
    orbital_ratio = orbital_impact_parameter / debye_length
    collection_ratio = collection_impact_parameter / debye_length
    collisionless_ratio = ion_neutral_mean_free_path_m / debye_length
    model_domain = charge_number <= 0.0
    derived = (
        acceleration,
        collection_cross_section,
        orbital_cross_section,
        debye_length,
        surface_potential,
        collection_impact_parameter,
        orbital_impact_parameter,
        coulomb_logarithm,
        ion_drift_ratio,
    )
    if any(not bool(np.isfinite(value).all()) for value in derived):
        raise PhysicsEvaluationError("Barnes ion drag produced a non-finite derived value")
    applicable = model_domain & (radius_ratio <= ION_DRAG_MAX_SCALE_OVER_DEBYE)
    applicable &= orbital_ratio <= ION_DRAG_MAX_SCALE_OVER_DEBYE
    applicable &= collection_ratio <= ION_DRAG_MAX_SCALE_OVER_DEBYE
    applicable &= collisionless_ratio >= ION_DRAG_MIN_MEAN_FREE_PATH_OVER_DEBYE
    applicable &= coulomb_logarithm > 0.0
    applicable &= ion_drift_ratio <= drift_limit
    return BarnesIonDragEvaluation(
        acceleration,
        collection_cross_section,
        orbital_cross_section,
        debye_length,
        surface_potential,
        collection_impact_parameter,
        orbital_impact_parameter,
        coulomb_logarithm,
        ion_drift_ratio,
        applicable,
    )


def relative_flow_screened_collection_orbital_ion_drag(
    *,
    mass_kg: FloatArray,
    electrostatic_radius_m: FloatArray,
    charge_number: FloatArray,
    velocity_m_s: FloatArray,
    positive_ion_number_density_m3: FloatArray,
    positive_ion_thermal_voltage_V: FloatArray,
    positive_ion_velocity_m_s: FloatArray,
    effective_positive_ion_mass_kg: FloatArray,
    screening_length_m: FloatArray,
    ion_neutral_mean_free_path_m: FloatArray,
    maximum_relative_ion_speed_m_s: float,
) -> RelativeFlowScreenedIonDragEvaluation:
    """Evaluate the aggregate relative-flow screened sensitivity revision."""

    count = _common_count(
        mass_kg,
        electrostatic_radius_m,
        charge_number,
        positive_ion_number_density_m3,
        positive_ion_thermal_voltage_V,
        effective_positive_ion_mass_kg,
        screening_length_m,
        ion_neutral_mean_free_path_m,
    )
    if velocity_m_s.shape != (count, 2) or positive_ion_velocity_m_s.shape != (count, 2):
        raise PhysicsEvaluationError("aggregate ion-drag velocities must have shape [N, 2]")
    _require_positive(mass_kg, "mass_kg")
    _require_positive(electrostatic_radius_m, "electrostatic_radius_m")
    _require_finite(charge_number, "charge_number")
    _require_finite(velocity_m_s, "velocity_m_s")
    _require_positive(positive_ion_number_density_m3, "positive_ion_number_density_m3")
    _require_positive(positive_ion_thermal_voltage_V, "positive_ion_thermal_voltage_V")
    _require_finite(positive_ion_velocity_m_s, "positive_ion_velocity_m_s")
    _require_positive(effective_positive_ion_mass_kg, "effective_positive_ion_mass_kg")
    _require_positive(screening_length_m, "screening_length_m")
    _require_positive(ion_neutral_mean_free_path_m, "ion_neutral_mean_free_path_m")
    relative_speed_limit = _finite_positive_scalar(
        maximum_relative_ion_speed_m_s,
        "maximum_relative_ion_speed_m_s",
    )

    points = np.empty((count, 12), dtype=np.float64)
    scalar = cast(CPUDispatcher, relative_ion_point_row).py_func
    try:
        with np.errstate(over="ignore", invalid="ignore", divide="ignore", under="ignore"):
            for row in range(count):
                points[row] = scalar(
                    mass_kg[row],
                    electrostatic_radius_m[row],
                    charge_number[row],
                    velocity_m_s[row, 0],
                    velocity_m_s[row, 1],
                    positive_ion_number_density_m3[row],
                    positive_ion_thermal_voltage_V[row],
                    positive_ion_velocity_m_s[row, 0],
                    positive_ion_velocity_m_s[row, 1],
                    effective_positive_ion_mass_kg[row],
                    screening_length_m[row],
                    ion_neutral_mean_free_path_m[row],
                    relative_speed_limit,
                )
    except PhysicsEvaluationError:
        raise
    except (ArithmeticError, ValueError) as error:
        raise PhysicsEvaluationError(
            "relative flow screened collection orbital ion drag produced a non-finite derived value"
        ) from error
    (
        relative_speed,
        effective_speed,
        _,
        surface_potential,
        screening_radius,
        _,
        _,
        _,
        ax,
        ay,
        collection_cross_section,
        orbital_cross_section,
    ) = points.T
    acceleration = np.column_stack((ax, ay))
    derived = (
        acceleration,
        collection_cross_section,
        orbital_cross_section,
        screening_radius,
        surface_potential,
        effective_speed,
    )
    if any(not bool(np.isfinite(value).all()) for value in derived):
        raise PhysicsEvaluationError("relative-flow screened ion drag is not finite")
    return RelativeFlowScreenedIonDragEvaluation(
        acceleration,
        collection_cross_section,
        orbital_cross_section,
        screening_radius,
        surface_potential,
        effective_speed,
        relative_speed <= relative_speed_limit,
    )


def electric_field_directed_image_orbital_ion_drag(
    *,
    mass_kg: FloatArray,
    electrostatic_radius_m: FloatArray,
    charge_number: FloatArray,
    positive_ion_number_density_m3: FloatArray,
    electron_thermal_voltage_V: FloatArray,
    positive_ion_thermal_voltage_V: FloatArray,
    positive_ion_velocity_m_s: FloatArray,
    effective_positive_ion_mass_kg: FloatArray,
    screening_length_m: FloatArray,
    electric_field_V_m: FloatArray,
) -> ElectricFieldDirectedImageIonDragEvaluation:
    """Evaluate the producer-independent electric-field-directed sensitivity revision."""

    count = _common_count(
        mass_kg,
        electrostatic_radius_m,
        charge_number,
        positive_ion_number_density_m3,
        electron_thermal_voltage_V,
        positive_ion_thermal_voltage_V,
        effective_positive_ion_mass_kg,
        screening_length_m,
    )
    if positive_ion_velocity_m_s.shape != (count, 2):
        raise PhysicsEvaluationError("positive_ion_velocity_m_s must have shape [N, 2]")
    if electric_field_V_m.shape != (count, 2):
        raise PhysicsEvaluationError("electric_field_V_m must have shape [N, 2]")
    _require_positive(mass_kg, "mass_kg")
    _require_positive(electrostatic_radius_m, "electrostatic_radius_m")
    _require_finite(charge_number, "charge_number")
    _require_positive(positive_ion_number_density_m3, "positive_ion_number_density_m3")
    _require_positive(electron_thermal_voltage_V, "electron_thermal_voltage_V")
    _require_positive(positive_ion_thermal_voltage_V, "positive_ion_thermal_voltage_V")
    _require_finite(positive_ion_velocity_m_s, "positive_ion_velocity_m_s")
    _require_positive(effective_positive_ion_mass_kg, "effective_positive_ion_mass_kg")
    _require_positive(screening_length_m, "screening_length_m")
    _require_finite(electric_field_V_m, "electric_field_V_m")

    points = np.empty((count, 11), dtype=np.float64)
    scalar = cast(CPUDispatcher, image_ion_point_row).py_func
    try:
        with np.errstate(over="ignore", invalid="ignore", divide="ignore", under="ignore"):
            for row in range(count):
                points[row] = scalar(
                    mass_kg[row],
                    electrostatic_radius_m[row],
                    charge_number[row],
                    positive_ion_number_density_m3[row],
                    electron_thermal_voltage_V[row],
                    positive_ion_thermal_voltage_V[row],
                    positive_ion_velocity_m_s[row, 0],
                    positive_ion_velocity_m_s[row, 1],
                    effective_positive_ion_mass_kg[row],
                    screening_length_m[row],
                    electric_field_V_m[row, 0],
                    electric_field_V_m[row, 1],
                )
    except PhysicsEvaluationError:
        raise
    except (ArithmeticError, ValueError) as error:
        raise PhysicsEvaluationError(
            "electric field directed image orbital ion drag produced a non-finite derived value"
        ) from error
    (
        ion_speed,
        effective_speed,
        _,
        surface_potential,
        collection_cross_section,
        _,
        _,
        _,
        orbital_cross_section,
        ax,
        ay,
    ) = points.T
    acceleration = np.column_stack((ax, ay))
    derived = (
        acceleration,
        collection_cross_section,
        orbital_cross_section,
        surface_potential,
        ion_speed,
        effective_speed,
    )
    if any(not bool(np.isfinite(value).all()) for value in derived):
        raise PhysicsEvaluationError("electric-field-directed image ion drag is not finite")
    return ElectricFieldDirectedImageIonDragEvaluation(
        acceleration,
        collection_cross_section,
        orbital_cross_section,
        surface_potential,
        ion_speed,
        effective_speed,
        np.ones(count, dtype=np.bool_),
    )


def relative_flow_screened_ion_drag_global_bound(
    *,
    mass_kg: FloatArray,
    electrostatic_radius_m: FloatArray,
    charge_number_lower: FloatArray,
    charge_number_upper: FloatArray,
    positive_ion_number_density_upper_m3: float,
    positive_ion_thermal_voltage_lower_V: float,
    positive_ion_thermal_voltage_upper_V: float,
    effective_positive_ion_mass_lower_kg: float,
    effective_positive_ion_mass_upper_kg: float,
    screening_length_upper_m: float,
    ion_neutral_mean_free_path_upper_m: float,
    maximum_relative_ion_speed_m_s: float,
) -> FloatArray:
    """Bound relative-flow sensitivity acceleration over declared run ranges."""

    count = _common_count(
        mass_kg,
        electrostatic_radius_m,
        charge_number_lower,
        charge_number_upper,
    )
    _require_positive(mass_kg, "mass_kg")
    _require_positive(electrostatic_radius_m, "electrostatic_radius_m")
    _require_finite(charge_number_lower, "charge_number_lower")
    _require_finite(charge_number_upper, "charge_number_upper")
    if bool((charge_number_lower > charge_number_upper).any()):
        raise PhysicsEvaluationError("ion-drag charge bounds are reversed")
    ion_density_upper = _finite_positive_scalar(
        positive_ion_number_density_upper_m3,
        "positive_ion_number_density_upper_m3",
    )
    ion_voltage_lower = _finite_positive_scalar(
        positive_ion_thermal_voltage_lower_V,
        "positive_ion_thermal_voltage_lower_V",
    )
    ion_voltage_upper = _finite_positive_scalar(
        positive_ion_thermal_voltage_upper_V,
        "positive_ion_thermal_voltage_upper_V",
    )
    ion_mass_lower = _finite_positive_scalar(
        effective_positive_ion_mass_lower_kg,
        "effective_positive_ion_mass_lower_kg",
    )
    ion_mass_upper = _finite_positive_scalar(
        effective_positive_ion_mass_upper_kg,
        "effective_positive_ion_mass_upper_kg",
    )
    screening_upper = _finite_positive_scalar(
        screening_length_upper_m,
        "screening_length_upper_m",
    )
    mean_free_path_upper = _finite_positive_scalar(
        ion_neutral_mean_free_path_upper_m,
        "ion_neutral_mean_free_path_upper_m",
    )
    relative_speed_upper = _finite_positive_scalar(
        maximum_relative_ion_speed_m_s,
        "maximum_relative_ion_speed_m_s",
    )
    if ion_voltage_lower > ion_voltage_upper or ion_mass_lower > ion_mass_upper:
        raise PhysicsEvaluationError("aggregate ion-drag primitive bounds are reversed")

    speed_square_upper = (
        relative_speed_upper**2
        + 8.0 * ELEMENTARY_CHARGE_C * ion_voltage_upper / (math.pi * ion_mass_lower)
        + AGGREGATE_ION_DRAG_RELATIVE_SPEED_REGULARIZATION_M_S**2
    )
    screening_radius_upper = np.maximum(
        electrostatic_radius_m,
        min(screening_upper, mean_free_path_upper),
    )
    total_cross_section_upper = _outward_abs_upper(
        3.0 * math.pi * screening_radius_upper**2,
        "relative-flow ion-drag cross-section bound",
    )
    scalar_upper = _outward_abs_upper(
        ion_density_upper
        * ion_mass_upper
        * math.sqrt(speed_square_upper)
        * total_cross_section_upper
        * relative_speed_upper
        / mass_kg,
        "relative-flow ion-drag acceleration bound",
    )
    return np.broadcast_to(scalar_upper[:, None], (count, 2)).copy()


def relative_flow_screened_ion_drag_local_bound(
    *,
    mass_kg: FloatArray,
    electrostatic_radius_m: FloatArray,
    charge_number_lower: FloatArray,
    charge_number_upper: FloatArray,
    velocity_lower_m_s: FloatArray,
    velocity_upper_m_s: FloatArray,
    positive_ion_number_density_upper_m3: FloatArray,
    positive_ion_thermal_voltage_lower_V: FloatArray,
    positive_ion_thermal_voltage_upper_V: FloatArray,
    positive_ion_velocity_lower_m_s: FloatArray,
    positive_ion_velocity_upper_m_s: FloatArray,
    effective_positive_ion_mass_lower_kg: FloatArray,
    effective_positive_ion_mass_upper_kg: FloatArray,
    screening_length_upper_m: FloatArray,
    ion_neutral_mean_free_path_upper_m: FloatArray,
    maximum_relative_ion_speed_m_s: float,
) -> tuple[FloatArray, BoolArray]:
    """Bound relative-flow ion drag over row-local state/primitive boxes.

    Unlike the run-global preparation bound, this certificate retains a
    positive lower bound on relative speed when the particle and ion velocity
    boxes are disjoint.  That lower bound is essential for bounding the
    charge-dependent orbital impact parameter without replacing it by the
    full screening disk.
    """

    count = _common_count(
        mass_kg,
        electrostatic_radius_m,
        charge_number_lower,
        charge_number_upper,
        positive_ion_number_density_upper_m3,
        positive_ion_thermal_voltage_lower_V,
        positive_ion_thermal_voltage_upper_V,
        effective_positive_ion_mass_lower_kg,
        effective_positive_ion_mass_upper_kg,
        screening_length_upper_m,
        ion_neutral_mean_free_path_upper_m,
    )
    vector_ranges = (
        velocity_lower_m_s,
        velocity_upper_m_s,
        positive_ion_velocity_lower_m_s,
        positive_ion_velocity_upper_m_s,
    )
    if any(value.shape != (count, 2) for value in vector_ranges):
        raise PhysicsEvaluationError("local ion-drag velocity bounds must have shape [N, 2]")
    for value in vector_ranges:
        _require_finite(value, "local ion-drag velocity bound")
    if bool(
        (charge_number_lower > charge_number_upper).any()
        or (velocity_lower_m_s > velocity_upper_m_s).any()
        or (positive_ion_velocity_lower_m_s > positive_ion_velocity_upper_m_s).any()
    ):
        raise PhysicsEvaluationError("local ion-drag bounds are reversed")
    _require_positive(mass_kg, "mass_kg")
    _require_positive(electrostatic_radius_m, "electrostatic_radius_m")
    _require_finite(charge_number_lower, "charge_number_lower")
    _require_finite(charge_number_upper, "charge_number_upper")
    _require_positive(
        positive_ion_number_density_upper_m3,
        "positive_ion_number_density_upper_m3",
    )
    _require_positive(
        positive_ion_thermal_voltage_lower_V,
        "positive_ion_thermal_voltage_lower_V",
    )
    _require_positive(
        positive_ion_thermal_voltage_upper_V,
        "positive_ion_thermal_voltage_upper_V",
    )
    _require_positive(
        effective_positive_ion_mass_lower_kg,
        "effective_positive_ion_mass_lower_kg",
    )
    _require_positive(
        effective_positive_ion_mass_upper_kg,
        "effective_positive_ion_mass_upper_kg",
    )
    _require_positive(screening_length_upper_m, "screening_length_upper_m")
    _require_positive(
        ion_neutral_mean_free_path_upper_m,
        "ion_neutral_mean_free_path_upper_m",
    )
    if bool(
        (positive_ion_thermal_voltage_lower_V > positive_ion_thermal_voltage_upper_V).any()
        or (effective_positive_ion_mass_lower_kg > effective_positive_ion_mass_upper_kg).any()
    ):
        raise PhysicsEvaluationError("local ion-drag primitive bounds are reversed")
    relative_speed_limit = _finite_positive_scalar(
        maximum_relative_ion_speed_m_s,
        "maximum_relative_ion_speed_m_s",
    )

    result = np.empty((count, 2), dtype=np.float64)
    applicable = np.empty(count, dtype=np.bool_)
    relative_flow_screened_ion_drag_local_bound_into(
        mass_kg,
        electrostatic_radius_m,
        charge_number_lower,
        charge_number_upper,
        velocity_lower_m_s,
        velocity_upper_m_s,
        positive_ion_number_density_upper_m3,
        positive_ion_thermal_voltage_lower_V,
        positive_ion_thermal_voltage_upper_V,
        positive_ion_velocity_lower_m_s,
        positive_ion_velocity_upper_m_s,
        effective_positive_ion_mass_lower_kg,
        effective_positive_ion_mass_upper_kg,
        screening_length_upper_m,
        ion_neutral_mean_free_path_upper_m,
        relative_speed_limit,
        result,
        applicable,
    )
    return result, applicable


@njit(cache=True, fastmath=False, error_model="numpy")
def _force_bound_upper_scalar(value: float) -> float:
    if not math.isfinite(value) or value < 0.0:
        raise PhysicsEvaluationError("local relative-flow ion-drag bound is not finite")
    result = np.nextafter(value * _BOUND_ROUNDOFF_FACTOR, np.inf)
    if not math.isfinite(result):
        raise PhysicsEvaluationError("local relative-flow ion-drag bound is not finite")
    return result


@njit(cache=True, fastmath=False, error_model="numpy")
def _force_bound_lower_scalar(value: float) -> float:
    if not math.isfinite(value) or value < 0.0:
        raise PhysicsEvaluationError("local relative-flow ion-drag bound is not finite")
    result = np.nextafter(value / _BOUND_ROUNDOFF_FACTOR, 0.0)
    if not math.isfinite(result):
        raise PhysicsEvaluationError("local relative-flow ion-drag bound is not finite")
    return result


@njit(cache=True, fastmath=False, error_model="numpy")
def relative_flow_screened_ion_drag_local_bound_row(
    mass: float,
    radius: float,
    charge_lo: float,
    charge_hi: float,
    velocity_x_lo: float,
    velocity_y_lo: float,
    velocity_x_hi: float,
    velocity_y_hi: float,
    density_hi: float,
    voltage_lo: float,
    voltage_hi: float,
    ion_x_lo: float,
    ion_y_lo: float,
    ion_x_hi: float,
    ion_y_hi: float,
    ion_mass_lo: float,
    ion_mass_hi: float,
    screening_hi: float,
    mean_free_path_hi: float,
    speed_limit: float,
) -> tuple[float, float, bool]:
    """Strict scalar owner of the existing screened local force enclosure."""

    component_x_hi = _force_bound_upper_scalar(
        max(abs(ion_x_lo - velocity_x_hi), abs(ion_x_hi - velocity_x_lo))
    )
    component_y_hi = _force_bound_upper_scalar(
        max(abs(ion_y_lo - velocity_y_hi), abs(ion_y_hi - velocity_y_lo))
    )
    component_x_lo = _force_bound_lower_scalar(
        max(max(ion_x_lo - velocity_x_hi, velocity_x_lo - ion_x_hi), 0.0)
    )
    component_y_lo = _force_bound_lower_scalar(
        max(max(ion_y_lo - velocity_y_hi, velocity_y_lo - ion_y_hi), 0.0)
    )
    speed_hi = _force_bound_upper_scalar(np.hypot(component_x_hi, component_y_hi))
    speed_lo = _force_bound_lower_scalar(np.hypot(component_x_lo, component_y_lo))
    speed_square_lo = _force_bound_lower_scalar(
        speed_lo**2
        + 8.0 * ELEMENTARY_CHARGE_C * voltage_lo / (math.pi * ion_mass_hi)
        + AGGREGATE_ION_DRAG_RELATIVE_SPEED_REGULARIZATION_M_S**2
    )
    speed_square_hi = _force_bound_upper_scalar(
        speed_hi**2
        + 8.0 * ELEMENTARY_CHARGE_C * voltage_hi / (math.pi * ion_mass_lo)
        + AGGREGATE_ION_DRAG_RELATIVE_SPEED_REGULARIZATION_M_S**2
    )
    charge_abs_hi = max(abs(charge_lo), abs(charge_hi))
    charge_abs_lo = min(abs(charge_lo), abs(charge_hi))
    if charge_lo <= 0.0 and charge_hi >= 0.0:
        charge_abs_lo = 0.0
    capacitance_lo = _force_bound_lower_scalar(
        4.0
        * math.pi
        * VACUUM_PERMITTIVITY_F_M
        * radius
        * (1.0 + radius / max(radius, screening_hi))
    )
    potential_hi = _force_bound_upper_scalar(charge_abs_hi * ELEMENTARY_CHARGE_C / capacitance_lo)
    screening_radius_hi = max(radius, min(screening_hi, mean_free_path_hi))
    screening_square_hi = _force_bound_upper_scalar(screening_radius_hi**2)
    focused_square_hi = _force_bound_upper_scalar(
        radius**2
        * (1.0 + 2.0 * ELEMENTARY_CHARGE_C * potential_hi / (ion_mass_lo * speed_square_lo))
    )
    collection_square_hi = min(screening_square_hi, focused_square_hi)
    orbital_lo = _force_bound_lower_scalar(
        np.sqrt(charge_abs_lo**2 + AGGREGATE_ION_DRAG_CHARGE_SQUARE_REGULARIZATION)
        * ELEMENTARY_CHARGE_C**2
        / (4.0 * math.pi * VACUUM_PERMITTIVITY_F_M * ion_mass_hi * speed_square_hi)
    )
    orbital_hi = _force_bound_upper_scalar(
        np.sqrt(charge_abs_hi**2 + AGGREGATE_ION_DRAG_CHARGE_SQUARE_REGULARIZATION)
        * ELEMENTARY_CHARGE_C**2
        / (4.0 * math.pi * VACUUM_PERMITTIVITY_F_M * ion_mass_lo * speed_square_lo)
    )
    log_argument_hi = _force_bound_upper_scalar(
        (screening_square_hi + _force_bound_upper_scalar(orbital_hi**2))
        / _force_bound_lower_scalar(orbital_lo**2)
    )
    log_hi = _force_bound_upper_scalar(0.5 * np.log(log_argument_hi))
    collection_cross_hi = _force_bound_upper_scalar(math.pi * collection_square_hi)
    orbital_cross_hi = _force_bound_upper_scalar(4.0 * math.pi * orbital_hi**2 * max(log_hi, 0.0))
    force_factor_hi = _force_bound_upper_scalar(
        density_hi
        * ion_mass_hi
        * np.sqrt(speed_square_hi)
        * (collection_cross_hi + orbital_cross_hi)
        / mass
    )
    x_hi = _force_bound_upper_scalar(force_factor_hi * component_x_hi)
    y_hi = _force_bound_upper_scalar(force_factor_hi * component_y_hi)
    return x_hi, y_hi, speed_hi <= speed_limit


@njit(cache=True, fastmath=False, error_model="numpy")
def relative_flow_screened_ion_drag_local_bound_into(
    mass: FloatArray,
    radius: FloatArray,
    charge_lo: FloatArray,
    charge_hi: FloatArray,
    velocity_lo: FloatArray,
    velocity_hi: FloatArray,
    density_hi: FloatArray,
    voltage_lo: FloatArray,
    voltage_hi: FloatArray,
    ion_lo: FloatArray,
    ion_hi: FloatArray,
    ion_mass_lo: FloatArray,
    ion_mass_hi: FloatArray,
    screening_hi: FloatArray,
    mean_free_path_hi: FloatArray,
    speed_limit: float,
    result: FloatArray,
    applicable: BoolArray,
) -> None:
    for row in range(mass.size):
        result[row, 0], result[row, 1], applicable[row] = (
            relative_flow_screened_ion_drag_local_bound_row(
                mass[row],
                radius[row],
                charge_lo[row],
                charge_hi[row],
                velocity_lo[row, 0],
                velocity_lo[row, 1],
                velocity_hi[row, 0],
                velocity_hi[row, 1],
                density_hi[row],
                voltage_lo[row],
                voltage_hi[row],
                ion_lo[row, 0],
                ion_lo[row, 1],
                ion_hi[row, 0],
                ion_hi[row, 1],
                ion_mass_lo[row],
                ion_mass_hi[row],
                screening_hi[row],
                mean_free_path_hi[row],
                speed_limit,
            )
        )


def electric_field_directed_image_ion_drag_global_bound(
    *,
    mass_kg: FloatArray,
    electrostatic_radius_m: FloatArray,
    charge_number_lower: FloatArray,
    charge_number_upper: FloatArray,
    positive_ion_number_density_lower_m3: float,
    positive_ion_number_density_upper_m3: float,
    electron_thermal_voltage_upper_V: float,
    positive_ion_thermal_voltage_lower_V: float,
    positive_ion_thermal_voltage_upper_V: float,
    positive_ion_velocity_abs_upper_m_s: FloatArray,
    effective_positive_ion_mass_lower_kg: float,
    effective_positive_ion_mass_upper_kg: float,
) -> FloatArray:
    """Bound image-sensitivity acceleration; each direction component is at most one."""

    count = _common_count(
        mass_kg,
        electrostatic_radius_m,
        charge_number_lower,
        charge_number_upper,
    )
    _require_positive(mass_kg, "mass_kg")
    _require_positive(electrostatic_radius_m, "electrostatic_radius_m")
    _require_finite(charge_number_lower, "charge_number_lower")
    _require_finite(charge_number_upper, "charge_number_upper")
    if bool((charge_number_lower > charge_number_upper).any()):
        raise PhysicsEvaluationError("ion-drag charge bounds are reversed")
    ion_density_lower = _finite_positive_scalar(
        positive_ion_number_density_lower_m3,
        "positive_ion_number_density_lower_m3",
    )
    ion_density_upper = _finite_positive_scalar(
        positive_ion_number_density_upper_m3,
        "positive_ion_number_density_upper_m3",
    )
    electron_voltage_upper = _finite_positive_scalar(
        electron_thermal_voltage_upper_V,
        "electron_thermal_voltage_upper_V",
    )
    ion_voltage_lower = _finite_positive_scalar(
        positive_ion_thermal_voltage_lower_V,
        "positive_ion_thermal_voltage_lower_V",
    )
    ion_voltage_upper = _finite_positive_scalar(
        positive_ion_thermal_voltage_upper_V,
        "positive_ion_thermal_voltage_upper_V",
    )
    ion_mass_lower = _finite_positive_scalar(
        effective_positive_ion_mass_lower_kg,
        "effective_positive_ion_mass_lower_kg",
    )
    ion_mass_upper = _finite_positive_scalar(
        effective_positive_ion_mass_upper_kg,
        "effective_positive_ion_mass_upper_kg",
    )
    if (
        ion_density_lower > ion_density_upper
        or ion_voltage_lower > ion_voltage_upper
        or ion_mass_lower > ion_mass_upper
    ):
        raise PhysicsEvaluationError("image ion-drag primitive bounds are reversed")
    ion_velocity_abs = _component_abs_upper(
        positive_ion_velocity_abs_upper_m_s,
        "positive_ion_velocity_abs_upper_m_s",
    )
    ion_speed_upper = math.nextafter(math.hypot(*ion_velocity_abs), math.inf)
    speed_square_lower = (
        8.0 * ELEMENTARY_CHARGE_C * ion_voltage_lower / (math.pi * ion_mass_upper)
        + AGGREGATE_ION_DRAG_RELATIVE_SPEED_REGULARIZATION_M_S**2
    )
    speed_square_upper = (
        ion_speed_upper**2
        + 8.0 * ELEMENTARY_CHARGE_C * ion_voltage_upper / (math.pi * ion_mass_lower)
        + AGGREGATE_ION_DRAG_RELATIVE_SPEED_REGULARIZATION_M_S**2
    )
    charge_abs_upper = np.maximum(np.abs(charge_number_lower), np.abs(charge_number_upper))
    surface_potential_abs_upper = _outward_abs_upper(
        charge_abs_upper
        * ELEMENTARY_CHARGE_C
        / (4.0 * math.pi * VACUUM_PERMITTIVITY_F_M * electrostatic_radius_m),
        "image ion-drag surface-potential bound",
    )
    collection_cross_section_upper = _outward_abs_upper(
        math.pi
        * electrostatic_radius_m**2
        * (1.0 + surface_potential_abs_upper / ion_voltage_lower),
        "image ion-drag collection-cross-section bound",
    )
    image_impact_abs_upper = _outward_abs_upper(
        ELEMENTARY_CHARGE_C**2
        * charge_abs_upper
        / (2.0 * math.pi * VACUUM_PERMITTIVITY_F_M * ion_mass_lower * speed_square_lower),
        "image ion-drag impact bound",
    )
    image_screening_upper = math.nextafter(
        math.sqrt(
            VACUUM_PERMITTIVITY_F_M
            * electron_voltage_upper
            / (ELEMENTARY_CHARGE_C * ion_density_lower)
        ),
        math.inf,
    )
    image_logarithm_upper = np.log(
        np.maximum(
            1.0 + IMAGE_ION_DRAG_LOG_ARGUMENT_OFFSET,
            image_screening_upper / electrostatic_radius_m,
        )
    )
    orbital_cross_section_upper = _outward_abs_upper(
        math.pi * image_impact_abs_upper**2 * image_logarithm_upper,
        "image ion-drag orbital-cross-section bound",
    )
    scalar_upper = _outward_abs_upper(
        ion_mass_upper
        * ion_density_upper
        * math.sqrt(speed_square_upper)
        * ion_speed_upper
        * (collection_cross_section_upper + orbital_cross_section_upper)
        / mass_kg,
        "image ion-drag acceleration bound",
    )
    return np.broadcast_to(scalar_upper[:, None], (count, 2)).copy()


def relative_flow_screened_continuous_applicability_batch(
    *,
    velocity_abs_upper_m_s: FloatArray,
    positive_ion_velocity_abs_upper_m_s: FloatArray,
    maximum_relative_ion_speed_m_s: float,
) -> tuple[BoolArray, UInt8Array]:
    """Certify the declared relative-speed envelope over one continuous path."""

    value = np.asarray(velocity_abs_upper_m_s, dtype=np.float64)
    if value.ndim != 2 or value.shape[1:] != (2,):
        raise PhysicsEvaluationError("velocity_abs_upper_m_s must have shape [N, 2]")
    count = int(value.shape[0])
    velocity, _ = _continuous_velocity_bound(value, count)
    ion_velocity = _component_abs_upper(
        positive_ion_velocity_abs_upper_m_s,
        "positive_ion_velocity_abs_upper_m_s",
    )
    speed_limit = _finite_positive_scalar(
        maximum_relative_ion_speed_m_s,
        "maximum_relative_ion_speed_m_s",
    )
    applicable = np.empty(count, dtype=np.bool_)
    status = np.empty(count, dtype=np.uint8)
    _relative_speed_continuous_applicability_into(
        velocity,
        ion_velocity,
        speed_limit,
        applicable,
        status,
    )
    return applicable, status


def barnes_collisionless_global_bounds(
    *,
    mass_kg: FloatArray,
    electrostatic_radius_m: FloatArray,
    charge_number_lower: FloatArray,
    charge_number_upper: FloatArray,
    electron_number_density_lower_m3: float,
    electron_number_density_upper_m3: float,
    positive_ion_number_density_lower_m3: float,
    positive_ion_number_density_upper_m3: float,
    electron_temperature_lower_K: float,
    electron_temperature_upper_K: float,
    positive_ion_temperature_lower_K: float,
    positive_ion_temperature_upper_K: float,
    ion_neutral_mean_free_path_lower_m: float,
    positive_ion_mass_kg: float,
    maximum_ion_drift_ratio: float,
) -> BarnesIonDragGlobalBounds:
    """Build conservative acceleration and static-applicability certificates."""

    count = _common_count(
        mass_kg,
        electrostatic_radius_m,
        charge_number_lower,
        charge_number_upper,
    )
    _require_positive(mass_kg, "mass_kg")
    _require_positive(electrostatic_radius_m, "electrostatic_radius_m")
    _require_finite(charge_number_lower, "charge_number_lower")
    _require_finite(charge_number_upper, "charge_number_upper")
    if bool((charge_number_lower > charge_number_upper).any()):
        raise PhysicsEvaluationError("ion-drag charge bounds are reversed")
    electron_density_lower = _finite_positive_scalar(
        electron_number_density_lower_m3,
        "electron_number_density_lower_m3",
    )
    electron_density_upper = _finite_positive_scalar(
        electron_number_density_upper_m3,
        "electron_number_density_upper_m3",
    )
    ion_density_lower = _finite_positive_scalar(
        positive_ion_number_density_lower_m3,
        "positive_ion_number_density_lower_m3",
    )
    ion_density_upper = _finite_positive_scalar(
        positive_ion_number_density_upper_m3,
        "positive_ion_number_density_upper_m3",
    )
    electron_temperature_lower = _finite_positive_scalar(
        electron_temperature_lower_K,
        "electron_temperature_lower_K",
    )
    electron_temperature_upper = _finite_positive_scalar(
        electron_temperature_upper_K,
        "electron_temperature_upper_K",
    )
    ion_temperature_lower = _finite_positive_scalar(
        positive_ion_temperature_lower_K,
        "positive_ion_temperature_lower_K",
    )
    ion_temperature_upper = _finite_positive_scalar(
        positive_ion_temperature_upper_K,
        "positive_ion_temperature_upper_K",
    )
    mean_free_path_lower = _finite_positive_scalar(
        ion_neutral_mean_free_path_lower_m,
        "ion_neutral_mean_free_path_lower_m",
    )
    ion_mass = _finite_positive_scalar(positive_ion_mass_kg, "positive_ion_mass_kg")
    drift_limit = _finite_positive_scalar(
        maximum_ion_drift_ratio,
        "maximum_ion_drift_ratio",
    )
    if (
        electron_density_lower > electron_density_upper
        or ion_density_lower > ion_density_upper
        or electron_temperature_lower > electron_temperature_upper
        or ion_temperature_lower > ion_temperature_upper
    ):
        raise PhysicsEvaluationError("ion-drag primitive bounds are reversed")

    debye_lower = math.nextafter(
        math.sqrt(
            VACUUM_PERMITTIVITY_F_M
            * BOLTZMANN_J_K
            / (
                ELEMENTARY_CHARGE_C**2
                * (
                    electron_density_upper / electron_temperature_lower
                    + ion_density_upper / ion_temperature_lower
                )
            )
        ),
        0.0,
    )
    debye_upper = math.nextafter(
        math.sqrt(
            VACUUM_PERMITTIVITY_F_M
            * BOLTZMANN_J_K
            / (
                ELEMENTARY_CHARGE_C**2
                * (
                    electron_density_lower / electron_temperature_upper
                    + ion_density_lower / ion_temperature_upper
                )
            )
        ),
        math.inf,
    )
    thermal_lower = math.nextafter(
        math.sqrt(8.0 * BOLTZMANN_J_K * ion_temperature_lower / (math.pi * ion_mass)),
        0.0,
    )
    thermal_upper = math.nextafter(
        math.sqrt(8.0 * BOLTZMANN_J_K * ion_temperature_upper / (math.pi * ion_mass)),
        math.inf,
    )
    charge_abs_upper = np.maximum(np.abs(charge_number_lower), np.abs(charge_number_upper))
    orbital_upper = _outward_abs_upper(
        charge_abs_upper
        * ELEMENTARY_CHARGE_C**2
        / (4.0 * math.pi * VACUUM_PERMITTIVITY_F_M * ion_mass * thermal_lower**2),
        "ion-drag orbital impact bound",
    )
    capacitance_lower = (
        4.0
        * math.pi
        * VACUUM_PERMITTIVITY_F_M
        * electrostatic_radius_m
        * (1.0 + electrostatic_radius_m / debye_upper)
    )
    potential_abs_upper = _outward_abs_upper(
        charge_abs_upper * ELEMENTARY_CHARGE_C / capacitance_lower,
        "ion-drag surface-potential bound",
    )
    collection_square_upper = _outward_abs_upper(
        electrostatic_radius_m**2
        * (1.0 + 2.0 * ELEMENTARY_CHARGE_C * potential_abs_upper / (ion_mass * thermal_lower**2)),
        "ion-drag collection-impact bound",
    )
    collection_upper = np.sqrt(collection_square_upper)
    coulomb_log_lower = 0.5 * np.log(debye_lower**2 / (collection_square_upper + orbital_upper**2))
    coulomb_log_upper = 0.5 * np.log(
        (debye_upper**2 + orbital_upper**2) / electrostatic_radius_m**2
    )
    coulomb_log_abs_upper = np.maximum(
        np.abs(coulomb_log_lower),
        np.abs(coulomb_log_upper),
    )
    maximum_relative_speed = math.nextafter(drift_limit * thermal_upper, math.inf)
    maximum_effective_speed = math.nextafter(
        thermal_upper * math.sqrt(1.0 + drift_limit**2),
        math.inf,
    )
    cross_section_upper = _outward_abs_upper(
        math.pi * collection_square_upper
        + 4.0 * math.pi * orbital_upper**2 * coulomb_log_abs_upper,
        "ion-drag cross-section bound",
    )
    acceleration_upper = _outward_abs_upper(
        ion_density_upper
        * ion_mass
        * maximum_effective_speed
        * cross_section_upper
        * maximum_relative_speed
        / mass_kg,
        "ion-drag acceleration bound",
    )
    static_applicable = charge_number_upper <= 0.0
    static_applicable &= electrostatic_radius_m / debye_lower <= ION_DRAG_MAX_SCALE_OVER_DEBYE
    static_applicable &= orbital_upper / debye_lower <= ION_DRAG_MAX_SCALE_OVER_DEBYE
    static_applicable &= collection_upper / debye_lower <= ION_DRAG_MAX_SCALE_OVER_DEBYE
    static_applicable &= (
        mean_free_path_lower / debye_upper >= ION_DRAG_MIN_MEAN_FREE_PATH_OVER_DEBYE
    )
    static_applicable &= np.isfinite(coulomb_log_lower) & (coulomb_log_lower > 0.0)
    return BarnesIonDragGlobalBounds(
        np.broadcast_to(acceleration_upper[:, None], (count, 2)).copy(),
        static_applicable,
        debye_lower,
        debye_upper,
        ion_temperature_lower,
    )


def barnes_collisionless_continuous_applicability_batch(
    *,
    static_applicable: BoolArray,
    velocity_abs_upper_m_s: FloatArray,
    positive_ion_velocity_abs_upper_m_s: FloatArray,
    positive_ion_temperature_lower_K: float,
    positive_ion_mass_kg: float,
    maximum_ion_drift_ratio: float,
) -> tuple[BoolArray, UInt8Array]:
    """Certify the remaining drift gate over one continuous path enclosure."""

    static = np.asarray(static_applicable, dtype=np.bool_)
    if static.ndim != 1:
        raise PhysicsEvaluationError("ion-drag static applicability must have shape [N]")
    count = int(static.size)
    velocity, _ = _continuous_velocity_bound(velocity_abs_upper_m_s, count)
    ion_velocity = _component_abs_upper(
        positive_ion_velocity_abs_upper_m_s,
        "positive_ion_velocity_abs_upper_m_s",
    )
    ion_temperature_lower = _finite_positive_scalar(
        positive_ion_temperature_lower_K,
        "positive_ion_temperature_lower_K",
    )
    ion_mass = _finite_positive_scalar(positive_ion_mass_kg, "positive_ion_mass_kg")
    drift_limit = _finite_positive_scalar(
        maximum_ion_drift_ratio,
        "maximum_ion_drift_ratio",
    )
    thermal_lower = _continuous_mean_thermal_speed_lower(ion_temperature_lower, ion_mass)
    applicable = np.empty(count, dtype=np.bool_)
    status = np.empty(count, dtype=np.uint8)
    _drift_continuous_applicability_into(
        static,
        velocity,
        ion_velocity,
        thermal_lower,
        drift_limit,
        applicable,
        status,
    )
    return applicable, status


def stokes_cunningham_linear_relaxation(
    *,
    mass_kg: FloatArray,
    drag_diameter_m: FloatArray,
    velocity_m_s: FloatArray,
    gas_velocity_m_s: FloatArray,
    gas_density_kg_m3: FloatArray,
    gas_dynamic_viscosity_Pa_s: FloatArray,
    gas_mean_free_path_m: FloatArray,
) -> LinearRelaxation:
    """Evaluate the Allen--Raabe air slip-corrected Stokes model."""

    count = _common_count(
        mass_kg,
        drag_diameter_m,
        gas_density_kg_m3,
        gas_dynamic_viscosity_Pa_s,
        gas_mean_free_path_m,
    )
    if velocity_m_s.shape != (count, 2) or gas_velocity_m_s.shape != (count, 2):
        raise PhysicsEvaluationError("Stokes-Cunningham velocity inputs must have shape [N, 2]")
    _require_positive(gas_density_kg_m3, "gas_density")
    if not bool(np.isfinite(velocity_m_s).all() and np.isfinite(gas_velocity_m_s).all()):
        raise PhysicsEvaluationError("Stokes-Cunningham velocity inputs must be finite")

    rate_s_inv, knudsen_radius, _ = stokes_cunningham_rate_s_inv(
        mass_kg=mass_kg,
        drag_diameter_m=drag_diameter_m,
        gas_dynamic_viscosity_Pa_s=gas_dynamic_viscosity_Pa_s,
        gas_mean_free_path_m=gas_mean_free_path_m,
    )
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        relative_speed_m_s = np.linalg.norm(gas_velocity_m_s - velocity_m_s, axis=1)
        reynolds = (
            gas_density_kg_m3 * drag_diameter_m * relative_speed_m_s / gas_dynamic_viscosity_Pa_s
        )
    if not bool(np.isfinite(relative_speed_m_s).all() and np.isfinite(reynolds).all()):
        raise PhysicsEvaluationError(
            "Stokes-Cunningham evaluation produced a non-finite derived value"
        )
    applicable = (
        (knudsen_radius >= STOKES_CUNNINGHAM_MIN_KNUDSEN_RADIUS)
        & (knudsen_radius <= STOKES_CUNNINGHAM_MAX_KNUDSEN_RADIUS)
        & (reynolds <= STOKES_CUNNINGHAM_MAX_REYNOLDS)
    )
    return LinearRelaxation(rate_s_inv, gas_velocity_m_s, applicable)


def stokes_cunningham_rate_s_inv(
    *,
    mass_kg: FloatArray,
    drag_diameter_m: FloatArray,
    gas_dynamic_viscosity_Pa_s: FloatArray,
    gas_mean_free_path_m: FloatArray,
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Return relaxation rate, radius-based Knudsen number, and slip factor."""

    _common_count(
        mass_kg,
        drag_diameter_m,
        gas_dynamic_viscosity_Pa_s,
        gas_mean_free_path_m,
    )
    _require_positive(mass_kg, "mass_kg")
    _require_positive(drag_diameter_m, "drag_diameter_m")
    _require_positive(gas_dynamic_viscosity_Pa_s, "gas_dynamic_viscosity")
    _require_positive(gas_mean_free_path_m, "gas_mean_free_path")

    rate_s_inv = np.empty(mass_kg.size, dtype=np.float64)
    knudsen_radius = np.empty(mass_kg.size, dtype=np.float64)
    slip_correction = np.empty(mass_kg.size, dtype=np.float64)
    scalar = cast(CPUDispatcher, stokes_cunningham_rate_row).py_func
    try:
        with np.errstate(over="ignore", invalid="ignore", divide="ignore", under="ignore"):
            for row in range(mass_kg.size):
                rate_s_inv[row], knudsen_radius[row], slip_correction[row] = scalar(
                    mass_kg[row],
                    drag_diameter_m[row],
                    gas_dynamic_viscosity_Pa_s[row],
                    gas_mean_free_path_m[row],
                )
    except PhysicsEvaluationError:
        raise
    except (ArithmeticError, ValueError) as error:
        raise PhysicsEvaluationError(
            "stokes cunningham rate s inv produced a non-finite derived value"
        ) from error
    if not bool(
        np.isfinite(rate_s_inv).all()
        and np.isfinite(knudsen_radius).all()
        and np.isfinite(slip_correction).all()
        and (rate_s_inv > 0.0).all()
        and (knudsen_radius > 0.0).all()
        and (slip_correction > 0.0).all()
    ):
        raise PhysicsEvaluationError("Stokes-Cunningham rate is not finite and positive")
    return rate_s_inv, knudsen_radius, slip_correction


def stokes_cunningham_rate_upper_s_inv(
    *,
    mass_kg: FloatArray,
    drag_diameter_m: FloatArray,
    gas_dynamic_viscosity_upper_Pa_s: float,
    gas_mean_free_path_lower_m: float,
) -> FloatArray:
    """Bound the linear relaxation rate over independent primitive extrema."""

    count = _common_count(mass_kg, drag_diameter_m)
    viscosity_upper = _finite_positive_scalar(
        gas_dynamic_viscosity_upper_Pa_s,
        "gas_dynamic_viscosity_upper_Pa_s",
    )
    mean_free_path_lower = _finite_positive_scalar(
        gas_mean_free_path_lower_m,
        "gas_mean_free_path_lower_m",
    )
    rate, _, _ = stokes_cunningham_rate_s_inv(
        mass_kg=mass_kg,
        drag_diameter_m=drag_diameter_m,
        gas_dynamic_viscosity_Pa_s=np.full(count, viscosity_upper, dtype=np.float64),
        gas_mean_free_path_m=np.full(count, mean_free_path_lower, dtype=np.float64),
    )
    return _outward_abs_upper(rate, "Stokes-Cunningham rate bound")


def stokes_cunningham_continuous_applicability_batch(
    *,
    drag_diameter_m: FloatArray,
    velocity_abs_upper_m_s: FloatArray,
    gas_velocity_abs_upper_m_s: FloatArray,
    gas_density_upper_kg_m3: float,
    gas_dynamic_viscosity_lower_Pa_s: float,
    gas_mean_free_path_lower_m: float,
    gas_mean_free_path_upper_m: float,
) -> tuple[BoolArray, UInt8Array]:
    """Certify Stokes applicability while localizing non-finite row arithmetic."""

    count = _common_count(drag_diameter_m)
    _require_positive(drag_diameter_m, "drag_diameter_m")
    velocity, _ = _continuous_velocity_bound(velocity_abs_upper_m_s, count)
    gas_velocity = _component_abs_upper(
        gas_velocity_abs_upper_m_s,
        "gas_velocity_abs_upper_m_s",
    )
    density_upper = _finite_positive_scalar(gas_density_upper_kg_m3, "gas_density_upper_kg_m3")
    viscosity_lower = _finite_positive_scalar(
        gas_dynamic_viscosity_lower_Pa_s,
        "gas_dynamic_viscosity_lower_Pa_s",
    )
    mean_free_path_lower = _finite_positive_scalar(
        gas_mean_free_path_lower_m,
        "gas_mean_free_path_lower_m",
    )
    mean_free_path_upper = _finite_positive_scalar(
        gas_mean_free_path_upper_m,
        "gas_mean_free_path_upper_m",
    )
    if mean_free_path_lower > mean_free_path_upper:
        raise PhysicsEvaluationError("gas mean-free-path bounds are reversed")

    applicable = np.empty(count, dtype=np.bool_)
    status = np.empty(count, dtype=np.uint8)
    _stokes_continuous_applicability_into(
        drag_diameter_m,
        velocity,
        gas_velocity,
        density_upper,
        viscosity_lower,
        mean_free_path_lower,
        mean_free_path_upper,
        applicable,
        status,
    )
    return applicable, status


def stokes_cunningham_continuous_applicability(
    *,
    drag_diameter_m: FloatArray,
    velocity_abs_upper_m_s: FloatArray,
    gas_velocity_abs_upper_m_s: FloatArray,
    gas_density_upper_kg_m3: float,
    gas_dynamic_viscosity_lower_Pa_s: float,
    gas_mean_free_path_lower_m: float,
    gas_mean_free_path_upper_m: float,
) -> BoolArray:
    """Certify Allen--Raabe Kn and creeping-flow Re over a path enclosure."""

    applicable, status = stokes_cunningham_continuous_applicability_batch(
        drag_diameter_m=drag_diameter_m,
        velocity_abs_upper_m_s=velocity_abs_upper_m_s,
        gas_velocity_abs_upper_m_s=gas_velocity_abs_upper_m_s,
        gas_density_upper_kg_m3=gas_density_upper_kg_m3,
        gas_dynamic_viscosity_lower_Pa_s=gas_dynamic_viscosity_lower_Pa_s,
        gas_mean_free_path_lower_m=gas_mean_free_path_lower_m,
        gas_mean_free_path_upper_m=gas_mean_free_path_upper_m,
    )
    if bool(np.any(status != CONTINUOUS_APPLICABILITY_OK)):
        raise PhysicsEvaluationError("Stokes-Cunningham applicability bound is not finite")
    return applicable


def linear_drag_acceleration_abs_upper(
    *,
    rate_upper_s_inv: FloatArray,
    target_velocity_abs_upper_m_s: FloatArray,
    velocity_abs_upper_m_s: FloatArray,
) -> FloatArray:
    """Return a component-wise bound for ``rate * (target - velocity)``."""

    result, status = linear_drag_acceleration_abs_upper_batch(
        rate_upper_s_inv=rate_upper_s_inv,
        target_velocity_abs_upper_m_s=target_velocity_abs_upper_m_s,
        velocity_abs_upper_m_s=velocity_abs_upper_m_s,
    )
    if bool(np.any(status != NUMERICAL_STATUS_OK)):
        raise PhysicsEvaluationError("linear drag acceleration bound is not finite")
    return result


def linear_drag_acceleration_abs_upper_batch(
    *,
    rate_upper_s_inv: FloatArray,
    target_velocity_abs_upper_m_s: FloatArray,
    velocity_abs_upper_m_s: FloatArray,
    numerical_status: UInt8Array | None = None,
) -> tuple[FloatArray, UInt8Array]:
    """Bound linear drag while localizing row arithmetic overflow."""

    count = _common_count(rate_upper_s_inv)
    _require_nonnegative(rate_upper_s_inv, "rate_upper_s_inv")
    target = _component_abs_upper(
        target_velocity_abs_upper_m_s,
        "target_velocity_abs_upper_m_s",
    )
    velocity, _ = _continuous_velocity_bound(velocity_abs_upper_m_s, count)
    status = _force_numerical_status(numerical_status, count)
    result = np.empty((count, 2), dtype=np.float64)
    velocity_acceleration_abs_upper_into(rate_upper_s_inv, target, velocity, False, result, status)
    return result, status


def electric_acceleration_abs_upper(
    *,
    charge_number: FloatArray,
    mass_kg: FloatArray,
    electric_field_abs_upper_V_m: FloatArray,
) -> FloatArray:
    """Return a component-wise Coulomb-acceleration magnitude bound."""

    _common_count(charge_number, mass_kg)
    _require_finite(charge_number, "charge_number")
    _require_positive(mass_kg, "mass_kg")
    field = _component_abs_upper(
        electric_field_abs_upper_V_m,
        "electric_field_abs_upper_V_m",
    )
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        result = (
            np.abs(charge_number)[:, None] * ELEMENTARY_CHARGE_C * field[None, :] / mass_kg[:, None]
        )
    return _outward_abs_upper(result, "electric acceleration bound")


def quasistatic_spherical_dep_acceleration_abs_upper(
    *,
    mass_kg: FloatArray,
    electrostatic_radius_m: FloatArray,
    gradient_mean_e_squared_abs_upper_V2_m3: FloatArray,
    medium_relative_permittivity: float,
    real_clausius_mossotti_factor: float,
) -> FloatArray:
    """Bound the component DEP acceleration for the versioned sphere model."""

    _common_count(mass_kg, electrostatic_radius_m)
    _require_positive(mass_kg, "mass_kg")
    _require_positive(electrostatic_radius_m, "electrostatic_radius_m")
    gradient = _component_abs_upper(
        gradient_mean_e_squared_abs_upper_V2_m3,
        "gradient_mean_e_squared_abs_upper_V2_m3",
    )
    relative_permittivity = _finite_positive_scalar(
        medium_relative_permittivity,
        "medium_relative_permittivity",
    )
    if not math.isfinite(real_clausius_mossotti_factor) or not (
        -0.5 <= real_clausius_mossotti_factor <= 1.0
    ):
        raise PhysicsEvaluationError("real_clausius_mossotti_factor must be in [-0.5, 1]")
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        factor = (
            2.0
            * math.pi
            * VACUUM_PERMITTIVITY_F_M
            * relative_permittivity
            * electrostatic_radius_m**3
            * abs(real_clausius_mossotti_factor)
            / mass_kg
        )
        result = factor[:, None] * gradient[None, :]
    return _outward_abs_upper(result, "quasistatic spherical DEP acceleration bound")


def gravity_buoyancy_acceleration_abs_upper(
    *,
    mass_kg: FloatArray,
    displaced_volume_m3: FloatArray,
    gas_density_lower_kg_m3: float,
    gas_density_upper_kg_m3: float,
    gravity_m_s2: tuple[float, float],
) -> FloatArray:
    """Bound gravity/buoyancy acceleration over a density interval."""

    _common_count(mass_kg, displaced_volume_m3)
    _require_positive(mass_kg, "mass_kg")
    _require_nonnegative(displaced_volume_m3, "displaced_volume_m3")
    density_lower = _finite_positive_scalar(
        gas_density_lower_kg_m3,
        "gas_density_lower_kg_m3",
    )
    density_upper = _finite_positive_scalar(
        gas_density_upper_kg_m3,
        "gas_density_upper_kg_m3",
    )
    if density_lower > density_upper:
        raise PhysicsEvaluationError("gas density bounds are reversed")
    gravity = np.asarray(gravity_m_s2, dtype=np.float64)
    if gravity.shape != (2,) or not bool(np.isfinite(gravity).all()):
        raise PhysicsEvaluationError("gravity_m_s2 must be a finite two-vector")
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        lower_factor = 1.0 - density_lower * displaced_volume_m3 / mass_kg
        upper_factor = 1.0 - density_upper * displaced_volume_m3 / mass_kg
        factor_abs_upper = np.maximum(np.abs(lower_factor), np.abs(upper_factor))
        result = factor_abs_upper[:, None] * np.abs(gravity)[None, :]
    return _outward_abs_upper(result, "gravity/buoyancy acceleration bound")


def epstein_continuous_applicability_batch(
    *,
    drag_diameter_m: FloatArray,
    velocity_abs_upper_m_s: FloatArray,
    gas_velocity_abs_upper_m_s: FloatArray,
    gas_temperature_lower_K: float,
    gas_mean_free_path_lower_m: float,
    gas_molecular_mass_kg: float,
    maximum_speed_ratio: float = EPSTEIN_MAX_SPEED_OVER_MEAN_THERMAL,
) -> tuple[BoolArray, UInt8Array]:
    """Certify Epstein applicability while localizing non-finite row arithmetic."""

    speed_ratio_limit = _sensitivity_maximum_speed_ratio(maximum_speed_ratio)
    return _epstein_continuous_applicability_batch(
        drag_diameter_m=drag_diameter_m,
        velocity_abs_upper_m_s=velocity_abs_upper_m_s,
        gas_velocity_abs_upper_m_s=gas_velocity_abs_upper_m_s,
        gas_temperature_lower_K=gas_temperature_lower_K,
        gas_mean_free_path_lower_m=gas_mean_free_path_lower_m,
        gas_molecular_mass_kg=gas_molecular_mass_kg,
        thermal_speed_squared_factor=8.0 / math.pi,
        maximum_speed_ratio=speed_ratio_limit,
    )


def epstein_finite_speed_continuous_applicability_batch(
    *,
    drag_diameter_m: FloatArray,
    velocity_abs_upper_m_s: FloatArray,
    gas_velocity_abs_upper_m_s: FloatArray,
    gas_temperature_lower_K: float,
    gas_mean_free_path_lower_m: float,
    gas_molecular_mass_kg: float,
    maximum_speed_ratio: float,
) -> tuple[BoolArray, UInt8Array]:
    """Certify the declared finite-speed free-molecular envelope over a path."""

    return _epstein_continuous_applicability_batch(
        drag_diameter_m=drag_diameter_m,
        velocity_abs_upper_m_s=velocity_abs_upper_m_s,
        gas_velocity_abs_upper_m_s=gas_velocity_abs_upper_m_s,
        gas_temperature_lower_K=gas_temperature_lower_K,
        gas_mean_free_path_lower_m=gas_mean_free_path_lower_m,
        gas_molecular_mass_kg=gas_molecular_mass_kg,
        thermal_speed_squared_factor=2.0,
        maximum_speed_ratio=maximum_speed_ratio,
    )


def _epstein_continuous_applicability_batch(
    *,
    drag_diameter_m: FloatArray,
    velocity_abs_upper_m_s: FloatArray,
    gas_velocity_abs_upper_m_s: FloatArray,
    gas_temperature_lower_K: float,
    gas_mean_free_path_lower_m: float,
    gas_molecular_mass_kg: float,
    thermal_speed_squared_factor: float,
    maximum_speed_ratio: float,
) -> tuple[BoolArray, UInt8Array]:
    """Shared continuous certificate for one explicit Epstein speed definition."""

    count = _common_count(drag_diameter_m)
    _require_positive(drag_diameter_m, "drag_diameter_m")
    velocity, _ = _continuous_velocity_bound(velocity_abs_upper_m_s, count)
    gas_velocity = _component_abs_upper(
        gas_velocity_abs_upper_m_s,
        "gas_velocity_abs_upper_m_s",
    )
    temperature_lower = _finite_positive_scalar(
        gas_temperature_lower_K,
        "gas_temperature_lower_K",
    )
    mean_free_path_lower = _finite_positive_scalar(
        gas_mean_free_path_lower_m,
        "gas_mean_free_path_lower_m",
    )
    molecular_mass = _finite_positive_scalar(
        gas_molecular_mass_kg,
        "gas_molecular_mass_kg",
    )
    speed_ratio_limit = _finite_positive_scalar(maximum_speed_ratio, "maximum_speed_ratio")

    speed_limit = _epstein_continuous_speed_limit(
        thermal_speed_squared_factor,
        temperature_lower,
        molecular_mass,
        speed_ratio_limit,
    )
    applicable = np.empty(count, dtype=np.bool_)
    status = np.empty(count, dtype=np.uint8)
    _epstein_continuous_applicability_into(
        drag_diameter_m,
        velocity,
        gas_velocity,
        mean_free_path_lower,
        speed_limit,
        applicable,
        status,
    )
    return applicable, status


def epstein_continuous_applicability(
    *,
    drag_diameter_m: FloatArray,
    velocity_abs_upper_m_s: FloatArray,
    gas_velocity_abs_upper_m_s: FloatArray,
    gas_temperature_lower_K: float,
    gas_mean_free_path_lower_m: float,
    gas_molecular_mass_kg: float,
) -> BoolArray:
    """Certify the Epstein revision-1 envelope over a continuous path bound."""

    applicable, status = epstein_continuous_applicability_batch(
        drag_diameter_m=drag_diameter_m,
        velocity_abs_upper_m_s=velocity_abs_upper_m_s,
        gas_velocity_abs_upper_m_s=gas_velocity_abs_upper_m_s,
        gas_temperature_lower_K=gas_temperature_lower_K,
        gas_mean_free_path_lower_m=gas_mean_free_path_lower_m,
        gas_molecular_mass_kg=gas_molecular_mass_kg,
    )
    if bool(np.any(status != CONTINUOUS_APPLICABILITY_OK)):
        raise PhysicsEvaluationError("Epstein applicability bound is not finite")
    return applicable


@njit(inline="always", fastmath=False, parallel=False, error_model="numpy")
def electric_coulomb_acceleration_component(
    charge_number: float, mass_kg: float, electric_field_V_m: float
) -> float:
    """Shared point law; callers own the optional Coulomb charge cap."""
    return charge_number * ELEMENTARY_CHARGE_C * electric_field_V_m / mass_kg


@njit(inline="always", fastmath=False, parallel=False, error_model="numpy")
def gravity_buoyancy_factor(
    mass_kg: float, displaced_volume_m3: float, gas_density_kg_m3: float
) -> float:
    return 1.0 - gas_density_kg_m3 * displaced_volume_m3 / mass_kg


@njit(inline="always", fastmath=False, parallel=False, error_model="numpy")
def quasistatic_spherical_dep_factor(
    mass_kg: float,
    electrostatic_radius_m: float,
    medium_relative_permittivity: float,
    real_clausius_mossotti_factor: float,
) -> float:
    return (
        2.0
        * math.pi
        * VACUUM_PERMITTIVITY_F_M
        * medium_relative_permittivity
        * electrostatic_radius_m**3
        * real_clausius_mossotti_factor
        / mass_kg
    )


def add_electric_coulomb_acceleration(
    acceleration_m_s2: FloatArray,
    *,
    charge_number: FloatArray,
    mass_kg: FloatArray,
    electric_field_V_m: FloatArray,
) -> None:
    """Add ``Z e E / mass`` to an existing acceleration buffer."""

    count = _common_count(charge_number, mass_kg)
    if acceleration_m_s2.shape != (count, 2) or electric_field_V_m.shape != (count, 2):
        raise PhysicsEvaluationError("electric acceleration inputs must have shape [N, 2]")
    _require_positive(mass_kg, "mass_kg")
    _require_finite(charge_number, "charge_number")
    _require_finite(electric_field_V_m, "electric_field")
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        point_law = cast(CPUDispatcher, electric_coulomb_acceleration_component).py_func
        acceleration_m_s2 += point_law(charge_number[:, None], mass_kg[:, None], electric_field_V_m)
    _require_finite(acceleration_m_s2, "combined acceleration")


def quasistatic_spherical_dep_acceleration(
    *,
    mass_kg: FloatArray,
    electrostatic_radius_m: FloatArray,
    gradient_mean_e_squared_V2_m3: FloatArray,
    medium_relative_permittivity: float,
    real_clausius_mossotti_factor: float,
) -> FloatArray:
    """Evaluate ``2*pi*epsilon_m*a^3*K*grad(mean(E^2))/mass``."""

    count = _common_count(mass_kg, electrostatic_radius_m)
    if gradient_mean_e_squared_V2_m3.shape != (count, 2):
        raise PhysicsEvaluationError("DEP gradient input must have shape [N, 2]")
    _require_positive(mass_kg, "mass_kg")
    _require_positive(electrostatic_radius_m, "electrostatic_radius_m")
    _require_finite(gradient_mean_e_squared_V2_m3, "gradient_mean_e_squared")
    relative_permittivity = _finite_positive_scalar(
        medium_relative_permittivity,
        "medium_relative_permittivity",
    )
    if not math.isfinite(real_clausius_mossotti_factor) or not (
        -0.5 <= real_clausius_mossotti_factor <= 1.0
    ):
        raise PhysicsEvaluationError("real_clausius_mossotti_factor must be in [-0.5, 1]")
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        point_factor = cast(CPUDispatcher, quasistatic_spherical_dep_factor).py_func
        factor = point_factor(
            mass_kg, electrostatic_radius_m, relative_permittivity, real_clausius_mossotti_factor
        )
        result = factor[:, None] * gradient_mean_e_squared_V2_m3
    _require_finite(result, "quasistatic spherical DEP acceleration")
    return result


def add_quasistatic_spherical_dep_acceleration(
    acceleration_m_s2: FloatArray,
    *,
    mass_kg: FloatArray,
    electrostatic_radius_m: FloatArray,
    gradient_mean_e_squared_V2_m3: FloatArray,
    medium_relative_permittivity: float,
    real_clausius_mossotti_factor: float,
) -> None:
    """Add the versioned quasistatic spherical DEP acceleration in place."""

    if acceleration_m_s2.shape != gradient_mean_e_squared_V2_m3.shape:
        raise PhysicsEvaluationError("DEP acceleration buffer must have shape [N, 2]")
    acceleration_m_s2 += quasistatic_spherical_dep_acceleration(
        mass_kg=mass_kg,
        electrostatic_radius_m=electrostatic_radius_m,
        gradient_mean_e_squared_V2_m3=gradient_mean_e_squared_V2_m3,
        medium_relative_permittivity=medium_relative_permittivity,
        real_clausius_mossotti_factor=real_clausius_mossotti_factor,
    )
    _require_finite(acceleration_m_s2, "combined acceleration")


def add_gravity_buoyancy_acceleration(
    acceleration_m_s2: FloatArray,
    *,
    mass_kg: FloatArray,
    displaced_volume_m3: FloatArray,
    gas_density_kg_m3: FloatArray,
    gravity_m_s2: tuple[float, float],
) -> None:
    """Add ``(1-rho*V/m) g`` using independent mass and displaced-volume authorities."""

    count = _common_count(mass_kg, displaced_volume_m3, gas_density_kg_m3)
    if acceleration_m_s2.shape != (count, 2):
        raise PhysicsEvaluationError("gravity acceleration buffer must have shape [N, 2]")
    _require_positive(mass_kg, "mass_kg")
    _require_nonnegative(displaced_volume_m3, "displaced_volume_m3")
    _require_positive(gas_density_kg_m3, "gas_density")
    gravity = np.asarray(gravity_m_s2, dtype=np.float64)
    if gravity.shape != (2,) or not bool(np.isfinite(gravity).all()):
        raise PhysicsEvaluationError("gravity_m_s2 must be a finite two-vector")
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        point_factor = cast(CPUDispatcher, gravity_buoyancy_factor).py_func
        factor = point_factor(mass_kg, displaced_volume_m3, gas_density_kg_m3)
        acceleration_m_s2 += factor[:, None] * gravity
    _require_finite(acceleration_m_s2, "combined acceleration")


def _common_count(first: FloatArray, *rest: FloatArray) -> int:
    if first.ndim != 1:
        raise PhysicsEvaluationError("particle scalar inputs must be one-dimensional")
    count = int(first.size)
    if any(array.shape != (count,) for array in rest):
        raise PhysicsEvaluationError("particle scalar inputs must have matching shape [N]")
    return count


def _require_positive(value: FloatArray, name: str) -> None:
    _require_finite(value, name)
    if bool((value <= 0.0).any()):
        raise PhysicsEvaluationError(f"{name} must be positive")


def _require_nonnegative(value: FloatArray, name: str) -> None:
    _require_finite(value, name)
    if bool((value < 0.0).any()):
        raise PhysicsEvaluationError(f"{name} must be nonnegative")


def _require_finite(value: FloatArray, name: str) -> None:
    if not bool(np.isfinite(value).all()):
        raise PhysicsEvaluationError(f"{name} must be finite")


def _continuous_mean_thermal_speed_lower(temperature_K: float, molecular_mass_kg: float) -> float:
    """Prepare the existing strictly downward-rounded mean thermal speed."""

    return math.nextafter(
        math.sqrt(8.0 * BOLTZMANN_J_K * temperature_K / (math.pi * molecular_mass_kg)),
        0.0,
    )


def _epstein_continuous_speed_limit(
    thermal_speed_squared_factor: float,
    temperature_K: float,
    molecular_mass_kg: float,
    maximum_speed_ratio: float,
) -> float:
    """Prepare the declared speed envelope in the original operation order."""

    thermal_lower = math.sqrt(
        thermal_speed_squared_factor * BOLTZMANN_J_K * temperature_K / molecular_mass_kg,
    )
    limit = float(
        np.nextafter(
            maximum_speed_ratio * thermal_lower / _BOUND_ROUNDOFF_FACTOR,
            -np.inf,
        )
    )
    if not math.isfinite(limit) or limit <= 0.0:
        raise PhysicsEvaluationError("Epstein applicability bound is not finite")
    return limit


@njit(cache=True, fastmath=False, parallel=False, error_model="numpy")
def _has_finite_negative_velocity(velocity: FloatArray) -> bool:
    """Preserve the shared-input rejection without a temporary sign mask."""

    for row in range(velocity.shape[0]):
        for component in range(velocity.shape[1]):
            value = velocity[row, component]
            if value < 0.0 and math.isfinite(value):
                return True
    return False


@njit(cache=True, fastmath=False, parallel=False, error_model="numpy")
def _continuous_velocity_is_finite(vx: float, vy: float) -> bool:
    return math.isfinite(vx) and math.isfinite(vy)


@njit(cache=True, fastmath=False, parallel=False, error_model="numpy")
def _outward_relative_speed(vx: float, vy: float, ux: float, uy: float) -> float:
    """Directed component sums followed by the existing hypot rounding."""

    relative_x = np.nextafter(vx + ux, np.inf)
    relative_y = np.nextafter(vy + uy, np.inf)
    return np.nextafter(np.hypot(relative_x, relative_y), np.inf)


@njit(cache=True, fastmath=False, parallel=False, error_model="numpy")
def _relative_speed_continuous_applicability_row(
    vx: float,
    vy: float,
    ux: float,
    uy: float,
    speed_limit: float,
) -> tuple[bool, np.uint8]:
    speed = _outward_relative_speed(vx, vy, ux, uy)
    numerical_ok = _continuous_velocity_is_finite(vx, vy) and math.isfinite(speed)
    status = (
        CONTINUOUS_APPLICABILITY_OK if numerical_ok else CONTINUOUS_APPLICABILITY_NUMERICAL_FAILURE
    )
    return numerical_ok and speed <= speed_limit, status


@njit(cache=True, fastmath=False, parallel=False, error_model="numpy")
def _drift_continuous_applicability_row(
    static: bool,
    vx: float,
    vy: float,
    ux: float,
    uy: float,
    thermal_lower: float,
    drift_limit: float,
) -> tuple[bool, np.uint8]:
    speed = _outward_relative_speed(vx, vy, ux, uy)
    ratio = np.nextafter(speed / thermal_lower, np.inf)
    numerical_ok = (
        _continuous_velocity_is_finite(vx, vy)
        and vx >= 0.0
        and vy >= 0.0
        and math.isfinite(ux)
        and math.isfinite(uy)
        and ux >= 0.0
        and uy >= 0.0
        and math.isfinite(ratio)
    )
    status = (
        CONTINUOUS_APPLICABILITY_OK if numerical_ok else CONTINUOUS_APPLICABILITY_NUMERICAL_FAILURE
    )
    return static and numerical_ok and ratio <= drift_limit, status


@njit(cache=True, fastmath=False, parallel=False, error_model="numpy")
def _epstein_continuous_applicability_row(
    diameter: float,
    vx: float,
    vy: float,
    ux: float,
    uy: float,
    mean_free_path_lower: float,
    speed_limit: float,
) -> tuple[bool, np.uint8]:
    radius = 0.5 * diameter
    required_path = np.nextafter(EPSTEIN_MIN_LAMBDA_OVER_RADIUS * radius, np.inf)
    speed = np.hypot(vx + ux, vy + uy)
    speed = np.nextafter(speed * _BOUND_ROUNDOFF_FACTOR, np.inf)
    numerical_ok = (
        _continuous_velocity_is_finite(vx, vy)
        and math.isfinite(required_path)
        and math.isfinite(speed)
    )
    status = (
        CONTINUOUS_APPLICABILITY_OK if numerical_ok else CONTINUOUS_APPLICABILITY_NUMERICAL_FAILURE
    )
    applicable = mean_free_path_lower >= required_path and speed <= speed_limit
    return applicable and numerical_ok, status


@njit(cache=True, fastmath=False, parallel=False, error_model="numpy")
def _stokes_continuous_applicability_row(
    diameter: float,
    vx: float,
    vy: float,
    ux: float,
    uy: float,
    density_upper: float,
    viscosity_lower: float,
    path_lower: float,
    path_upper: float,
) -> tuple[bool, np.uint8]:
    kn_lower = np.nextafter(2.0 * path_lower / diameter, -np.inf)
    kn_upper = np.nextafter(2.0 * path_upper / diameter, np.inf)
    speed = np.hypot(vx + ux, vy + uy)
    speed = np.nextafter(speed * _BOUND_ROUNDOFF_FACTOR, np.inf)
    reynolds = np.nextafter(
        density_upper * diameter * speed / viscosity_lower * _BOUND_ROUNDOFF_FACTOR,
        np.inf,
    )
    numerical_ok = (
        _continuous_velocity_is_finite(vx, vy)
        and math.isfinite(kn_lower)
        and math.isfinite(kn_upper)
        and math.isfinite(speed)
        and math.isfinite(reynolds)
    )
    status = (
        CONTINUOUS_APPLICABILITY_OK if numerical_ok else CONTINUOUS_APPLICABILITY_NUMERICAL_FAILURE
    )
    applicable = (
        kn_lower >= STOKES_CUNNINGHAM_MIN_KNUDSEN_RADIUS
        and kn_upper <= STOKES_CUNNINGHAM_MAX_KNUDSEN_RADIUS
        and reynolds <= STOKES_CUNNINGHAM_MAX_REYNOLDS
    )
    return applicable and numerical_ok, status


@njit(cache=True, fastmath=False, parallel=False, error_model="numpy")
def _saffman_continuous_applicability_row(
    static: bool,
    diameter: float,
    vx: float,
    vy: float,
    ux: float,
    uy: float,
    density_upper: float,
    viscosity_lower: float,
    shear_lower: float,
    shear_upper: float,
) -> tuple[bool, np.uint8]:
    speed = _outward_relative_speed(vx, vy, ux, uy)
    slip_reynolds = density_upper * (0.5 * diameter) * speed
    slip_reynolds /= viscosity_lower
    slip_reynolds = np.nextafter(slip_reynolds * _BOUND_ROUNDOFF_FACTOR, np.inf)
    numerical_ok = _continuous_velocity_is_finite(vx, vy) and math.isfinite(slip_reynolds)
    status = (
        CONTINUOUS_APPLICABILITY_OK if numerical_ok else CONTINUOUS_APPLICABILITY_NUMERICAL_FAILURE
    )
    applicable = (
        static
        and numerical_ok
        and slip_reynolds <= SAFFMAN_MAX_SLIP_REYNOLDS
        and (
            shear_upper == 0.0
            or slip_reynolds <= SAFFMAN_MAX_SLIP_TO_SQRT_SHEAR_REYNOLDS * np.sqrt(shear_lower)
        )
    )
    return applicable, status


@njit(cache=True, fastmath=False, parallel=False, error_model="numpy")
def _relative_speed_continuous_applicability_into(
    velocity: FloatArray,
    flow: FloatArray,
    speed_limit: float,
    applicable: BoolArray,
    status: UInt8Array,
) -> None:
    for row in range(velocity.shape[0]):
        applicable[row], status[row] = _relative_speed_continuous_applicability_row(
            velocity[row, 0],
            velocity[row, 1],
            flow[0],
            flow[1],
            speed_limit,
        )


@njit(cache=True, fastmath=False, parallel=False, error_model="numpy")
def _drift_continuous_applicability_into(
    static: BoolArray,
    velocity: FloatArray,
    flow: FloatArray,
    thermal_lower: float,
    drift_limit: float,
    applicable: BoolArray,
    status: UInt8Array,
) -> None:
    for row in range(velocity.shape[0]):
        applicable[row], status[row] = _drift_continuous_applicability_row(
            static[row],
            velocity[row, 0],
            velocity[row, 1],
            flow[0],
            flow[1],
            thermal_lower,
            drift_limit,
        )


@njit(cache=True, fastmath=False, parallel=False, error_model="numpy")
def _epstein_continuous_applicability_into(
    diameter: FloatArray,
    velocity: FloatArray,
    flow: FloatArray,
    path_lower: float,
    speed_limit: float,
    applicable: BoolArray,
    status: UInt8Array,
) -> None:
    for row in range(velocity.shape[0]):
        applicable[row], status[row] = _epstein_continuous_applicability_row(
            diameter[row],
            velocity[row, 0],
            velocity[row, 1],
            flow[0],
            flow[1],
            path_lower,
            speed_limit,
        )


@njit(cache=True, fastmath=False, parallel=False, error_model="numpy")
def _stokes_continuous_applicability_into(
    diameter: FloatArray,
    velocity: FloatArray,
    flow: FloatArray,
    density_upper: float,
    viscosity_lower: float,
    path_lower: float,
    path_upper: float,
    applicable: BoolArray,
    status: UInt8Array,
) -> None:
    for row in range(velocity.shape[0]):
        applicable[row], status[row] = _stokes_continuous_applicability_row(
            diameter[row],
            velocity[row, 0],
            velocity[row, 1],
            flow[0],
            flow[1],
            density_upper,
            viscosity_lower,
            path_lower,
            path_upper,
        )


@njit(cache=True, fastmath=False, parallel=False, error_model="numpy")
def _saffman_continuous_applicability_into(
    static: BoolArray,
    diameter: FloatArray,
    velocity: FloatArray,
    flow: FloatArray,
    density_upper: float,
    viscosity_lower: float,
    shear_lower: FloatArray,
    shear_upper: FloatArray,
    applicable: BoolArray,
    status: UInt8Array,
) -> None:
    for row in range(velocity.shape[0]):
        applicable[row], status[row] = _saffman_continuous_applicability_row(
            static[row],
            diameter[row],
            velocity[row, 0],
            velocity[row, 1],
            flow[0],
            flow[1],
            density_upper,
            viscosity_lower,
            shear_lower[row],
            shear_upper[row],
        )


def _component_abs_upper(value: FloatArray, name: str) -> FloatArray:
    result = np.asarray(value, dtype=np.float64)
    if result.shape != (2,):
        raise PhysicsEvaluationError(f"{name} must have shape [2]")
    _require_nonnegative(result, name)
    return result


def _continuous_velocity_bound(
    value: FloatArray,
    count: int,
) -> tuple[FloatArray, BoolArray]:
    """Validate shared shape/sign and identify row-local non-finite bounds."""

    result = np.asarray(value, dtype=np.float64)
    if result.shape != (count, 2):
        raise PhysicsEvaluationError("velocity_abs_upper_m_s must have shape [N, 2]")
    finite = np.isfinite(result)
    if _has_finite_negative_velocity(result):
        raise PhysicsEvaluationError("velocity_abs_upper_m_s must be nonnegative")
    return result, finite.all(axis=1)


def _force_numerical_status(value: UInt8Array | None, count: int) -> UInt8Array:
    if value is None:
        return np.full(count, NUMERICAL_STATUS_OK, dtype=np.uint8)
    status = np.asarray(value)
    if status.shape != (count,) or status.dtype != np.uint8:
        raise PhysicsEvaluationError("numerical status must be a uint8 array with shape [N]")
    return status.copy()


def _finite_positive_scalar(value: float, name: str) -> float:
    if isinstance(value, bool) or not math.isfinite(value) or value <= 0.0:
        raise PhysicsEvaluationError(f"{name} must be positive and finite")
    return float(value)


def _sensitivity_maximum_speed_ratio(value: float) -> float:
    result = _finite_positive_scalar(value, "maximum_speed_ratio")
    if result > 1.0:
        raise PhysicsEvaluationError("maximum_speed_ratio must be at most 1.0")
    return result


def _finite_nonnegative_scalar(value: float, name: str) -> float:
    if isinstance(value, bool) or not math.isfinite(value) or value < 0.0:
        raise PhysicsEvaluationError(f"{name} must be nonnegative and finite")
    return float(value)


def _outward_abs_upper(value: FloatArray, name: str) -> FloatArray:
    """Expand a short nonnegative float64 expression toward positive infinity."""

    result = np.asarray(value, dtype=np.float64)
    _require_nonnegative(result, name)
    with np.errstate(over="ignore", invalid="ignore"):
        result = np.nextafter(result * _BOUND_ROUNDOFF_FACTOR, np.inf)
    if not bool(np.isfinite(result).all()):
        raise PhysicsEvaluationError(f"{name} is not finite")
    return result


ERROR_NONE = 0
ERROR_RATE = 1
ERROR_DERIVED_VALUE = 2
ERROR_ACCELERATION = 3


@njit(inline="always", fastmath=False, parallel=False, error_model="numpy")
def _epstein_drag_row(
    mass_kg: float,
    diameter_m: float,
    velocity_x_m_s: float,
    velocity_y_m_s: float,
    gas_velocity_x_m_s: float,
    gas_velocity_y_m_s: float,
    gas_density_kg_m3: float,
    gas_temperature_K: float,
    gas_mean_free_path_m: float,
    gas_molecular_mass_kg: float,
    delta: float,
    maximum_speed_ratio: float,
    velocity_z_m_s: float = 0.0,
    gas_velocity_z_m_s: float = 0.0,
) -> tuple[float, float, float, bool, int]:
    rate, mean_thermal_speed, radius = epstein_rate_row(
        mass_kg, diameter_m, gas_density_kg_m3, gas_temperature_K, gas_molecular_mass_kg, delta
    )
    if not math.isfinite(rate) or rate <= 0.0:
        return 0.0, 0.0, 0.0, True, ERROR_RATE
    relative_x = gas_velocity_x_m_s - velocity_x_m_s
    relative_y = gas_velocity_y_m_s - velocity_y_m_s
    relative_speed = math.sqrt(relative_x * relative_x + relative_y * relative_y)
    if velocity_z_m_s != 0.0 or gas_velocity_z_m_s != 0.0:
        relative_speed = math.hypot(relative_speed, gas_velocity_z_m_s - velocity_z_m_s)
    lambda_over_radius = gas_mean_free_path_m / radius
    speed_ratio = relative_speed / mean_thermal_speed
    if not (
        math.isfinite(mean_thermal_speed)
        and mean_thermal_speed > 0.0
        and math.isfinite(relative_speed)
        and math.isfinite(lambda_over_radius)
        and math.isfinite(speed_ratio)
    ):
        return 0.0, 0.0, 0.0, True, ERROR_DERIVED_VALUE
    applicable = (
        lambda_over_radius >= EPSTEIN_MIN_LAMBDA_OVER_RADIUS and speed_ratio <= maximum_speed_ratio
    )
    return relative_x * rate, relative_y * rate, rate, applicable, ERROR_NONE


@njit(inline="always", fastmath=False, parallel=False, error_model="numpy")
def _epstein_finite_speed_drag_row(
    mass_kg: float,
    diameter_m: float,
    velocity_x_m_s: float,
    velocity_y_m_s: float,
    gas_velocity_x_m_s: float,
    gas_velocity_y_m_s: float,
    gas_density_kg_m3: float,
    gas_temperature_K: float,
    gas_mean_free_path_m: float,
    gas_molecular_mass_kg: float,
    diffuse_reflection_fraction: float,
    maximum_speed_ratio: float,
    velocity_z_m_s: float = 0.0,
    gas_velocity_z_m_s: float = 0.0,
) -> tuple[float, float, float, bool, int]:
    radius = 0.5 * diameter_m
    mean_thermal_speed = math.sqrt(
        8.0 * BOLTZMANN_J_K * gas_temperature_K / (math.pi * gas_molecular_mass_kg)
    )
    base_beta = (4.0 * math.pi / 3.0) * radius * radius * gas_density_kg_m3 * mean_thermal_speed
    base_rate = base_beta / mass_kg
    relative_x = gas_velocity_x_m_s - velocity_x_m_s
    relative_y = gas_velocity_y_m_s - velocity_y_m_s
    relative_speed = math.hypot(relative_x, relative_y)
    if velocity_z_m_s != 0.0 or gas_velocity_z_m_s != 0.0:
        relative_speed = math.hypot(relative_speed, gas_velocity_z_m_s - velocity_z_m_s)
    most_probable_speed = math.sqrt(2.0 * BOLTZMANN_J_K * gas_temperature_K / gas_molecular_mass_kg)
    speed_ratio = relative_speed / most_probable_speed
    specular_factor = epstein_finite_speed_factor_row(speed_ratio)
    rate = base_rate * (specular_factor + diffuse_reflection_fraction * math.pi / 8.0)
    lambda_over_radius = gas_mean_free_path_m / radius
    if not (
        math.isfinite(rate)
        and rate > 0.0
        and math.isfinite(relative_speed)
        and math.isfinite(most_probable_speed)
        and most_probable_speed > 0.0
        and math.isfinite(speed_ratio)
        and math.isfinite(lambda_over_radius)
    ):
        return 0.0, 0.0, 0.0, True, ERROR_DERIVED_VALUE
    applicable = (
        lambda_over_radius >= EPSTEIN_MIN_LAMBDA_OVER_RADIUS and speed_ratio <= maximum_speed_ratio
    )
    return relative_x * rate, relative_y * rate, rate, applicable, ERROR_NONE


@njit(inline="always", fastmath=False, parallel=False, error_model="numpy")
def _stokes_cunningham_drag_row(
    mass_kg: float,
    diameter_m: float,
    velocity_x_m_s: float,
    velocity_y_m_s: float,
    gas_velocity_x_m_s: float,
    gas_velocity_y_m_s: float,
    gas_density_kg_m3: float,
    gas_dynamic_viscosity_Pa_s: float,
    gas_mean_free_path_m: float,
    velocity_z_m_s: float = 0.0,
    gas_velocity_z_m_s: float = 0.0,
) -> tuple[float, float, float, bool, int]:
    rate, knudsen_radius, slip_correction = stokes_cunningham_rate_row(
        mass_kg, diameter_m, gas_dynamic_viscosity_Pa_s, gas_mean_free_path_m
    )
    if not math.isfinite(rate) or rate <= 0.0:
        return 0.0, 0.0, 0.0, True, ERROR_RATE
    relative_x = gas_velocity_x_m_s - velocity_x_m_s
    relative_y = gas_velocity_y_m_s - velocity_y_m_s
    relative_speed = math.sqrt(relative_x * relative_x + relative_y * relative_y)
    if velocity_z_m_s != 0.0 or gas_velocity_z_m_s != 0.0:
        relative_speed = math.hypot(relative_speed, gas_velocity_z_m_s - velocity_z_m_s)
    reynolds = gas_density_kg_m3 * diameter_m * relative_speed / gas_dynamic_viscosity_Pa_s
    if not (
        math.isfinite(knudsen_radius)
        and math.isfinite(slip_correction)
        and slip_correction > 0.0
        and math.isfinite(relative_speed)
        and math.isfinite(reynolds)
    ):
        return 0.0, 0.0, 0.0, True, ERROR_DERIVED_VALUE
    applicable = (
        knudsen_radius >= STOKES_CUNNINGHAM_MIN_KNUDSEN_RADIUS
        and knudsen_radius <= STOKES_CUNNINGHAM_MAX_KNUDSEN_RADIUS
        and reynolds <= STOKES_CUNNINGHAM_MAX_REYNOLDS
    )
    return relative_x * rate, relative_y * rate, rate, applicable, ERROR_NONE


@njit(inline="always", fastmath=False, error_model="numpy")
def epstein_rate_row(
    mass: float,
    diameter: float,
    density: float,
    temperature: float,
    molecular_mass: float,
    delta: float,
) -> tuple[float, float, float]:
    radius = 0.5 * diameter
    mean_thermal = math.sqrt(8.0 * BOLTZMANN_J_K * temperature / (math.pi * molecular_mass))
    beta = (4.0 * math.pi / 3.0) * radius * radius * density * mean_thermal * delta
    return beta / mass, mean_thermal, radius


@njit(inline="always", fastmath=False, error_model="numpy")
def stokes_cunningham_rate_row(
    mass: float,
    diameter: float,
    viscosity: float,
    mean_free_path: float,
) -> tuple[float, float, float]:
    knudsen_radius = 2.0 * mean_free_path / diameter
    slip = 1.0 + knudsen_radius * (
        _ALLEN_RAABE_A1 + _ALLEN_RAABE_A2 * math.exp(-_ALLEN_RAABE_A3 / knudsen_radius)
    )
    rate = 3.0 * math.pi * viscosity * diameter / (slip * mass)
    return rate, knudsen_radius, slip


@njit(inline="always", fastmath=False, error_model="numpy")
def talbot_factor_row(
    particle_mass_kg: float,
    particle_diameter_m: float,
    gas_temperature_K: float,
    gas_density_kg_m3: float,
    gas_dynamic_viscosity_Pa_s: float,
    gas_thermal_conductivity_W_m_K: float,
    gas_mean_free_path_m: float,
    particle_thermal_conductivity_W_m_K: float,
    thermal_slip_coefficient: float,
    momentum_exchange_coefficient: float,
    thermal_exchange_coefficient: float,
) -> tuple[float, float, float, float]:
    knudsen_radius = 2.0 * (gas_mean_free_path_m / particle_diameter_m)
    conductivity_ratio = gas_thermal_conductivity_W_m_K / particle_thermal_conductivity_W_m_K
    correction = (
        thermal_slip_coefficient
        * (conductivity_ratio + thermal_exchange_coefficient * knudsen_radius)
        / (
            (1.0 + 3.0 * momentum_exchange_coefficient * knudsen_radius)
            * (1.0 + 2.0 * conductivity_ratio + 2.0 * thermal_exchange_coefficient * knudsen_radius)
        )
    )
    factor = (
        -6.0
        * math.pi
        * particle_diameter_m
        * gas_dynamic_viscosity_Pa_s**2
        * correction
        / (particle_mass_kg * gas_density_kg_m3 * gas_temperature_K)
    )
    return factor, knudsen_radius, conductivity_ratio, correction


@njit(inline="always", fastmath=False, error_model="numpy")
def saffman_factors_row(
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
) -> tuple[float, float, float, float, float]:
    radius_m = 0.5 * particle_diameter_m
    slip_x = gas_velocity_x_m_s - velocity_x_m_s
    slip_y = gas_velocity_y_m_s - velocity_y_m_s
    slip_speed = math.hypot(slip_x, slip_y)
    omega_abs = abs(out_of_plane_gas_vorticity_s_inv)
    coupling_rate = (
        SAFFMAN_LIFT_COEFFICIENT
        * radius_m**2
        * math.sqrt(gas_dynamic_viscosity_Pa_s * gas_density_kg_m3 * omega_abs)
        / particle_mass_kg
    )
    signed_coupling = math.copysign(coupling_rate, out_of_plane_gas_vorticity_s_inv)
    mean_free_path_over_radius = gas_mean_free_path_m / radius_m
    slip_reynolds = gas_density_kg_m3 * radius_m * slip_speed / gas_dynamic_viscosity_Pa_s
    shear_reynolds = gas_density_kg_m3 * radius_m**2 * omega_abs / gas_dynamic_viscosity_Pa_s
    return coupling_rate, signed_coupling, mean_free_path_over_radius, slip_reynolds, shear_reynolds


@njit(inline="always", fastmath=False, error_model="numpy")
def barnes_point_row(
    particle_mass_kg: float,
    particle_radius_m: float,
    charge_number: float,
    velocity_x_m_s: float,
    velocity_y_m_s: float,
    electron_density_m3: float,
    ion_density_m3: float,
    electron_temperature_K: float,
    ion_temperature_K: float,
    ion_velocity_m_s_x: float,
    ion_velocity_m_s_y: float,
    ion_neutral_mean_free_path_m: float,
    ion_mass_kg: float,
    maximum_ion_drift_ratio: float,
) -> tuple[float, ...]:
    inverse_debye_square = (
        ELEMENTARY_CHARGE_C
        * ELEMENTARY_CHARGE_C
        / (VACUUM_PERMITTIVITY_F_M * BOLTZMANN_J_K)
        * (electron_density_m3 / electron_temperature_K + ion_density_m3 / ion_temperature_K)
    )
    debye_length = 1.0 / math.sqrt(inverse_debye_square)
    relative_x = ion_velocity_m_s_x - velocity_x_m_s
    relative_y = ion_velocity_m_s_y - velocity_y_m_s
    relative_speed = math.hypot(relative_x, relative_y)
    ion_mean_thermal_speed = math.sqrt(
        8.0 * BOLTZMANN_J_K * ion_temperature_K / (math.pi * ion_mass_kg)
    )
    effective_speed_square = relative_speed * relative_speed + ion_mean_thermal_speed**2
    effective_speed = math.sqrt(effective_speed_square)
    capacitance = (
        4.0
        * math.pi
        * VACUUM_PERMITTIVITY_F_M
        * particle_radius_m
        * (1.0 + particle_radius_m / debye_length)
    )
    surface_potential = charge_number * ELEMENTARY_CHARGE_C / capacitance
    if charge_number > 0.0:
        return (
            debye_length,
            effective_speed,
            capacitance,
            surface_potential,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            relative_speed / ion_mean_thermal_speed,
            0.0,
            0.0,
        )
    orbital_impact = (
        abs(charge_number)
        * ELEMENTARY_CHARGE_C
        * ELEMENTARY_CHARGE_C
        / (4.0 * math.pi * VACUUM_PERMITTIVITY_F_M * ion_mass_kg * effective_speed_square)
    )
    collection_square = (
        particle_radius_m
        * particle_radius_m
        * (
            1.0
            - 2.0 * ELEMENTARY_CHARGE_C * surface_potential / (ion_mass_kg * effective_speed_square)
        )
    )
    collection_impact = math.sqrt(collection_square)
    coulomb_logarithm = 0.5 * math.log(
        (debye_length * debye_length + orbital_impact * orbital_impact)
        / (collection_square + orbital_impact * orbital_impact)
    )
    cross_section = (
        math.pi * collection_square
        + 4.0 * math.pi * orbital_impact * orbital_impact * coulomb_logarithm
    )
    factor = ion_density_m3 * ion_mass_kg * effective_speed * cross_section
    factor /= particle_mass_kg
    acceleration_x = factor * relative_x
    acceleration_y = factor * relative_y
    ion_drift_ratio = relative_speed / ion_mean_thermal_speed
    collection_cross_section = math.pi * collection_square
    orbital_cross_section = 4.0 * math.pi * orbital_impact * orbital_impact * coulomb_logarithm
    return (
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
        collection_cross_section,
        orbital_cross_section,
    )


@njit(inline="always", fastmath=False, error_model="numpy")
def relative_ion_point_row(
    particle_mass_kg: float,
    particle_radius_m: float,
    charge_number: float,
    velocity_x_m_s: float,
    velocity_y_m_s: float,
    ion_density_m3: float,
    ion_thermal_voltage_V: float,
    ion_velocity_m_s_x: float,
    ion_velocity_m_s_y: float,
    ion_mass_kg: float,
    screening_length_m: float,
    ion_neutral_mean_free_path_m: float,
    maximum_relative_ion_speed_m_s: float,
) -> tuple[float, ...]:
    relative_x = ion_velocity_m_s_x - velocity_x_m_s
    relative_y = ion_velocity_m_s_y - velocity_y_m_s
    relative_speed = math.hypot(relative_x, relative_y)
    mass = ion_mass_kg
    speed_square = (
        relative_speed * relative_speed
        + 8.0 * ELEMENTARY_CHARGE_C * ion_thermal_voltage_V / (math.pi * mass)
        + AGGREGATE_ION_DRAG_RELATIVE_SPEED_REGULARIZATION_M_S**2
    )
    effective_speed = math.sqrt(speed_square)
    capacitance_screening = max(particle_radius_m, screening_length_m)
    capacitance = (
        4.0
        * math.pi
        * VACUUM_PERMITTIVITY_F_M
        * particle_radius_m
        * (1.0 + particle_radius_m / capacitance_screening)
    )
    surface_potential = charge_number * ELEMENTARY_CHARGE_C / capacitance
    screening_radius = max(
        particle_radius_m,
        min(screening_length_m, ion_neutral_mean_free_path_m),
    )
    orbital_impact = (
        math.sqrt(charge_number * charge_number + AGGREGATE_ION_DRAG_CHARGE_SQUARE_REGULARIZATION)
        * ELEMENTARY_CHARGE_C**2
        / (4.0 * math.pi * VACUUM_PERMITTIVITY_F_M * mass * speed_square)
    )
    collection_square = min(
        screening_radius * screening_radius,
        particle_radius_m
        * particle_radius_m
        * max(
            0.0,
            1.0 - 2.0 * ELEMENTARY_CHARGE_C * surface_potential / (mass * speed_square),
        ),
    )
    coulomb_logarithm = max(
        0.0,
        0.5
        * math.log(
            (screening_radius * screening_radius + orbital_impact * orbital_impact)
            / (collection_square + orbital_impact * orbital_impact)
        ),
    )
    cross_section = (
        math.pi * collection_square
        + 4.0 * math.pi * orbital_impact * orbital_impact * coulomb_logarithm
    )
    factor = ion_density_m3 * mass * effective_speed * cross_section / particle_mass_kg
    acceleration_x = factor * relative_x
    acceleration_y = factor * relative_y
    collection_cross_section = math.pi * collection_square
    orbital_cross_section = 4.0 * math.pi * orbital_impact * orbital_impact * coulomb_logarithm
    return (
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
        collection_cross_section,
        orbital_cross_section,
    )


@njit(inline="always", fastmath=False, error_model="numpy")
def image_ion_point_row(
    particle_mass_kg: float,
    particle_radius_m: float,
    charge_number: float,
    ion_density_m3: float,
    electron_thermal_voltage_V: float,
    ion_thermal_voltage_V: float,
    ion_velocity_m_s_x: float,
    ion_velocity_m_s_y: float,
    ion_mass_kg: float,
    screening_length_m: float,
    electric_field_V_m_x: float,
    electric_field_V_m_y: float,
) -> tuple[float, ...]:
    ion_speed = math.hypot(ion_velocity_m_s_x, ion_velocity_m_s_y)
    mass = ion_mass_kg
    speed_square = (
        ion_speed * ion_speed
        + 8.0 * ELEMENTARY_CHARGE_C * ion_thermal_voltage_V / (math.pi * mass)
        + AGGREGATE_ION_DRAG_RELATIVE_SPEED_REGULARIZATION_M_S**2
    )
    effective_speed = math.sqrt(speed_square)
    capacitance_screening = max(particle_radius_m, screening_length_m)
    capacitance = (
        4.0
        * math.pi
        * VACUUM_PERMITTIVITY_F_M
        * particle_radius_m
        * (1.0 + particle_radius_m / capacitance_screening)
    )
    surface_potential = charge_number * ELEMENTARY_CHARGE_C / capacitance
    collection_cross_section = (
        math.pi
        * particle_radius_m
        * particle_radius_m
        * max(0.0, 1.0 - surface_potential / ion_thermal_voltage_V)
    )
    image_impact = (
        ELEMENTARY_CHARGE_C**2
        * charge_number
        / (2.0 * math.pi * VACUUM_PERMITTIVITY_F_M * mass * speed_square)
    )
    image_screening_length = math.sqrt(
        VACUUM_PERMITTIVITY_F_M
        * electron_thermal_voltage_V
        / (ELEMENTARY_CHARGE_C * ion_density_m3)
    )
    image_logarithm = math.log(
        max(
            1.0 + IMAGE_ION_DRAG_LOG_ARGUMENT_OFFSET,
            image_screening_length / particle_radius_m,
        )
    )
    orbital_cross_section = math.pi * image_impact * image_impact * image_logarithm
    force_magnitude = (
        mass
        * ion_density_m3
        * effective_speed
        * ion_speed
        * (collection_cross_section + orbital_cross_section)
    )
    electric_x = electric_field_V_m_x
    electric_y = electric_field_V_m_y
    electric_norm = math.sqrt(
        electric_x * electric_x
        + electric_y * electric_y
        + IMAGE_ION_DRAG_ELECTRIC_FIELD_SQUARE_FLOOR_V2_M2
    )
    acceleration_scale = force_magnitude / (electric_norm * particle_mass_kg)
    acceleration_x = acceleration_scale * electric_x
    acceleration_y = acceleration_scale * electric_y
    return (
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


@njit(inline="always", fastmath=False, error_model="numpy")
def waldmann_factors_row(
    particle_mass_kg: float,
    particle_diameter_m: float,
    gas_temperature_K: float,
    gas_mean_free_path_m: float,
    gas_molecular_mass_kg: float,
    gas_velocity_x: float,
    gas_velocity_y: float,
    velocity_x_m_s: float,
    velocity_y_m_s: float,
    relative_z_m_s: float = 0.0,
) -> tuple[float, float, float, float, float]:
    radius_m = 0.5 * particle_diameter_m
    mean_thermal_speed = math.sqrt(
        8.0 * BOLTZMANN_J_K * gas_temperature_K / (math.pi * gas_molecular_mass_kg)
    )
    factor = (32.0 / 15.0) * radius_m * radius_m / (particle_mass_kg * mean_thermal_speed)
    relative_x = gas_velocity_x - velocity_x_m_s
    relative_y = gas_velocity_y - velocity_y_m_s
    relative_speed = math.hypot(relative_x, relative_y)
    if relative_z_m_s != 0.0:
        relative_speed = math.hypot(relative_speed, relative_z_m_s)
    relative_speed_ratio = relative_speed / mean_thermal_speed
    mean_free_path_over_radius = gas_mean_free_path_m / radius_m
    return factor, mean_thermal_speed, mean_free_path_over_radius, relative_speed_ratio, radius_m


@njit(inline="always", fastmath=False, error_model="numpy")
def rarefied_lift_factors_row(
    particle_mass_kg: float,
    particle_diameter_m: float,
    gas_density_kg_m3: float,
    gas_mean_free_path_m: float,
    azimuthal_gas_vorticity_s_inv: float,
    lift_coefficient: float,
) -> tuple[float, float, float]:
    radius_m = 0.5 * particle_diameter_m
    coupling_rate = (
        lift_coefficient
        * math.pi
        * gas_density_kg_m3
        * gas_mean_free_path_m
        * radius_m**2
        * azimuthal_gas_vorticity_s_inv
        / particle_mass_kg
    )
    return coupling_rate, gas_mean_free_path_m / radius_m, radius_m
