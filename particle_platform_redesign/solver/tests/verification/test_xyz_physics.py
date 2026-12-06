"""Independent coordinate and same-stage physics oracles for RZ-backed XYZ motion."""

import math

import numpy as np
import pytest

from chamber_particles.coordinates import (
    resolve_motion_map,
    rz_primitive_pack_to_xyz_into,
    rz_vector_to_xyz_into,
    xyz_enclosure_to_rz_into,
    xyz_to_rz_into,
)
from chamber_particles.physics.catalog import PhysicsConfigurationError, resolve_physics_plan
from chamber_particles.physics.runtime import (
    LocalPrimitiveRange,
    PrimitiveRange,
    prepare_physics_runtime,
)


def test_xyz_query_and_vectors_keep_azimuth_and_continuous_axis_passage():
    position = np.array([[3.0, 4.0, 7.0], [-3.0, -4.0, 7.0], [0.0, 0.0, 7.0]])
    query = np.empty((3, 2))
    vector = np.empty_like(position)
    xyz_to_rz_into(position, query)
    rz_vector_to_xyz_into(np.array([[10.0, -2.0], [10.0, -2.0], [0.0, -2.0]]), position, vector)
    np.testing.assert_array_equal(query, [[5.0, 7.0], [5.0, 7.0], [0.0, 7.0]])
    np.testing.assert_allclose(vector, [[6.0, 8.0, -2.0], [-6.0, -8.0, -2.0], [0.0, 0.0, -2.0]])
    motion = resolve_motion_map("axisymmetric_rz", "axisymmetric_rz_xyz")
    assert motion.state_dimension == 3 and motion.revolved and not motion.meridional_axis
    assert motion.state_basis == "cartesian_xyz"


def test_xyz_box_query_contains_interior_axis_and_all_box_corners():
    lower = np.array([[-2.0, -3.0, -7.0], [3.0, 4.0, -1.0]])
    upper = np.array([[4.0, 5.0, 9.0], [6.0, 8.0, 1.0]])
    query_lower = np.empty((2, 2))
    query_upper = np.empty((2, 2))
    xyz_enclosure_to_rz_into(lower, upper, query_lower, query_upper)
    assert query_lower[0, 0] == 0.0
    assert 0.0 <= query_lower[1, 0] <= 5.0
    assert query_upper[0, 0] >= math.sqrt(41.0)
    assert query_upper[1, 0] >= 10.0
    np.testing.assert_array_equal(query_lower[:, 1], lower[:, 2])
    np.testing.assert_array_equal(query_upper[:, 1], upper[:, 2])


def test_stage_primitive_pack_resolves_different_input_and_motion_offsets():
    position = np.array([[0.0, 2.0, 3.0]])
    # Scalar, RZ vector, scalar, RZ vector: widths 1/2/1/2 -> 1/3/1/3.
    values = np.array([[7.0, 2.0, 3.0, 11.0, -4.0, 5.0]])
    binding = np.array([[0, 0, 1], [1, 1, 2], [3, 4, 1], [4, 5, 2]], dtype=np.int64)
    stage = np.empty((1, 8))
    rz_primitive_pack_to_xyz_into(values, position, binding, stage)
    np.testing.assert_array_equal(stage, [[7.0, 0.0, 2.0, 3.0, 11.0, -0.0, -4.0, 5.0]])


def test_xyz_refuses_planar_noise_revision_instead_of_changing_its_meaning():
    with pytest.raises(PhysicsConfigurationError, match="does not support"):
        resolve_physics_plan(
            {
                "noise": {
                    "model": "inertial_langevin_fdt",
                    "revision": "inertial_langevin_fdt_epstein_linear_midpoint_2d_v2",
                    "interval_tree_depth": 1,
                }
            },
            "axisymmetric_rz",
            motion_mode="axisymmetric_rz_xyz",
        )


def test_xyz_thermal_dep_electric_and_gravity_follow_independent_three_component_formulae():
    mass, diameter, radius, volume = 1e-20, 2e-8, 1e-8, 5e-16
    models = {
        "charge": {"model": "fixed"},
        "electric": {
            "model": "coulomb",
            "revision": "electric_coulomb_charge_cap_v1",
            "electric_field": "E",
            "maximum_abs_charge_number": 2.0,
        },
        "gravity_buoyancy": {
            "model": "standard",
            "revision": "gravity_buoyancy_standard_v1",
            "gas_density_field": "rho",
            "gravity_m_s2": [0.0, 0.0, -10.0],
        },
        "thermophoresis": {
            "model": "talbot",
            "revision": "talbot_cross_regime_radius_knudsen_v1",
            "applicability": "error",
            "gas_temperature_field": "T",
            "gas_temperature_gradient_field": "gradT",
            "gas_density_field": "rho",
            "gas_dynamic_viscosity_field": "mu",
            "gas_thermal_conductivity_field": "kg",
            "gas_mean_free_path_field": "lambda",
            "particle_thermal_conductivity_W_m_K": 1.0,
            "thermal_slip_coefficient": 1.17,
            "momentum_exchange_coefficient": 0.573,
            "thermal_exchange_coefficient": 1.1,
        },
        "dielectrophoresis": {
            "model": "quasistatic_spherical",
            "revision": "quasistatic_spherical_gradient_e2_v1",
            "gradient_mean_e_squared_field": "gradE2",
            "medium_relative_permittivity": 1.0,
            "real_clausius_mossotti_factor": 0.4,
            "maximum_point_dipole_radius_m": 1e-7,
        },
    }
    values = {
        "E": [1.0, -2.0],
        "rho": [1e-5],
        "T": [300.0],
        "gradT": [2.0, 3.0],
        "mu": [2e-5],
        "kg": [0.02],
        "lambda": [0.001],
        "gradE2": [1e16, -2e16],
    }
    sampled = {name: np.tile(value, (2, 1)) for name, value in values.items()}
    ranges = {
        name: PrimitiveRange(np.array(value), np.array(value), np.array(value))
        for name, value in values.items()
    }
    runtime = prepare_physics_runtime(
        plan=resolve_physics_plan(models, "axisymmetric_rz", motion_mode="axisymmetric_rz_xyz"),
        coordinate_system="axisymmetric_rz",
        mass_kg=np.full(2, mass),
        drag_diameter_m=np.full(2, diameter),
        electrostatic_radius_m=np.full(2, radius),
        displaced_volume_m3=np.full(2, volume),
        charge_number=np.array([3.0, -3.0]),
        primitive_ranges=ranges,
    )
    position = np.array([[3.0, 4.0, 1.0], [-3.0, -4.0, 1.0]])
    radial = position.copy()
    radial[:, :2] /= 5.0
    radial[:, 2] = 0.0
    axial = np.array([0.0, 0.0, 1.0])
    kn = 2 * 0.001 / diameter
    kth = 1.17 * (0.02 + 1.1 * kn) / ((1 + 3 * 0.573 * kn) * (1 + 2 * 0.02 + 2 * 1.1 * kn))
    thermal_factor = -6 * math.pi * diameter * (2e-5) ** 2 * kth / (mass * 1e-5 * 300)
    dep_factor = 2 * math.pi * 8.8541878128e-12 * radius**3 * 0.4 / mass
    expected = thermal_factor * (2 * radial + 3 * axial) + dep_factor * (
        1e16 * radial - 2e16 * axial
    )
    expected += (1 - 1e-5 * volume / mass) * (-10 * axial)
    expected += (np.array([2.0, -2.0]) * 1.602176634e-19 / mass)[:, None] * (radial - 2 * axial)
    actual = runtime.evaluate(
        np.arange(2), np.zeros((2, 3)), np.array([3.0, -3.0]), sampled, position_m=position
    )
    np.testing.assert_allclose(actual.acceleration_m_s2, expected, rtol=3e-15)
    assert actual.applicable.all()
    local = {name: LocalPrimitiveRange(value, value) for name, value in sampled.items()}
    bound, applicable, status = runtime.local_additive_acceleration_abs_upper_batch(
        np.arange(2),
        np.zeros((2, 3)),
        np.zeros((2, 3)),
        np.array([3.0, -3.0]),
        np.array([3.0, -3.0]),
        local,
    )
    assert applicable.all() and not status.any()
    assert (bound >= np.abs(expected)).all()


@pytest.mark.parametrize("radial_field", [0.0, 1.0])
def test_xyz_exact_acceleration_requires_cartesian_constancy_not_constant_rz_components(
    radial_field,
):
    models = {
        "charge": {"model": "fixed"},
        "electric": {"model": "coulomb", "revision": "electric_coulomb_v1", "electric_field": "E"},
    }
    vector = np.array([radial_field, 2.0])
    runtime = prepare_physics_runtime(
        plan=resolve_physics_plan(models, "axisymmetric_rz", motion_mode="axisymmetric_rz_xyz"),
        coordinate_system="axisymmetric_rz",
        mass_kg=np.array([1.602176634e-19]),
        drag_diameter_m=np.array([1.0]),
        electrostatic_radius_m=np.array([0.5]),
        displaced_volume_m3=np.zeros(1),
        charge_number=np.ones(1),
        primitive_ranges={"E": PrimitiveRange(vector, vector, vector)},
    )
    if radial_field == 0.0:
        np.testing.assert_array_equal(runtime.constant_acceleration_m_s2, [[0.0, 0.0, 2.0]])
    else:
        assert runtime.constant_acceleration_m_s2 is None
