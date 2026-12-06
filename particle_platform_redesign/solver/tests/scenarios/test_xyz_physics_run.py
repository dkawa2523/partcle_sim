"""Public XYZ transport with analytic references and Case A/P model-family wiring."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np

from chamber_particles import check_case, open_result, simulate
from chamber_particles.case_format import (
    BoundaryData,
    DataBundle,
    FieldData,
    GeometryData,
    RealizedTableSource,
    RegularLayout,
)
from chamber_particles.physics.catalog import resolve_physics_plan
from chamber_particles_tools.inputs import create_case


def _inputs(
    position, velocity, charge, *, mass=1.602176634e-19, diameter=1e-6, radius=0.5e-6, volume=0.0
):
    count = len(position)
    nodes = np.array([[0.0, -2.0], [2.0, -2.0], [2.0, 2.0], [0.0, 2.0]])
    boundary = BoundaryData(
        np.array([[0, 1], [1, 2], [2, 3]], dtype=np.int64),
        np.arange(1, 4, dtype=np.int32),
        np.zeros(3, dtype=np.int32),
        np.zeros(3, dtype=np.int32),
        np.full(3, 2, dtype=np.uint8),
        np.zeros(3, dtype=np.int64),
        np.ones(3, dtype=np.int8),
    )
    geometry = GeometryData(
        nodes,
        boundary,
        ("wall",),
        quad4=np.array([[0, 1, 2, 3]], dtype=np.int64),
        quad4_domain_id=np.ones(1, dtype=np.int32),
    )
    source = RealizedTableSource(
        "particles",
        np.arange(101, 101 + count, dtype=np.int64),
        np.zeros(count),
        np.asarray(position),
        np.asarray(velocity),
        np.asarray(charge),
        np.full(count, mass),
        np.full(count, diameter),
        np.zeros(count),
        np.full(count, radius),
        np.full(count, volume),
        np.ones(count),
        np.zeros(count, dtype=np.int32),
        state_basis="cartesian_xyz",
    )
    layout = RegularLayout(
        "background", np.array([0.0, 2.0]), np.array([-2.0, 2.0]), np.ones((1, 1), dtype=np.uint8)
    )
    provenance = json.dumps(
        {
            "producer": "xyz_physics_independent_verification",
            "producer_version": "1",
            "source_sha256": "sha256:" + hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "field_semantics_revision": "manufactured_static_axisymmetric_v1",
            "producer_metadata": {},
        }
    )
    return DataBundle("axisymmetric_rz", provenance, geometry, layouts=(layout,), sources=(source,))


def _settings(models, *, method, end, step, observations, wall):
    return {
        "format_version": 3,
        "case": {"name": "xyz_physics"},
        "motion": {"mode": "axisymmetric_rz_xyz"},
        "time": {"start_s": 0.0, "end_s": end, "dt_s": step},
        "solver": {
            "integrator": method,
            "backend": "cpu",
            "seed": 21,
            "event": {
                "geometry_rtol": 1e-11,
                "roundoff_ulps": 64,
                "max_refinements": 48,
                "max_interactions_per_step": 8,
                "corner_policy": "priority_then_combined_normal_v1",
            },
        },
        "resources": {"memory_limit_mb": 256},
        "physics": models,
        "sources": [{"name": "release", "type": "table", "table": "particles"}],
        "boundaries": [
            {
                "boundary_group": "wall",
                "priority": 10,
                "contact_geometry": "particle_center",
                **wall,
            }
        ],
        "output": {
            "trajectories": {"selection": "all", "schedule": {"explicit_times_s": observations}}
        },
    }


def _with_fields(bundle, models, values):
    from dataclasses import replace

    plan = resolve_physics_plan(models, "axisymmetric_rz", motion_mode="axisymmetric_rz_xyz")
    fields = tuple(
        FieldData(
            role.name,
            "background",
            "node",
            role.components,
            role.stored_basis,
            np.asarray(values[role.name], dtype=np.float64).reshape(4, len(role.components)),
            role.unit,
        )
        for role in plan.required_fields
    )
    return replace(bundle, fields=fields)


def test_xyz_public_rz_electric_oscillator_has_fourth_order_endpoint_and_bounded_dense_error(
    tmp_path,
):
    x0, v0 = np.array([0.6, 0.0, 0.4]), np.array([0.0, 0.8, -0.2])
    omega = np.array([2.0, 2.0, 3.0])
    end, dense_time = 0.4, 0.073
    models = {
        "charge": {"model": "fixed"},
        "electric": {"model": "coulomb", "revision": "electric_coulomb_v1", "electric_field": "E"},
    }
    bundle = _inputs([x0], [v0], [1.0])
    values = {"E": [[0.0, 18.0], [0.0, -18.0], [-8.0, 18.0], [-8.0, -18.0]]}
    bundle = _with_fields(bundle, models, values)
    endpoint_position_errors, endpoint_velocity_errors = [], []
    amplitude = np.hypot(omega * x0, v0)
    for step in (0.1, 0.05, 0.025):
        case = create_case(
            bundle,
            _settings(
                models,
                method="rk4_fixed",
                end=end,
                step=step,
                observations=[0.0, dense_time, end],
                wall={"law": "specular"},
            ),
            tmp_path / f"input-{step}",
        )
        check_case(case)
        summary = simulate(case, tmp_path / f"result-{step}")
        assert summary.failure_event_count == 0
        result = open_result(tmp_path / f"result-{step}")
        result.verify_contents()
        assert result.read_boundary_events().time_s.size == 0
        assert result.manifest["resolved"]["path_kind"] == "rk4_dense"
        for frame in result.iter_frames():
            time = frame.time_s
            exact_x = x0 * np.cos(omega * time) + v0 / omega * np.sin(omega * time)
            exact_v = v0 * np.cos(omega * time) - omega * x0 * np.sin(omega * time)
            # RK4's imaginary-axis amplification is contractive for omega*h<=0.3.
            # Summing the exponential Taylor remainder bounds scaled (omega*x,v).
            budget = (
                (math.ceil(end / step) + 1)
                * np.exp(omega * step)
                * (omega * step) ** 5
                / 120
                * amplitude
            )
            roundoff = 128 * np.finfo(float).eps * (1 + amplitude) * math.ceil(end / step)
            hermite = (omega**4 * (np.abs(x0) + np.abs(v0 / omega))) * step**4 / 384
            assert np.all(
                np.abs(frame.position_m[0] - exact_x) <= 2 * budget / omega + hermite + roundoff
            )
            assert np.all(np.abs(frame.velocity_m_s[0] - exact_v) <= 2 * budget + roundoff)
            assert frame.position_m.shape == frame.velocity_m_s.shape == (1, 3)
            if time == end:
                endpoint_position_errors.append(np.max(np.abs(frame.position_m[0] - exact_x)))
                endpoint_velocity_errors.append(np.max(np.abs(frame.velocity_m_s[0] - exact_v)))
    for errors in (endpoint_position_errors, endpoint_velocity_errors):
        assert np.all(np.log2(np.array(errors[:-1]) / np.array(errors[1:])) > 3.7)


def _all_force_models(properties):
    return {
        "charge": {
            "model": "prescribed_exponential_linear",
            "revision": "prescribed_exponential_linear_collection_v1",
            "electron_rate_reference_number_s": 1.0,
            "electron_exponent_offset_field": "c",
            "electron_charge_slope_field": "alpha",
            "ion_rate_field": "Ai",
            "ion_charge_slope_field": "betaZ",
            "particle_properties": properties,
        },
        "drag": {
            "model": "prescribed_linear_friction",
            "revision": "prescribed_linear_friction_v1",
            "gas_velocity_field": "u",
            "friction_coefficient_field": "friction",
            "particle_properties": properties,
        },
        "noise": {
            "model": "prescribed_force_diffusion",
            "revision": "prescribed_force_diffusion_midpoint_3d_v1",
            "force_spectral_density_field": "D",
            "interval_tree_depth": 1,
            "adaptive_max_depth": 3,
            "particle_properties": properties,
        },
        "ion_drag": {
            "model": "prescribed_charge_polynomial",
            "revision": "prescribed_charge_polynomial_v1",
            "constant_force_field": "F0",
            "linear_charge_force_field": "F1",
            "quadratic_charge_force_field": "F2",
            "particle_properties": properties,
        },
        "lift": {
            "model": "prescribed_rotational_lift",
            "revision": "prescribed_rotational_lift_axisymmetric_xyz_v1",
            "gas_velocity_field": "u",
            "rotation_coefficient_field": "rotation",
            "particle_properties": properties,
        },
        "electric": {
            "model": "coulomb",
            "revision": "electric_coulomb_charge_cap_v1",
            "electric_field": "E",
            "maximum_abs_charge_number": 17.0,
        },
        "gravity_buoyancy": {
            "model": "standard",
            "revision": "gravity_buoyancy_standard_v1",
            "gas_density_field": "rho",
            "gravity_m_s2": [0.0, 0.0, -0.2],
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


def test_xyz_public_all_case_ap_force_families_charge_and_three_component_noise(tmp_path):
    # Manufactured coefficients exercise the selected A/P families, not native parity.
    properties = {
        "mass_kg": 2.0,
        "drag_diameter_m": 1.0,
        "electrostatic_radius_m": 1e-9,
        "displaced_volume_m3": 0.1,
    }
    models = _all_force_models(properties)
    angles = 2 * math.pi * (np.arange(16) + 0.5) / 16
    radial = np.column_stack((np.cos(angles), np.sin(angles), np.zeros(16)))
    tangent = np.column_stack((-np.sin(angles), np.cos(angles), np.zeros(16)))
    position = 1.9 * radial + np.array([0.0, 0.0, 0.25])
    velocity = 10 * radial + 0.3 * tangent + np.array([0.0, 0.0, -0.3])
    bundle = _inputs(
        position, velocity, np.ones(16), mass=2.0, diameter=1.0, radius=1e-9, volume=0.1
    )
    r, z = np.repeat([0.0, 2.0], 2), np.tile([-2.0, 2.0], 2)

    def scalar(value):
        return np.full((4, 1), value)

    values = {
        "c": scalar(-2.0),
        "alpha": scalar(0.2),
        "Ai": scalar(0.1),
        "betaZ": scalar(0.1),
        "friction": scalar(6.0),
        "D": scalar(0.2),
        "rho": scalar(1.0),
        "mu": scalar(1.0),
        "kg": scalar(1.0),
        "lambda": scalar(1.0),
        "T": (300 + 2 * z)[:, None],
        "gradT": np.column_stack((np.zeros(4), np.full(4, 2.0))),
        "u": np.column_stack((0.1 * r, np.full(4, -0.2))),
        "rotation": (0.3 * r)[:, None],
        "F0": np.column_stack((0.02 * r, np.full(4, 0.03))),
        "F1": np.column_stack((0.01 * r, np.full(4, 0.02))),
        "F2": np.column_stack((0.005 * r, np.full(4, 0.01))),
        "E": 1e18 * np.column_stack((r, z)),
        "gradE2": 2e36 * np.column_stack((r, z)),
    }
    bundle = _with_fields(bundle, models, values)
    settings = _settings(
        models,
        method="ou_langevin",
        end=0.02,
        step=0.001,
        observations=[0.0, 0.007, 0.02],
        wall={
            "law": "probabilistic_stick",
            "probability": 0.25,
            "otherwise": {"law": "isotropic_hemisphere"},
        },
    )
    case = create_case(bundle, settings, tmp_path / "input")
    check_case(case)
    summary = simulate(case, tmp_path / "result")
    assert summary.failure_event_count == 0
    result = open_result(tmp_path / "result")
    result.verify_contents()
    resolved = result.manifest["resolved"]["physics_models"]
    assert set(resolved) == set(models)
    assert all(resolved[name]["revision"] == model["revision"] for name, model in models.items())
    final = result.read_final()
    assert final.position_m.shape == final.velocity_m_s.shape == (16, 3)
    assert np.isfinite(final.position_m).all() and np.isfinite(final.velocity_m_s).all()
    assert np.isfinite(final.charge_number).all() and np.all(final.charge_number < 1.0)
    events = result.read_boundary_events()
    assert events.time_s.size > 0
    assert (
        events.position_m.shape[1]
        == events.velocity_pre_m_s.shape[1]
        == events.normal.shape[1]
        == 3
    )
    assert not any(result.manifest["failure_reason_counts"].values())
    assert [frame.time_s for frame in result.iter_frames()] == [0.0, 0.007, 0.02]


def test_xyz_public_prescribed_ou_has_full_joint_covariance_and_independent_components(tmp_path):
    count, duration, step = 4096, 0.15, 0.05
    gamma, theta = 3.0, 0.2 / (2 * 6.0 * 2.0)
    x0, v0, target = (
        np.array([0.5, 0.25, 0.1]),
        np.array([0.2, -0.3, 0.4]),
        np.array([0.0, 0.0, 0.2]),
    )
    properties = {
        "mass_kg": 2.0,
        "drag_diameter_m": 1.0,
        "electrostatic_radius_m": 1e-9,
        "displaced_volume_m3": 0.0,
    }
    models = {
        "charge": {"model": "fixed"},
        "drag": {
            "model": "prescribed_linear_friction",
            "revision": "prescribed_linear_friction_v1",
            "gas_velocity_field": "u",
            "friction_coefficient_field": "friction",
            "particle_properties": properties,
        },
        "noise": {
            "model": "prescribed_force_diffusion",
            "revision": "prescribed_force_diffusion_midpoint_3d_v1",
            "force_spectral_density_field": "D",
            "interval_tree_depth": 2,
            "adaptive_max_depth": 3,
            "particle_properties": properties,
        },
    }
    bundle = _inputs(
        np.tile(x0, (count, 1)),
        np.tile(v0, (count, 1)),
        np.zeros(count),
        mass=2.0,
        diameter=1.0,
        radius=1e-9,
    )
    values = {
        "u": np.tile([0.0, target[2]], (4, 1)),
        "friction": np.full((4, 1), 6.0),
        "D": np.full((4, 1), 0.2),
    }
    case = create_case(
        _with_fields(bundle, models, values),
        _settings(
            models,
            method="ou_langevin",
            end=duration,
            step=step,
            observations=[0.0, duration],
            wall={"law": "specular"},
        ),
        tmp_path / "input",
    )
    check_case(case)
    summary = simulate(case, tmp_path / "result")
    assert summary.failure_event_count == summary.boundary_event_count == 0
    result = open_result(tmp_path / "result")
    result.verify_contents()
    final = result.read_final()
    decay = math.exp(-gamma * duration)
    expected_mean = np.concatenate(
        (
            x0 + target * duration + (v0 - target) * (1 - decay) / gamma,
            target + (v0 - target) * decay,
        )
    )
    qvv = theta * (1 - decay**2)
    qxv = theta * (1 - decay) ** 2 / gamma
    qxx = 2 * theta / gamma * (duration - 2 * (1 - decay) / gamma + (1 - decay**2) / (2 * gamma))
    covariance = np.block([[qxx * np.eye(3), qxv * np.eye(3)], [qxv * np.eye(3), qvv * np.eye(3)]])
    sample = np.column_stack((final.position_m, final.velocity_m_s))
    # Gaussian means and unbiased Gaussian sample covariances have known SEs.
    # Seven preselected SEs cover all 6 means / 36 covariance entries together.
    mean_se = np.sqrt(np.diag(covariance) / count)
    covariance_se = np.sqrt(
        (covariance**2 + np.outer(np.diag(covariance), np.diag(covariance))) / (count - 1)
    )
    assert np.all(np.abs(sample.mean(axis=0) - expected_mean) <= 7 * mean_se + 1e-12)
    assert np.all(np.abs(np.cov(sample, rowvar=False) - covariance) <= 7 * covariance_se + 1e-14)
