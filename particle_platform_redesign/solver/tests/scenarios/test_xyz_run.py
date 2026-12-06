"""Public RZ-input / XYZ-motion paths with independent geometric references."""

from __future__ import annotations

import hashlib
import json
import math
import os
from dataclasses import fields, replace
from pathlib import Path

import numpy as np
import pytest
import yaml

import chamber_particles.engine as engine_module
import chamber_particles.output as output_module
from chamber_particles import CaseError, SimulationError, check_case, open_result, simulate
from chamber_particles.case_format import (
    BoundaryData,
    DataBundle,
    GeometryData,
    RealizedSurfaceSource,
    RealizedTableSource,
)
from chamber_particles_tools.inputs import create_case, init_example
from tests.scenarios.test_process_run import _assert_science_identity


def _case(path: Path, position: np.ndarray, velocity: np.ndarray):
    nodes = np.asarray([[0.0, -1.0], [1.0, -1.0], [1.0, 1.0], [0.0, 1.0]])
    boundary = BoundaryData(
        np.asarray([[0, 1], [1, 2], [2, 3]], dtype=np.int64),
        np.asarray([1, 2, 3], dtype=np.int32),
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
        quad4=np.asarray([[0, 1, 2, 3]], dtype=np.int64),
        quad4_domain_id=np.asarray([1], dtype=np.int32),
    )
    source = RealizedTableSource(
        "particles",
        np.asarray([101], dtype=np.int64),
        np.zeros(1),
        position.reshape(1, 3),
        velocity.reshape(1, 3),
        np.zeros(1),
        np.full(1, 1e-15),
        np.full(1, 1e-6),
        np.zeros(1),
        np.full(1, 0.5e-6),
        np.full(1, math.pi * 1e-18 / 6),
        np.ones(1),
        np.zeros(1, dtype=np.int32),
        state_basis="cartesian_xyz",
    )
    settings = {
        "format_version": 3,
        "case": {"name": "xyz_cylinder"},
        "motion": {"mode": "axisymmetric_rz_xyz"},
        "time": {"start_s": 0.0, "end_s": 0.8, "dt_s": 0.6},
        "solver": {
            "integrator": "rk4_fixed",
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
        "resources": {"memory_limit_mb": 128},
        "physics": {"charge": {"model": "fixed"}},
        "sources": [{"name": "release", "type": "table", "table": "particles"}],
        "boundaries": [
            {
                "boundary_group": "wall",
                "priority": 10,
                "law": "specular",
                "contact_geometry": "particle_center",
            }
        ],
        "output": {
            "trajectories": {
                "selection": "all",
                "schedule": {"explicit_times_s": [0.0, 0.2, 0.6, 0.8]},
            }
        },
    }
    provenance = json.dumps(
        {
            "producer": "xyz_analytic_verification",
            "producer_version": "1",
            "source_sha256": "sha256:" + hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "field_semantics_revision": "analytic_cylinder_v1",
            "producer_metadata": {},
        }
    )
    return create_case(
        DataBundle("axisymmetric_rz", provenance, geometry, sources=(source,)), settings, path
    )


@pytest.mark.parametrize("angle", [0.0, 0.7])
@pytest.mark.parametrize("workers", [1, 2])
def test_xyz_public_cylinder_hit_reflection_and_remaining_time(
    tmp_path: Path, angle: float, workers: int
) -> None:
    rotation = np.asarray(
        [
            [math.cos(angle), -math.sin(angle), 0.0],
            [math.sin(angle), math.cos(angle), 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    x0 = rotation @ np.asarray([0.3, 0.0, 0.1])
    v0 = rotation @ np.asarray([0.0, 2.0, 0.3])
    case = _case(tmp_path / "case", x0, v0)
    check_case(case, workers=workers)
    summary = simulate(case, tmp_path / "result", workers=workers)
    assert summary.failure_event_count == 0
    result = open_result(tmp_path / "result")
    result.verify_contents()
    event = result.read_boundary_events()
    hit_time = math.sqrt(1.0 - 0.3**2) / 2.0
    hit = x0 + v0 * hit_time
    normal = np.asarray([hit[0], hit[1], 0.0])
    post = v0 - 2.0 * np.dot(v0, normal) * normal
    assert event.time_s.size == 1
    assert abs(event.time_s[0] - hit_time) <= event.time_budget_s[0]
    final = result.read_final()
    np.testing.assert_allclose(
        final.position_m[0], hit + post * (0.8 - hit_time), rtol=0.0, atol=1e-9
    )
    np.testing.assert_allclose(final.velocity_m_s[0], post, rtol=0.0, atol=1e-9)
    assert result.read_context().state_basis == "cartesian_xyz"
    assert result.read_context().coordinate_system == "axisymmetric_rz"
    for frame in result.iter_frames():
        angular_momentum = (
            frame.position_m[:, 0] * frame.velocity_m_s[:, 1]
            - frame.position_m[:, 1] * frame.velocity_m_s[:, 0]
        )
        np.testing.assert_allclose(angular_momentum, 0.6, rtol=0.0, atol=1e-9)


def test_xyz_public_axis_passage_keeps_cartesian_velocity(tmp_path: Path) -> None:
    x0 = np.asarray([0.4, 0.0, 0.1])
    v0 = np.asarray([-1.0, 0.0, 0.3])
    case = _case(tmp_path / "case", x0, v0)
    summary = simulate(case, tmp_path / "result")
    assert summary.failure_event_count == 0
    result = open_result(tmp_path / "result")
    assert result.read_boundary_events().time_s.size == 0
    np.testing.assert_allclose(result.read_final().position_m[0], x0 + 0.8 * v0, atol=1e-14)
    np.testing.assert_array_equal(result.read_final().velocity_m_s[0], v0)


def test_xyz_point_profile_rejects_source_contact_radius_during_public_creation(
    tmp_path: Path,
) -> None:
    case = _case(tmp_path / "source", np.asarray([0.3, 0.0, 0.1]), np.asarray([0.0, 2.0, 0.3]))
    source = replace(case.data.sources[0], contact_radius_m=np.asarray([0.01]))
    settings = yaml.safe_load(case.case_path.read_text(encoding="utf-8"))
    destination = tmp_path / "invalid"
    with pytest.raises(CaseError, match="requires source contact_radius_m=0"):
        create_case(replace(case.data, sources=(source,)), settings, destination)
    assert not destination.exists()


@pytest.mark.parametrize("outward", [False, True])
def test_xyz_rotated_surface_release_commits_response_and_departure(
    tmp_path: Path, outward: bool
) -> None:
    base = _case(tmp_path / "source", np.asarray([0.3, 0.0, 0.1]), np.asarray([0.0, 2.0, 0.3]))
    parent = base.data.sources[0]
    theta = 0.7
    x0 = np.asarray([math.cos(theta), math.sin(theta), 0.0])
    inward = np.asarray([-2.0 * math.cos(theta), -2.0 * math.sin(theta), 0.3])
    velocity = -inward if outward else inward
    columns = {
        item.name: getattr(parent, item.name)
        for item in fields(parent)
        if item.name != "position_m"
    }
    columns["velocity_m_s"] = velocity[None, :]
    source = RealizedSurfaceSource(
        **columns,
        facet_id=np.asarray([1], dtype=np.int64),
        facet_parameter=np.asarray([0.5]),
        azimuth_rad=np.asarray([theta]),
    )
    settings = yaml.safe_load(base.case_path.read_text(encoding="utf-8"))
    settings["sources"][0]["type"] = "surface"
    case = create_case(replace(base.data, sources=(source,)), settings, tmp_path / "case")
    summary = simulate(case, tmp_path / "result")
    assert summary.failure_event_count == 0
    result = open_result(tmp_path / "result")
    events = result.read_boundary_events()
    assert events.time_s.size == int(outward)
    expected_velocity = velocity.copy()
    if outward:
        assert events.time_s[0] == 0.0
        expected_velocity[:2] *= -1.0
        np.testing.assert_allclose(events.normal[0], x0, rtol=0.0, atol=1e-14)
    np.testing.assert_allclose(
        result.read_final().position_m[0], x0 + 0.8 * expected_velocity, atol=1e-13
    )
    np.testing.assert_allclose(result.read_final().velocity_m_s[0], expected_velocity, atol=1e-14)


@pytest.mark.parametrize("brownian", [False, True])
def test_xyz_checkpoint_resume_preserves_science_across_worker_counts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, brownian: bool
) -> None:
    monkeypatch.setattr(engine_module, "_DURABLE_COMMIT_MINIMUM_WORK", 1)
    monkeypatch.setattr(engine_module, "_DURABLE_COMMIT_WORK_PER_PARTICLE", 0)
    case = (
        init_example("rz-xyz-brownian", tmp_path / "case")
        if brownian
        else _case(tmp_path / "case", np.asarray([0.3, 0.0, 0.1]), np.asarray([0.0, 2.0, 0.3]))
    )
    reference_path, interrupted_path = tmp_path / "reference", tmp_path / "interrupted"
    simulate(case, reference_path, workers=1)
    original_replace = os.replace

    def replace_then_interrupt(
        source: str | os.PathLike[str], destination: str | os.PathLike[str]
    ) -> None:
        original_replace(source, destination)
        if Path(destination).name == "LATEST":
            raise OSError("injected interruption after XYZ macro commit")

    with monkeypatch.context() as patch:
        patch.setattr(output_module.os, "replace", replace_then_interrupt)
        with pytest.raises(SimulationError):
            simulate(case, interrupted_path, workers=2)
    recovered = open_result(interrupted_path, recovery=True)
    assert recovered.read_lifecycle_series().time_s.size == 1
    simulate(case, interrupted_path, workers=1)
    actual = open_result(interrupted_path)
    actual.verify_contents()
    _assert_science_identity(open_result(reference_path), actual)
