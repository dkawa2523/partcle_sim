"""Independent volume/area measures and row-correlation checks for source producers."""

from __future__ import annotations

import csv
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import yaml

from chamber_particles.case_format import (
    BoundaryData,
    FieldData,
    GeometryData,
    P1TriLayout,
    read,
    write,
)
from chamber_particles_tools.source_builder import (
    expand_from_configuration,
    generate_from_configuration,
)
from tests.verification.test_case_format import _bundle


def _input(
    path: Path, *, density_field: bool = False, frustum: bool = False, parents: bool = False
):
    bundle = _bundle()
    nodes = bundle.geometry.nodes_m.copy()
    nodes[:, 0] += 1
    geometry = replace(bundle.geometry, nodes_m=nodes)
    if frustum:
        nodes = np.asarray([[1.0, 0.0], [2.0, 0.0], [2.0, 1.0]])
        geometry = GeometryData(
            nodes,
            BoundaryData(
                np.asarray([[0, 1], [1, 2], [2, 0]], dtype="<i8"),
                np.asarray([10, 11, 12], dtype="<i4"),
                np.zeros(3, dtype="<i4"),
                np.zeros(3, dtype="<i4"),
                np.ones(3, dtype="u1"),
                np.zeros(3, dtype="<i8"),
                np.ones(3, dtype="i1"),
            ),
            ("wall",),
            tri3=np.asarray([[0, 1, 2]], dtype="<i8"),
            tri3_domain_id=np.zeros(1, dtype="<i4"),
        )
    layouts = (P1TriLayout("tri", nodes, geometry.tri3, np.ones(len(geometry.tri3), dtype="u1")),)
    fields = (
        (
            FieldData(
                "particle_density",
                "tri",
                "node",
                ("value",),
                "scalar",
                nodes[:, 0, None].copy(),
                "1/m^2" if frustum else "1/m^3",
            ),
        )
        if density_field
        else ()
    )
    sources = ()
    if parents:
        source = bundle.sources[0]
        position = source.position_m.copy()
        position[:, 0] += 1
        sources = (replace(source, position_m=position, state_basis="cylindrical_rz"),)
    data = replace(
        bundle,
        coordinate_system="axisymmetric_rz",
        geometry=geometry,
        layouts=layouts,
        fields=fields,
        sources=sources,
    )
    write(path, data)
    return data


def _config():
    return {
        "format_version": 1,
        "input_bundle": "input.h5",
        "table": "generated",
        "particle_count": 30000,
        "particle_id_start": 100,
        "seed": 123,
        "measure": "volume_population",
        "density": {"kind": "uniform", "value": 2.0, "unit": "1/m^3"},
        "angular": {
            "kind": "uniform",
            "start_rad": 0.0,
            "end_rad": 2 * np.pi,
            "population": "sector",
        },
        "velocity": {"basis": "cylindrical_r_theta_z", "value_m_s": [3.0, 2.0, 0.0]},
        "properties": {
            "charge_number": 3.0,
            "mass_kg": 2e-18,
            "drag_diameter_m": 1e-7,
            "contact_radius_m": 0.0,
            "electrostatic_radius_m": 5e-8,
            "displaced_volume_m3": 1e-22,
            "material_id": 0,
        },
        "release": {"time_s": 0.0},
        "weight_meaning": "physical_particle_count",
    }


def _configuration(path: Path, config: dict):
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    return path


@pytest.mark.parametrize("p1", [False, True])
def test_annulus_volume_density_and_positive_p1_moments(tmp_path: Path, p1: bool):
    _input(tmp_path / "input.h5", density_field=p1)
    config = _config()
    if p1:
        config["density"] = {"kind": "p1_field", "field": "particle_density"}
    path = _configuration(tmp_path / "generate.yaml", config)
    report = generate_from_configuration(path, tmp_path / "generated")
    source = read(tmp_path / "generated/bundle.h5").sources[0]
    radius = np.hypot(source.position_m[:, 0], source.position_m[:, 1])
    expected = 14 * np.pi / 3 if p1 else 6 * np.pi
    np.testing.assert_allclose(report["integrated_population"], expected, rtol=2e-15)
    np.testing.assert_allclose(source.model_weight.sum(), expected, rtol=3e-15)
    if p1:
        variance = 93 / 35 - (45 / 28) ** 2
        assert abs(radius.mean() - 45 / 28) < 5 * np.sqrt(variance / radius.size)
    else:
        assert abs(np.mean(radius**2) - 2.5) < 5 * np.sqrt(0.75 / radius.size)
    assert abs(source.position_m[:, 2].mean() - 0.5) < 5 / np.sqrt(12 * radius.size)
    assert (
        source.state_basis == "cartesian_xyz" and source.weight_meaning == "physical_particle_count"
    )
    theta = np.arctan2(source.position_m[:, 1], source.position_m[:, 0])
    np.testing.assert_allclose(
        -np.sin(theta) * source.velocity_m_s[:, 0] + np.cos(theta) * source.velocity_m_s[:, 1],
        2.0,
        rtol=2e-15,
    )
    second = generate_from_configuration(path, tmp_path / "same_seed")
    assert second["content_hash"] == report["content_hash"]


@pytest.mark.parametrize("rate", [False, True])
def test_frustum_surface_measure_parameter_law_and_emission_clock(tmp_path: Path, rate: bool):
    _input(tmp_path / "input.h5", frustum=True)
    config = _config()
    config.update(
        measure="surface_emission_rate" if rate else "surface_population", surface_boundary_ids=[12]
    )
    config["density"] = {"kind": "uniform", "value": 3.0, "unit": "1/(m^2*s)" if rate else "1/m^2"}
    config["release"] = {"start_s": 0.2, "end_s": 0.7} if rate else {"time_s": 0.0}
    report = generate_from_configuration(
        _configuration(tmp_path / "source.yaml", config), tmp_path / "source"
    )
    source = read(tmp_path / "source/bundle.h5").sources[0]
    expected = 9 * np.pi * np.sqrt(2) * (0.5 if rate else 1)
    np.testing.assert_allclose(report["integrated_population"], expected, rtol=3e-15)
    # r(lambda)=2-lambda, so density proportional to 2-lambda has E[lambda]=4/9.
    assert abs(source.facet_parameter.mean() - 4 / 9) < 5 / np.sqrt(12 * source.particle_id.size)
    assert np.all(source.facet_id == 2) and np.all(
        (source.facet_parameter > 0) & (source.facet_parameter < 1)
    )
    if rate:
        assert np.all((source.release_time_s >= 0.2) & (source.release_time_s < 0.7))
        assert abs(source.release_time_s.mean() - 0.45) < 2.5 / np.sqrt(
            12 * source.particle_id.size
        )


def test_sector_restriction_and_full_population_redistribution_are_distinct(tmp_path: Path):
    _input(tmp_path / "input.h5")
    config = _config()
    config["angular"]["end_rad"] = float(np.pi)
    first = generate_from_configuration(
        _configuration(tmp_path / "sector.yaml", config), tmp_path / "sector"
    )
    config["angular"]["population"] = "redistribute_full_circle"
    second = generate_from_configuration(
        _configuration(tmp_path / "full.yaml", config), tmp_path / "full"
    )
    np.testing.assert_allclose(
        second["integrated_population"], 2 * first["integrated_population"], rtol=1e-15
    )
    for name in ("sector", "full"):
        source = read(tmp_path / name / "bundle.h5").sources[0]
        assert np.all(source.position_m[:, 1] >= 0)


def test_nonuniform_surface_density_has_its_own_measure_and_parameter_moment(tmp_path: Path):
    _input(tmp_path / "input.h5", density_field=True, frustum=True)
    config = _config()
    config.update(
        measure="surface_population",
        surface_boundary_ids=[12],
        density={"kind": "p1_field", "field": "particle_density"},
    )
    report = generate_from_configuration(
        _configuration(tmp_path / "surface.yaml", config), tmp_path / "surface"
    )
    source = read(tmp_path / "surface/bundle.h5").sources[0]
    np.testing.assert_allclose(
        report["integrated_population"], 14 * np.pi * np.sqrt(2) / 3, rtol=3e-15
    )
    variance = 8 / 35 - (11 / 28) ** 2
    assert abs(source.facet_parameter.mean() - 11 / 28) < 5 * np.sqrt(
        variance / source.particle_id.size
    )


def test_xyz_row_rotation_preserves_angular_momentum_and_sets_new_epoch(tmp_path: Path):
    _input(tmp_path / "input.h5")
    config = _config()
    config["particle_count"] = 8
    generate_from_configuration(
        _configuration(tmp_path / "generate.yaml", config), tmp_path / "generated"
    )
    parent = read(tmp_path / "generated/bundle.h5").sources[0]
    expansion = {
        "format_version": 1,
        "input_bundle": "generated/bundle.h5",
        "source_table": "generated",
        "table": "rotated",
        "copies": 3,
        "particle_id_start": 0,
        "seed": 12,
        "angular": {"kind": "uniform", "start_rad": -float(np.pi), "end_rad": float(np.pi)},
        "angular_operation": "rotate_xyz_rows",
        "release": {"mode": "new_epoch", "time_s": 2.0},
    }
    expand_from_configuration(
        _configuration(tmp_path / "rotate.yaml", expansion), tmp_path / "rotated"
    )
    child = read(tmp_path / "rotated/bundle.h5").sources[0]
    parent_lz = (
        parent.position_m[:, 0] * parent.velocity_m_s[:, 1]
        - parent.position_m[:, 1] * parent.velocity_m_s[:, 0]
    )
    child_lz = (
        child.position_m[:, 0] * child.velocity_m_s[:, 1]
        - child.position_m[:, 1] * child.velocity_m_s[:, 0]
    )
    np.testing.assert_allclose(child_lz, np.repeat(parent_lz, 3), rtol=2e-15)
    np.testing.assert_allclose(
        child.model_weight.reshape((-1, 3)).sum(axis=1), parent.model_weight, rtol=2e-15
    )
    np.testing.assert_array_equal(child.release_time_s, np.full(24, 2.0))


def test_row_expansion_conserves_parent_weight_correlations_and_explicit_velocity(tmp_path: Path):
    data = _input(tmp_path / "input.h5", parents=True)
    config = {
        "format_version": 1,
        "input_bundle": "input.h5",
        "source_table": "particles",
        "table": "expanded",
        "copies": 4,
        "particle_id_start": 100,
        "seed": 123,
        "angular": {"kind": "uniform", "start_rad": 0.0, "end_rad": 2 * np.pi},
        "angular_operation": "place_rz_rows",
        "azimuthal_velocity_m_s": 2.0,
        "release": {"mode": "preserve"},
    }
    report = expand_from_configuration(
        _configuration(tmp_path / "expand.yaml", config), tmp_path / "expanded"
    )
    source = read(tmp_path / "expanded/bundle.h5").sources[0]
    np.testing.assert_allclose(
        source.model_weight.reshape((2, 4)).sum(axis=1), data.sources[0].model_weight, rtol=2e-15
    )
    np.testing.assert_array_equal(source.charge_number, np.repeat(data.sources[0].charge_number, 4))
    np.testing.assert_array_equal(source.mass_kg, np.repeat(data.sources[0].mass_kg, 4))
    np.testing.assert_array_equal(
        source.release_time_s, np.repeat(data.sources[0].release_time_s, 4)
    )
    with (tmp_path / "expanded/correspondence.csv").open(newline="") as stream:
        correspondence = list(csv.DictReader(stream))
    assert [int(row["parent_particle_id"]) for row in correspondence] == [7] * 4 + [9] * 4
    assert report["parent_weight_sum"] == report["child_weight_sum"]
    config.pop("azimuthal_velocity_m_s")
    with pytest.raises(ValueError, match="azimuthal_velocity"):
        expand_from_configuration(
            _configuration(tmp_path / "invalid.yaml", config), tmp_path / "invalid"
        )
    assert not (tmp_path / "invalid").exists()


def test_invalid_density_and_unknown_generation_settings_leave_no_published_output(tmp_path: Path):
    _input(tmp_path / "input.h5")
    config = _config()
    config["density"]["value"] = -1.0
    with pytest.raises(ValueError, match="density"):
        generate_from_configuration(_configuration(tmp_path / "bad.yaml", config), tmp_path / "bad")
    assert not (tmp_path / "bad").exists()
    config["density"]["value"] = 2.0
    config["inferred_azimuth"] = True
    with pytest.raises(ValueError, match="unknown"):
        generate_from_configuration(
            _configuration(tmp_path / "bad2.yaml", config), tmp_path / "bad2"
        )
