"""Public consumers on explicit XYZ payloads with independent cylindrical measures."""

from __future__ import annotations

import csv
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import yaml

from chamber_particles import open_result, simulate
from chamber_particles.case_format import content_hash
from chamber_particles.output import (
    ReleaseEvents,
    ResultSource,
    ResultWriter,
    TrajectoryFrame,
    make_result_context,
)
from chamber_particles_tools.analysis import export_result, summarize_result
from chamber_particles_tools.analysis.spatial import cylindrical_coordinates
from chamber_particles_tools.inputs import create_case, init_example
from chamber_particles_tools.revolved_surface import revolve_surface
from chamber_particles_tools.visualization import render_result
from tests.verification.microcases import build_microcase
from tests.verification.test_output import _boundary_events, _checkpoint_state, _final_particles


def _result(
    path: Path,
    meaning: str = "physical_particle_count",
    *,
    partial_frames: bool = False,
    xyz: bool = True,
    capture_events: bool = True,
):
    definition = build_microcase("C08")
    nodes = definition.data.geometry.nodes_m.copy()
    nodes[:, 0] += 1
    data = replace(
        definition.data,
        coordinate_system="axisymmetric_rz",
        geometry=replace(
            definition.data.geometry,
            nodes_m=nodes,
            boundary=replace(
                definition.data.geometry.boundary,
                boundary_id=np.asarray([10, 20, 30, 40], dtype="<i4"),
            ),
        ),
        sources=(),
        fields=(),
        layouts=(),
    )
    identity = {
        "case": "independent-annulus-payload",
        "case_file_hash": "sha256:" + "0" * 64,
        "data_content_hash": content_hash(data),
    }
    context = make_result_context(
        data,
        case_file_hash=identity["case_file_hash"],
        data_content_hash=identity["data_content_hash"],
        motion_mode="axisymmetric_rz_xyz" if xyz else "axisymmetric_rz_meridional",
        sources=tuple(
            ResultSource(i, f"source{i}", f"table{i}", "table", 1, meaning) for i in range(3)
        ),
        boundaries=(),
    )
    final = replace(
        _final_particles(),
        position_m=np.asarray([[0.0, 1.25, 0.25], [-1.75, 0, 1], [1.25, 0, 1]]),
        velocity_m_s=np.asarray([[1.0, 2.0, 3.0], [0, 0, 0], [0, 0, 0]]),
        time_s=np.ones(3),
        lifecycle=np.asarray([1, 2, 2], dtype="u1"),
        failure_reason_code=np.zeros(3, dtype="<u2"),
        kinematics_valid=np.ones(3, dtype="u1"),
        model_weight=np.asarray([1.0, 2.0, 3.0]),
    )
    checkpoint = _checkpoint_state(macro_step_count=1)
    particles = replace(
        checkpoint.particles,
        position_m=final.position_m,
        velocity_m_s=final.velocity_m_s,
        exact_origin_position_m=final.position_m,
        exact_origin_velocity_m_s=final.velocity_m_s,
        lifecycle=final.lifecycle,
        failure_reason_code=final.failure_reason_code,
    )
    event = _boundary_events(
        [0.75, 0.5],
        [20, 30],
        [1, 1],
        [2, 2],
        [[2], [2]],
        position_m=[[-1.75, 0, 1], [1.25, 0, 1]],
        law_id=["stick", "stick"],
        outcome=["stuck", "stuck"],
    )
    event = replace(
        event,
        boundary_id=np.asarray([30, 30], dtype="<i4"),
        model_weight=np.asarray([2.0, 3.0]),
        normal=np.asarray([[0.0, 0.0, 1.0]] * 2),
        velocity_pre_m_s=np.zeros((2, 3)),
        velocity_post_m_s=np.zeros((2, 3)),
    )
    if not xyz:
        final = replace(
            final,
            position_m=np.column_stack(
                (np.hypot(final.position_m[:, 0], final.position_m[:, 1]), final.position_m[:, 2])
            ),
            velocity_m_s=final.velocity_m_s[:, [0, 2]].copy(),
        )
        particles = replace(
            particles,
            position_m=final.position_m,
            velocity_m_s=final.velocity_m_s,
            exact_origin_position_m=final.position_m,
            exact_origin_velocity_m_s=final.velocity_m_s,
        )
        event = replace(
            event,
            position_m=event.position_m[:, [0, 2]].copy(),
            position_post_m=event.position_post_m[:, [0, 2]].copy(),
            normal=event.normal[:, [0, 2]].copy(),
            velocity_pre_m_s=event.velocity_pre_m_s[:, [0, 2]].copy(),
            velocity_post_m_s=event.velocity_post_m_s[:, [0, 2]].copy(),
        )
    with ResultWriter(path, 3, identity) as writer:
        writer.initialize_context(context)
        writer.begin_epoch()
        writer.write_release_events(
            ReleaseEvents(np.zeros(3), final.particle_id, np.zeros(3, dtype="<u4"), final.source_id)
        )
        if capture_events:
            writer.write_boundary_events(event)
        positions = final.position_m.copy()
        positions[:, -1] = 0.25
        first = TrajectoryFrame(
            0.25,
            final.particle_id,
            positions,
            final.velocity_m_s,
            final.charge_number,
            np.ones(3, dtype="u1"),
        )
        if partial_frames:
            first = replace(
                first,
                particle_id=first.particle_id[:1],
                position_m=first.position_m[:1],
                velocity_m_s=first.velocity_m_s[:1],
                charge_number=first.charge_number[:1],
                lifecycle=first.lifecycle[:1],
            )
        writer.write_frame(first)
        writer.write_frame(
            TrajectoryFrame(
                1.0,
                final.particle_id,
                final.position_m,
                final.velocity_m_s,
                final.charge_number,
                final.lifecycle,
            )
        )
        writer.commit_epoch(replace(checkpoint, particles=particles))
        writer.finalize(final, {"time": {"start_s": 0.0, "end_s": 1.0}}, macro_step_count=1)
    return open_result(path)


def test_partial_saved_population_does_not_become_full_physical_density(tmp_path: Path):
    result = _result(tmp_path / "partial", partial_frames=True)
    report = summarize_result(result, radial_bin_edges_m=(1.0, 2.0))
    frame = report["spatial_distribution"]["active_occupancy"][0]
    assert frame["expected_active_particles"] == 3
    assert frame["active_cohort_coverage"] == "incomplete"
    assert frame["physical_particles_per_m3"] is None
    selected = summarize_result(result, particle_ids=(10,), radial_bin_edges_m=(1.0, 2.0))
    frame = selected["spatial_distribution"]["active_occupancy"][0]
    assert frame["expected_active_particles"] == 1 and frame["active_cohort_coverage"] == "complete"
    assert frame["physical_particles_per_m3"] is not None


@pytest.mark.parametrize("meaning", ["physical_particle_count", "model", "probability"])
def test_xyz_spatial_counts_actual_annulus_measures_and_weight_meaning(
    tmp_path: Path, meaning: str
):
    result = _result(tmp_path / "result", meaning)
    report = summarize_result(
        result,
        radial_bin_edges_m=(1.0, 1.5, 2.0),
        azimuth_bin_edges_rad=(0.0, np.pi, 2 * np.pi),
        axial_bin_edges_m=(0.0, 0.5, 1.0),
        surface_boundary_ids=(30,),
        flux_window_s=(0.0, 1.0),
    )
    spatial = report["spatial_distribution"]
    np.testing.assert_allclose(np.sum(spatial["volume_m3"]), 3 * np.pi, rtol=2e-15)
    assert sum(np.asarray(spatial["active_occupancy"][0]["particles"]).flat) == 3
    assert sum(np.asarray(spatial["active_occupancy"][1]["particles"]).flat) == 1
    capture = spatial["terminal_capture_surfaces"][0]
    np.testing.assert_allclose(
        capture["area_m2"], [[0.625 * np.pi] * 2, [0.875 * np.pi] * 2], rtol=2e-15
    )
    np.testing.assert_array_equal(capture["particles"], [[1, 0], [0, 1]])
    np.testing.assert_array_equal(capture["model_weight"], [[3, 0], [0, 2]])
    if meaning == "physical_particle_count":
        np.testing.assert_allclose(
            capture["physical_particles_per_m2"],
            np.asarray([[3, 0], [0, 2]]) / np.asarray(capture["area_m2"]),
        )
        np.testing.assert_array_equal(
            capture["physical_particle_flux_per_m2_s"], capture["physical_particles_per_m2"]
        )
    else:
        assert capture["physical_particles_per_m2"] is None
        assert capture["physical_particle_flux_per_m2_s"] is None
        assert spatial["active_occupancy"][0]["physical_particles_per_m3"] is None


def test_xyz_exports_have_named_columns_and_display_preserves_xyz(tmp_path: Path):
    result = _result(tmp_path / "result")
    exported = export_result(result, tmp_path / "csv")
    with (tmp_path / "csv/final.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert rows[0]["x_m"] == "0.0" and rows[0]["y_m"] == "1.25" and rows[0]["z_m"] == "0.25"
    assert rows[0]["velocity_z_m_s"] == "3.0"
    with (tmp_path / "csv/final_cylindrical.csv").open(newline="") as stream:
        derived = list(csv.DictReader(stream))
    assert float(derived[0]["r_m"]) == 1.25
    assert float(derived[0]["theta_rad"]) == np.pi / 2
    assert float(derived[0]["velocity_theta_m_s"]) == -1
    assert exported["state_basis"] == "cartesian_xyz"
    view = render_result(result, tmp_path / "view", focus_particle_id=10, surface_angular_sectors=8)
    assert view["population"]["binned_positions"] == 3
    assert view["projection_basis"] == "cylindrical_rz"
    html = Path(view["index_html"]).read_text(encoding="utf-8")
    assert "Interactive XYZ particle" in html and '"particles":[[0.0,1.25,0.25]' in html
    mesh = json.loads(Path(view["surface_mesh_json"]).read_text(encoding="utf-8"))
    assert len(mesh["triangles"]) == len(result.read_context().geometry.boundary.line2) * 8 * 2
    assert len(set(mesh["boundary_id"])) == 4


def test_xyz_final_view_explains_escaped_rows_without_inventing_points(tmp_path: Path):
    base = init_example("rz-xyz-charged", tmp_path / "input")
    settings = yaml.safe_load(base.case_path.read_text(encoding="utf-8"))
    for boundary in settings["boundaries"]:
        boundary["law"] = "escape"
    case = create_case(base.data, settings, tmp_path / "escape")
    summary = simulate(case, tmp_path / "result")
    assert summary.boundary_event_count == 1 and summary.failure_event_count == 0
    view = render_result(tmp_path / "result", tmp_path / "view")
    index_path = view["index_html"]
    assert isinstance(index_path, str)
    html = Path(index_path).read_text(encoding="utf-8")
    payload = json.loads(html.split('id="data">', 1)[1].split("</script>", 1)[0])
    assert payload["selected_particles"] == 1
    assert payload["eligible_particles"] == payload["displayed_particles"] == 0
    assert payload["particles"] == []
    assert payload["selected_lifecycle_counts"]["escaped"] == 1
    assert payload["selected_lifecycle_counts"]["failed"] == 0
    assert payload["invalid_spatial_state_particles"] == 0
    assert "Eligible final states are active, numerically stuck or held" in html
    assert 'href="boundary_events.svg"' in html and 'href="trajectory.svg"' in html
    events_path = view["boundary_events_svg"]
    assert isinstance(events_path, str) and Path(events_path).is_file()


def test_cylindrical_axis_is_undefined_and_revolved_mesh_is_oriented_closed(tmp_path: Path):
    values, defined = cylindrical_coordinates(
        np.asarray([[0.0, 0.0, 2.0], [3.0, 4.0, 2.0]]),
        np.asarray([[1.0, 2.0, 3.0], [5.0, 0.0, -1.0]]),
    )
    np.testing.assert_array_equal(defined, [False, True])
    assert np.isnan(values[0, [1, 3, 4]]).all()
    np.testing.assert_allclose(values[1, [0, 3, 4, 5]], [5, 3, -4, -1])
    result = _result(tmp_path / "result")
    mesh = revolve_surface(result.read_context(), 8, 1000)
    points = np.asarray(mesh["vertices_m"])
    faces = np.asarray(mesh["triangles"])
    cross = np.cross(
        points[faces[:, 1]] - points[faces[:, 0]], points[faces[:, 2]] - points[faces[:, 0]]
    )
    assert np.all(np.linalg.norm(cross, axis=1) > 0)
    np.testing.assert_allclose(
        mesh["max_chord_deviation_m"], 2 * (1 - np.cos(np.pi / 8)), rtol=2e-15
    )
    with pytest.raises(ValueError, match="max_surface_triangles"):
        revolve_surface(result.read_context(), 8, 1)


def test_saved_rz_revolution_is_explicit_display_and_mesh_export_is_result_only(tmp_path: Path):
    result = _result(tmp_path / "rz", xyz=False)
    angles = (0.0, np.pi / 2)
    view = render_result(
        result,
        tmp_path / "view",
        focus_particle_id=30,
        revolution_angles_rad=angles,
        surface_angular_sectors=8,
    )
    encoded = (
        Path(view["index_html"])
        .read_text(encoding="utf-8")
        .split('id="data">', 1)[1]
        .split("</script>", 1)[0]
    )
    payload = json.loads(encoded)
    assert payload["display_kind"] == "saved_rz_static_angle_revolution"
    assert payload["selected_particles"] == 3 and payload["selected_model_weight"] == 6
    assert payload["angular_copies"] == 2 and len(payload["particles"]) == 6
    assert payload["parent_model_weights"] == [1, 2, 3]
    assert payload["particle_ids"] == [10, 20, 30, 10, 20, 30]
    np.testing.assert_allclose(payload["particles"][2], [1.25, 0, 1])
    np.testing.assert_allclose(payload["particles"][5], [0, 1.25, 1], atol=1e-15)
    assert len(payload["tracks"]) == 2
    np.testing.assert_allclose(payload["tracks"][1][0][1:4], [0, 1.25, 0.25], atol=1e-15)
    assert result.state_dimension == 2
    exported = export_result(result, tmp_path / "export", surface_angular_sectors=8)
    assert "surface_mesh.json" in exported["files"]
    assert exported["state_basis"] == "cylindrical_rz"
    for invalid in ((), (0, 2 * np.pi), (np.nan,)):
        with pytest.raises(ValueError, match="revolution angles"):
            render_result(result, tmp_path / "invalid", revolution_angles_rad=invalid)
    xyz = _result(tmp_path / "xyz")
    with pytest.raises(ValueError, match="meridional RZ"):
        render_result(xyz, tmp_path / "invalid_xyz", revolution_angles_rad=angles)


def test_axis_fan_surface_has_shared_seam_positive_orientation_and_analytic_volume(tmp_path: Path):
    context = _result(tmp_path / "xyz").read_context()
    nodes = context.geometry.nodes_m.copy()
    nodes[:, 0] -= 1
    boundary = context.geometry.boundary
    # Axis facets generate no triangles; retaining their input row also checks omission.
    context = replace(context, geometry=replace(context.geometry, nodes_m=nodes))
    mesh = revolve_surface(context, 8, 1000)
    points = np.asarray(mesh["vertices_m"])
    faces = np.asarray(mesh["triangles"])
    assert len(points) == 18 and len(faces) == 32
    edges = np.sort(np.concatenate((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]])), axis=1)
    _, incidence = np.unique(edges, axis=0, return_counts=True)
    assert np.all(incidence == 2)
    volume = (
        np.einsum(
            "ij,ij->i", points[faces[:, 0]], np.cross(points[faces[:, 1]], points[faces[:, 2]])
        ).sum()
        / 6
    )
    np.testing.assert_allclose(volume, 4 * np.sin(np.pi / 4), rtol=2e-15)
    axis_facets = np.flatnonzero(np.all(nodes[boundary.line2, 0] == 0, axis=1))
    assert not set(axis_facets).intersection(mesh["facet_id"])
    assert len(mesh["facet_id"]) == len(mesh["boundary_id"]) == len(faces)


def test_capture_flux_window_uses_event_time_and_requires_ledger_coverage(tmp_path: Path):
    result = _result(tmp_path / "complete")
    summary = summarize_result(
        result, radial_bin_edges_m=(1, 2), surface_boundary_ids=(30,), flux_window_s=(0.5, 0.75)
    )
    assert json.loads(json.dumps(summary, allow_nan=False)) == summary
    capture = summary["spatial_distribution"]["terminal_capture_surfaces"][0]
    # Capture at t=.5 enters; .75 is excluded, though every final.time_s is 1.
    assert np.sum(capture["particles"]) == 1
    assert np.sum(capture["model_weight"]) == 3
    assert capture["capture_coverage"] == capture["window_coverage"] == "complete"
    np.testing.assert_allclose(capture["physical_particle_flux_per_m2_s"], [[4 / np.pi]])
    with pytest.raises(ValueError, match="completed run"):
        summarize_result(result, surface_boundary_ids=(30,), flux_window_s=(-1, 1))
    missing = _result(tmp_path / "missing", capture_events=False)
    summary = summarize_result(missing, surface_boundary_ids=(30,), radial_bin_edges_m=(1, 2))
    capture = summary["spatial_distribution"]["terminal_capture_surfaces"][0]
    assert capture["capture_coverage"] == "incomplete"
    assert capture["physical_particles_per_m2"] is None
