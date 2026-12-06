"""Case-bound installed XYZ source-generation/expansion workflow.

Copy outside the checkout and run with the clean wheel's interpreter.
The input is an independently specified analytic annulus, not a checkout fixture.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
from dataclasses import fields
from pathlib import Path

import numpy as np
import yaml

import chamber_particles
from chamber_particles import check_case, open_result, simulate
from chamber_particles.case_format import BoundaryData, DataBundle, GeometryData, read, write
from chamber_particles_tools.analysis import export_result, summarize_result
from chamber_particles_tools.inputs import create_from_configuration
from chamber_particles_tools.visualization import render_result


def _yaml(path: Path, value: object) -> None:
    path.write_text(yaml.safe_dump(value, sort_keys=False), encoding="utf-8")


def _command(*arguments: str) -> dict[str, object]:
    command = [sys.executable, "-m", "chamber_particles", *arguments, "--json"]
    process = subprocess.run(command, capture_output=True, check=True, text=True, encoding="utf-8")
    return {"argv": command, "result": json.loads(process.stdout)}


def _background(root: Path) -> None:
    boundary = BoundaryData(
        np.asarray([[0, 1], [1, 2], [2, 3], [3, 0]], dtype="<i8"),
        np.asarray([10, 20, 30, 40], dtype="<i4"),
        np.arange(4, dtype="<i4"),
        np.zeros(4, dtype="<i4"),
        np.full(4, 2, dtype="u1"),
        np.zeros(4, dtype="<i8"),
        np.ones(4, dtype="i1"),
    )
    geometry = GeometryData(
        np.asarray([[1.0, 0.0], [2.0, 0.0], [2.0, 1.0], [1.0, 1.0]]),
        boundary,
        ("bottom", "outer", "top", "inner"),
        quad4=np.asarray([[0, 1, 2, 3]], dtype="<i8"),
        quad4_domain_id=np.ones(1, dtype="<i4"),
    )
    provenance = json.dumps(
        {
            "producer": "installed_xyz_annulus_workflow",
            "producer_version": "1",
            "source_sha256": "sha256:" + hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "field_semantics_revision": "no_background_force_v1",
            "producer_metadata": {"scope": "analytic annulus; computational verification input"},
        }
    )
    write(root / "background.h5", DataBundle("axisymmetric_rz", provenance, geometry))


def _settings(table: str) -> dict[str, object]:
    return {
        "format_version": 3,
        "case": {"name": table},
        "motion": {"mode": "axisymmetric_rz_xyz"},
        "time": {"start_s": 0.0, "end_s": 1.2, "dt_s": 0.4},
        "solver": {
            "integrator": "rk4_fixed",
            "backend": "cpu",
            "seed": 123,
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
        "sources": [{"name": "release", "type": "table", "table": table}],
        "boundaries": [
            {
                "boundary_group": group,
                "priority": index,
                "law": "stick" if group == "outer" else "escape",
                "contact_geometry": "particle_center",
            }
            for index, group in enumerate(("bottom", "outer", "top", "inner"), 1)
        ],
        "output": {
            "trajectories": {
                "selection": "all",
                "schedule": {"explicit_times_s": [0.0, 0.2, 0.4, 0.8, 1.2]},
            }
        },
    }


def _recipe(root: Path, table: str, directory: str) -> Path:
    path = root / f"{table}_recipe.yaml"
    _yaml(
        path,
        {
            "format_version": 2,
            "input_bundle": f"{directory}/bundle.h5",
            "sources": [{"existing_table": table}],
            "settings": _settings(table),
        },
    )
    return path


def _analytic_capture(result_path: Path, bundle_path: Path) -> dict[str, object]:
    source = read(bundle_path).sources[0]
    result = open_result(result_path)
    result.verify_contents()
    event = result.read_boundary_events()
    assert result.read_failure_events().time_s.size == 0
    assert event.particle_id.size == source.particle_id.size
    assert np.all(event.boundary_id == 20) and np.all(event.outcome == "stuck")
    order = np.searchsorted(source.particle_id, event.particle_id)
    x, v = source.position_m[order], source.velocity_m_s[order]
    r2 = np.sum(x[:, :2] ** 2, axis=1)
    radial_dot = np.sum(x[:, :2] * v[:, :2], axis=1)
    transverse_speed2 = np.sum(v[:, :2] ** 2, axis=1)
    exact = (4 - r2) / (np.sqrt(radial_dot**2 + transverse_speed2 * (4 - r2)) + radial_dot)
    error = np.abs(event.time_s - exact)
    assert np.all(error <= event.time_budget_s)
    expected_position = x + exact[:, None] * v
    assert np.all(
        np.linalg.norm(event.position_m - expected_position, axis=1) <= event.position_budget_m
    )
    assert np.all(result.read_final().lifecycle == 2)
    return {
        "particles": int(source.particle_id.size),
        "events": int(event.time_s.size),
        "maximum_hit_time_error_s": float(error.max()),
        "maximum_position_error_m": float(
            np.linalg.norm(event.position_m - expected_position, axis=1).max()
        ),
        "physical_weight": math.fsum(source.model_weight.tolist()),
    }


def _same_records(first_path: Path, second_path: Path) -> None:
    first, second = open_result(first_path), open_result(second_path)

    def compare(left, right):
        for item in fields(left):
            a, b = getattr(left, item.name), getattr(right, item.name)
            if isinstance(a, np.ndarray):
                assert a.shape == b.shape and a.dtype == b.dtype
                assert (
                    a.tolist() == b.tolist() if a.dtype.kind == "O" else a.tobytes() == b.tobytes()
                )
            else:
                assert a == b

    for name in (
        "read_final",
        "read_release_events",
        "read_boundary_events",
        "read_failure_events",
        "read_lifecycle_series",
    ):
        compare(getattr(first, name)(), getattr(second, name)())
    for left, right in zip(first.iter_frames(), second.iter_frames(), strict=True):
        compare(left, right)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    assert Path(chamber_particles.__file__).resolve().is_relative_to(Path(sys.prefix).resolve())
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=False)
    _background(root)
    generation = {
        "format_version": 1,
        "input_bundle": "background.h5",
        "table": "generated",
        "particle_count": 32,
        "particle_id_start": 101,
        "seed": 123,
        "measure": "volume_population",
        "density": {"kind": "uniform", "value": 2.0, "unit": "1/m^3"},
        "angular": {
            "kind": "uniform",
            "start_rad": 0.0,
            "end_rad": math.pi / 2,
            "population": "sector",
        },
        "velocity": {"basis": "cylindrical_r_theta_z", "value_m_s": [1.0, 0.25, 0.0]},
        "properties": {
            "charge_number": 0.0,
            "mass_kg": 1e-18,
            "drag_diameter_m": 1e-7,
            "contact_radius_m": 0.0,
            "electrostatic_radius_m": 5e-8,
            "displaced_volume_m3": 1e-22,
            "material_id": 0,
        },
        "release": {"time_s": 0.0},
        "weight_meaning": "physical_particle_count",
    }
    _yaml(root / "generation.yaml", generation)
    commands = [
        _command(
            "inputs",
            "source-generate",
            str(root / "generation.yaml"),
            "-o",
            str(root / "generated"),
        )
    ]
    case = create_from_configuration(_recipe(root, "generated", "generated"), root / "input")
    check_case(case, workers=2)
    simulate(case, root / "serial", workers=1)
    simulate(case, root / "parallel", workers=2)
    _same_records(root / "serial", root / "parallel")
    first = _analytic_capture(root / "serial", root / "generated/bundle.h5")
    assert abs(first["physical_weight"] - 1.5 * math.pi) <= 8 * math.ulp(1.5 * math.pi)
    expansion = {
        "format_version": 1,
        "input_bundle": "generated/bundle.h5",
        "source_table": "generated",
        "table": "expanded",
        "copies": 2,
        "particle_id_start": 1001,
        "seed": 124,
        "angular": {"kind": "uniform", "start_rad": 0.0, "end_rad": 2 * math.pi},
        "angular_operation": "rotate_xyz_rows",
        "release": {"mode": "preserve"},
    }
    _yaml(root / "expansion.yaml", expansion)
    commands.append(
        _command(
            "inputs", "source-expand", str(root / "expansion.yaml"), "-o", str(root / "expanded")
        )
    )
    expanded = create_from_configuration(
        _recipe(root, "expanded", "expanded"), root / "expanded_input"
    )
    simulate(expanded, root / "expanded_result")
    second = _analytic_capture(root / "expanded_result", root / "expanded/bundle.h5")
    assert abs(first["physical_weight"] - second["physical_weight"]) <= 8 * math.ulp(1.5 * math.pi)
    (root / "input").rename(root / "input_absent")
    (root / "expanded_input").rename(root / "expanded_input_absent")
    try:
        summary = summarize_result(
            root / "serial",
            radial_bin_edges_m=(1.0, 1.5, 2.0),
            azimuth_bin_edges_rad=(0.0, math.pi / 2, math.pi, 1.5 * math.pi, 2 * math.pi),
            axial_bin_edges_m=(0.0, 1.0),
            surface_boundary_ids=(20,),
            flux_window_s=(0.0, 1.2),
        )
        export_result(root / "serial", root / "export", surface_angular_sectors=12)
        render_result(root / "serial", root / "view", detail=True)
        commands.append(_command("inspect", str(root / "serial"), "--verify"))
    finally:
        (root / "input_absent").rename(root / "input")
        (root / "expanded_input_absent").rename(root / "expanded_input")
    (root / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8"
    )
    report = {
        "status": "passed",
        "interpreter": sys.executable,
        "package": chamber_particles.__file__,
        "cwd": str(Path.cwd()),
        "PYTHONPATH": os.environ.get("PYTHONPATH"),
        "NUMBA_CACHE_DIR": os.environ.get("NUMBA_CACHE_DIR"),
        "generated": first,
        "expanded": second,
        "worker_full_records_identical": True,
        "case_absent_consumers": "passed",
        "commands": commands,
        "scope": "installed analytic source workflow; numerical stick is not experimental adhesion",
    }
    (root / "verification.json").write_text(
        json.dumps(report, indent=2, allow_nan=False), encoding="utf-8"
    )
    print(
        json.dumps(
            {
                key: report[key]
                for key in ("status", "generated", "expanded", "worker_full_records_identical")
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
