"""Publish the declared A/P localized-spot 50k comparison and bounded controls.

Run from the locked solver project. This evidence producer uses the current
canonical reader and case publisher; it does not run trajectories or COMSOL.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import fields, replace
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from chamber_particles import check_case, load_case
from chamber_particles.case_format import RealizedTableSource
from chamber_particles_tools.inputs import create_case

SOLVER = Path(__file__).resolve().parents[2]
BASE = SOLVER / ".artifacts/rz_xyz_goal_2026_11_26/ap/current"
REVISION = "case_ap_local_xyz_ball_paired_rz_50000_v1"
COUNT = 50_000
SOURCE_SEED = 20261126
RUNTIME_SEED = 31
CENTER = np.asarray([0.160, 0.0, 0.0245])
RADIUS = 0.0005
WORKERS = 8
MEMORY_MB = 4096
PROPERTY_NAMES = (
    "charge_number",
    "mass_kg",
    "drag_diameter_m",
    "contact_radius_m",
    "electrostatic_radius_m",
    "displaced_volume_m3",
    "model_weight",
    "material_id",
)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write(path: Path, value: object) -> None:
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def _array_hash(value: np.ndarray) -> str:
    digest = hashlib.sha256()
    digest.update(json.dumps([value.dtype.str, list(value.shape)]).encode())
    digest.update(np.ascontiguousarray(value).tobytes())
    return digest.hexdigest()


def _geometry_identity(data: Any) -> dict[str, object]:
    geometry = data.geometry
    return {
        "group_names": list(geometry.group_names),
        "arrays": {
            item.name: _array_hash(value)
            for item in fields(geometry)
            if isinstance(value := getattr(geometry, item.name), np.ndarray)
        },
        "boundary_arrays": {
            item.name: _array_hash(getattr(geometry.boundary, item.name))
            for item in fields(geometry.boundary)
        },
    }


def _field_identity(data: Any) -> dict[str, object]:
    return {
        field.name: {
            "layout": field.layout,
            "association": field.association,
            "components": list(field.components),
            "stored_basis": field.stored_basis,
            "unit": field.unit,
            "values_sha256": _array_hash(field.values),
            "time_sha256": None if field.time_s is None else _array_hash(field.time_s),
        }
        for field in data.fields
    }


def _base_identity(case: Any) -> dict[str, object]:
    return {
        "case_yaml": str(case.case_path),
        "case_yaml_sha256": _sha(case.case_path),
        "case_h5": str(case.data_path),
        "case_h5_sha256": _sha(case.data_path),
        "logical_content_hash": case.content_hash,
        "geometry": _geometry_identity(case.data),
        "fields": _field_identity(case.data),
        "layouts": {
            layout.name: {
                item.name: _array_hash(getattr(layout, item.name))
                for item in fields(layout)
                if isinstance(getattr(layout, item.name), np.ndarray)
            }
            for layout in case.data.layouts
        },
    }


def _native_properties(bases: dict[str, dict[str, Any]]) -> tuple[dict[str, float], np.ndarray]:
    reference = bases["A"]["xyz"].data.sources[0]
    if not isinstance(reference, RealizedTableSource):
        raise ValueError("the bound A/P source must be an internal realized table")
    index = int(np.flatnonzero(reference.particle_id == 144)[0])
    properties = {name: float(getattr(reference, name)[index]) for name in PROPERTY_NAMES}
    velocity = reference.velocity_m_s[index].copy()
    for modes in bases.values():
        for case in modes.values():
            source = case.data.sources[0]
            for name, value in properties.items():
                if not np.all(getattr(source, name) == value):
                    raise ValueError(f"A/P uniform property authority differs: {name}")
    if not np.array_equal(velocity, bases["P"]["xyz"].data.sources[0].velocity_m_s[index]):
        raise ValueError("the selected native ID144 velocities differ between A/P")
    if velocity[1] != 0.0:
        raise ValueError("the selected native initial vtheta is not zero")
    return properties, velocity


def _realize(properties: dict[str, float], cylindrical_velocity: np.ndarray) -> RealizedTableSource:
    rng = np.random.Generator(np.random.PCG64(SOURCE_SEED))
    direction = rng.standard_normal((COUNT, 3))
    norm = np.linalg.norm(direction, axis=1)
    if np.any(norm == 0.0):
        raise ValueError("zero sampled direction; source was not silently resampled")
    offset = direction * ((RADIUS * np.cbrt(rng.random(COUNT))) / norm)[:, None]
    position = CENTER + offset
    radial = np.hypot(position[:, 0], position[:, 1])
    velocity = np.zeros((COUNT, 3))
    velocity[:, :2] = cylindrical_velocity[0] * position[:, :2] / radial[:, None]
    velocity[:, 2] = cylindrical_velocity[2]
    return RealizedTableSource(
        name="particles",
        particle_id=np.arange(1, COUNT + 1, dtype="<i8"),
        release_time_s=np.zeros(COUNT),
        position_m=position,
        velocity_m_s=velocity,
        **{
            name: np.full(COUNT, value, dtype="<i4" if name == "material_id" else "<f8")
            for name, value in properties.items()
        },
        state_basis="cartesian_xyz",
        weight_meaning="model",
    )


def _project(source: RealizedTableSource) -> RealizedTableSource:
    x, y, z = source.position_m.T
    vx, vy, vz = source.velocity_m_s.T
    radial = np.hypot(x, y)
    vr = (x * vx + y * vy) / radial
    return replace(
        source,
        position_m=np.column_stack((radial, z)),
        velocity_m_s=np.column_stack((vr, vz)),
        state_basis="cylindrical_rz",
    )


def _prefix(source: RealizedTableSource, count: int) -> RealizedTableSource:
    return replace(
        source,
        **{
            item.name: value[:count].copy()
            for item in fields(source)
            if isinstance(value := getattr(source, item.name), np.ndarray)
        },
    )


def _source_hash(source: RealizedTableSource) -> str:
    arrays = {
        item.name: _array_hash(value)
        for item in fields(source)
        if isinstance(value := getattr(source, item.name), np.ndarray)
    }
    return hashlib.sha256(json.dumps(arrays, sort_keys=True).encode()).hexdigest()


def _sampling_moments(source: RealizedTableSource) -> dict[str, object]:
    delta = source.position_m - CENTER
    second = delta.T @ delta / COUNT
    expected = np.eye(3) * RADIUS**2 / 5.0
    mean_se = RADIUS / np.sqrt(5.0 * COUNT)
    second_se = np.full((3, 3), RADIUS**2 / np.sqrt(35.0 * COUNT))
    np.fill_diagonal(second_se, RADIUS**2 * np.sqrt(8.0 / (175.0 * COUNT)))
    mean_z = np.abs(delta.mean(axis=0)) / mean_se
    second_z = np.abs(second - expected) / second_se
    if np.max(mean_z) > 7.0 or np.max(second_z) > 7.0:
        raise ValueError("uniform-ball independent moment screen exceeded preregistered seven SE")
    return {
        "meaning": "uniform XYZ volume ball; empirical moment screen, not a probability bound",
        "expected_mean_xyz_m": CENTER.tolist(),
        "sample_mean_xyz_m": source.position_m.mean(axis=0).tolist(),
        "expected_centered_second_moment_m2": expected.tolist(),
        "sample_centered_second_moment_m2": second.tolist(),
        "max_mean_standard_errors": float(np.max(mean_z)),
        "max_second_moment_standard_errors": float(np.max(second_z)),
        "screen_standard_errors": 7.0,
        "maximum_distance_from_center_m": float(np.linalg.norm(delta, axis=1).max()),
    }


def _save_source(path: Path, source: RealizedTableSource) -> None:
    columns = [
        "particle_id",
        "release_time_s",
        "x_m",
        "y_m",
        "z_m",
        "vx_m_s",
        "vy_m_s",
        "vz_m_s",
        *PROPERTY_NAMES,
    ]
    values = np.column_stack(
        (
            source.particle_id,
            source.release_time_s,
            source.position_m,
            source.velocity_m_s,
            *(getattr(source, name) for name in PROPERTY_NAMES),
        )
    )
    with path.open("x", encoding="utf-8", newline="") as stream:
        np.savetxt(
            stream, values, delimiter=",", header=",".join(columns), comments="", fmt="%.17g"
        )


def _profiles(mode: str) -> list[dict[str, object]]:
    profiles = [
        {"kind": "main", "name": "h0p5us_d2", "count": COUNT, "dt": 5e-7, "depth": 2, "end": 0.03},
        {
            "kind": "deterministic",
            "name": "h0p5us_no_noise_specular",
            "count": 256,
            "dt": 5e-7,
            "depth": None,
            "end": 1e-5,
        },
    ]
    profiles.extend(
        {"kind": "pilot", "name": name, "count": 2048, "dt": step, "depth": 2, "end": 0.005}
        for name, step in (("h1us_d2", 1e-6), ("h0p5us_d2", 5e-7), ("h0p25us_d2", 2.5e-7))
    )
    if mode == "xyz":
        profiles.extend(
            {
                "kind": "pilot",
                "name": f"h0p25us_d{depth}",
                "count": 2048,
                "dt": 2.5e-7,
                "depth": depth,
                "end": 0.005,
            }
            for depth in (3, 4)
        )
    return profiles


def _settings(base: Any, tag: str, mode: str, profile: dict[str, Any]) -> dict[str, Any]:
    settings = yaml.safe_load(base.case_path.read_text(encoding="utf-8"))
    settings["case"] = {"name": f"spot50k_case{tag}_{mode}_{profile['kind']}_{profile['name']}"}
    settings["time"] = {"start_s": 0.0, "end_s": profile["end"], "dt_s": profile["dt"]}
    settings["solver"]["seed"] = RUNTIME_SEED
    settings["resources"]["memory_limit_mb"] = MEMORY_MB
    times = list(settings["output"]["trajectories"]["schedule"]["explicit_times_s"])
    if profile["kind"] == "deterministic":
        clock_case = (
            SOLVER
            / f".artifacts/rz_xyz_goal_2026_11_26/ap/pre_event_native_clock/case{tag}_h0p5us/case.yaml"
        )
        clock = yaml.safe_load(clock_case.read_text(encoding="utf-8"))
        times = clock["output"]["trajectories"]["schedule"]["explicit_times_s"]
        settings["solver"]["integrator"] = "exponential_midpoint"
        settings["physics"].pop("noise")
        for rule in settings["boundaries"]:
            if rule["law"] == "probabilistic_stick":
                rule["otherwise"] = {"law": "specular"}
    else:
        settings["physics"]["noise"].update(
            interval_tree_depth=profile["depth"], adaptive_max_depth=5
        )
        times = [time for time in times if time <= profile["end"]]
    settings["output"] = {
        "trajectories": {"selection": "all", "schedule": {"explicit_times_s": times}}
    }
    return settings


def _publish(
    base: Any,
    tag: str,
    mode: str,
    profile: dict[str, Any],
    source: RealizedTableSource,
    source_record: dict[str, object],
    output: Path,
) -> dict[str, object]:
    selected = _prefix(source, profile["count"])
    settings = _settings(base, tag, mode, profile)
    upstream = json.loads(base.data.provenance_json)
    provenance = {
        "producer": "spot_ap_50000_evidence_preparation",
        "producer_version": REVISION,
        "source_sha256": "sha256:" + _sha(Path(__file__)),
        "field_semantics_revision": upstream["field_semantics_revision"],
        "producer_metadata": {
            "upstream": upstream,
            "spot_source": source_record,
            "derivative": {"case": tag, "mode": mode, **profile},
            "reference_scope": "new spot experiment; no matching native spot trajectory reference",
        },
    }
    if "derived_field_generations" in upstream:
        provenance["derived_field_generations"] = upstream["derived_field_generations"]
    destination = output / "cases" / f"case{tag}" / profile["kind"] / mode / profile["name"]
    published = create_case(
        replace(base.data, sources=(selected,), provenance_json=json.dumps(provenance)),
        settings,
        destination,
    )
    checked = check_case(published, workers=WORKERS)
    physical_source = published.data.sources[0]
    normalized = _project(physical_source) if mode == "xyz" else physical_source
    return {
        "case_id": f"case{tag}_{mode}_{profile['kind']}_{profile['name']}",
        "case": tag,
        "mode": mode,
        "kind": profile["kind"],
        "profile": profile["name"],
        "particles": checked.particle_count,
        "dt_s": checked.dt_s,
        "base_depth": profile["depth"],
        "adaptive_max_depth": None if profile["depth"] is None else 5,
        "window_s": [checked.start_time_s, checked.end_time_s],
        "observation_times_s": settings["output"]["trajectories"]["schedule"]["explicit_times_s"],
        "case_yaml": str(published.case_path),
        "result_path": str(destination / "result"),
        "case_yaml_sha256": _sha(published.case_path),
        "case_h5_sha256": _sha(published.data_path),
        "logical_content_hash": published.content_hash,
        "initial_rz_join_sha256": _source_hash(normalized),
        "check_workers8": {
            "status": checked.status,
            "workers": checked.workers,
            "planned_memory_bytes": checked.planned_memory_bytes,
            "memory_limit_bytes": checked.memory_limit_bytes,
            "slab_particles": checked.slab_particles,
            "motion_mode": checked.motion_mode,
            "required_fields": list(checked.required_fields),
        },
    }


def prepare(output: Path) -> None:
    output.mkdir(parents=True, exist_ok=True)
    for owned in ("source", "cases", "inventory.json"):
        if (output / owned).exists():
            raise FileExistsError(f"preparation output already exists: {output / owned}")
    bases = {
        tag: {
            mode: load_case(BASE / f"case{tag}" / folder / "case.yaml")
            for mode, folder in (("rz", "baseline_rz"), ("xyz", "companion_xyz"))
        }
        for tag in ("A", "P")
    }
    identities = {
        tag: {mode: _base_identity(case) for mode, case in modes.items()}
        for tag, modes in bases.items()
    }
    for modes in identities.values():
        for role in ("geometry", "fields", "layouts"):
            if modes["rz"][role] != modes["xyz"][role]:
                raise ValueError(f"paired RZ/XYZ base {role} differs")
    properties, velocity = _native_properties(bases)
    xyz = _realize(properties, velocity)
    rz = _project(xyz)
    source_dir = output / "source"
    source_dir.mkdir()
    source_csv = source_dir / "realized_xyz_50000.csv"
    _save_source(source_csv, xyz)
    radial = np.hypot(xyz.position_m[:, 0], xyz.position_m[:, 1])
    vtheta = (
        -xyz.position_m[:, 1] * xyz.velocity_m_s[:, 0]
        + xyz.position_m[:, 0] * xyz.velocity_m_s[:, 1]
    ) / radial
    source_record = {
        "source_csv": str(source_csv),
        "source_csv_sha256": _sha(source_csv),
        "source_rng": {"algorithm": "PCG64", "seed": SOURCE_SEED},
        "runtime_seed": RUNTIME_SEED,
        "count": COUNT,
        "spot": {
            "geometry": "uniform_cartesian_ball",
            "center_xyz_m": CENTER.tolist(),
            "radius_m": RADIUS,
        },
        "velocity": {
            "authority": "native source ID144",
            "cylindrical_m_s": velocity.tolist(),
            "meaning": "constant cylindrical vr/vtheta=0/vz rotated at each realized theta",
        },
        "properties": properties,
        "release_time_s": 0.0,
        "weight_meaning": "model",
        "source_projection": "same realized XYZ rows projected to RZ; not an independent uniform RZ disk or a full-circle ring source",
        "initial_rz_join_sha256": _source_hash(rz),
        "float_projection_roundoff": {
            "max_abs_vtheta_m_s": float(np.abs(vtheta).max()),
            "max_abs_vr_minus_declared_m_s": float(
                np.abs(rz.velocity_m_s[:, 0] - velocity[0]).max()
            ),
        },
        "sampling_moments": _sampling_moments(xyz),
    }
    _write(source_dir / "source_summary.json", source_record)
    cases = []
    for tag, modes in bases.items():
        for mode, base in modes.items():
            for profile in _profiles(mode):
                cases.append(
                    _publish(
                        base,
                        tag,
                        mode,
                        profile,
                        xyz if mode == "xyz" else rz,
                        source_record,
                        output,
                    )
                )
                print(
                    json.dumps(
                        {key: cases[-1][key] for key in ("case_id", "particles", "check_workers8")}
                    ),
                    flush=True,
                )
    joins = {}
    for item in cases:
        key = (item["particles"], item["case"], item["kind"], item["profile"])
        if key in joins and joins[key] != item["initial_rz_join_sha256"]:
            raise ValueError(f"paired realized initial projection changed: {key}")
        joins[key] = item["initial_rz_join_sha256"]
    plan = Path(__file__).with_name("plan.json")
    inventory = {
        "producer_revision": REVISION,
        "producer_script_sha256": _sha(Path(__file__)),
        "plan_path": str(plan),
        "plan_sha256": _sha(plan),
        "status": "all_cases_published_and_checked_workers8_not_run",
        "source": source_record,
        "base_inputs": identities,
        "cases": cases,
        "families": {
            kind: [row["case_id"] for row in cases if row["kind"] == kind]
            for kind in ("main", "pilot", "deterministic")
        },
        "paired_initial_rz_join": "exact normalized source-array hashes; source velocity rotation roundoff reported separately",
        "native_execution_performed": False,
        "trajectory_execution_performed": False,
    }
    _write(output / "inventory.json", inventory)
    print(
        json.dumps({"inventory": str(output / "inventory.json"), "cases": len(cases)}), flush=True
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    prepare(args.output.resolve())


if __name__ == "__main__":
    main()
