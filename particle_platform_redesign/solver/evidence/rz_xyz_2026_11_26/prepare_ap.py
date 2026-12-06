"""Publish current A/P inputs from verified raw exports; never read legacy HDF5.

Run from the locked solver project. This case-specific external preparation
reuses saved native fields; it neither starts COMSOL nor runs trajectories.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import shutil
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from tools.vv.comsol.prepare_vigus_transport import prepare_transport

from chamber_particles import check_case, load_case
from chamber_particles.case_format import RealizedTableSource, read
from chamber_particles_tools.csv_import import adapt_from_configuration
from chamber_particles_tools.inputs import create_case

SOLVER = Path(__file__).resolve().parents[2]
DEFAULT_EVIDENCE = SOLVER / ".artifacts/case_ap_vigus_repair_20261122"
REVISION = "case_ap_verified_raw_to_rz_xyz_v1"


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, document: object) -> None:
    path.write_text(
        json.dumps(document, indent=2, default=str, allow_nan=False) + "\n", encoding="utf-8"
    )


def _check_summary(case: Any) -> dict[str, object]:
    report = check_case(case)
    return {
        "status": report.status,
        "particle_count": report.particle_count,
        "motion_mode": report.motion_mode,
        "field_query_coordinate_system": report.field_query_coordinate_system,
        "motion_state_components": report.motion_state_components,
        "axis_policy": report.axis_policy,
        "planned_memory_bytes": report.planned_memory_bytes,
        "models": [
            {"category": model.category, "revision": model.revision} for model in report.models
        ],
    }


def _verify_native(root: Path) -> dict[str, object]:
    native = root / "native"
    manifest = _json(native / "extraction_manifest.json")
    for artifact in manifest["artifact_files"]:
        path = native / artifact["path"]
        if _sha(path) != artifact["sha256"]:
            raise ValueError(f"native artifact hash mismatch: {path}")
    sources = _json(native / "source_snapshot_after_companions.json")
    for source in sources["files"]:
        path = SOLVER / source["path"]
        if _sha(path) != source["sha256"]:
            raise ValueError(f"source MPH hash mismatch: {path}")
    return {
        "extraction_manifest_sha256": _sha(native / "extraction_manifest.json"),
        "native_artifacts_verified": len(manifest["artifact_files"]),
        "original_mph": sources["files"],
        "native_run_performed": False,
    }


def _import_fields(root: Path, tag: str, destination: Path) -> tuple[Path, dict[str, str]]:
    refined = root / f"case{tag}/refined1"
    raw = destination / "raw"
    raw.mkdir()
    configuration = yaml.safe_load((refined / "adapter.yaml").read_text(encoding="utf-8"))
    source = {}
    identities = {}
    for role in ("vertices", "triangles", "quadrilaterals", "boundary_edges", "field_columns"):
        original = refined / (
            "adapter_columns.csv" if role == "field_columns" else f"mesh_csv/{role}.csv"
        )
        target = raw / original.name
        shutil.copyfile(original, target)
        identities[str(original.relative_to(root))] = _sha(original)
        source[f"{role}_path"] = str(target.relative_to(destination))
    original = refined / "adapter_fields.csv"
    values = raw / original.name
    shutil.copyfile(original, values)
    identities[str(original.relative_to(root))] = _sha(original)
    configuration.update(format_version=5, provider="comsol", source=source)
    for field in configuration["fields"]["mappings"]:
        field["snapshots"] = [{"time_s": None, "values_path": str(values.relative_to(destination))}]
    mapping_path = destination / "mapping.yaml"
    mapping_path.write_text(yaml.safe_dump(configuration, sort_keys=False), encoding="utf-8")
    adapt_from_configuration(mapping_path, destination / "background")
    return destination / "background/bundle.h5", identities


def _source(root: Path, tag: str) -> RealizedTableSource:
    rows = np.genfromtxt(
        root / f"native/case{tag}_particles_initial.csv", delimiter=",", names=True
    )
    if len(rows) != 287 or not np.all(rows["time_s"] == 0) or not np.all(rows["vphi_m_s"] == 0):
        raise ValueError("A/P realized initial cohort or azimuthal state changed")
    if not np.array_equal(rows["particle_id"], np.arange(1, 288)):
        raise ValueError("A/P initial particle identity mismatch")
    return RealizedTableSource(
        name="particles",
        particle_id=rows["particle_id"].astype("<i8"),
        release_time_s=rows["release_time_s"].astype("<f8"),
        position_m=np.column_stack((rows["r_m"], rows["z_m"])),
        velocity_m_s=np.column_stack((rows["vr_m_s"], rows["vz_m_s"])),
        charge_number=rows["charge_number"].astype("<f8"),
        mass_kg=rows["mass_kg"].astype("<f8"),
        drag_diameter_m=rows["drag_diameter_m"].astype("<f8"),
        contact_radius_m=np.zeros(len(rows)),
        electrostatic_radius_m=rows["electrostatic_radius_m"].astype("<f8"),
        displaced_volume_m3=rows["displaced_volume_m3"].astype("<f8"),
        model_weight=np.ones(len(rows)),
        material_id=np.zeros(len(rows), dtype="<i4"),
        state_basis="cylindrical_rz",
        weight_meaning="model",
    )


def _settings(root: Path, tag: str) -> dict[str, Any]:
    # YAML remains format 3; only the retired HDF5 reader is excluded.
    settings = yaml.safe_load(
        (root / f"case{tag}/refined1/primitive/case.yaml").read_text(encoding="utf-8")
    )
    settings["case"] = {"name": f"case{tag}_10nm_refined_rz_baseline"}
    times = _json(root / f"native/case{tag}_particle_export_receipt.json")["saved_times_s"]
    settings["output"]["trajectories"]["schedule"] = {"explicit_times_s": times}
    return settings


def _xyz_source(source: RealizedTableSource) -> RealizedTableSource:
    count = len(source.particle_id)
    return replace(
        source,
        position_m=np.column_stack(
            (source.position_m[:, 0], np.zeros(count), source.position_m[:, 1])
        ),
        velocity_m_s=np.column_stack(
            (source.velocity_m_s[:, 0], np.zeros(count), source.velocity_m_s[:, 1])
        ),
        state_basis="cartesian_xyz",
    )


def _companion_profile() -> dict[str, object]:
    return {
        "correspondence": "deliberate 3DOF common-model companion; not the original 2DOF native problem",
        "source": "exact 287 native rows; theta0=0 rad, vtheta0=0 m/s; model weight=1 preserved",
        "field": "same saved static RZ primitives, axis-projected P1 interpolation; no swirl",
        "noise": {
            "D_used": "(5/9)*6*pi*mu*drag_diameter_m*k_B*gas_temperature",
            "D_original": "6*pi*mu*drag_diameter_m*k_B*gas_temperature, recoverable from retained primitive fields",
            "D_original_from_used": "reference_force_diffusion*(9/5)",
            "interpretation": "same scalar spectral density independently per Cartesian component",
            "limit": "fixed-RK4 weak-limit evidence is native 2D; 3D covariance and finite-step native correspondence unqualified",
        },
        "lift": "axisymmetric azimuthal-vorticity lift revision; meridional signed rotation retained; zero azimuthal lift",
        "gravity_m_s2": [0.0, 0.0, -9.80665],
        "wall": "probability 0.5 stick; otherwise uniform solid-angle inward hemisphere at unchanged speed; replaces native planar angle/vphi=0 law",
        "retained_model_limits": [
            "native-to-P1 transfer/recovery and exact-axis odd projection are approximations",
            "prescribed signed lift retains coefficient-producer formula; native near-zero Saffman eps regularization not equivalent",
            "literal charge/ion equations retained; no kinetic-model or experimental validation claim",
            "point-center contact; numerical stuck is not physical adhesion or deposit flux",
        ],
        "numerical_plan": {
            "status": "checked inputs only; no accuracy qualification or trajectory execution",
            "macro_dt_s": 1e-6,
            "base_tree_depth": 2,
            "adaptive_max_depth": 5,
            "basis": "retained A/P refinement pilot; independent h/depth sensitivity and common-model native comparison remain required",
        },
    }


def _prepare(
    root: Path, tag: str, output: Path, verification: dict[str, object]
) -> dict[str, object]:
    destination = output / f"case{tag}"
    destination.mkdir()
    fields_path, identities = _import_fields(root, tag, destination)
    source = _source(root, tag)
    bundle = read(fields_path)
    provenance = json.loads(bundle.provenance_json)
    source_path = root / f"native/case{tag}_particles_initial.csv"
    provenance["producer_metadata"]["realized_native_source"] = {
        "path": str(source_path),
        "sha256": _sha(source_path),
        "identity": "all 287 exact realized native initial rows; no resampling",
        "properties": "native mass, drag/electric dimensions and displaced volume remain independent",
        "weight_meaning": "model weight 1; physical release rate not inferred",
    }
    primitive = create_case(
        replace(bundle, sources=(source,), provenance_json=json.dumps(provenance)),
        _settings(root, tag),
        destination / "primitive_rz",
    )
    parameter_source = root / f"case{tag}/refined1/parameters_rk4_white_limit_v2.yaml"
    parameter_path = destination / "parameters.yaml"
    shutil.copyfile(parameter_source, parameter_path)
    identities[str(parameter_source.relative_to(root))] = _sha(parameter_source)
    prepare_transport(
        primitive.case_path,
        parameter_path,
        destination / "baseline_rz",
        interval_tree_depth=2,
        adaptive_max_depth=5,
    )
    baseline = load_case(destination / "baseline_rz/case.yaml")
    profile = _companion_profile()
    provenance = json.loads(baseline.data.provenance_json)
    provenance["producer_metadata"]["xyz_common_profile"] = profile
    settings = yaml.safe_load(baseline.case_path.read_text(encoding="utf-8"))
    settings["case"] = {"name": f"case{tag}_10nm_refined_xyz_common_model"}
    settings["motion"] = {"mode": "axisymmetric_rz_xyz"}
    settings["physics"]["noise"]["revision"] = "prescribed_force_diffusion_midpoint_3d_v1"
    settings["physics"]["lift"]["revision"] = "prescribed_rotational_lift_axisymmetric_xyz_v1"
    settings["physics"]["gravity_buoyancy"]["gravity_m_s2"] = [0.0, 0.0, -9.80665]
    for boundary in settings["boundaries"]:
        if boundary["law"] == "probabilistic_stick":
            if boundary["otherwise"] != {"law": "isotropic"}:
                raise ValueError("unexpected native-planar wall profile")
            boundary["otherwise"] = {"law": "isotropic_hemisphere"}
    companion = create_case(
        replace(
            baseline.data, sources=(_xyz_source(source),), provenance_json=json.dumps(provenance)
        ),
        settings,
        destination / "companion_xyz",
        supporting_files={"common_profile.json": json.dumps(profile, indent=2).encode("utf-8")},
    )
    baseline_check = _check_summary(baseline)
    companion_check = _check_summary(companion)
    _write_json(destination / "baseline_rz/check.json", baseline_check)
    _write_json(destination / "companion_xyz/check.json", companion_check)
    receipt = {
        "producer_revision": REVISION,
        "script_sha256": _sha(Path(__file__)),
        "case": tag,
        "status": "current_schema_inputs_checked_not_run",
        "native_reuse": verification,
        "source_input_sha256": identities,
        "native_initial_csv_sha256": _sha(source_path),
        "primitive_content_hash": primitive.content_hash,
        "baseline_content_hash": baseline.content_hash,
        "companion_content_hash": companion.content_hash,
        "baseline_check": baseline_check,
        "companion_check": companion_check,
        "profile": profile,
        "legacy_canonical_read": False,
        "trajectory_run_performed": False,
    }
    _write_json(destination / "preparation_receipt.json", receipt)
    return receipt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, default=DEFAULT_EVIDENCE)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--case", choices=("A", "P", "both"), default="both")
    args = parser.parse_args()
    evidence = args.evidence.resolve()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    verification = _verify_native(evidence)
    tags = ("A", "P") if args.case == "both" else (args.case,)
    results = [_prepare(evidence, tag, output, copy.deepcopy(verification)) for tag in tags]
    _write_json(output / "preparation_receipt.json", results)
    print(
        json.dumps(
            [
                {
                    key: item[key]
                    for key in ("case", "status", "baseline_content_hash", "companion_content_hash")
                }
                for item in results
            ],
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
