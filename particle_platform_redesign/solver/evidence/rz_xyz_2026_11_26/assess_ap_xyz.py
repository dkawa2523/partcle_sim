"""Describe the explicit no-noise A/P 3DOF companion and candidate refinements.

This bounded external readout has no agreement threshold or trajectory fitting.
All 287 IDs and all common stored clocks are retained. Native and candidate
integration resolution, field transfer and model correspondence remain distinct.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from dataclasses import replace
from pathlib import Path

import numpy as np

from chamber_particles import load_case, open_result
from chamber_particles.case_format import content_hash

_SOLVER_ROOT = Path(__file__).resolve().parents[2]


def _artifact(path: Path) -> dict[str, str]:
    return {"path": str(path.resolve()), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def _native(path: Path) -> dict[float, np.ndarray]:
    grouped: dict[float, dict[int, list[float]]] = {}
    columns = ("x_m", "y_m", "z_m", "vx_m_s", "vy_m_s", "vz_m_s", "charge_number")
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            if float(row["native_status"]) != 1.0:
                raise ValueError("native companion has a non-active row; do not silently trim it")
            time_s, particle_id = float(row["time_s"]), int(row["particle_id"])
            group = grouped.setdefault(time_s, {})
            if particle_id in group:
                raise ValueError("duplicate native ID/time")
            group[particle_id] = [float(row[name]) for name in columns]
    result = {}
    for time_s, rows in sorted(grouped.items()):
        if sorted(rows) != list(range(1, 288)):
            raise ValueError("native observation must retain the exact 287-ID cohort")
        values = np.asarray([rows[index] for index in range(1, 288)])
        if not np.isfinite(values).all():
            raise ValueError("nonfinite native companion state")
        result[time_s] = values
    return result


def _candidate(path: Path) -> tuple[dict[float, np.ndarray], dict[str, object], dict[str, object]]:
    result = open_result(path)
    result.verify_contents()
    if result.state_dimension != 3:
        raise ValueError("candidate must be the XYZ companion")
    if result.read_boundary_events().time_s.size or result.read_failure_events().time_s.size:
        raise ValueError("candidate has events; report the altered scope instead of trimming rows")
    frames = {}
    for frame in result.iter_frames():
        if not np.array_equal(frame.particle_id, np.arange(1, 288)) or not np.all(
            frame.lifecycle == 1
        ):
            raise ValueError("candidate must retain all 287 active IDs at every observation")
        values = np.column_stack((frame.position_m, frame.velocity_m_s, frame.charge_number))
        if not np.isfinite(values).all():
            raise ValueError("nonfinite candidate state")
        frames[frame.time_s] = values
    manifest = result.manifest
    controls = {
        "dt_s": manifest["time"]["dt_s"],
        "start_s": manifest["time"]["start_s"],
        "end_s": manifest["time"]["end_s"],
        "macro_steps": manifest["counts"]["macro_steps"],
        "field_time_splits_s": list(manifest["time"]["field_snapshot_splits_s"]),
        "integrator": manifest["requested"]["integrator"],
        "physics_models": {
            key: dict(value) for key, value in manifest["resolved"]["physics_models"].items()
        },
        "boundary_laws": [dict(value) for value in manifest["resolved"]["boundary_laws"]],
    }
    return frames, result.source_identity(), controls


def _saved_path(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else _SOLVER_ROOT / path


def _same_physical_bundle(first, second) -> None:
    """Check original bundles; exclude only the publisher's numerical study note."""
    provenance = []
    for case in (first, second):
        value = json.loads(case.data.provenance_json)
        note = value["producer_metadata"]["no_noise_3dof_companion"]
        for key in ("candidate_dt_s", "native_observation_csv_sha256", "observation_clock"):
            note.pop(key, None)
        provenance.append(value)
    if provenance[0] != provenance[1]:
        raise ValueError("Candidate physical producer provenance changed beyond numerical notes")
    if (
        content_hash(replace(first.data, provenance_json=second.data.provenance_json))
        != second.content_hash
    ):
        raise ValueError("Candidate geometry, layouts, fields, sources or metadata changed")


def _native_contact(
    path: Path, evidence_path: Path, resolution: dict[str, object]
) -> dict[str, object]:
    receipt_path = path.parent / "receipt.json"
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    case = receipt["case"]
    evidence = json.loads(evidence_path.read_text(encoding="utf-8"))[case]
    counter_directory = _saved_path(evidence["counter_directory"])
    counter_receipt = json.loads((counter_directory / "receipt.json").read_text(encoding="utf-8"))
    counter_path = counter_directory / "particles_long.csv"
    if (
        not counter_receipt["native_success_marker"]
        or not counter_receipt["solve_success_marker"]
        or not counter_receipt["source_unchanged"]
    ):
        raise ValueError("Native counter companion has no completed source-preserving execution")
    if _artifact(counter_path)["sha256"] != counter_receipt["particle_export"]["long_sha256"]:
        raise ValueError("Native counter CSV changed after its execution receipt")
    data = np.genfromtxt(counter_path, delimiter=",", names=True)
    if data.size != 3157 or not np.all(data["native_wall_count"] == 0.0):
        raise ValueError("Fine native companion does not establish zero wall1 count for all rows")
    fine_pair = resolution["refinement_0p5_to_0p25us"]
    original_path = _saved_path(fine_pair["refined"]) / "particles_long.csv"
    if _artifact(original_path)["sha256"] != fine_pair["refined_long_sha256"]:
        raise ValueError("Original fine native CSV changed after numerical readout")
    original = np.genfromtxt(original_path, delimiter=",", names=True)
    if not all(np.array_equal(original[name], data[name]) for name in original.dtype.names):
        raise ValueError("The counter companion differs from the fine numerical reference")
    requested = _native(path)
    counter = _native(counter_path)
    if set(requested) != set(counter) or not all(
        np.array_equal(requested[t], counter[t]) for t in counter
    ):
        raise ValueError("Requested native reference is not the verified fine counter realization")
    readback_path = counter_directory / "readback.jsonl"
    nodes = {
        row["path"].rsplit("/", 1)[-1]: row
        for row in (
            json.loads(line) for line in readback_path.read_text(encoding="utf-8").splitlines()
        )
        if row.get("kind") == "node" and row.get("path", "").startswith("xyz_configured/physics/")
    }
    variable = nodes["hitcount"]["properties"]["fieldVariableName"]["value"]
    facts = (
        nodes["hitcount"]["properties"]["R"]["value"] == "0",
        nodes["relg1"]["properties"]["aux0_hitcount"]["value"] == "0",
        nodes["wall1"]["properties"]["daux_hitcount"]["value"] == variable + "+1",
        nodes["wall1"]["properties"]["caux_hitcount"]["value"] == "1",
        nodes["wall1"]["properties"]["Otherwise"]["value"] == "Stick",
        nodes["outpump"]["properties"]["WallCondition"]["value"] == "Disappear",
        nodes["outin"]["properties"]["WallCondition"]["value"] == "Stick",
    )
    if not all(facts):
        raise ValueError(
            "Observed native counter/terminal rules do not establish the stated contact scope"
        )
    for item in counter_receipt["environment_logs"]:
        log_path = counter_directory / item["copy"]
        if _artifact(log_path)["sha256"] != item["sha256"]:
            raise ValueError("Native counter server readback log changed")
        actual = [
            json.loads(line.split("CASE_AP_REPAIR_JSON|", 1)[1].rsplit(" [com.comsol.", 1)[0])
            for line in log_path.read_text(encoding="utf-8").splitlines()
            if "CASE_AP_REPAIR_JSON|" in line
        ]
        retained = [
            json.loads(line) for line in readback_path.read_text(encoding="utf-8").splitlines()
        ]
        if actual != retained:
            raise ValueError("Counter readback is not the observed server log projection")
    return {
        "case": case,
        "evidence": _artifact(evidence_path),
        "counter_csv": _artifact(counter_path),
        "receipt": _artifact(counter_directory / "receipt.json"),
        "readback": _artifact(readback_path),
        "variable": variable,
        "counter_initial": 0,
        "counter_rate": 0,
        "wall1_reset": variable + "+1",
        "all_3157_counter_rows_zero": True,
        "original_23_fine_columns_identical": True,
        "scope": "fine-level wall1 interactions excluded by observed nondecreasing counter; all-active rows exclude terminal outpump/outin; axis is not a material wall",
        "coarse_levels": "no counter export; do not infer their intermediate hit histories from active status",
    }


def _error(first: np.ndarray, second: np.ndarray) -> dict[str, object]:
    differences = first - second
    result = {}
    for name, columns in (
        ("position_m", slice(0, 3)),
        ("velocity_m_s", slice(3, 6)),
        ("charge_number", slice(6, 7)),
    ):
        magnitude = np.linalg.norm(differences[:, columns], axis=1)
        result[name] = {
            "rms": float(np.sqrt(np.mean(magnitude**2))),
            "maximum": float(magnitude.max()),
        }
    return result


def compare(
    reference: dict[float, np.ndarray], candidate: dict[float, np.ndarray]
) -> dict[str, object]:
    if not set(reference).issubset(candidate):
        raise ValueError(
            f"stored clocks differ: native-only={sorted(set(reference) - set(candidate))}, "
            f"candidate-only={sorted(set(candidate) - set(reference))}; no implicit interpolation"
        )
    times = sorted(reference)
    return {
        "exact_common_times_s": times,
        "additional_candidate_times_s": sorted(set(candidate) - set(reference)),
        "paired_id_time_rows": len(times) * 287,
        "all_observations": _error(
            np.concatenate([candidate[t] for t in times]),
            np.concatenate([reference[t] for t in times]),
        ),
        "final_observation": _error(candidate[times[-1]], reference[times[-1]]),
        "by_time": [{"time_s": t, **_error(candidate[t], reference[t])} for t in times],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--candidate-coarse", type=Path, required=True)
    parser.add_argument("--candidate-middle", type=Path, required=True)
    parser.add_argument("--native-hit-evidence", type=Path, required=True)
    parser.add_argument("--native-resolution", type=Path, required=True)
    parser.add_argument("--initial-diagnostic", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    native = _native(arguments.native)
    candidate, identity, controls = _candidate(arguments.candidate)
    coarse, coarse_identity, coarse_controls = _candidate(arguments.candidate_coarse)
    middle, middle_identity, middle_controls = _candidate(arguments.candidate_middle)
    cases = [
        load_case(path.parent / "case.yaml")
        for path in (arguments.candidate, arguments.candidate_coarse, arguments.candidate_middle)
    ]
    for case, recorded in zip(cases, (identity, coarse_identity, middle_identity), strict=True):
        if (
            case.content_hash != recorded["data_content_hash"]
            or case.case_file_hash != recorded["case_file_hash"]
        ):
            raise ValueError("Candidate input changed after its executed result")
    _same_physical_bundle(cases[0], cases[1])
    _same_physical_bundle(cases[0], cases[2])
    for name in (
        "start_s",
        "end_s",
        "integrator",
        "physics_models",
        "boundary_laws",
        "field_time_splits_s",
    ):
        if not controls[name] == coarse_controls[name] == middle_controls[name]:
            raise ValueError(f"Candidate refinement levels changed {name}")
    if (coarse_controls["dt_s"], middle_controls["dt_s"], controls["dt_s"]) != (1e-6, 5e-7, 2.5e-7):
        raise ValueError("This registered readout needs executed 1/.5/.25us candidate levels")
    native_resolution_all = json.loads(arguments.native_resolution.read_text(encoding="utf-8"))
    native_case = json.loads(
        (arguments.native.parent / "receipt.json").read_text(encoding="utf-8")
    )["case"]
    native_resolution = native_resolution_all[native_case]
    contact = _native_contact(arguments.native, arguments.native_hit_evidence, native_resolution)
    diagnostic = json.loads(arguments.initial_diagnostic.read_text(encoding="utf-8"))
    diagnostic_case = load_case(_saved_path(diagnostic["candidate_case"]))
    _same_physical_bundle(cases[0], diagnostic_case)
    if (
        diagnostic_case.case_file_hash.removeprefix("sha256:")
        != diagnostic["candidate_case_sha256"]
    ):
        raise ValueError("Initial derivative diagnostic is not bound to these physical inputs")
    diagnostic_csv = arguments.initial_diagnostic.parent / diagnostic["csv"]
    if _artifact(diagnostic_csv)["sha256"] != diagnostic["csv_sha256"]:
        raise ValueError("Initial derivative diagnostic rows changed")
    native_times = sorted(native)
    report = {
        "readout_revision": "no_noise_3dof_bound_counter_and_resolution_v2",
        "readout": _artifact(Path(__file__)),
        "native": _artifact(arguments.native),
        "candidate": {"identity": identity, "controls": controls},
        "scope": "explicit altered A/P 3DOF, no noise, vtheta0=1 m/s, theta0=0, 0-10us",
        "measure": "equal computational ID/time rows; vector Euclidean RMS and maximum, scalar charge error",
        "native_boundary_history": contact,
        "candidate_boundary_events": 0,
        "candidate_failures": 0,
        "agreement_allowance": None,
        "qualified_native_parity": "NOT_TESTED",
        "physical_validation": "NOT_CERTIFIED",
        "comparison": compare(native, candidate),
        "candidate_resolution": {
            "scope": "actual macro steps and empirical state changes on the 11 exact native clocks; no Richardson bound",
            "physical_input_check": "all canonical datasets and non-study provenance identical; distinct original hashes retain candidate_dt_s and native observation source/clock notes. Only those three publisher study-note keys excluded for this comparison; no input rewritten.",
            "levels": [
                {"identity": coarse_identity, "controls": coarse_controls},
                {"identity": middle_identity, "controls": middle_controls},
                {"identity": identity, "controls": controls},
            ],
            "coarse_to_middle": compare({t: coarse[t] for t in native_times}, middle),
            "middle_to_fine": compare({t: middle[t] for t in native_times}, candidate),
        },
        "native_time_resolution": {
            "artifact": _artifact(arguments.native_resolution),
            "readout": native_resolution,
            "limit": "three executed native levels; coarse counters unavailable and observed rates are not uniformly second order; empirical changes are not certified error bounds",
        },
        "initial_derivative": {
            "artifact": _artifact(arguments.initial_diagnostic),
            "csv": _artifact(diagnostic_csv),
            "readout": diagnostic,
            "limit": "same-state wiring/input-transfer diagnosis; it does not attribute every full-trajectory residual",
        },
        "interpretation": "deterministic common-model pre-contact comparison at the verified fine native realization; differences and time sensitivities are descriptive. No supplied purpose allowance, fitted threshold, qualified native parity or physical certification.",
    }
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    with arguments.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps(report["comparison"]["final_observation"], indent=2))


if __name__ == "__main__":
    main()
