"""Case-bound local XYZ timings with analytic cylinder/OU checks; not an SLA."""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import tempfile
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
from evidence.rz_xyz_2026_11_26.installed_xyz_workflow import (
    _analytic_capture,
    _background,
    _settings,
)
from tests.performance.process_memory import (
    directory_bytes,
    file_sha256,
    machine_metadata,
    process_memory_bytes,
)
from tests.performance.result_payload import scientific_payload_digest

from chamber_particles import check_case, load_case, open_result, simulate
from chamber_particles.case_format import FieldData, RealizedTableSource, RegularLayout, read
from chamber_particles_tools.inputs import create_case


def _case(root: Path, kind: str, count: int) -> Path:
    directory = root / f"{kind}_{count}"
    directory.mkdir()
    _background(directory)
    bundle = read(directory / "background.h5")
    index = np.arange(count)
    angle = 2 * math.pi * (index + 0.5) / count
    radius = 1.1 + 0.8 * ((index * 73) % count + 0.5) / count
    position = np.column_stack(
        (radius * np.cos(angle), radius * np.sin(angle), np.full(count, 0.5))
    )
    velocity = np.column_stack(
        (
            np.cos(angle) - 0.25 * np.sin(angle),
            np.sin(angle) + 0.25 * np.cos(angle),
            np.zeros(count),
        )
    )
    if kind == "ou":
        position[:] = (1.5, 0.0, 0.5)
        velocity[:] = (0.1, 0.2, -0.3)
    source = RealizedTableSource(
        name="particles",
        particle_id=np.arange(101, 101 + count, dtype="<i8"),
        release_time_s=np.zeros(count),
        position_m=position,
        velocity_m_s=velocity,
        charge_number=np.zeros(count),
        mass_kg=np.full(count, 2.0),
        drag_diameter_m=np.ones(count),
        contact_radius_m=np.zeros(count),
        electrostatic_radius_m=np.full(count, 1e-9),
        displaced_volume_m3=np.zeros(count),
        model_weight=np.ones(count),
        material_id=np.zeros(count, dtype="<i4"),
        state_basis="cartesian_xyz",
    )
    settings = _settings("particles")
    settings["case"] = {"name": f"measurement_{kind}_{count}"}
    settings["resources"] = {"memory_limit_mb": 512}
    settings["output"] = {
        "trajectories": None,
        "probes": {
            "particle_ids": list(range(101, 117)),
            "schedule": {"explicit_times_s": [0.0, 0.2, 0.4, 0.8, 1.2]},
        },
    }
    bundle = replace(bundle, sources=(source,))
    if kind == "ou":
        properties = {
            "mass_kg": 2.0,
            "drag_diameter_m": 1.0,
            "electrostatic_radius_m": 1e-9,
            "displaced_volume_m3": 0.0,
        }
        settings["physics"].update(
            drag={
                "model": "prescribed_linear_friction",
                "revision": "prescribed_linear_friction_v1",
                "gas_velocity_field": "u",
                "friction_coefficient_field": "friction",
                "particle_properties": properties,
            },
            noise={
                "model": "prescribed_force_diffusion",
                "revision": "prescribed_force_diffusion_midpoint_3d_v1",
                "force_spectral_density_field": "D",
                "interval_tree_depth": 2,
                "adaptive_max_depth": 4,
                "particle_properties": properties,
            },
        )
        settings["solver"]["integrator"] = "ou_langevin"
        settings["time"] = {"start_s": 0.0, "end_s": 0.3, "dt_s": 0.02}
        settings["output"]["probes"]["schedule"] = {"explicit_times_s": [0.0, 0.1, 0.3]}
        layout = RegularLayout(
            "background", np.array([1.0, 2.0]), np.array([0.0, 1.0]), np.ones((1, 1), dtype="u1")
        )
        fields = (
            FieldData(
                "u", "background", "node", ("r", "z"), "axisymmetric_rz", np.zeros((4, 2)), "m/s"
            ),
            FieldData(
                "friction",
                "background",
                "node",
                ("value",),
                "scalar",
                np.full((4, 1), 6.0),
                "kg/s",
            ),
            FieldData(
                "D", "background", "node", ("value",), "scalar", np.full((4, 1), 0.2), "N^2*s"
            ),
        )
        bundle = replace(bundle, layouts=(layout,), fields=fields)
    case = create_case(bundle, settings, directory / "input")
    return case.case_path


def _ou_reference(result_path: Path) -> dict[str, object]:
    result = open_result(result_path)
    assert (
        result.read_boundary_events().time_s.size == result.read_failure_events().time_s.size == 0
    )
    final = result.read_final()
    sample = np.column_stack((final.position_m, final.velocity_m_s))
    gamma, theta, duration = 3.0, 0.2 / (2 * 6.0 * 2.0), 0.3
    decay = math.exp(-gamma * duration)
    initial_x, initial_v = np.array([1.5, 0.0, 0.5]), np.array([0.1, 0.2, -0.3])
    mean = np.concatenate((initial_x + initial_v * (1 - decay) / gamma, initial_v * decay))
    qvv = theta * (1 - decay**2)
    qxv = theta * (1 - decay) ** 2 / gamma
    qxx = 2 * theta / gamma * (duration - 2 * (1 - decay) / gamma + (1 - decay**2) / (2 * gamma))
    covariance = np.block([[qxx * np.eye(3), qxv * np.eye(3)], [qxv * np.eye(3), qvv * np.eye(3)]])
    mean_se = np.sqrt(np.diag(covariance) / len(sample))
    covariance_se = np.sqrt(
        (covariance**2 + np.outer(np.diag(covariance), np.diag(covariance))) / (len(sample) - 1)
    )
    normalized_mean_error = np.abs(sample.mean(axis=0) - mean) / mean_se
    normalized_covariance_error = np.abs(np.cov(sample, rowvar=False) - covariance) / covariance_se
    assert np.all(normalized_mean_error <= 7) and np.all(normalized_covariance_error <= 7)
    return {
        "reference": "constant-coefficient joint OU endpoint means/full 6x6 covariance",
        "mean_max_sampling_SE": float(normalized_mean_error.max()),
        "covariance_max_sampling_SE": float(normalized_covariance_error.max()),
        "acceptance_sampling_SE": 7,
        "boundary_and_failure_events": 0,
        "scope": "Gaussian ensemble check at macro endpoint; no interior exact OU passage claim",
    }


def _worker(args) -> None:
    rss_before = process_memory_bytes()
    started = time.perf_counter()
    case = load_case(args.case)
    loaded = time.perf_counter()
    check_case(case, workers=args.workers)
    checked = time.perf_counter()
    simulate(case, args.output, workers=args.workers)
    simulated = time.perf_counter()
    result = open_result(args.output)
    opened = time.perf_counter()
    rss_after = process_memory_bytes()
    result.verify_contents()
    reference = (
        _analytic_capture(args.output, args.case.parent / "case.h5")
        if args.kind == "cylinder"
        else _ou_reference(args.output)
    )
    manifest = result.manifest_document()
    report = {
        "kind": args.kind,
        "workers": args.workers,
        "particles": int(result.read_final().particle_id.size),
        "load_s": loaded - started,
        "check_s": checked - loaded,
        "simulate_s": simulated - checked,
        "open_s": opened - simulated,
        "public_end_to_end_s": opened - started,
        "verification_and_digest_s": None,
        "process_peak_RSS_before_bytes": rss_before[0],
        "process_peak_RSS_after_bytes": rss_after[0],
        "process_RSS_after_bytes": rss_after[1],
        "RSS_source": rss_after[2],
        "RSS_scope": "parent process only; parallel workers are not included",
        "owned_memory_plan": manifest["memory_plan"],
        "science_sha256": scientific_payload_digest(result),
        "reference": reference,
        "result_bytes": directory_bytes(args.output),
        "case_sha256": file_sha256(args.case),
        "data_sha256": file_sha256(args.case.parent / "case.h5"),
    }
    report["verification_and_digest_s"] = time.perf_counter() - opened
    args.receipt.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--case", type=Path)
    parser.add_argument("--kind", choices=("cylinder", "ou"))
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--receipt", type=Path)
    args = parser.parse_args()
    if args.case is not None:
        _worker(args)
        return
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=False)
    observations = []
    source_map = {str(path): file_sha256(path) for path in Path("src").rglob("*.py")}
    for kind in ("cylinder", "ou"):
        cache = Path(tempfile.mkdtemp(prefix=f"cp_xyz_{kind}_"))
        for count in (512, 4096):
            case = _case(root, kind, count)
            specifications = (
                [(1, "empty_cache"), (1, "populated_cache")]
                if count == 512
                else [(1, "populated_cache"), (2, "populated_cache")]
            )
            group = []
            for ordinal, (workers, cache_state) in enumerate(specifications):
                label = f"{kind}_{count}_{workers}_{ordinal}"
                receipt = root / f"{label}.json"
                environment = dict(os.environ, NUMBA_CACHE_DIR=str(cache))
                started = time.perf_counter()
                process = subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        "evidence.rz_xyz_2026_11_26.xyz_measurement",
                        "--case",
                        str(case),
                        "--kind",
                        kind,
                        "--workers",
                        str(workers),
                        "--output",
                        str(root / label),
                        "--receipt",
                        str(receipt),
                    ],
                    env=environment,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                )
                (root / f"{label}.log").write_text(
                    process.stdout + process.stderr, encoding="utf-8"
                )
                assert process.returncode == 0, f"{label}: {process.stderr}"
                row = json.loads(receipt.read_text(encoding="utf-8"))
                row.update(
                    cache_state=cache_state,
                    cache_directory=str(cache),
                    subprocess_wall_s=time.perf_counter() - started,
                )
                observations.append(row)
                group.append(row)
            assert group[0]["science_sha256"] == group[1]["science_sha256"]
    assert source_map == {str(path): file_sha256(path) for path in Path("src").rglob("*.py")}
    report = {
        "status": "passed",
        "scope": "local bounded XYZ workload; shared host load; no portable threshold, speedup or full-scale qualification",
        "machine": machine_metadata(driver_path=Path(__file__)),
        "source_sha256": source_map,
        "record_digest_revision": "public_result_record_stream_v1",
        "worker_and_cache_science_identity": "passed for each same-case pair",
        "observations": observations,
    }
    (root / "measurement.json").write_text(
        json.dumps(report, indent=2, allow_nan=False), encoding="utf-8"
    )
    print(json.dumps({"status": "passed", "runs": len(observations)}))


if __name__ == "__main__":
    main()
