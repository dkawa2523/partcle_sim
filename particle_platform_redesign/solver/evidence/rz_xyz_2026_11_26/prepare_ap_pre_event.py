"""Publish no-noise A/P XYZ derivatives for an explicit 3DOF native companion.

This external preparation keeps the verified RZ primitives and all deterministic
force/charge bindings. It never edits native inputs or reads a retired format.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import yaml

from chamber_particles import check_case, load_case
from chamber_particles.case_format import RealizedTableSource
from chamber_particles_tools.inputs import create_case


def prepare(
    source_path: Path, destination: Path, *, dt_s: float, native_times: Path | None = None
) -> None:
    case = load_case(source_path)
    if case.spec.motion.mode != "axisymmetric_rz_xyz":
        raise ValueError("source must be the verified XYZ A/P companion")
    if len(case.data.sources) != 1 or not isinstance(case.data.sources[0], RealizedTableSource):
        raise ValueError("the realized native A/P cohort must be a single internal table")
    source = case.data.sources[0]
    if source.particle_id.size != 287 or not np.all(source.position_m[:, 1] == 0.0):
        raise ValueError("the exact 287-row theta0=0 A/P cohort is required")
    velocity = source.velocity_m_s.copy()
    velocity[:, 1] = 1.0
    profile = {
        "purpose": "no-noise 3DOF pre-event companion; not a full stochastic comparison",
        "source_case_yaml_sha256": hashlib.sha256(source_path.read_bytes()).hexdigest(),
        "source_content_hash": case.content_hash,
        "initial_azimuth_rad": 0.0,
        "initial_azimuthal_velocity_m_s": 1.0,
        "noise": "disabled explicitly in both proposed problems",
        "deterministic_bindings": "all other A/P field, force, charge and particle properties retained",
        "wall": "unchanged XYZ companion hemisphere; comparison must report every event and lifecycle mismatch",
        "candidate_integrator": "exponential_midpoint",
        "candidate_dt_s": dt_s,
        "native_integrator": "independently selected/read back in native companion receipt",
        "window_s": [0.0, 1e-5],
        "qualification": "preparation/check only; no native or candidate accuracy claim",
    }
    provenance = json.loads(case.data.provenance_json)
    provenance["producer_metadata"]["no_noise_3dof_companion"] = profile
    settings = yaml.safe_load(source_path.read_text(encoding="utf-8"))
    settings["case"] = {"name": case.spec.name + "_no_noise_pre_event"}
    settings["physics"].pop("noise")
    settings["solver"]["integrator"] = "exponential_midpoint"
    settings["time"] = {"start_s": 0.0, "end_s": 1e-5, "dt_s": dt_s}
    times = np.linspace(0.0, 1e-5, 11).tolist()
    if native_times is not None:
        with native_times.open(encoding="utf-8-sig", newline="") as stream:
            times = sorted({float(row["time_s"]) for row in csv.DictReader(stream)} | {0.0, 1e-5})
        profile["native_observation_csv_sha256"] = hashlib.sha256(
            native_times.read_bytes()
        ).hexdigest()
        profile["observation_clock"] = (
            "exact native stored timestamps plus candidate run end; no time interpolation"
        )
    settings["output"] = {
        "trajectories": {
            "selection": "all",
            "schedule": {"explicit_times_s": times},
        }
    }
    result = create_case(
        replace(
            case.data,
            sources=(replace(source, velocity_m_s=velocity),),
            provenance_json=json.dumps(provenance),
        ),
        settings,
        destination,
        supporting_files={"correspondence.json": json.dumps(profile, indent=2).encode("utf-8")},
    )
    report = check_case(result)
    print(json.dumps({"case_path": str(result.case_path), "status": report.status, "dt_s": dt_s}))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--dt-s", type=float, required=True)
    parser.add_argument("--native-times", type=Path)
    arguments = parser.parse_args()
    prepare(
        arguments.source.resolve(),
        arguments.output.resolve(),
        dt_s=arguments.dt_s,
        native_times=arguments.native_times,
    )


if __name__ == "__main__":
    main()
