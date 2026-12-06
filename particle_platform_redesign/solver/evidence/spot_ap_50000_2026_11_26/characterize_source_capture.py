"""Describe near-source numerical capture from existing A/P public results.

The distance/time cuts answer a descriptive question, not an accuracy or
physical-adhesion acceptance test. No trajectories are recomputed.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from chamber_particles import open_result
from chamber_particles.lifecycle import ESCAPED, STUCK

CENTER_XYZ_M = np.asarray((0.160, 0.0, 0.0245))
CENTER_RZ_M = CENTER_XYZ_M[[0, 2]]
RADII_MM = (3.0, 5.0, 10.0, 20.0)
AGES_US = (10.0, 20.0, 50.0, 100.0)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rows_for(ids: np.ndarray, query: np.ndarray) -> np.ndarray:
    rows = np.searchsorted(ids, query)
    if np.any(rows >= ids.size) or not np.array_equal(ids[rows], query):
        raise ValueError("observed ID outside fixed released population")
    return rows


def distance(position: np.ndarray) -> np.ndarray:
    center = CENTER_XYZ_M if position.shape[1] == 3 else CENTER_RZ_M
    return np.linalg.norm(position - center, axis=1)


def count(mask: np.ndarray) -> dict:
    return {"count": int(mask.sum()), "percent_of_released": float(100 * mask.mean())}


def observe(maximum: np.ndarray, first_outside: np.ndarray, rows, position, age) -> None:
    finite = np.isfinite(position).all(axis=1)
    selected = rows[finite]
    distances = distance(position[finite])
    np.maximum.at(maximum, selected, distances)
    outside = distances > 0.005
    observed_age = np.broadcast_to(age, (len(rows),))[finite]
    np.minimum.at(first_outside, selected[outside], observed_age[outside])


def read_case(path: Path) -> dict:
    result = open_result(path)
    context, final = result.read_context(), result.read_final()
    ids, n = final.particle_id, len(final.particle_id)
    if n != 50000 or not np.isin(final.lifecycle, (STUCK, ESCAPED)).all():
        raise ValueError("expected the complete terminal 50000-particle main cohort")
    releases = result.read_release_events()
    release_age = np.full(n, np.nan)
    if len(releases.time_s) != n or np.unique(releases.particle_id).size != n:
        raise ValueError("release coverage is incomplete")
    release_age[rows_for(ids, releases.particle_id)] = releases.time_s
    if np.any(release_age != 0):
        raise ValueError("this bound spot experiment has all releases at zero")
    terminal_age = np.full(n, np.nan)
    terminal_position = np.full_like(final.position_m, np.nan)
    terminal_boundary = np.full(n, -1, dtype=np.int32)
    outcome = np.full(n, "", dtype="U12")
    maximum, first_outside = np.zeros(n), np.full(n, np.inf)
    for batch in result.iter_boundary_event_batches(batch_rows=8192):
        if not np.all(batch.interaction_kind == "wall"):
            raise ValueError("this readout does not infer flight across topology jumps")
        rows = rows_for(ids, batch.particle_id)
        age = batch.time_s - release_age[rows]
        observe(maximum, first_outside, rows, batch.position_m, age)
        observe(maximum, first_outside, rows, batch.position_post_m, age)
        ended = np.isin(batch.outcome, ("stuck", "escaped"))
        terminal_rows = rows[ended]
        if (
            np.unique(terminal_rows).size != terminal_rows.size
            or np.isfinite(terminal_age[terminal_rows]).any()
        ):
            raise ValueError("duplicate terminal event")
        terminal_age[terminal_rows] = age[ended]
        terminal_position[terminal_rows] = batch.position_m[ended]
        terminal_boundary[terminal_rows] = batch.boundary_id[ended]
        outcome[terminal_rows] = batch.outcome[ended]
    if not np.isfinite(terminal_age).all() or not np.isfinite(terminal_position).all():
        raise ValueError("missing terminal event time or location")
    if not np.array_equal(outcome == "stuck", final.lifecycle == STUCK):
        raise ValueError("terminal ledger differs from final lifecycle")
    frame_count = 0
    for frame in result.iter_frames():
        rows = rows_for(ids, frame.particle_id)
        observe(maximum, first_outside, rows, frame.position_m, frame.time_s - release_age[rows])
        frame_count += 1
    end_distance = distance(terminal_position)
    stopped = outcome == "stuck"
    near = end_distance <= 0.005
    early = terminal_age <= 50e-6
    masks = {
        "early_near_capture": stopped & near & early,
        "late_near_capture": stopped & near & ~early,
        "far_capture": stopped & ~near,
        "escaped": outcome == "escaped",
    }
    if not np.all(sum(mask.astype(int) for mask in masks.values()) == 1):
        raise ValueError("classification is not an exhaustive disjoint partition")
    departed = maximum > 0.005
    if np.any((masks["far_capture"] | masks["escaped"]) & ~departed):
        raise ValueError("far terminal fate must itself confirm departure")
    sensitivities = [
        {
            "radius_mm": radius,
            "max_age_us": age,
            **count(stopped & (end_distance <= radius * 1e-3) & (terminal_age <= age * 1e-6)),
        }
        for radius in RADII_MM
        for age in AGES_US
    ]
    near_times = terminal_age[stopped & near]
    document = {
        "result": str(path.resolve()),
        "manifest_sha256": sha256(path / "run.json"),
        "canonical_data_content_hash": context.data_content_hash,
        "state_basis": context.state_basis,
        "particles": n,
        "saved_frames": frame_count,
        "distance_measure": "Euclidean XYZ ball"
        if result.state_dimension == 3
        else "meridional RZ neighborhood, annular when revolved; not an XYZ ball",
        "primary_partition": {key: count(mask) for key, mask in masks.items()},
        "all_near_capture": count(stopped & near),
        "near_capture_median_age_us": float(np.median(near_times) * 1e6),
        "observed_departure": {
            "ever_observed_outside_5mm": count(departed),
            "observed_outside_by_50us": count(first_outside <= 50e-6),
            "early_near_capture_after_observed_departure": count(
                masks["early_near_capture"] & departed
            ),
            "late_near_capture_after_observed_departure": count(
                masks["late_near_capture"] & departed
            ),
            "early_near_capture_without_observed_departure": count(
                masks["early_near_capture"] & ~departed
            ),
            "remaining_late_near_capture_without_observed_departure": count(
                masks["late_near_capture"] & ~departed
            ),
            "meaning": "A saved position or exact boundary event confirms being outside; unobserved intervening excursions are not excluded. These overlap terminal-local classifications.",
        },
        "early_near_boundary_counts": {
            str(int(boundary)): int(
                np.count_nonzero(masks["early_near_capture"] & (terminal_boundary == boundary))
            )
            for boundary in np.unique(terminal_boundary[masks["early_near_capture"]])
        },
        "sensitivity": sensitivities,
        "coverage": {
            "unique_terminal_events": int(np.isfinite(terminal_age).sum()),
            "failure_events": result.manifest_document()["counts"]["failure_events"],
        },
    }
    if result.state_dimension == 3:
        rz = np.column_stack(
            (np.hypot(terminal_position[:, 0], terminal_position[:, 1]), terminal_position[:, 2])
        )
        projected_near = np.linalg.norm(rz - CENTER_RZ_M, axis=1) <= 0.005
        document["projected_rz_looks_near_but_not_true_xyz_near_capture"] = count(
            stopped & projected_near & ~near
        )
        document["early_capture_with_projected_rz_distance_5mm"] = count(
            stopped & projected_near & early
        )
    return document


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    cases = {}
    for case in "AP":
        for mode in ("xyz", "rz"):
            print(f"Reading saved {case}/{mode}", flush=True)
            path = args.root / "cases" / f"case{case}" / "main" / mode / "h0p5us_d2" / "result"
            cases[f"{case}_{mode}"] = read_case(path)
    report = {
        "revision": "spot_near_source_capture_v1",
        "script_sha256": sha256(Path(__file__)),
        "source_center_xyz_m": CENTER_XYZ_M.tolist(),
        "source_ball_radius_m": 0.0005,
        "primary_radius_mm": 5.0,
        "primary_max_age_us": 50.0,
        "threshold_role": "descriptive, declared for this question; not a physical law or numerical acceptance threshold",
        "cases": cases,
        "new_simulation_performed": False,
        "limits": [
            "Numerical stuck is not independently validated physical adhesion",
            "Observed departure is not exact continuous-path first exit",
            "No new numerical convergence qualification of this spatial metric",
        ],
    }
    (args.output / "summary.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    with (args.output / "sensitivity.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=("case_mode", "radius_mm", "max_age_us", "count", "percent_of_released"),
        )
        writer.writeheader()
        for name, case in cases.items():
            writer.writerows({"case_mode": name, **row} for row in case["sensitivity"])
    print(
        json.dumps(
            {
                key: {
                    "partition": value["primary_partition"],
                    "departure": value["observed_departure"],
                }
                for key, value in cases.items()
            },
            ensure_ascii=False,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
