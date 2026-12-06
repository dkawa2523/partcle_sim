"""Execute the preregistered, case-bound A/P XYZ h/depth/seed study.

This external evidence script uses public input, execution and result clients.
It does not change physics, generate a native reference or provide a new runner.
Invoke as ``uv run --locked python -m evidence.rz_xyz_2026_11_26.ap_xyz_sensitivity``.
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import time
from datetime import UTC, datetime
from functools import cache
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from tests.performance.process_memory import directory_bytes, file_sha256, machine_metadata

from chamber_particles import check_case, load_case, open_result, simulate
from chamber_particles.lifecycle import ACTIVE, NAMES, STUCK
from chamber_particles_tools.analysis import summarize_result
from chamber_particles_tools.selection import select_result

SOLVER = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT = SOLVER / ".artifacts/rz_xyz_goal_2026_11_26/ap_xyz_sensitivity"


def _write(path: Path, value: object) -> None:
    path.write_text(
        json.dumps(value, indent=2, allow_nan=False, default=str) + "\n", encoding="utf-8"
    )


def _read(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


@cache
def _student_quantile(probability: float, degrees: int) -> float:
    """Invert the integer-df t CDF through its finite cosine-integral recurrence."""
    coefficient = math.gamma((degrees + 1) / 2) / (math.sqrt(math.pi) * math.gamma(degrees / 2))
    lower, upper = 0.0, math.pi / 2
    for _ in range(64):
        angle = (lower + upper) / 2
        previous_even, previous_odd = angle, math.sin(angle)
        for power in range(2, degrees):
            integral = math.sin(angle) * math.cos(angle) ** (power - 1) / power
            if power % 2 == 0:
                previous_even = integral + (power - 1) / power * previous_even
            else:
                previous_odd = integral + (power - 1) / power * previous_odd
        integral = previous_even if degrees % 2 else previous_odd
        if 0.5 + coefficient * integral < probability:
            lower = angle
        else:
            upper = angle
    return math.sqrt(degrees) * math.tan((lower + upper) / 2)


def _source_map() -> dict[str, str]:
    paths = [SOLVER / "uv.lock", SOLVER / "pyproject.toml", Path(__file__)]
    paths.extend(sorted((SOLVER / "src").rglob("*.py")))
    paths.append(SOLVER / "tests/performance/process_memory.py")
    return {path.relative_to(SOLVER).as_posix(): file_sha256(path) for path in paths}


def _guard(output: Path) -> None:
    before = _read(output / "source_before.json")
    actual = _source_map()
    if actual != before["source_map"]:
        _write(output / f"source_changed_{time.time_ns()}.json", {"source_map": actual})
        raise RuntimeError("frozen execution source changed; retained results must not be mixed")
    if file_sha256(output / "plan.json") != before["plan_sha256"]:
        raise RuntimeError("preregistered plan changed")


def _input_path(output: Path, tag: str, profile: str, seed: int) -> Path:
    return output / "runs" / tag / profile / f"seed{seed}" / "case.yaml"


def prepare(output: Path) -> None:
    plan = _read(output / "plan.json")
    if (output / "source_before.json").exists():
        raise FileExistsError("source_before already published; use the recorded inputs")
    source = {
        "recorded_utc": datetime.now(UTC).isoformat(),
        "plan_sha256": file_sha256(output / "plan.json"),
        "source_map": _source_map(),
        "environment": machine_metadata(driver_path=Path(__file__)),
        "git_head": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=SOLVER, text=True
        ).strip(),
        "git_dirty": subprocess.check_output(["git", "status", "--short"], cwd=SOLVER, text=True),
    }
    checks = []
    for tag in plan["cases"]:
        binding = plan["inputs"][tag]
        base_path = Path(binding["case_yaml"])
        if file_sha256(base_path) != "sha256:" + binding["case_yaml_sha256"]:
            raise ValueError(f"bound case YAML changed: {tag}")
        base = load_case(base_path)
        if file_sha256(base.data_path) != "sha256:" + binding["canonical_file_sha256"]:
            raise ValueError(f"bound canonical file changed: {tag}")
        for profile in plan["profiles"]:
            for seed in plan["seeds"]:
                settings = yaml.safe_load(base_path.read_text(encoding="utf-8"))
                settings["case"].update(
                    name=f"case{tag}_xyz_sensitivity_{profile['name']}_s{seed}",
                    data_path=str(base.data_path),
                )
                settings["time"].update(end_s=plan["window_s"][1], dt_s=profile["dt_s"])
                settings["solver"]["seed"] = seed
                settings["physics"]["noise"].update(
                    interval_tree_depth=profile["base_depth"],
                    adaptive_max_depth=profile["adaptive_max_depth"],
                )
                settings["output"]["trajectories"]["schedule"] = {
                    "explicit_times_s": binding["observation_times_s"]
                }
                path = _input_path(output, tag, profile["name"], seed)
                path.parent.mkdir(parents=True, exist_ok=False)
                path.write_text(yaml.safe_dump(settings, sort_keys=False), encoding="utf-8")
                if seed == plan["seeds"][0]:
                    report = check_case(load_case(path), workers=1)
                    checks.append(
                        {
                            "case": tag,
                            "profile": profile["name"],
                            "status": report.status,
                            "particles": report.particle_count,
                            "planned_memory_bytes": report.planned_memory_bytes,
                        }
                    )
    if _source_map() != source["source_map"]:
        raise RuntimeError("source changed during preparation; no source freeze recorded")
    _write(output / "source_before.json", source)
    _write(output / "preparation_checks.json", checks)
    print(
        json.dumps({"operation": "prepare", "profiles_checked": len(checks), "run_inputs": 80}),
        flush=True,
    )


def _distribution(values: np.ndarray) -> dict[str, object] | None:
    if values.size == 0:
        return None
    return {
        "mean": float(values.mean()),
        **dict(
            zip(
                ("p10", "p50", "p90"), map(float, np.quantile(values, [0.1, 0.5, 0.9])), strict=True
            )
        ),
    }


def _observe(
    output: Path, plan: dict[str, Any], tag: str, profile: dict[str, Any], seed: int, elapsed: float
) -> dict[str, Any]:
    path = _input_path(output, tag, profile["name"], seed)
    result = open_result(path.parent / "result")
    result.verify_contents()
    cohort = select_result(result)
    final = cohort.final
    if final.particle_id.size != 287 or not np.all(final.model_weight == 1):
        raise RuntimeError("full realized cohort or weight changed")
    if not np.array_equal(final.particle_id, np.arange(1, 288)):
        raise RuntimeError("particle IDs changed")
    analysis = summarize_result(cohort)
    _write(path.parent / "analysis.json", analysis)
    events = result.read_boundary_events()
    terminal = np.isin(events.outcome, ["stuck", "held", "escaped"])
    terminal_ids, terminal_times = events.particle_id[terminal], events.time_s[terminal]
    if np.unique(terminal_ids).size != terminal_ids.size:
        raise RuntimeError("a particle has repeated terminal events")
    release = result.read_release_events()
    if not np.array_equal(np.sort(release.particle_id), final.particle_id) or not np.all(
        release.time_s == 0
    ):
        raise RuntimeError("release cohort or time changed")
    failures = result.read_failure_events()
    horizon = plan["window_s"][1]
    lifetime = np.full(final.particle_id.size, horizon)
    lifetime[np.searchsorted(final.particle_id, terminal_ids)] = terminal_times
    capture = events.outcome == "stuck"
    captures = events.time_s[capture]
    clock = np.asarray(plan["inputs"][tag]["observation_times_s"])
    boundaries = np.unique(cohort.context.geometry.boundary.boundary_id).tolist()
    scalar: dict[str, float | None] = {
        f"fate.{name}": float(np.count_nonzero(final.lifecycle == code) / 287)
        for code, name in NAMES.items()
    }
    scalar.update(
        {
            f"capture_boundary.{boundary}": float(
                np.count_nonzero(capture & (events.boundary_id == boundary)) / 287
            )
            for boundary in boundaries
        }
    )
    scalar["restricted_active_time_s"] = float(lifetime.mean())
    scalar["capture_median_s"] = None if captures.size == 0 else float(np.median(captures))
    frames = []
    for frame in result.iter_frames():
        active = frame.lifecycle == ACTIVE
        finite = np.isfinite(frame.velocity_m_s).all(axis=1) & np.isfinite(frame.charge_number)
        if not finite[active].all():
            raise RuntimeError("active frame has nonfinite physical state")
        expected = 287 - int(np.count_nonzero(terminal_times <= frame.time_s))
        if failures.particle_id.size == 0 and int(active.sum()) != expected:
            raise RuntimeError("saved active frame disagrees with release/terminal ledger")
        frames.append(
            {
                "time_s": frame.time_s,
                "active_count": int(active.sum()),
                "speed_m_s": _distribution(np.linalg.norm(frame.velocity_m_s[active], axis=1)),
                "charge_number": _distribution(frame.charge_number[active]),
            }
        )
    if not np.array_equal(np.asarray([row["time_s"] for row in frames]), clock):
        raise RuntimeError("requested observation clocks were not preserved")
    manifest = result.manifest_document()
    expected_macro = round(horizon / profile["dt_s"])
    if (
        manifest["counts"]["macro_steps"] != expected_macro
        or manifest["time"]["field_snapshot_splits_s"]
    ):
        raise RuntimeError("declared independent macro refinement was not executed")
    row = {
        "case": tag,
        "profile": profile["name"],
        "dt_s": profile["dt_s"],
        "base_depth": profile["base_depth"],
        "adaptive_max_depth": profile["adaptive_max_depth"],
        "seed": seed,
        "seconds": elapsed,
        "result_bytes": directory_bytes(path.parent / "result"),
        "case_yaml_sha256": file_sha256(path),
        "source_before_sha256": file_sha256(output / "source_before.json"),
        "run_manifest_sha256": file_sha256(path.parent / "result/run.json"),
        "source_result": result.source_identity(),
        "counts": manifest["counts"],
        "fate_counts": manifest["lifecycle_counts"],
        "failure_reason_counts": manifest["failure_reason_counts"],
        "macro_grid_revision": manifest["macro_grid_revision"],
        "actual_time": manifest["time"],
        "event_refinement": manifest["event_refinement"],
        "boundary_interactions": manifest["boundary_interactions"],
        "scalar_metrics": scalar,
        "capture_time_s": _distribution(captures),
        "capture_time_by_boundary_s": {
            str(b): _distribution(events.time_s[capture & (events.boundary_id == b)])
            for b in boundaries
        },
        "active_fraction": [
            float(np.count_nonzero(terminal_times > t) + 287 - terminal_ids.size) / 287
            for t in clock
        ],
        "capture_cdf": [float(np.count_nonzero(captures <= t)) / 287 for t in clock],
        "frames": frames,
        "verification": result.verification_document(),
    }
    _write(path.parent / "observation.json", row)
    if failures.particle_id.size or manifest["lifecycle_counts"]["failed"]:
        raise RuntimeError(
            f"scientific particle failure: {path.parent}; matrix stopped with evidence retained"
        )
    if len(terminal_ids) != int(np.count_nonzero(np.isin(final.lifecycle, [STUCK, 3, 5]))):
        raise RuntimeError("terminal population ledger incomplete")
    return row


def run(output: Path, tag: str, *, limit: int | None) -> None:
    plan = _read(output / "plan.json")
    rows = []
    executed = 0
    try:
        for profile in plan["profiles"]:
            for seed in plan["seeds"]:
                _guard(output)
                path = _input_path(output, tag, profile["name"], seed)
                observation = path.parent / "observation.json"
                if observation.exists():
                    prior = _read(observation)
                    if prior["fate_counts"]["failed"]:
                        raise RuntimeError(
                            "retained scientific failure prevents matrix continuation"
                        )
                    if prior["case_yaml_sha256"] != file_sha256(path) or prior[
                        "run_manifest_sha256"
                    ] != file_sha256(path.parent / "result/run.json"):
                        raise RuntimeError("retained run identity changed")
                    rows.append(prior)
                    continue
                if limit is not None and executed >= limit:
                    return
                case = load_case(path)
                expected = plan["inputs"][tag]["canonical_content_hash"]
                if case.content_hash != expected:
                    raise RuntimeError("canonical input identity changed")
                begin = time.perf_counter()
                simulate(case, path.parent / "result", workers=1)
                elapsed = time.perf_counter() - begin
                row = _observe(output, plan, tag, profile, seed, elapsed)
                _guard(output)
                rows.append(row)
                executed += 1
                _write(output / f"runs_{tag}.json", rows)
                print(
                    json.dumps(
                        {
                            "case": tag,
                            "profile": profile["name"],
                            "seed": seed,
                            "seconds": round(elapsed, 3),
                            "counts": row["fate_counts"],
                        }
                    ),
                    flush=True,
                )
    finally:
        _write(
            output / f"source_after_{tag}.json",
            {"source_map": _source_map(), "recorded_utc": datetime.now(UTC).isoformat()},
        )


def _ensemble(values: list[float | None]) -> dict[str, Any]:
    array = np.asarray([value for value in values if value is not None], dtype=float)
    if array.size == 0:
        return {
            "replicas": 0,
            "mean": None,
            "sd": None,
            "se": None,
            "approximate_ci95": None,
            "contrast_marginal_halfwidth": None,
        }
    mean = float(array.mean())
    sd = float(array.std(ddof=1)) if array.size > 1 else None
    se = sd / np.sqrt(array.size) if sd is not None else None
    half95 = float(_student_quantile(0.975, int(array.size - 1)) * se) if se is not None else None
    half975 = float(_student_quantile(0.9875, int(array.size - 1)) * se) if se is not None else None
    return {
        "replicas": int(array.size),
        "mean": mean,
        "sd": sd,
        "se": se,
        "min": float(array.min()),
        "max": float(array.max()),
        "approximate_ci95": None if half95 is None else [mean - half95, mean + half95],
        "contrast_marginal_halfwidth": half975,
    }


def _budget(name: str, plan: dict[str, Any]) -> float:
    budgets = plan["provisional_screening_budgets"]
    if name.startswith(("fate.", "capture_boundary.")):
        return budgets["final_fate_and_each_boundary_capture_fraction_absolute"]
    return budgets[
        "restricted_active_time_absolute_s"
        if name == "restricted_active_time_s"
        else "conditional_capture_median_absolute_s"
    ]


def _contrast(left: dict[str, Any], right: dict[str, Any], plan: dict[str, Any]) -> dict[str, Any]:
    metrics: dict[str, dict[str, Any]] = {}
    for key, a in left["scalar_metrics"].items():
        b = right["scalar_metrics"][key]
        budget = _budget(key, plan)
        if a["mean"] is None or b["mean"] is None:
            metrics[key] = {"point_screen": "NOT_TESTED", "reason": "no conditional observations"}
            continue
        delta = b["mean"] - a["mean"]
        uncertainty = a["contrast_marginal_halfwidth"] + b["contrast_marginal_halfwidth"]
        metrics[key] = {
            "right_minus_left": delta,
            "absolute_budget": budget,
            "point_screen": "PASS" if abs(delta) <= budget else "FAIL",
            "approximate_pointwise_difference_interval": [delta - uncertainty, delta + uncertainty],
            "seed_precision_resolved_within_margin": abs(delta) + uncertainty <= budget,
        }
    curves = {}
    for key in ("active_fraction", "capture_cdf"):
        delta = np.asarray(right[key]["mean"]) - np.asarray(left[key]["mean"])
        index = int(np.argmax(np.abs(delta)))
        curves[key] = {
            "max_abs_mean_change": float(abs(delta[index])),
            "clock_index": index,
            "mean_change": delta.tolist(),
        }
    return {
        "primary_metrics": metrics,
        "curves": curves,
        "provisional_point_screen": "PASS"
        if all(m["point_screen"] == "PASS" for m in metrics.values())
        else "FAIL",
        "all_seed_precision_resolved": all(
            m.get("seed_precision_resolved_within_margin", False) for m in metrics.values()
        ),
        "qualification": "provisional pointwise screening; no formal simultaneous equivalence or native-accuracy claim",
    }


def summarize(output: Path) -> None:
    _guard(output)
    plan = _read(output / "plan.json")
    cases = {}
    for tag in plan["cases"]:
        profiles = {}
        for profile in plan["profiles"]:
            rows = [
                _read(_input_path(output, tag, profile["name"], seed).parent / "observation.json")
                for seed in plan["seeds"]
            ]
            scalar = {
                key: _ensemble([row["scalar_metrics"][key] for row in rows])
                for key in rows[0]["scalar_metrics"]
            }
            curves = {}
            for key in ("active_fraction", "capture_cdf"):
                samples = np.asarray([row[key] for row in rows])
                curves[key] = {
                    "mean": samples.mean(axis=0).tolist(),
                    "sd": samples.std(axis=0, ddof=1).tolist(),
                    "se": (samples.std(axis=0, ddof=1) / np.sqrt(len(rows))).tolist(),
                }
            frames = []
            for index, time_s in enumerate(plan["inputs"][tag]["observation_times_s"]):
                frame = {
                    "time_s": time_s,
                    "active_count": _ensemble(
                        [float(row["frames"][index]["active_count"]) for row in rows]
                    ),
                }
                for quantity in ("speed_m_s", "charge_number"):
                    frame[quantity] = {
                        stat: _ensemble(
                            [
                                None
                                if row["frames"][index][quantity] is None
                                else row["frames"][index][quantity][stat]
                                for row in rows
                            ]
                        )
                        for stat in ("mean", "p10", "p50", "p90")
                    }
                frames.append(frame)
            profiles[profile["name"]] = {
                "scalar_metrics": scalar,
                **curves,
                "frames": frames,
                "total_failures": sum(row["fate_counts"]["failed"] for row in rows),
                "seeds": plan["seeds"],
                "run_observations": [
                    str(_input_path(output, tag, profile["name"], seed).parent / "observation.json")
                    for seed in plan["seeds"]
                ],
            }
        pairs = plan["comparisons"]["separate_resolution_axes"]
        contrasts = {f"{a}__{b}": _contrast(profiles[a], profiles[b], plan) for a, b in pairs}
        anchor = plan["comparisons"]["anchor"]
        anchors = {
            name: _contrast(profile, profiles[anchor], plan)
            for name, profile in profiles.items()
            if name != anchor
        }
        cases[tag] = {
            "profiles": profiles,
            "separate_axis_contrasts": contrasts,
            "finest_anchor_contrasts": anchors,
        }
    summary = {
        "scope": plan["scope"],
        "plan_sha256": file_sha256(output / "plan.json"),
        "runs": 80,
        "cases": cases,
        "qualified_native_parity": "NOT_TESTED",
        "absolute_numerical_error_bound": "NOT_TESTED",
        "uncertainty_limits": [
            *plan["qualification_limits"],
            "Zero empirical seed variance is not a probability bound on unobserved rare outcomes; pointwise t intervals are not a simultaneous equivalence test.",
        ],
        "source_unchanged": True,
    }
    _write(output / "summary.json", summary)
    _write(
        output / "source_after.json",
        {"source_map": _source_map(), "recorded_utc": datetime.now(UTC).isoformat()},
    )
    print(
        json.dumps(
            {
                tag: {
                    name: {
                        key: row[key]
                        for key in ("provisional_point_screen", "all_seed_precision_resolved")
                    }
                    for name, row in case["separate_axis_contrasts"].items()
                }
                for tag, case in cases.items()
            },
            indent=2,
        ),
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("prepare", "run", "summarize"))
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--case", choices=("A", "P"), default="A")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    output = args.output.resolve()
    if args.operation == "prepare":
        prepare(output)
    elif args.operation == "run":
        run(output, args.case, limit=args.limit)
    else:
        summarize(output)


if __name__ == "__main__":
    main()
