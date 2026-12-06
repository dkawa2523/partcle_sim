"""Read the registered spot-source numerical controls through public results.

Invoke with ``uv run --locked python -m
evidence.spot_ap_50000_2026_11_26.analyze_resolution --root ROOT --output NEW_JSON``.
``--include-main`` adds a comparison with the full-population dimensional effect.
This task-bound evidence consumer does not choose physics or run a solver.
"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from tests.performance.process_memory import file_sha256

from chamber_particles import load_case, open_result
from chamber_particles.lifecycle import ACTIVE, ESCAPED, FAILED, HELD, NAMES, PENDING, STUCK
from chamber_particles.time_grid import MACRO_GRID_REVISION, MacroGrid
from chamber_particles_tools.analysis.spatial import cylindrical_coordinates

from .analyze_comparison import read_result_metrics

REVISION = "spot_ap_bound_numerical_sensitivity_v1"
_H_PAIRS = (("h1us_d2", "h0p5us_d2"), ("h0p5us_d2", "h0p25us_d2"))
_D_PAIRS = (("h0p25us_d2", "h0p25us_d3"), ("h0p25us_d3", "h0p25us_d4"))


def _record(path: Path) -> dict[str, str]:
    return {"path": str(path.resolve()), "sha256": file_sha256(path)}


def _same_hash(actual: str, expected: str) -> bool:
    return actual.removeprefix("sha256:") == expected.removeprefix("sha256:")


def _select(
    entries: list[dict[str, Any]], case: str, mode: str, kind: str
) -> dict[str, dict[str, Any]]:
    selected = {
        row["profile"]: row
        for row in entries
        if (row["case"], row["mode"], row["kind"]) == (case, mode, kind)
    }
    if not selected:
        raise ValueError(f"no registered inputs: {case}/{mode}/{kind}")
    return selected


def _prepared_identity(row: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    path = Path(row["case_yaml"])
    if not _same_hash(file_sha256(path), row["case_yaml_sha256"]):
        raise ValueError(f"registered case YAML changed: {path}")
    case = load_case(path)
    if case.content_hash != row["logical_content_hash"]:
        raise ValueError(f"registered canonical identity changed: {path}")
    if not _same_hash(file_sha256(case.data_path), row["case_h5_sha256"]):
        raise ValueError(f"registered canonical bytes changed: {path}")
    settings = yaml.safe_load(path.read_text(encoding="utf-8"))
    source = case.data.sources[0]
    if len(case.data.sources) != 1 or not np.all(source.release_time_s == 0):
        raise ValueError("this experiment requires one fully released time-zero cohort")
    if not np.all(source.model_weight == 1) or source.particle_id.size != row["particles"]:
        raise ValueError("registered equal-weight population changed")
    if settings["time"]["dt_s"] != row["dt_s"] or settings["solver"]["seed"] != 31:
        raise ValueError("registered step/runtime seed changed")
    return settings, {
        "case": _record(path),
        "canonical": _record(case.data_path),
        "data_content_hash": case.content_hash,
    }


def _completed_binding(row: dict[str, Any], identity: dict, manifest: dict) -> None:
    if not _same_hash(manifest["case_file_hash"], identity["case"]["sha256"]):
        raise ValueError("completed result is not bound to the registered case")
    if manifest["data_content_hash"] != identity["data_content_hash"]:
        raise ValueError("completed result is not bound to the registered canonical input")
    expected_mode = "axisymmetric_rz_xyz" if row["mode"] == "xyz" else "axisymmetric_rz_meridional"
    if manifest["motion_mode"] != expected_mode:
        raise ValueError("registered motion mode changed")
    if manifest["status"] != "complete" or manifest["counts"]["particles"] != row["particles"]:
        raise ValueError("requested full run did not complete")
    if manifest["counts"]["failure_events"] or manifest["lifecycle_counts"]["failed"]:
        raise ValueError("scientific failures must be investigated before resolution aggregation")


def _executed_macro(row: dict[str, Any], manifest: dict) -> dict:
    actual = manifest["time"]
    if actual["dt_s"] != row["dt_s"] or actual["field_snapshot_splits_s"]:
        raise ValueError("registered static macro policy changed")
    if manifest["macro_grid_revision"] != MACRO_GRID_REVISION:
        raise ValueError("unknown executed macro-grid policy")
    if manifest["requested"]["workers"] != 8 or manifest["execution"]["worker_count"] != 8:
        raise ValueError("the registered CPU-parallel execution resource changed")
    grid = MacroGrid(actual["start_s"], actual["end_s"], actual["dt_s"])
    intervals = list(grid.intervals(actual["start_s"], actual["end_s"]))
    if len(intervals) != manifest["counts"]["macro_steps"]:
        raise ValueError("completed macro count disagrees with the bound grid")
    widths = np.asarray([right - left for left, right in intervals])
    return {
        "actual_time": actual,
        "macro_grid_revision": manifest["macro_grid_revision"],
        "reconstructed_macro_intervals": len(intervals),
        "macro_width_min_s": float(widths.min()),
        "macro_width_max_s": float(widths.max()),
        "interval_meaning": "Bound parent macro grid; individual post-event/conditional roots are not reconstructed from global counters.",
    }


def _executed_models(row: dict[str, Any], settings: dict, manifest: dict) -> dict:
    noise = settings["physics"].get("noise")
    if row["kind"] == "deterministic":
        if noise is not None or settings["solver"]["integrator"] != "exponential_midpoint":
            raise ValueError("noise-free dimensional control contains noise or a changed method")
    else:
        expected = row["base_depth"], row["adaptive_max_depth"]
        requested = noise["interval_tree_depth"], noise["adaptive_max_depth"]
        actual = manifest["brownian_interval_tree_depth"], manifest["brownian_adaptive_max_depth"]
        if requested != expected or actual != expected:
            raise ValueError("requested/executed stochastic path depths changed")
    physics = copy.deepcopy(settings["physics"])
    if "noise" in physics:
        physics["noise"].pop("interval_tree_depth")
        physics["noise"].pop("adaptive_max_depth")
    return {
        "motion": settings["motion"],
        "integrator": settings["solver"]["integrator"],
        "physics": physics,
        "boundaries": settings["boundaries"],
        "source_selection": settings["sources"],
    }


def _executed_observations(row: dict[str, Any], metrics: Any) -> dict:
    if not np.array_equal(metrics.particle_id, np.arange(1, row["particles"] + 1)):
        raise ValueError("stable full particle IDs changed")
    coverage = metrics.document["coverage"]
    if not coverage["saved_active_coverage_complete"] or coverage["missing_lifetime_particles"]:
        raise ValueError("saved active or terminal-lifetime coverage is incomplete")
    if not np.all(metrics.release_time_s == 0) or not np.all(metrics.model_weight == 1):
        raise ValueError("executed source release/weight differs from the registered problem")
    observed = np.asarray(metrics.document["curves"]["time_s"])
    requested = _clock(row)
    if not np.isin(requested, observed).all():
        raise ValueError("requested observation clocks were not preserved")
    return {
        "observed_times_s": observed.tolist(),
        "additional_observation_times_s": observed[~np.isin(observed, requested)].tolist(),
    }


def _load(row: dict[str, Any]) -> tuple[Any, dict[str, Any]]:
    settings, identity = _prepared_identity(row)
    result = open_result(Path(row["result_path"]))
    result.verify_contents()
    manifest = result.manifest_document()
    _completed_binding(row, identity, manifest)
    macro = _executed_macro(row, manifest)
    equation = _executed_models(row, settings, manifest)
    metrics = read_result_metrics(Path(row["result_path"]))
    evidence = {
        **identity,
        **macro,
        **_executed_observations(row, metrics),
        "source_result": result.source_identity(),
        "manifest": _record(Path(row["result_path"]) / "run.json"),
        "counts": manifest["counts"],
        "boundary_interactions": manifest["boundary_interactions"],
        "event_refinement": manifest["event_refinement"],
        "execution": manifest["execution"],
        "planned_memory_bytes": manifest["memory_plan"]["planned_bytes"],
        "memory_limit_bytes": manifest["memory_plan"]["limit_bytes"],
        "base_depth": row["base_depth"],
        "adaptive_max_depth": row["adaptive_max_depth"],
        "initial_rz_join_sha256": row["initial_rz_join_sha256"],
        "equation_configuration": equation,
    }
    return metrics, evidence


def _window_samples(metrics: Any, horizon: float, keys: list[str]) -> dict[str, np.ndarray]:
    life = metrics.lifecycle
    if np.any(np.isin(life, (FAILED, PENDING))):
        raise ValueError("time-zero comparison cannot hide failed or pending rows")
    terminal = np.isin(life, (STUCK, ESCAPED, HELD))
    if not np.isfinite(metrics.terminal_time_s[terminal]).all():
        raise ValueError("terminal event coverage is incomplete")
    ended = terminal & (metrics.terminal_time_s <= horizon)
    window_life = np.where(ended, life, ACTIVE)
    samples = {f"fate.{name}": (window_life == code).astype(float) for code, name in NAMES.items()}
    samples["restricted_active_time_s"] = np.where(ended, metrics.terminal_time_s, horizon)
    for key in keys:
        if key.startswith(("capture_boundary.", "escape_boundary.", "held_boundary.")):
            prefix, boundary = key.split(".")
            code = {"capture_boundary": STUCK, "escape_boundary": ESCAPED, "held_boundary": HELD}[
                prefix
            ]
            samples[key] = (
                (window_life == code) & (metrics.terminal_boundary_id == int(boundary))
            ).astype(float)
    return samples


def _window_metrics(
    metrics: Any, horizon: float, keys: list[str]
) -> tuple[dict[str, float | None], dict]:
    samples = _window_samples(metrics, horizon, keys)
    values: dict[str, float | None] = {key: float(sample.mean()) for key, sample in samples.items()}
    for key, times in (
        ("capture_median_s", metrics.capture_time_s),
        ("first_hit_median_s", metrics.first_hit_time_s),
    ):
        retained = times[np.isfinite(times) & (times <= horizon)]
        values[key] = None if retained.size == 0 else float(np.median(retained))
    return values, samples


def _difference_row(left: float | None, right: float | None, delta: np.ndarray | None) -> dict:
    if left is None or right is None:
        return {"left": left, "right": right, "right_minus_left": None, "paired_id_se": None}
    se = None if delta is None else float(delta.std(ddof=1) / np.sqrt(delta.size))
    return {
        "left": left,
        "right": right,
        "right_minus_left": right - left,
        "paired_id_se": se,
        "approximate_95_indicator": None
        if se is None
        else [right - left - 1.96 * se, right - left + 1.96 * se],
    }


def _curve_samples(metrics: Any, name: str, time_s: float) -> np.ndarray:
    if name == "active_fraction":
        terminal = np.isin(metrics.lifecycle, (STUCK, ESCAPED, HELD))
        return (~(terminal & (metrics.terminal_time_s <= time_s))).astype(float)
    times = {
        "capture_cdf": metrics.capture_time_s,
        "first_hit_cdf": metrics.first_hit_time_s,
        "escape_cdf": np.where(metrics.lifecycle == ESCAPED, metrics.terminal_time_s, np.inf),
    }[name]
    return (np.isfinite(times) & (times <= time_s)).astype(float)


def _contrast(left: Any, right: Any, horizon: float, clock: np.ndarray) -> dict:
    if not np.array_equal(left.particle_id, right.particle_id):
        raise ValueError("paired source cohort changed")
    keys = sorted(set(left.document["primary_metrics"]) | set(right.document["primary_metrics"]))
    lm, ls = _window_metrics(left, horizon, keys)
    rm, rs = _window_metrics(right, horizon, keys)
    scalars = {
        key: _difference_row(lm[key], rm[key], rs[key] - ls[key] if key in ls else None)
        for key in lm
    }
    curves = {}
    for name in ("active_fraction", "capture_cdf", "first_hit_cdf", "escape_cdf"):
        rows = []
        for time_s in clock:
            lv, rv = _curve_samples(left, name, time_s), _curve_samples(right, name, time_s)
            rows.append(_difference_row(float(lv.mean()), float(rv.mean()), rv - lv))
        difference = np.asarray([row["right_minus_left"] for row in rows])
        at = int(np.argmax(np.abs(difference)))
        curves[name] = {
            "time_s": clock.tolist(),
            "rows": rows,
            "maximum_absolute_mean_change": float(abs(difference[at])),
            "maximum_at_time_s": float(clock[at]),
        }
    return {"window_s": [0.0, horizon], "primary_metrics": scalars, "curves": curves}


def _clock(row: dict[str, Any]) -> np.ndarray:
    clock = np.asarray(row["observation_times_s"], dtype=float)
    if clock.ndim != 1 or clock.size < 2 or clock[0] != 0 or np.any(np.diff(clock) <= 0):
        raise ValueError("registered observation clock is invalid")
    return clock


def _deterministic(left_row: dict[str, Any], right_row: dict[str, Any]) -> dict:
    left, right = open_result(left_row["result_path"]), open_result(right_row["result_path"])
    lf, rf = list(left.iter_frames()), list(right.iter_frames())
    if len(lf) != len(rf):
        raise ValueError("deterministic observation clocks differ")
    rows = []
    for a, b in zip(lf, rf, strict=True):
        if a.time_s != b.time_s or not np.array_equal(a.particle_id, b.particle_id):
            raise ValueError("deterministic realized IDs or clocks differ")
        for frame in (a, b):
            active = frame.lifecycle == ACTIVE
            if not all(
                np.isfinite(values[active]).all()
                for values in (frame.position_m, frame.velocity_m_s, frame.charge_number)
            ):
                raise ValueError("the noise-free control has a nonfinite active state")
        rz, defined = cylindrical_coordinates(b.position_m, b.velocity_m_s)
        common = (a.lifecycle == ACTIVE) & (b.lifecycle == ACTIVE)
        velocity_common = common & defined
        position_difference = rz[common][:, (0, 2)] - a.position_m[common]
        velocity_difference = rz[velocity_common][:, (3, 5)] - a.velocity_m_s[velocity_common]
        charge_difference = b.charge_number[common] - a.charge_number[common]
        rows.append(
            {
                "time_s": a.time_s,
                "rows": int(a.particle_id.size),
                "common_active": int(common.sum()),
                "lifecycle_mismatch": int(np.count_nonzero(a.lifecycle != b.lifecycle)),
                "axis_velocity_rows_excluded": int(np.count_nonzero(common & ~defined)),
                "position_rz_m": _norm(position_difference),
                "velocity_rz_m_s": _norm(velocity_difference),
                "charge_number_e": _norm(charge_difference),
                "xyz_azimuthal_velocity_m_s": _norm(rz[velocity_common, 4]),
            }
        )
    return {
        "meaning": "Noise-free pre-event dimensional control at one h; probabilistic sticking remains registered, with otherwise=specular. This is not Brownian or post-wall validation or a time-order estimate.",
        "pre_event_scope": "SUPPORTED"
        if left.manifest_document()["counts"]["boundary_events"] == 0
        and right.manifest_document()["counts"]["boundary_events"] == 0
        and all(row["common_active"] == left_row["particles"] for row in rows)
        else "NOT_TESTED",
        "rows": rows,
        "left_counts": left.manifest_document()["counts"],
        "right_counts": right.manifest_document()["counts"],
    }


def _norm(values: np.ndarray) -> dict[str, float | None]:
    if values.size == 0:
        return {"rms": None, "maximum": None}
    norm = np.abs(values) if values.ndim == 1 else np.linalg.norm(values, axis=1)
    if not np.isfinite(norm).all():
        raise ValueError("deterministic common state is nonfinite")
    return {"rms": float(np.sqrt(np.mean(norm**2))), "maximum": float(norm.max())}


def _check_pilot_family(selected: dict, evidence: dict, mode: str) -> tuple[np.ndarray, float]:
    source_joins = {row["initial_rz_join_sha256"] for row in selected.values()}
    configurations = {
        json.dumps(evidence[f"{mode}/{profile}"]["equation_configuration"], sort_keys=True)
        for profile in selected
    }
    if len(source_joins) != 1 or len(configurations) != 1:
        raise ValueError("numerical controls changed the realized source or governing settings")
    reference = selected["h0p5us_d2"]
    clock = _clock(reference)
    for row in selected.values():
        if not np.array_equal(_clock(row), clock) or row["window_s"] != reference["window_s"]:
            raise ValueError("numerical observation window changed")
    return clock, reference["window_s"][1]


def _pilot_mode(entries: list[dict], case: str, mode: str) -> tuple[dict, dict, dict]:
    selected = _select(entries, case, mode, "pilot")
    pairs = _H_PAIRS + (_D_PAIRS if mode == "xyz" else ())
    required = {item for pair in pairs for item in pair}
    if set(selected) != required:
        raise ValueError("registered numerical profile set differs from the selected study")
    values, evidence = {}, {}
    for profile, row in selected.items():
        values[profile], evidence[f"{mode}/{profile}"] = _load(row)
    clock, horizon = _check_pilot_family(selected, evidence, mode)
    contrasts = {f"{a}__{b}": _contrast(values[a], values[b], horizon, clock) for a, b in pairs}
    return values, evidence, contrasts


def _main_comparison(entries: list[dict], case: str, horizon: float, clock: np.ndarray) -> dict:
    main, evidence = {}, {}
    for mode in ("rz", "xyz"):
        row = next(iter(_select(entries, case, mode, "main").values()))
        main[mode], evidence[mode] = _load(row)
    return {
        "inputs_and_execution": evidence,
        "xyz_minus_rz_common_5ms_window": _contrast(main["rz"], main["xyz"], horizon, clock),
        "scope": "Main N=50000 event-ledger metrics evaluated on the pilot clock/horizon; no saved-state interpolation. The N=2048 fixed prefix is sensitivity evidence, not a numerical bound for all50000 or late5-30ms.",
    }


def _maximum_metric(contrasts: dict, key: str) -> float | None:
    changes = [
        value
        for contrast in contrasts.values()
        if (value := contrast["primary_metrics"].get(key, {}).get("right_minus_left")) is not None
    ]
    return None if not changes else max(map(abs, changes))


def _effect_context(result: dict) -> dict:
    main = result["main_effect_comparison"]["xyz_minus_rz_common_5ms_window"]
    self_changes = result["separate_axis_contrasts"]
    xyz_h = {f"{a}__{b}": self_changes["xyz"][f"{a}__{b}"] for a, b in _H_PAIRS}
    xyz_depth = {f"{a}__{b}": self_changes["xyz"][f"{a}__{b}"] for a, b in _D_PAIRS}
    rows = {}
    for key, measurement in main["primary_metrics"].items():
        dimensions = result["pilot_xyz_minus_rz_at_each_h"]
        medium = dimensions["h0p5us_d2"]["primary_metrics"].get(key, {}).get("right_minus_left")
        fine = dimensions["h0p25us_d2"]["primary_metrics"].get(key, {}).get("right_minus_left")
        rows[key] = {
            "unit": "s" if key.endswith("_s") else "fraction of released population",
            "main_xyz_minus_rz": measurement["right_minus_left"],
            "main_paired_id_se_approx": measurement["paired_id_se"],
            "pilot_max_abs_rz_h_change": _maximum_metric(self_changes["rz"], key),
            "pilot_max_abs_xyz_h_change": _maximum_metric(xyz_h, key),
            "pilot_max_abs_xyz_depth_change": _maximum_metric(xyz_depth, key),
            "pilot_dimension_effect_h0p5_to_h0p25_change": None
            if medium is None or fine is None
            else fine - medium,
        }
    return {
        "primary_metrics": rows,
        "interpretation": "Magnitudes provide context for the measured dimensional effect. The2048-prefix empirical changes are neither independent absolute error bounds nor qualification of all50000. Missing pilot metrics are unavailable, not zero. No PASS threshold or Richardson estimate was fitted.",
    }


def _case_result(entries: list[dict[str, Any]], case: str, include_main: bool) -> dict:
    values, evidence, controls, deterministic = {}, {}, {}, {}
    for mode in ("rz", "xyz"):
        values[mode], current, controls[mode] = _pilot_mode(entries, case, mode)
        evidence.update(current)
        row = next(iter(_select(entries, case, mode, "deterministic").values()))
        _, evidence[f"{mode}/deterministic"] = _load(row)
        deterministic[mode] = row
    reference = _select(entries, case, "rz", "pilot")["h0p5us_d2"]
    clock, horizon = _clock(reference), reference["window_s"][1]
    result = {
        "inputs_and_execution": evidence,
        "separate_axis_contrasts": controls,
        "pilot_xyz_minus_rz_at_each_h": {
            profile: _contrast(values["rz"][profile], values["xyz"][profile], horizon, clock)
            for profile in ("h1us_d2", "h0p5us_d2", "h0p25us_d2")
        },
        "noise_free_pre_event_dimensional_control": _deterministic(
            deterministic["rz"], deterministic["xyz"]
        ),
    }
    if include_main:
        result["main_effect_comparison"] = _main_comparison(entries, case, horizon, clock)
        result["dimensional_effect_in_resolution_context"] = _effect_context(result)
    return result


def analyze(root: Path, *, include_main: bool = False) -> dict[str, Any]:
    inventory_path = root / "inventory.json"
    inventory = json.loads(inventory_path.read_text(encoding="utf-8"))
    sources = (Path(__file__), Path(__file__).with_name("analyze_comparison.py"))
    before = [_record(path) for path in sources]
    report = {
        "revision": REVISION,
        "inventory": _record(inventory_path),
        "evaluation_source": before,
        "scope": "Case A/P spot-source candidate h/path sensitivity and deterministic dimensional control.",
        "cases": {
            case: _case_result(inventory["cases"], case, include_main) for case in ("A", "P")
        },
        "statistical_meaning": (
            "Paired ID standard errors use independent equal-weight particle sampling as an assumption; "
            "same seed across h/modes is not the same Brownian path. Normal95 indicators are approximate, "
            "pointwise, not simultaneous equivalence intervals; zero observed variance does not bound rare outcomes. "
            "Conditional medians have raw changes only, without an invented paired mean standard error."
        ),
        "qualification": {
            "absolute_numerical_error_bound": "NOT_TESTED",
            "formal_convergence_order": "NOT_TESTED",
            "native_3d_parity": "NOT_TESTED",
            "physical_validation": "NOT_TESTED",
        },
        "limits": [
            "Fixed background mesh, representation, force model and effective 5/9 native2D noise mapping are not tested by h/path refinement.",
            "Finite-depth Hermite paths do not certify continuous-OU first passage or zero missed events.",
            "2D angle scattering versus 3D hemisphere scattering and the extra stochastic DOF are intentional model differences.",
            "A pointwise small change is sensitivity evidence, not an absolute error bound or a purpose-level PASS.",
        ],
    }
    if before != [_record(path) for path in sources]:
        raise RuntimeError("evaluation source changed while reading the results")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--include-main", action="store_true")
    args = parser.parse_args()
    report = analyze(args.root.resolve(), include_main=args.include_main)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps({"output": str(args.output), "cases": list(report["cases"])}))


if __name__ == "__main__":
    main()
