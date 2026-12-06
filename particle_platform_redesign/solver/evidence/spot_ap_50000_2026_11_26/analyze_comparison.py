"""Task-bound, streaming A/P spot-source comparison and scientific SVG figures.

Run from the locked solver project. All figures summarize completed public
results; this file never advances particles or reconstructs unsaved paths.
"""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import math
import struct
import subprocess
import tempfile
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from chamber_particles import open_result
from chamber_particles.lifecycle import ACTIVE, ESCAPED, FAILED, HELD, NAMES, PENDING, STUCK
from chamber_particles_tools.analysis import summarize_result

REVISION = "ap_spot_rz_xyz_streaming_comparison_v1"
DEFAULT_TIMES_S = (0.0, 1e-5, 5e-5, 1e-4, 5e-4, 1e-3, 5e-3, 3e-2)
BLUE, RED, GREEN, INK = "#2563eb", "#dc2626", "#059669", "#172033"


@dataclass(slots=True)
class ResultMetrics:
    path: Path
    context: Any
    final: Any
    document: dict[str, Any]
    particle_id: np.ndarray
    lifecycle: np.ndarray
    model_weight: np.ndarray
    release_time_s: np.ndarray
    terminal_time_s: np.ndarray
    first_hit_time_s: np.ndarray
    capture_time_s: np.ndarray
    terminal_boundary_id: np.ndarray
    active_lifetime_s: np.ndarray
    boundary_event_count_by_id: np.ndarray
    capture_position_m: np.ndarray
    initial_position_m: np.ndarray | None
    initial_velocity_m_s: np.ndarray | None
    initial_charge_number: np.ndarray | None
    histograms: list[dict[str, Any]]


def _artifact(path: Path) -> dict[str, str]:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(1024 * 1024):
            digest.update(block)
    return {"path": str(path.resolve()), "sha256": digest.hexdigest()}


def _quantiles(values: np.ndarray) -> list[float] | None:
    finite = values[np.isfinite(values)]
    return None if not finite.size else np.quantile(finite, (0.1, 0.5, 0.9)).tolist()


def _mean(values: np.ndarray) -> float | None:
    finite = values[np.isfinite(values)]
    return float(finite.mean()) if finite.size else None


def _positions_rz(position: np.ndarray, basis: str) -> np.ndarray:
    if basis == "cartesian_xyz":
        return np.column_stack((np.hypot(position[:, 0], position[:, 1]), position[:, 2]))
    if basis != "cylindrical_rz":
        raise ValueError("this A/P comparison accepts RZ meridional or actual XYZ results only")
    return position.copy()


def _row_index(ids: np.ndarray, rows: np.ndarray) -> np.ndarray:
    index = np.searchsorted(ids, rows)
    if np.any(index == ids.size) or not np.array_equal(ids[index], rows):
        raise ValueError("event/frame particle identity is outside the complete final population")
    return index


def _reflection_rows(
    events: Any, index: np.ndarray, sums: dict[str, np.ndarray], coverage: dict[str, int]
) -> None:
    reflected = (
        (events.interaction_kind == "wall")
        & (events.law_id == "probabilistic_stick")
        & (events.outcome == "reflected")
    )
    coverage["probabilistic_stick_reflections"] += int(reflected.sum())
    single = np.diff(events.candidate_offset) == 1
    speed_in = np.linalg.norm(events.velocity_pre_m_s, axis=1)
    speed_out = np.linalg.norm(events.velocity_post_m_s, axis=1)
    eligible = (
        reflected
        & single
        & np.isfinite(speed_in)
        & np.isfinite(speed_out)
        & (speed_in > 0)
        & np.isfinite(events.normal).all(axis=1)
    )
    coverage["excluded_multiple_incident_facets"] += int(np.count_nonzero(reflected & ~single))
    coverage["excluded_zero_or_nonfinite_speed_normal"] += int(
        np.count_nonzero(reflected & single & ~eligible)
    )
    ids = index[eligible]
    mu = (
        -np.einsum("ij,ij->i", events.velocity_post_m_s[eligible], events.normal[eligible])
        / speed_in[eligible]
    )
    ratio = speed_out[eligible] / speed_in[eligible]
    np.add.at(sums["n"], ids, 1)
    np.add.at(sums["mu"], ids, mu)
    np.add.at(sums["mu2"], ids, mu * mu)
    np.add.at(sums["speed_ratio"], ids, ratio)
    coverage["cosine_outside_roundoff_tolerant_unit_interval"] += int(
        np.count_nonzero((mu < -1e-12) | (mu > 1 + 1e-12))
    )
    if ratio.size:
        coverage["maximum_absolute_speed_ratio_error"] = max(
            coverage["maximum_absolute_speed_ratio_error"], float(np.max(np.abs(ratio - 1)))
        )


def _cluster_ratio(values: np.ndarray, counts: np.ndarray) -> dict[str, Any]:
    total = int(counts.sum())
    if total == 0:
        return {"event_weighted_mean": None, "particle_cluster_se_approx": None}
    mean = float(values.sum() / total)
    influence = values - mean * counts
    se = (
        float(influence.std(ddof=1) / math.sqrt(values.size) / counts.mean())
        if values.size > 1
        else None
    )
    return {"event_weighted_mean": mean, "particle_cluster_se_approx": se}


def _event_arrays(result: Any, final: Any) -> dict[str, Any]:
    n = final.particle_id.size
    arrays = {
        "terminal": np.full(n, np.nan),
        "first_hit": np.full(n, np.inf),
        "boundary": np.full(n, -1, dtype=np.int32),
        "counts": np.zeros(n, dtype=np.int64),
        "capture_position": np.full_like(final.position_m, np.nan),
    }
    reflection_sums = {name: np.zeros(n) for name in ("n", "mu", "mu2", "speed_ratio")}
    reflection_coverage = dict.fromkeys(
        (
            "probabilistic_stick_reflections",
            "excluded_multiple_incident_facets",
            "excluded_zero_or_nonfinite_speed_normal",
            "cosine_outside_roundoff_tolerant_unit_interval",
            "maximum_absolute_speed_ratio_error",
        ),
        0,
    )
    for events in result.iter_boundary_event_batches(batch_rows=8192):
        index = _row_index(final.particle_id, events.particle_id)
        _reflection_rows(events, index, reflection_sums, reflection_coverage)
        wall = events.interaction_kind == "wall"
        np.minimum.at(arrays["first_hit"], index[wall], events.time_s[wall])
        np.add.at(arrays["counts"], index[wall], 1)
        terminal = np.isin(events.outcome, ("stuck", "held", "escaped"))
        destinations = index[terminal]
        if np.unique(destinations).size != destinations.size or np.any(
            np.isfinite(arrays["terminal"][destinations])
        ):
            raise ValueError("duplicate terminal boundary outcome for one particle")
        arrays["terminal"][destinations] = events.time_s[terminal]
        arrays["boundary"][destinations] = events.boundary_id[terminal]
        capture = events.outcome == "stuck"
        arrays["capture_position"][index[capture]] = events.position_m[capture]
    failures = result.read_failure_events()
    if failures.particle_id.size:
        index = _row_index(final.particle_id, failures.particle_id)
        if np.any(np.isfinite(arrays["terminal"][index])):
            raise ValueError("particle has both terminal boundary and failure ledger entries")
        arrays["terminal"][index] = failures.time_s
    arrays["reflection_diagnostics"] = {
        "coverage": reflection_coverage,
        "eligible_events": int(reflection_sums["n"].sum()),
        "particles_with_eligible_reflections": int(np.count_nonzero(reflection_sums["n"])),
        "mu": _cluster_ratio(reflection_sums["mu"], reflection_sums["n"]),
        "mu_squared": _cluster_ratio(reflection_sums["mu2"], reflection_sums["n"]),
        "speed_ratio": _cluster_ratio(reflection_sums["speed_ratio"], reflection_sums["n"]),
        "normalization": "mu=-(v_post dot outward_normal)/|v_pre|; single-facet nonterminal probabilistic_stick reflections only",
        "uncertainty": "ratio-of-sums particle-cluster approximate SE; repeated hits are not independent samples",
    }
    return arrays


def _circular_summary(position: np.ndarray) -> dict[str, Any]:
    radius = np.hypot(position[:, 0], position[:, 1])
    valid = radius > 0
    if not np.any(valid):
        return {"defined_particles": 0, "mean_rad": None, "resultant_length": None, "sd_rad": None}
    c = float(np.mean(position[valid, 0] / radius[valid]))
    s = float(np.mean(position[valid, 1] / radius[valid]))
    resultant = min(1.0, math.hypot(c, s))
    return {
        "defined_particles": int(valid.sum()),
        "undefined_axis_particles": int((~valid).sum()),
        "mean_rad": math.atan2(s, c),
        "resultant_length": resultant,
        "sd_rad": math.sqrt(-2 * math.log(resultant)) if resultant > 0 else None,
    }


def _state_statistics(position: np.ndarray, velocity: np.ndarray, charge: np.ndarray, basis: str):
    rz = _positions_rz(position, basis)
    if basis == "cartesian_xyz":
        radius = rz[:, 0]
        vr = np.full(radius.size, np.nan)
        vt = np.full(radius.size, np.nan)
        np.divide(
            position[:, 0] * velocity[:, 0] + position[:, 1] * velocity[:, 1],
            radius,
            out=vr,
            where=radius > 0,
        )
        np.divide(
            position[:, 0] * velocity[:, 1] - position[:, 1] * velocity[:, 0],
            radius,
            out=vt,
            where=radius > 0,
        )
        vz = velocity[:, 2]
        angular = _circular_summary(position)
    else:
        vr, vz = velocity[:, 0], velocity[:, 1]
        vt, angular = None, None
    return {
        "particles": int(position.shape[0]),
        "conditioning": "each run's own finite active particles at this saved time",
        "radial_m_quantiles_p10_p50_p90": _quantiles(rz[:, 0]),
        "axial_m_quantiles_p10_p50_p90": _quantiles(rz[:, 1]),
        "speed_m_s_quantiles_p10_p50_p90": _quantiles(np.linalg.norm(velocity, axis=1)),
        "meridional_speed_m_s_quantiles_p10_p50_p90": _quantiles(np.hypot(vr, vz)),
        "charge_e_quantiles_p10_p50_p90": _quantiles(charge),
        "azimuthal_velocity_m_s_quantiles_p10_p50_p90": None if vt is None else _quantiles(vt),
        "angular": angular,
    }


def _nearest_saved_times(
    clock: np.ndarray, requested: tuple[float, ...]
) -> dict[float, list[float]]:
    selected: dict[float, list[float]] = {}
    for target in requested:
        if target < clock[0] or target > clock[-1] + 8 * np.spacing(clock[-1]):
            continue
        actual = float(clock[np.argmin(np.abs(clock - target))])
        selected.setdefault(actual, []).append(float(target))
    return selected


def _frames(
    result: Any,
    final: Any,
    basis: str,
    requested: tuple[float, ...],
    radial: np.ndarray,
    axial: np.ndarray,
    clock: np.ndarray,
):
    # The public index supplies actual clocks; no physics step or state is interpolated.
    selected = _nearest_saved_times(clock, requested) if clock.size else {}
    statistics, histograms, times, counts = [], [], [], []
    initial = None
    for frame in result.iter_frames():
        index = _row_index(final.particle_id, frame.particle_id)
        finite = (
            np.isfinite(frame.position_m).all(axis=1)
            & np.isfinite(frame.velocity_m_s).all(axis=1)
            & np.isfinite(frame.charge_number)
        )
        if np.any((frame.lifecycle == ACTIVE) & ~finite):
            raise ValueError(
                "a saved active state has nonfinite x/v/Z; comparison cannot silently drop it"
            )
        active = (frame.lifecycle == ACTIVE) & finite
        stat = _state_statistics(
            frame.position_m[active], frame.velocity_m_s[active], frame.charge_number[active], basis
        )
        stat.update(time_s=float(frame.time_s), stored_rows=int(index.size))
        statistics.append(stat)
        times.append(float(frame.time_s))
        counts.append(int(active.sum()))
        if frame.time_s == result.manifest_document()["time"]["start_s"] and np.array_equal(
            frame.particle_id, final.particle_id
        ):
            initial = (
                frame.position_m.copy(),
                frame.velocity_m_s.copy(),
                frame.charge_number.copy(),
            )
        if frame.time_s in selected:
            rz = _positions_rz(frame.position_m[active], basis)
            histogram = np.histogram2d(rz[:, 0], rz[:, 1], bins=(radial, axial))[0].astype(np.int64)
            histograms.append(
                {
                    "time_s": float(frame.time_s),
                    "requested_display_times_s": selected[frame.time_s],
                    "active_particles": int(active.sum()),
                    "binned_particles": int(histogram.sum()),
                    "outside_plot_range_particles": int(active.sum() - histogram.sum()),
                    "counts": histogram,
                    "radial_edges_m": radial,
                    "axial_edges_m": axial,
                }
            )
    return np.asarray(times), np.asarray(counts), statistics, histograms, initial


def _cdf(times: np.ndarray, clock: np.ndarray, n: int) -> list[float]:
    finite = np.sort(times[np.isfinite(times)])
    return (np.searchsorted(finite, clock, side="right") / n).tolist()


def _primary_metrics(
    final: Any, events: dict[str, np.ndarray], lifetime: np.ndarray
) -> dict[str, Any]:
    n = final.particle_id.size
    values = {
        f"fate.{name}": float(np.count_nonzero(final.lifecycle == code) / n)
        for code, name in NAMES.items()
    }
    for code, name in ((STUCK, "capture"), (ESCAPED, "escape"), (HELD, "held")):
        mask = (final.lifecycle == code) & (events["boundary"] >= 0)
        for boundary in np.unique(events["boundary"][mask]):
            values[f"{name}_boundary.{boundary}"] = float(
                np.count_nonzero(mask & (events["boundary"] == boundary)) / n
            )
    values["restricted_active_time_s"] = _mean(lifetime)
    for code, name in ((STUCK, "capture"),):
        q = _quantiles(events["terminal"][final.lifecycle == code])
        values[f"{name}_median_s"] = None if q is None else q[1]
    q = _quantiles(events["first_hit"])
    values["first_hit_median_s"] = None if q is None else q[1]
    return values


def read_result_metrics(
    path: str | Path,
    *,
    histogram_times_s: tuple[float, ...] = (),
    radial_edges_m: np.ndarray | None = None,
    axial_edges_m: np.ndarray | None = None,
) -> ResultMetrics:
    """Read a completed task result in O(particles + selected histogram bins) memory."""
    result = open_result(path)
    context, final = result.read_context(), result.read_final()
    n = final.particle_id.size
    if n == 0:
        raise ValueError("the spot comparison requires a nonempty released population")
    # Reuse the installed semantic summary, not a duplicate interpretation of statuses.
    public_summary = summarize_result(result, event_batch_rows=8192)
    release = result.read_release_events()
    if release.particle_id.size != n or np.unique(release.particle_id).size != n:
        raise ValueError(
            "task analysis requires every selected particle to be released exactly once"
        )
    released = np.empty(n)
    released[_row_index(final.particle_id, release.particle_id)] = release.time_s
    events = _event_arrays(result, final)
    manifest = result.manifest_document()
    end = float(manifest["time"]["end_s"])
    lifetime = np.full(n, np.nan)
    active = final.lifecycle == ACTIVE
    lifetime[active] = end - released[active]
    terminal = np.isfinite(events["terminal"])
    lifetime[terminal] = events["terminal"][terminal] - released[terminal]
    if np.any(lifetime[np.isfinite(lifetime)] < 0):
        raise ValueError("terminal event precedes the actual release")
    capture_time = np.where(final.lifecycle == STUCK, events["terminal"], np.nan)
    bounds = context.geometry.nodes_m
    radial = (
        np.linspace(float(bounds[:, 0].min()), float(bounds[:, 0].max()), 81)
        if radial_edges_m is None
        else np.asarray(radial_edges_m)
    )
    axial = (
        np.linspace(float(bounds[:, 1].min()), float(bounds[:, 1].max()), 81)
        if axial_edges_m is None
        else np.asarray(axial_edges_m)
    )
    expected = public_summary["active_curve"].get("expected_active_rows") or []
    frame_clock = np.asarray([float(row["time_s"]) for row in expected])
    clock, active_counts, statistics, histograms, initial = _frames(
        result, final, context.state_basis, histogram_times_s, radial, axial, frame_clock
    )
    expected_by_time = {float(row["time_s"]): int(row["active_particles"]) for row in expected}
    missing = {
        str(t): expected_by_time.get(float(t), -1) - int(count)
        for t, count in zip(clock, active_counts, strict=True)
    }
    primaries = _primary_metrics(final, events, lifetime)
    doc = {
        "analysis_revision": REVISION,
        "source_result": result.source_identity(),
        "labels": public_summary["labels"],
        "particles": int(n),
        "population_meaning": "all released computational particles; no physical source rate or adhesion inferred",
        "time_window_s": [float(manifest["time"]["start_s"]), end],
        "weight_sum": float(final.model_weight.sum()),
        "public_summary": public_summary,
        "primary_metrics": primaries,
        "curves": {
            "time_s": clock.tolist(),
            "active_fraction": (active_counts / n).tolist(),
            "capture_cdf": _cdf(capture_time, clock, n),
            "first_hit_cdf": _cdf(events["first_hit"], clock, n),
            "escape_cdf": _cdf(
                np.where(final.lifecycle == ESCAPED, events["terminal"], np.nan), clock, n
            ),
        },
        "active_state_statistics": statistics,
        "wall_interaction_count": {
            "sum": int(events["counts"].sum()),
            "per_particle_quantiles_p10_p50_p90": _quantiles(events["counts"]),
            "max": int(events["counts"].max()),
        },
        "wall_reflection_diagnostics": events["reflection_diagnostics"],
        "event_time_quantiles_s": {
            "first_hit": _quantiles(events["first_hit"]),
            "capture": _quantiles(capture_time),
        },
        "coverage": {
            "all_release_rows": True,
            "missing_active_rows_by_saved_time": missing,
            "saved_active_coverage_complete": all(value == 0 for value in missing.values()),
            "missing_lifetime_particles": int(np.count_nonzero(~np.isfinite(lifetime))),
            "missing_capture_positions": int(
                np.count_nonzero(
                    (final.lifecycle == STUCK)
                    & ~np.isfinite(events["capture_position"]).all(axis=1)
                )
            ),
            "failed_particles": int(np.count_nonzero(final.lifecycle == FAILED)),
            "pending_particles": int(np.count_nonzero(final.lifecycle == PENDING)),
        },
        "histogram_selection": "nearest actual stored frame to each requested display time; actual clock and outside-range coverage retained; no interpolation",
        "verification": result.verification_document(),
    }
    laws = {
        row.get("parameters", {}).get("otherwise", {}).get("law")
        for row in public_summary["labels"]["boundary_conditions"]
        if row["law"] == "probabilistic_stick"
    }
    reference = None
    if context.state_basis == "cartesian_xyz" and laws == {"isotropic_hemisphere"}:
        reference = {
            "mean_mu": 0.5,
            "mean_mu_squared": 1 / 3,
            "mean_speed_ratio": 1.0,
            "law": "uniform inward solid angle",
        }
    elif context.state_basis == "cylindrical_rz" and laws == {"isotropic"}:
        reference = {
            "mean_mu": 2 / math.pi,
            "mean_mu_squared": 0.5,
            "mean_speed_ratio": 1.0,
            "law": "uniform inward planar angle",
        }
    doc["wall_reflection_diagnostics"]["independent_law_moments"] = reference
    return ResultMetrics(
        Path(path).resolve(),
        context,
        final,
        doc,
        final.particle_id,
        final.lifecycle,
        final.model_weight,
        released,
        events["terminal"],
        events["first_hit"],
        capture_time,
        events["boundary"],
        lifetime,
        events["counts"],
        events["capture_position"],
        None if initial is None else initial[0],
        None if initial is None else initial[1],
        None if initial is None else initial[2],
        histograms,
    )


def _paired_mean_difference(left: np.ndarray, right: np.ndarray) -> dict[str, Any]:
    finite = np.isfinite(left) & np.isfinite(right)
    difference = right[finite].astype(float) - left[finite].astype(float)
    se = float(difference.std(ddof=1) / math.sqrt(difference.size)) if difference.size > 1 else None
    mean = float(difference.mean()) if difference.size else None
    return {
        "xyz_minus_rz": mean,
        "paired_particle_se_approx": se,
        "approximate_normal_95_interval": None
        if se is None
        else [mean - 1.96 * se, mean + 1.96 * se],
        "paired_particles": int(difference.size),
        "excluded_nonfinite_pairs": int((~finite).sum()),
    }


def _indicator(metrics: ResultMetrics, key: str) -> np.ndarray:
    group, value = key.split(".")
    if group == "fate":
        code = next(code for code, name in NAMES.items() if name == value)
        return metrics.lifecycle == code
    code = {"capture_boundary": STUCK, "escape_boundary": ESCAPED, "held_boundary": HELD}[group]
    return (metrics.lifecycle == code) & (metrics.terminal_boundary_id == int(value))


def compare_pair(left: ResultMetrics, right: ResultMetrics) -> dict[str, Any]:
    """Descriptive dimensional-model difference, with paired source identity preserved."""
    if not np.array_equal(left.particle_id, right.particle_id):
        raise ValueError("2D and XYZ comparisons require the exact same stable particle ID set")
    if not np.array_equal(left.release_time_s, right.release_time_s):
        raise ValueError("paired initial particles have different release times")
    if left.document["time_window_s"] != right.document["time_window_s"]:
        raise ValueError("the compared runs cover different physical windows")
    lp, rp = left.document["primary_metrics"], right.document["primary_metrics"]
    indicators = sorted(key for key in set(lp) | set(rp) if "." in key)
    result = {
        key: _paired_mean_difference(_indicator(left, key), _indicator(right, key))
        for key in indicators
    }
    result["restricted_active_time_s"] = _paired_mean_difference(
        left.active_lifetime_s, right.active_lifetime_s
    )
    for key in ("capture_median_s", "first_hit_median_s"):
        result[key] = {
            "rz": lp[key],
            "xyz": rp[key],
            "xyz_minus_rz": None if lp[key] is None or rp[key] is None else rp[key] - lp[key],
            "meaning": "conditional quantiles of each run's own eligible subpopulation; no paired quantile SE asserted",
        }
    common = sorted(
        set(left.document["curves"]["time_s"]) & set(right.document["curves"]["time_s"])
    )
    initial = None
    if left.initial_position_m is not None and right.initial_position_m is not None:
        delta = _positions_rz(right.initial_position_m, right.context.state_basis) - _positions_rz(
            left.initial_position_m, left.context.state_basis
        )
        initial = {
            "position_rz_vector_rms_m": float(np.sqrt(np.mean(np.sum(delta * delta, axis=1)))),
            "position_rz_vector_max_m": float(np.linalg.norm(delta, axis=1).max()),
            "charge_max_difference_e": float(
                np.max(np.abs(right.initial_charge_number - left.initial_charge_number))
            ),
        }
    histograms = []
    right_hist = {row["time_s"]: row for row in right.histograms}
    for first in left.histograms:
        second = right_hist.get(first["time_s"])
        if second is None:
            continue
        p, q = first["counts"], second["counts"]
        histograms.append(
            {
                "time_s": first["time_s"],
                "active_occupancy_fraction_L1": float(np.abs(q - p).sum() / left.particle_id.size),
                "shape_total_variation_given_active": None
                if p.sum() == 0 or q.sum() == 0
                else float(0.5 * np.abs(q / q.sum() - p / p.sum()).sum()),
                "rz_active": first["active_particles"],
                "xyz_active": second["active_particles"],
                "meaning": "common physical RZ bins; unconditional occupancy mass and own-survivor conditional shape are separate",
            }
        )
    return {
        "mode": "DESCRIPTIVE_DIMENSIONAL_MODEL_COMPARISON",
        "common_particles": int(left.particle_id.size),
        "source_initial_projection": initial,
        "primary_differences": result,
        "common_saved_times_s": common,
        "rz_unshared_saved_times_s": sorted(set(left.document["curves"]["time_s"]) - set(common)),
        "xyz_unshared_saved_times_s": sorted(set(right.document["curves"]["time_s"]) - set(common)),
        "spatial_differences": histograms,
        "uncertainty_meaning": "approximate sampling SE across independent computational particle pairs with common initial IDs; not independent-run/seed uncertainty, numerical bias, simultaneous confidence, or random-path matching. Zero empirical variance does not bound unobserved rare outcomes.",
        "native_parity": "NOT_TESTED",
        "physical_validation": "NOT_CERTIFIED",
    }


def _text(x: float, y: float, value: object, size=15, anchor="start", color=INK) -> str:
    return f'<text x="{x:.2f}" y="{y:.2f}" fill="{color}" font-family="Arial,sans-serif" font-size="{size}" text-anchor="{anchor}">{html.escape(str(value))}</text>'


def _svg(title: str, width: int, height: int) -> list[str]:
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}"><rect width="100%" height="100%" fill="white"/>',
        _text(34, 36, title, 25),
    ]


def _axes(
    parts: list[str],
    box: tuple[float, float, float, float],
    xlim,
    ylim,
    xlabel,
    ylabel,
    equal=False,
):
    left, top, width, height = box
    if equal:
        scale = min(width / (xlim[1] - xlim[0]), height / (ylim[1] - ylim[0]))
        actual_w, actual_h = scale * (xlim[1] - xlim[0]), scale * (ylim[1] - ylim[0])
        left += (width - actual_w) / 2
        top += (height - actual_h) / 2
        width, height = actual_w, actual_h

    def xy(x, y):
        return left + (x - xlim[0]) * width / (xlim[1] - xlim[0]), top + height - (
            y - ylim[0]
        ) * height / (ylim[1] - ylim[0])

    parts.append(
        f'<rect x="{left:.2f}" y="{top:.2f}" width="{width:.2f}" height="{height:.2f}" fill="#f8fafc" stroke="#94a3b8"/>'
    )
    for value in np.linspace(*xlim, 4):
        px, py = xy(value, ylim[0])
        parts.append(_text(px, py + 18, f"{value:.4g}", 11, "middle"))
    for value in np.linspace(*ylim, 4):
        px, py = xy(xlim[0], value)
        parts.append(_text(px - 7, py + 4, f"{value:.4g}", 11, "end"))
    parts.extend(
        (
            _text(left + width / 2, top + height + 39, xlabel, 13, "middle"),
            _text(left, top - 11, ylabel, 12),
        )
    )
    return xy


def _heat(
    parts: list[str],
    counts: np.ndarray,
    edges_x: np.ndarray,
    edges_y: np.ndarray,
    xy,
    maximum: float,
    color="blue",
) -> None:
    denominator = math.log1p(max(1, maximum))
    for i, j in np.argwhere(counts > 0):
        intensity = math.log1p(float(counts[i, j])) / denominator
        low = 255 - round(205 * intensity)
        fill = f"rgb({low},{low},240)" if color == "blue" else f"rgb(235,{low},{low})"
        x0, y1 = xy(edges_x[i], edges_y[j])
        x1, y0 = xy(edges_x[i + 1], edges_y[j + 1])
        parts.append(
            f'<rect x="{x0:.2f}" y="{y0:.2f}" width="{x1 - x0 + 0.1:.2f}" height="{y1 - y0 + 0.1:.2f}" fill="{fill}"/>'
        )


def _outline(parts: list[str], context: Any, xy) -> None:
    nodes = context.geometry.nodes_m * 1000
    for a, b in context.geometry.boundary.line2:
        x0, y0 = xy(*nodes[a])
        x1, y1 = xy(*nodes[b])
        parts.append(
            f'<path d="M{x0:.2f},{y0:.2f}L{x1:.2f},{y1:.2f}" fill="none" stroke="#475569" stroke-width=".6"/>'
        )


def _save_svg(path: Path, parts: list[str]) -> None:
    path.write_text("\n".join([*parts, "</svg>"]), encoding="utf-8")


def render_rz_panels(
    left: ResultMetrics, right: ResultMetrics, destination: Path, tag: str
) -> Path:
    lookup = {row["time_s"]: row for row in right.histograms}
    pairs = [(row, lookup[row["time_s"]]) for row in left.histograms if row["time_s"] in lookup]
    if not pairs:
        raise ValueError("no common saved histogram clock for RZ panels")
    parts = _svg(
        f"Case {tag}: projected active population, RZ vs actual XYZ", 1020, 150 + len(pairs) * 350
    )
    parts += [
        _text(
            34,
            65,
            f"All {left.particle_id.size:,} released model particles; left: RZ meridional, right: XYZ projected with r=hypot(x,y).",
            14,
        ),
        _text(
            34,
            86,
            "Shared geometry, limits, bins and log count colour. Active only; empty late panels do not mean escaped coordinates were zero.",
            13,
        ),
    ]
    maximum = max(float(h["counts"].max()) for pair in pairs for h in pair)
    parts.append(
        _text(
            34,
            108,
            f"Colour is log1p(count); darkest displayed bin = {maximum:g} computational particles.",
            12,
        )
    )
    for row, pair in enumerate(pairs):
        top = 170 + row * 350
        for col, (metrics, histogram, label) in enumerate(
            zip((left, right), pair, ("RZ", "XYZ"), strict=True)
        ):
            radial, axial = histogram["radial_edges_m"] * 1000, histogram["axial_edges_m"] * 1000
            box = (80 + col * 490, top, 370, 255)
            xy = _axes(
                parts,
                box,
                (radial[0], radial[-1]),
                (axial[0], axial[-1]),
                "r [mm]",
                "z [mm]",
                equal=True,
            )
            _heat(parts, histogram["counts"], radial, axial, xy, maximum)
            _outline(parts, metrics.context, xy)
            parts += [
                _text(
                    70 + col * 490,
                    top - 30,
                    f"{label}: t={histogram['time_s'] * 1e6:.6g} us; active={histogram['active_particles']:,}",
                    15,
                ),
                _text(
                    70 + col * 490,
                    top + 303,
                    f"Outside plotted range: {histogram['outside_plot_range_particles']}",
                    12,
                ),
            ]
    parts.append(
        _text(
            34,
            145 + len(pairs) * 350,
            "Counts, not physical concentration. These are observed states, not reconstructed Brownian flights.",
            13,
        )
    )
    path = destination / f"case{tag}_rz_active_panels.svg"
    _save_svg(path, parts)
    return path


def _step_path(x: np.ndarray, y: np.ndarray, xy) -> str:
    if not x.size:
        return ""
    first = xy(x[0], y[0])
    values = [f"M{first[0]:.2f},{first[1]:.2f}"]
    for xx, yy in zip(x[1:], y[1:], strict=True):
        px, py = xy(xx, yy)
        values.append(f"H{px:.2f}V{py:.2f}")
    return "".join(values)


def _curve_panel(parts, pair, box, window, metric, title):
    xy = _axes(parts, box, (0, window * 1e6), (0, 1), "time [us]", "fraction / all released")
    parts.append(_text(box[0], box[1] - 31, title, 17))
    for metrics, color in zip(pair, (BLUE, RED), strict=True):
        curves = metrics.document["curves"]
        clock = np.asarray(curves["time_s"])
        keep = clock <= window + 8 * np.spacing(window)
        d = _step_path(clock[keep] * 1e6, np.asarray(curves[metric])[keep], xy)
        parts.append(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="2"/>')


def render_outcomes(
    pairs: dict[str, tuple[ResultMetrics, ResultMetrics]], destination: Path, early: float
) -> Path:
    parts = _svg("Spot-source 2D / 3D population outcomes", 1300, 1570)
    parts += [
        _text(
            34,
            67,
            "Blue: RZ meridional; red: actual XYZ. All released model particles contribute; actual N is displayed for each case.",
            13,
        ),
        _text(
            34,
            88,
            "CDFs use exact event times evaluated on the saved clock; all released particles are the denominator. No interpolated trajectories.",
            13,
        ),
    ]
    for col, (tag, pair) in enumerate(pairs.items()):
        end = pair[0].document["time_window_s"][1]
        x = 90 + col * 625
        parts.append(_text(x, 121, f"Case {tag} / N={pair[0].particle_id.size:,}", 20))
        for row, (metric, title) in enumerate(
            (
                ("active_fraction", "Active fraction, early window"),
                ("capture_cdf", "Cumulative numerical capture, early window"),
                ("first_hit_cdf", "First recorded material-boundary hit, early window"),
                ("active_fraction", "Active fraction, full requested window"),
            )
        ):
            window = end if row == 3 else min(end, early)
            _curve_panel(parts, pair, (x, 175 + row * 310, 490, 220), window, metric, title)
        y = 1430
        for metrics, label, color in zip(pair, ("RZ", "XYZ"), (BLUE, RED), strict=True):
            pm = metrics.document["primary_metrics"]
            parts.append(
                _text(
                    x,
                    y,
                    f"{label}: capture {pm['fate.stuck'] * 100:.3f}%, escape {pm['fate.escaped'] * 100:.3f}%, failed {pm['fate.failed'] * 100:.3f}%",
                    14,
                    color=color,
                )
            )
            y += 24
            mean = pm["restricted_active_time_s"]
            parts.append(
                _text(
                    x,
                    y,
                    f"Exact-ledger restricted active mean: {mean * 1e6:.4g} us"
                    if mean is not None
                    else "Restricted active mean unavailable",
                    13,
                )
            )
            y += 24
    parts.append(
        _text(
            34,
            1550,
            "Numerical capture is not certified adhesion. Approximate sampling errors and per-boundary outcomes are in comparison.json.",
            13,
        )
    )
    path = destination / "population_outcomes.svg"
    _save_svg(path, parts)
    return path


def render_capture_rz(
    pairs: dict[str, tuple[ResultMetrics, ResultMetrics]], destination: Path
) -> Path:
    parts = _svg("Terminal numerical captures: common RZ projection", 1050, 880)
    parts += [
        _text(
            34,
            66,
            "One exact terminal capture per particle; escape/failure excluded and reported separately. Log bin count colour, common scale.",
            13,
        )
    ]
    values = []
    for tag, pair in pairs.items():
        for metrics in pair:
            nodes = metrics.context.geometry.nodes_m
            r = np.linspace(nodes[:, 0].min(), nodes[:, 0].max(), 101)
            z = np.linspace(nodes[:, 1].min(), nodes[:, 1].max(), 101)
            positions = _positions_rz(metrics.capture_position_m, metrics.context.state_basis)
            valid = np.isfinite(positions).all(axis=1)
            counts = np.histogram2d(positions[valid, 0], positions[valid, 1], bins=(r, z))[0]
            values.append((tag, metrics, r, z, counts, int(valid.sum())))
    maximum = max(float(value[4].max()) for value in values)
    parts.append(
        _text(
            34,
            88,
            f"Colour is log1p(count); darkest displayed bin = {maximum:g} computational captures.",
            12,
        )
    )
    for i, (tag, metrics, r, z, counts, n) in enumerate(values):
        row, col = divmod(i, 2)
        top, left = 150 + row * 365, 85 + col * 510
        xy = _axes(
            parts,
            (left, top, 380, 270),
            (r[0] * 1000, r[-1] * 1000),
            (z[0] * 1000, z[-1] * 1000),
            "r [mm]",
            "z [mm]",
            equal=True,
        )
        _heat(parts, counts, r * 1000, z * 1000, xy, maximum, "red")
        _outline(parts, metrics.context, xy)
        label = "RZ" if col == 0 else "XYZ"
        parts.append(_text(left, top - 31, f"Case {tag}, {label}: {n:,} terminal captures", 17))
    parts.append(
        _text(
            34,
            858,
            "Projection combines azimuths and different surfaces; it is neither a wafer-only map nor a physical surface flux.",
            13,
        )
    )
    path = destination / "terminal_capture_rz.svg"
    _save_svg(path, parts)
    return path


def render_xyz_spot(
    pairs: dict[str, tuple[ResultMetrics, ResultMetrics]], destination: Path
) -> Path:
    parts = _svg("Actual XYZ initial source and capture footprint", 1280, 980)
    parts += [
        _text(
            34,
            66,
            "Each point contributes once to a computational-count bin. XY projection combines distinct z positions and material surfaces.",
            13,
        ),
        _text(
            34,
            87,
            "A localized spot is not an annular source; no full-circle source rescaling or physical adhesion/flux is inferred.",
            13,
        ),
    ]
    xyz = [pair[1] for pair in pairs.values()]
    if any(metrics.initial_position_m is None for metrics in xyz):
        raise ValueError("actual source spot view needs a complete saved initial frame")
    initial_all = np.concatenate([metrics.initial_position_m[:, :2] for metrics in xyz])
    center = initial_all.mean(axis=0)
    extent = max(float(np.ptp(initial_all[:, 0])), float(np.ptp(initial_all[:, 1])), 1e-12) * 0.65
    global_radius = max(float(metrics.context.geometry.nodes_m[:, 0].max()) for metrics in xyz)
    matrices = []
    for metrics in xyz:
        initial = metrics.initial_position_m[:, :2]
        capture = metrics.capture_position_m[
            np.isfinite(metrics.capture_position_m).all(axis=1), :2
        ]
        for row, (positions, xlim, ylim) in enumerate(
            (
                (
                    initial,
                    (center[0] - extent, center[0] + extent),
                    (center[1] - extent, center[1] + extent),
                ),
                (capture, (-global_radius, global_radius), (-global_radius, global_radius)),
            )
        ):
            xe, ye = np.linspace(*xlim, 91), np.linspace(*ylim, 91)
            matrices.append(
                (
                    metrics,
                    row,
                    xe,
                    ye,
                    np.histogram2d(positions[:, 0], positions[:, 1], bins=(xe, ye))[0],
                    positions.shape[0],
                )
            )
    maximum = max(float(value[4].max()) for value in matrices)
    parts.append(
        _text(
            34,
            108,
            f"Shared log1p(count) colour; darkest bin = {maximum:g} computational particles.",
            12,
        )
    )
    for i, (_metrics, row, xe, ye, count, n) in enumerate(matrices):
        col = i // 2
        top, left = 170 + row * 385, 95 + col * 620
        xy = _axes(
            parts,
            (left, top, 450, 275),
            (xe[0] * 1000, xe[-1] * 1000),
            (ye[0] * 1000, ye[-1] * 1000),
            "x [mm]",
            "y [mm]",
            equal=True,
        )
        _heat(parts, count, xe * 1000, ye * 1000, xy, maximum, "blue" if row == 0 else "red")
        tag = tuple(pairs)[col]
        label = "initial source" if row == 0 else "terminal capture projection"
        parts.append(_text(left, top - 32, f"Case {tag}, XYZ {label}: N={n:,}", 17))
        parts.append(_text(left, top + 322, f"Outside shown range: {n - int(count.sum())}", 12))
    parts += [
        _text(
            34,
            950,
            "3D viewer uses the actual revolved chamber surface. These XY density panels deliberately do not invent a single-z boundary outline.",
            13,
        )
    ]
    path = destination / "xyz_spot_capture_xy.svg"
    _save_svg(path, parts)
    return path


def _histogram_document(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            key: value.tolist() if isinstance(value, np.ndarray) else value
            for key, value in row.items()
        }
        for row in rows
    ]


def _input_paths(
    args: argparse.Namespace,
) -> tuple[dict[str, tuple[Path, Path]], dict[str, Any] | None]:
    if args.inventory is not None:
        inventory = json.loads(args.inventory.read_text(encoding="utf-8"))
        rows = [row for row in inventory["cases"] if row["kind"] == "main"]
        lookup = {(row["case"], row["mode"]): Path(row["result_path"]) for row in rows}
        if len(rows) != 4 or set(lookup) != {("A", "rz"), ("A", "xyz"), ("P", "rz"), ("P", "xyz")}:
            raise ValueError("inventory must contain exactly the four A/P main RZ/XYZ results")
        return {tag: (lookup[tag, "rz"], lookup[tag, "xyz"]) for tag in ("A", "P")}, {
            "artifact": _artifact(args.inventory),
            "source": inventory.get("source"),
            "meaning": "source assumptions copied from the bound preparation inventory, not inferred from final states",
        }
    paths = (args.case_a_rz, args.case_a_xyz, args.case_p_rz, args.case_p_xyz)
    if any(path is None for path in paths):
        raise ValueError("supply --inventory or all four explicit result paths")
    return {"A": (paths[0], paths[1]), "P": (paths[2], paths[3])}, None


def _rasterize_figures(figures: list[Path], browser: Path) -> dict[str, Any]:
    """Export the task's static SVGs with an existing browser, without runtime dependencies."""
    if not browser.is_file():
        raise ValueError("PNG browser executable does not exist")
    outputs = []
    with tempfile.TemporaryDirectory(
        prefix="spot_figure_png_", ignore_cleanup_errors=True
    ) as profile:
        for path in figures:
            root = ET.parse(path).getroot()
            width, height = int(root.attrib["width"]), int(root.attrib["height"])
            target = path.with_suffix(".png")
            command = [
                str(browser.resolve()),
                "--headless=new",
                "--disable-gpu",
                "--hide-scrollbars",
                "--no-first-run",
                "--disable-background-mode",
                "--disable-sync",
                f"--user-data-dir={profile}",
                f"--screenshot={target}",
                f"--window-size={width},{height}",
                path.resolve().as_uri(),
            ]
            process = subprocess.run(
                command,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=60,
            )
            if process.returncode != 0:
                raise RuntimeError(f"static PNG export failed: {process.stderr[-2000:]}")
            header = target.read_bytes()[:24]
            if header[:8] != b"\x89PNG\r\n\x1a\n" or struct.unpack(">II", header[16:24]) != (
                width,
                height,
            ):
                raise RuntimeError("PNG dimensions do not cover the complete source SVG")
            outputs.append(_artifact(target))
    return {
        "browser": _artifact(browser),
        "figures": outputs,
        "meaning": "static SVG raster export; no simulation or visual interpolation",
    }


def _write_index(destination: Path, figures: list[Path], report: dict[str, Any]) -> None:
    sections = "".join(
        f'<section><h2>{html.escape(path.stem.replace("_", " "))}</h2><img src="{path.name}" alt="{html.escape(path.stem)}"></section>'
        for path in figures
    )
    limits = "".join(f"<li>{html.escape(value)}</li>" for value in report["limits"])
    prefix = "Development only: " if report["mode"].startswith("DEVELOPMENT") else ""
    title = (
        f"{prefix}Case A/P: {report['expected_particles_per_run']:,} particles, RZ and actual XYZ"
    )
    document = f'<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>{title}</title><style>body{{font:16px/1.6 Arial,sans-serif;margin:24px auto;max-width:1400px;padding:0 16px;color:#172033}}img{{width:100%;height:auto}}section{{margin-top:32px}}code{{overflow-wrap:anywhere}}</style><h1>{title}</h1><p>Completed scientific outputs only. All-population metrics and exact identities: <a href="comparison.json">comparison.json</a>. No trajectory is recomputed by this page.</p><ul>{limits}</ul>{sections}</html>'
    (destination / "index.html").write_text(document, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory", type=Path)
    for flag in ("--case-a-rz", "--case-a-xyz", "--case-p-rz", "--case-p-xyz"):
        parser.add_argument(flag, type=Path)
    parser.add_argument("--source-metadata", type=Path)
    parser.add_argument("--output-directory", required=True, type=Path)
    parser.add_argument("--expected-particles", type=int, default=50000)
    parser.add_argument("--histogram-times-s", default=",".join(map(str, DEFAULT_TIMES_S)))
    parser.add_argument("--early-window-s", type=float, default=1e-3)
    parser.add_argument("--development", action="store_true")
    parser.add_argument("--png-browser", type=Path)
    args = parser.parse_args()
    paths, source = _input_paths(args)
    requested = tuple(map(float, args.histogram_times_s.split(",")))
    destination = args.output_directory.resolve()
    destination.mkdir(parents=True, exist_ok=False)
    pairs: dict[str, tuple[ResultMetrics, ResultMetrics]] = {}
    for tag, pair in paths.items():
        left = read_result_metrics(pair[0], histogram_times_s=requested)
        geometry = left.context.geometry.nodes_m
        right = read_result_metrics(
            pair[1],
            histogram_times_s=requested,
            radial_edges_m=np.linspace(geometry[:, 0].min(), geometry[:, 0].max(), 81),
            axial_edges_m=np.linspace(geometry[:, 1].min(), geometry[:, 1].max(), 81),
        )
        if any(metrics.particle_id.size != args.expected_particles for metrics in (left, right)):
            raise ValueError("completed result population differs from the explicitly expected N")
        pairs[tag] = (left, right)
    if args.source_metadata is not None:
        source = {
            "artifact": _artifact(args.source_metadata),
            "document": json.loads(args.source_metadata.read_text(encoding="utf-8")),
        }
    report = {
        "revision": REVISION,
        "producer": _artifact(Path(__file__)),
        "mode": "DEVELOPMENT_NON_50000_OUTPUT"
        if args.development
        else "DESCRIPTIVE_50000_SPOT_DIMENSION_COMPARISON",
        "expected_particles_per_run": args.expected_particles,
        "source_metadata": source,
        "parameters": {
            "requested_histogram_times_s": list(requested),
            "radial_bins": 80,
            "axial_bins": 80,
            "early_window_s": args.early_window_s,
        },
        "cases": {
            tag: {
                "rz": pair[0].document,
                "xyz": pair[1].document,
                "comparison": compare_pair(*pair),
                "saved_rz_histograms": {
                    label: _histogram_document(metrics.histograms)
                    for label, metrics in zip(("rz", "xyz"), pair, strict=True)
                },
            }
            for tag, pair in pairs.items()
        },
        "limits": [
            "A localized XYZ spot is not an axisymmetric annular source. RZ results compare projected dimensional models; angular spreading exists only in XYZ.",
            "All metrics use released computational particles. Model weights are not physical source rates; numerical capture is not certified adhesion or physical flux.",
            "Paired particle SE is an approximate finite-population sampling description under independent particle draws. It excludes run/seed uncertainty, numerical bias and simultaneous confidence.",
            "2D planar scattering/noise and 3D hemisphere scattering/three-component noise are different model semantics. Matching IDs do not imply matching Brownian paths.",
            "Figures show exact saved states and event-derived outcomes. They do not reconstruct unsaved bounces or continuous OU first passage.",
            "This task does not establish native COMSOL solver parity or experimental physical validation.",
        ],
    }
    figures = [
        render_outcomes(pairs, destination, args.early_window_s),
        render_capture_rz(pairs, destination),
        render_xyz_spot(pairs, destination),
    ]
    figures += [render_rz_panels(*pair, destination, tag) for tag, pair in pairs.items()]
    report["figures"] = [_artifact(path) for path in figures]
    if args.png_browser is not None:
        report["png_export"] = _rasterize_figures(figures, args.png_browser)
    (destination / "comparison.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    _write_index(destination, figures, report)
    print(
        json.dumps(
            {
                "output_directory": str(destination),
                "cases": {
                    tag: {
                        label: metrics.document["primary_metrics"]
                        for label, metrics in zip(("rz", "xyz"), pair, strict=True)
                    }
                    for tag, pair in pairs.items()
                },
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
