"""Cylindrical result bins with the actual revolved domain and surface measure."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from itertools import pairwise

import numpy as np

from chamber_particles.lifecycle import ACTIVE, STUCK

from ..selection import ResultCohort


def cylindrical_coordinates(
    position: np.ndarray, velocity: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Return r/theta/z/vr/vtheta/vz; theta and transverse components are NaN on axis."""
    radius = np.hypot(position[:, 0], position[:, 1])
    defined = radius != 0
    values = np.full((position.shape[0], 6), np.nan)
    values[:, 0], values[:, 2], values[:, 5] = radius, position[:, 2], velocity[:, 2]
    x, y = position[defined, 0] / radius[defined], position[defined, 1] / radius[defined]
    values[defined, 1] = np.mod(np.arctan2(position[defined, 1], position[defined, 0]), 2 * np.pi)
    values[defined, 3] = x * velocity[defined, 0] + y * velocity[defined, 1]
    values[defined, 4] = x * velocity[defined, 1] - y * velocity[defined, 0]
    return values, defined


def _edges(raw: tuple[float, ...], label: str) -> np.ndarray:
    values = np.asarray(raw, dtype=np.float64)
    if (
        values.ndim != 1
        or values.size < 2
        or not np.isfinite(values).all()
        or np.any(np.diff(values) <= 0)
    ):
        raise ValueError(f"{label} edges must be finite and strictly increasing")
    return values


def _weight_meaning(cohort: ResultCohort) -> str:
    selected_sources = set(map(int, cohort.final.source_id[cohort.selected]))
    meanings = {
        source.weight_meaning
        for source in cohort.context.sources
        if source.source_id in selected_sources
    }
    return next(iter(meanings)) if len(meanings) == 1 else "mixed_or_empty"


def _density(weight: np.ndarray, measure: np.ndarray) -> list:
    result = np.full(weight.shape, np.nan)
    np.divide(weight, measure, out=result, where=measure > 0)
    return _json_numbers(result)


def _json_numbers(values: np.ndarray) -> list:
    array = values.astype(object)
    array[~np.isfinite(values)] = None
    return array.tolist()


def _clip_polygon(polygon: np.ndarray, axis: int, bound: float, keep_above: bool) -> np.ndarray:
    if not polygon.size:
        return polygon
    output: list[np.ndarray] = []
    previous = polygon[-1]
    previous_inside = previous[axis] >= bound if keep_above else previous[axis] <= bound
    for point in polygon:
        inside = point[axis] >= bound if keep_above else point[axis] <= bound
        if inside != previous_inside:
            parameter = (bound - previous[axis]) / (point[axis] - previous[axis])
            intersection = previous + parameter * (point - previous)
            intersection[axis] = bound
            output.append(intersection)
        if inside:
            output.append(point)
        previous, previous_inside = point, inside
    return np.asarray(output, dtype=np.float64).reshape((-1, 2))


def _radial_area_moment(polygon: np.ndarray) -> float:
    if len(polygon) < 3:
        return 0.0
    # Translate before the cross products, retaining small cells at large origins.
    origin = polygon[0]
    local = polygon - origin
    following = np.roll(local, -1, axis=0)
    cross = local[:, 0] * following[:, 1] - following[:, 0] * local[:, 1]
    area = cross.sum() / 2
    radial_moment = ((local[:, 0] + following[:, 0]) * cross).sum() / 6
    result = float(radial_moment + origin[0] * area)
    if result < 0:
        raise ValueError("clipped geometry produced a negative radial volume measure")
    return result


def _cell_polygons(cohort: ResultCohort) -> Iterable[np.ndarray]:
    geometry = cohort.context.geometry
    for cells in (geometry.tri3, geometry.quad4):
        if cells is not None:
            for cell in cells:
                yield geometry.nodes_m[cell]


def _domain_volume(
    cohort: ResultCohort, radial: np.ndarray, theta: np.ndarray, axial: np.ndarray
) -> np.ndarray:
    moment = np.zeros((radial.size - 1, axial.size - 1))
    for polygon in _cell_polygons(cohort):
        lower, upper = polygon.min(axis=0), polygon.max(axis=0)
        first = np.maximum(
            0,
            [
                np.searchsorted(radial, lower[0], side="right") - 1,
                np.searchsorted(axial, lower[1], side="right") - 1,
            ],
        )
        stop = np.minimum(
            [radial.size - 1, axial.size - 1],
            [
                np.searchsorted(radial, upper[0], side="left"),
                np.searchsorted(axial, upper[1], side="left"),
            ],
        )
        for i in range(int(first[0]), int(stop[0])):
            for j in range(int(first[1]), int(stop[1])):
                clipped = polygon
                for axis, edge, above in (
                    (0, radial[i], True),
                    (0, radial[i + 1], False),
                    (1, axial[j], True),
                    (1, axial[j + 1], False),
                ):
                    clipped = _clip_polygon(clipped, axis, float(edge), above)
                moment[i, j] += _radial_area_moment(clipped)
    return moment[:, None, :] * np.diff(theta)[None, :, None]


def _surface_area(
    cohort: ResultCohort, boundary_id: int, radial: np.ndarray, theta: np.ndarray
) -> np.ndarray:
    geometry = cohort.context.geometry
    moment = np.zeros(radial.size - 1)
    for facet in np.flatnonzero(geometry.boundary.boundary_id == boundary_id):
        first, last = geometry.nodes_m[geometry.boundary.line2[facet]]
        delta = last - first
        length = float(np.linalg.norm(delta))
        for i, (low, high) in enumerate(pairwise(radial)):
            if delta[0] == 0:
                index = min(
                    int(np.searchsorted(radial, first[0], side="right") - 1), radial.size - 2
                )
                if index == i and radial[0] <= first[0] <= radial[-1]:
                    moment[i] += length * first[0]
                continue
            roots = sorted(((low - first[0]) / delta[0], (high - first[0]) / delta[0]))
            a, b = max(0.0, roots[0]), min(1.0, roots[1])
            if b > a:
                moment[i] += length * (b - a) * (first[0] + delta[0] * (b + a) / 2)
    return moment[:, None] * np.diff(theta)[None, :]


def _coordinates(position: np.ndarray, theta: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    radius = np.hypot(position[:, 0], position[:, 1])
    angle = np.mod(np.arctan2(position[:, 1], position[:, 0]), 2 * np.pi)
    # An axis point belongs to the full circle once; no angular sector is inferred.
    full_circle = theta.size == 2 and theta[0] == 0 and theta[-1] == 2 * np.pi
    valid = np.isfinite(position).all(axis=1) & ((radius > 0) | full_circle)
    return np.column_stack((radius, angle, position[:, 2])), valid


def _histogram(
    position: np.ndarray, weights: np.ndarray, edges: tuple[np.ndarray, ...]
) -> dict[str, object]:
    values, valid = _coordinates(position, edges[1])
    values = values[:, : len(edges)]
    retained = valid & (values[:, 1] < edges[1][-1])
    counts = np.histogramdd(values[retained], bins=edges)[0].astype(np.int64)
    weighted = np.histogramdd(values[retained], bins=edges, weights=weights[retained])[0]
    return {
        "particles": counts.tolist(),
        "model_weight": weighted.tolist(),
        "undefined_angular_particles": int(np.count_nonzero(~valid)),
        "outside_range_particles": int(valid.sum() - counts.sum()),
    }


def spatial_summary(
    cohort: ResultCohort,
    terminal_boundary_id: np.ndarray,
    terminal_time_s: np.ndarray,
    *,
    radial_bin_edges_m: tuple[float, ...] | None,
    azimuth_bin_edges_rad: tuple[float, ...] | None,
    axial_bin_edges_m: tuple[float, ...] | None,
    surface_boundary_ids: tuple[int, ...] | None,
    flux_window_s: tuple[float, float] | None,
    expected_active_counts: dict[float, int],
) -> dict[str, object] | None:
    """Evaluate requested cylindrical bins; do not infer a physical weight or a source rate."""
    if all(
        value is None
        for value in (
            radial_bin_edges_m,
            azimuth_bin_edges_rad,
            axial_bin_edges_m,
            surface_boundary_ids,
            flux_window_s,
        )
    ):
        return None
    if cohort.context.state_basis != "cartesian_xyz":
        raise ValueError("cylindrical spatial bins require an XYZ result")
    bounds = cohort.context.geometry.nodes_m
    radial = _edges(
        radial_bin_edges_m
        if radial_bin_edges_m is not None
        else (float(bounds[:, 0].min()), float(bounds[:, 0].max())),
        "radial",
    )
    theta = _edges(
        azimuth_bin_edges_rad if azimuth_bin_edges_rad is not None else (0.0, 2 * np.pi), "azimuth"
    )
    axial = _edges(
        axial_bin_edges_m
        if axial_bin_edges_m is not None
        else (float(bounds[:, 1].min()), float(bounds[:, 1].max())),
        "axial",
    )
    if radial[0] < 0 or theta[0] < 0 or theta[-1] > 2 * np.pi:
        raise ValueError("radial bins require r>=0 and azimuth bins must lie in [0,2*pi]")
    if (radial.size - 1) * (theta.size - 1) * (axial.size - 1) > 100_000:
        raise ValueError("spatial summary is limited to 100000 bins")
    meaning = _weight_meaning(cohort)
    volume = _domain_volume(cohort, radial, theta, axial)
    frames = _occupancy_frames(
        cohort, (radial, theta, axial), volume, meaning, expected_active_counts
    )
    surfaces = _surface_summaries(
        cohort,
        terminal_boundary_id,
        terminal_time_s,
        radial,
        theta,
        surface_boundary_ids,
        flux_window_s,
        meaning,
    )
    return {
        "basis": "cylindrical_r_theta_z",
        "radial_edges_m": radial.tolist(),
        "azimuth_edges_rad": theta.tolist(),
        "axial_edges_m": axial.tolist(),
        "weight_meaning": meaning,
        "volume_m3": volume.tolist(),
        "active_occupancy": frames,
        "active_occupancy_available": bool(frames),
        "terminal_capture_surfaces": surfaces,
        "occupancy_coverage": "saved selected rows only; absent frame rows are not filled with zero or inferred active state",
        "bin_convention": "radial/axial final bin includes its right edge; azimuth sectors are always half-open",
        "meaning": "instantaneous active occupancy and one final numerical capture per particle; no full-circle source scaling",
        "axis_meaning": "axis points counted once for a single full-circle bin; angular sectors leave them undefined",
    }


def _occupancy_frames(
    cohort: ResultCohort,
    edges: tuple[np.ndarray, ...],
    volume: np.ndarray,
    meaning: str,
    expected_active_counts: dict[float, int],
) -> list[dict[str, object]]:
    """Count saved active rows and qualify physical density by independent ledger coverage."""
    frames = []
    for frame in cohort.result.iter_frames():
        index = np.searchsorted(cohort.selected_ids, frame.particle_id)
        selected = index < cohort.selected_ids.size
        selected[selected] &= cohort.selected_ids[index[selected]] == frame.particle_id[selected]
        stored_selected_rows = int(selected.sum())
        selected &= frame.lifecycle == ACTIVE
        final_rows = np.searchsorted(cohort.final.particle_id, frame.particle_id[selected])
        histogram = _histogram(
            frame.position_m[selected],
            cohort.final.model_weight[final_rows],
            edges,
        )
        histogram["time_s"] = frame.time_s
        histogram["stored_selected_rows"] = stored_selected_rows
        histogram["selected_population"] = int(cohort.selected_ids.size)
        expected = expected_active_counts.get(frame.time_s)
        complete = expected == int(selected.sum()) if expected is not None else False
        histogram["expected_active_particles"] = expected
        histogram["active_cohort_coverage"] = (
            ("complete" if complete else "incomplete") if expected is not None else "unknown"
        )
        histogram["computational_particles_per_m3"] = _density(
            np.asarray(histogram["particles"]), volume
        )
        histogram["physical_particles_per_m3"] = (
            _density(np.asarray(histogram["model_weight"]), volume)
            if meaning == "physical_particle_count" and complete
            else None
        )
        frames.append(histogram)
    return frames


def _surface_summaries(
    cohort: ResultCohort,
    terminal_boundary_id: np.ndarray,
    terminal_time_s: np.ndarray,
    radial: np.ndarray,
    theta: np.ndarray,
    boundaries: tuple[int, ...] | None,
    window: tuple[float, float] | None,
    meaning: str,
) -> list[dict[str, object]]:
    boundaries = _surface_selection(cohort, boundaries, window)
    final, selected = cohort.final, cohort.selected
    retained = final.lifecycle[selected] == STUCK
    complete = bool(
        np.all((terminal_boundary_id[retained] >= 0) & np.isfinite(terminal_time_s[retained]))
    )
    window_coverage = _window_coverage(cohort, window)
    physical = meaning == "physical_particle_count" and complete and window_coverage != "unknown"
    if window is not None:
        retained &= (terminal_time_s >= window[0]) & (terminal_time_s < window[1])
    result = []
    for boundary in boundaries:
        mask = retained & (terminal_boundary_id == boundary)
        positions, weights = final.position_m[selected][mask], final.model_weight[selected][mask]
        histogram = _histogram(positions, weights, (radial, theta))
        area = _surface_area(cohort, boundary, radial, theta)
        counts, weighted = np.asarray(histogram["particles"]), np.asarray(histogram["model_weight"])
        result.append(
            {
                "boundary_id": boundary,
                "area_m2": area.tolist(),
                **histogram,
                "computational_particles_per_m2": _density(counts, area),
                "physical_particles_per_m2": _density(weighted, area) if physical else None,
                "physical_particle_flux_per_m2_s": _density(
                    weighted, area * (window[1] - window[0])
                )
                if physical and window is not None
                else None,
                "capture_coverage": "complete" if complete else "incomplete",
                "window_coverage": window_coverage,
                "window_s": None if window is None else list(window),
                "window_convention": "start inclusive, end exclusive",
            }
        )
    return result


def _window_coverage(cohort: ResultCohort, window: tuple[float, float] | None) -> str:
    if window is None:
        return "not_requested"
    clock = cohort.result.manifest.get("time")
    if not isinstance(clock, Mapping):
        return "unknown"
    start, end = clock.get("start_s"), clock.get("end_s")
    if not isinstance(start, (int, float)) or not isinstance(end, (int, float)):
        return "unknown"
    if window[0] < start or window[1] > end:
        raise ValueError("flux_window_s must lie within the completed run interval")
    return "complete"


def _surface_selection(
    cohort: ResultCohort, boundaries: tuple[int, ...] | None, window: tuple[float, float] | None
) -> tuple[int, ...]:
    if window is not None and (
        len(window) != 2 or not np.isfinite(window).all() or window[1] <= window[0]
    ):
        raise ValueError("flux_window_s must give a finite increasing start/end pair")
    if window is not None and boundaries is None:
        raise ValueError("flux_window_s requires explicit surface_boundary_ids")
    if boundaries is None:
        return ()
    known = set(map(int, cohort.context.geometry.boundary.boundary_id))
    if len(set(boundaries)) != len(boundaries) or any(
        type(value) is not int or value not in known for value in boundaries
    ):
        raise ValueError("surface_boundary_ids must name unique known boundary IDs")
    return boundaries
