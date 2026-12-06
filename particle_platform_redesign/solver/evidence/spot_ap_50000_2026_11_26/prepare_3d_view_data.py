"""Export saved A/P XYZ frames for all-ID animation and a fixed 2000-ID view."""

from __future__ import annotations

import argparse
import base64
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

from chamber_particles import open_result
from chamber_particles.lifecycle import ACTIVE, ESCAPED, STUCK


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def indices(ids, query):
    rows = np.searchsorted(ids, query)
    if np.any(rows >= len(ids)) or not np.array_equal(ids[rows], query):
        raise ValueError("unexpected or missing particle identity")
    return rows


def wire_geometry(context) -> np.ndarray:
    geometry = context.geometry
    lines = geometry.nodes_m[geometry.boundary.line2] * 1000
    lines = lines[np.any(lines[:, :, 0] != 0, axis=1)]
    wire = []
    for angle in np.linspace(0, 2 * np.pi, 8, endpoint=False):
        wire.extend(
            np.stack(
                (lines[:, :, 0] * np.cos(angle), lines[:, :, 0] * np.sin(angle), lines[:, :, 1]),
                axis=-1,
            )
        )
    adjacent = {}
    for first, last in geometry.boundary.line2:
        adjacent.setdefault(int(first), []).append(int(last))
        adjacent.setdefault(int(last), []).append(int(first))
    theta = np.linspace(0, 2 * np.pi, 49)
    for node, neighbors in adjacent.items():
        point = geometry.nodes_m[node]
        if point[0] == 0 or len(neighbors) != 2:
            continue
        first, last = geometry.nodes_m[neighbors] - point
        cross = first[0] * last[1] - first[1] * last[0]
        if abs(cross) <= 1e-8 * np.linalg.norm(first) * np.linalg.norm(last):
            continue
        radius, height = point * 1000
        circle = np.column_stack(
            (radius * np.cos(theta), radius * np.sin(theta), np.full(theta.size, height))
        )
        wire.extend(np.stack((circle[:-1], circle[1:]), axis=1))
    return np.asarray(wire, dtype="<f4")


def terminal_events(result, ids):
    n = len(ids)
    times, positions, life = np.full(n, np.nan), np.full((n, 3), np.nan), np.zeros(n, np.uint8)
    event_ids, event_times, event_positions = [], [], []
    for batch in result.iter_boundary_event_batches(batch_rows=8192):
        if not np.all(batch.interaction_kind == "wall"):
            raise ValueError("the bound A/P display does not infer topology jumps")
        rows = indices(ids, batch.particle_id)
        event_ids.append(rows)
        event_times.append(batch.time_s)
        event_positions.append(batch.position_m * 1000)
        ended = np.isin(batch.outcome, ("stuck", "escaped"))
        target = rows[ended]
        if np.unique(target).size != len(target) or np.isfinite(times[target]).any():
            raise ValueError("duplicate terminal event")
        times[target] = batch.time_s[ended]
        positions[target] = batch.position_m[ended] * 1000
        life[target] = np.where(batch.outcome[ended] == "stuck", STUCK, ESCAPED)
    if not np.isfinite(times).all() or not np.isfinite(positions).all():
        raise ValueError("all particles require exact terminal event coverage")
    return (
        times,
        positions,
        life,
        np.concatenate(event_ids),
        np.concatenate(event_times),
        np.concatenate(event_positions),
    )


def read_case(path: Path, sample: np.ndarray):
    result = open_result(path)
    context, final = result.read_context(), result.read_final()
    ids, n = final.particle_id, len(final.particle_id)
    if context.state_basis != "cartesian_xyz" or n != 50000:
        raise ValueError("expected the registered real XYZ main case")
    release = result.read_release_events()
    if (
        len(release.particle_id) != n
        or np.unique(release.particle_id).size != n
        or np.any(release.time_s != 0)
    ):
        raise ValueError("the source must contain all50000 time-zero releases")
    terminal_time, terminal_position, terminal_life, event_rows, event_times, _event_positions = (
        terminal_events(result, ids)
    )
    if not np.array_equal(terminal_life, final.lifecycle):
        raise ValueError("terminal ledger and final lifecycle differ")
    frames, lives, clocks, counts, offsets = [], [], [], [], [0]
    active_rows, active_positions = [], []
    for frame in result.iter_frames():
        rows = indices(ids, frame.particle_id)
        ended = terminal_time <= frame.time_s
        lifecycle = np.where(ended, terminal_life, ACTIVE).astype(np.uint8)
        if not np.array_equal(lifecycle[rows], frame.lifecycle):
            raise ValueError("timewise lifecycle reconstruction differs from saved frame")
        observed = frame.lifecycle == ACTIVE
        active = rows[observed]
        if (
            len(active) != np.count_nonzero(~ended)
            or not np.isfinite(frame.position_m[observed]).all()
        ):
            raise ValueError("active saved coverage is incomplete")
        display = terminal_position.astype("<f4")
        display[active] = frame.position_m[observed] * 1000
        if not np.isfinite(display).all():
            raise ValueError("all-ID display lost a particle")
        frames.append(display)
        lives.append(lifecycle)
        clocks.append(frame.time_s)
        active_rows.append(active.astype("<i4"))
        active_positions.append((frame.position_m[observed] * 1000).astype("<f4"))
        offsets.append(offsets[-1] + len(active))
        counts.append(
            [int(np.count_nonzero(lifecycle == code)) for code in (ACTIVE, STUCK, ESCAPED)]
        )
    positions = np.stack(frames)
    lifecycle = np.stack(lives)
    times = np.asarray(clocks, dtype="<f8")
    cuts = np.zeros((len(times) - 1, len(sample)), dtype=np.uint8)
    sample_lookup = np.full(n, -1, dtype=np.int32)
    sample_lookup[sample] = np.arange(len(sample))
    selected = sample_lookup[event_rows] >= 0
    intervals = np.searchsorted(times, event_times[selected], side="left") - 1
    in_interval = (intervals >= 0) & (intervals < len(times) - 1)
    cuts[intervals[in_interval], sample_lookup[event_rows[selected][in_interval]]] = 1
    tracks = positions[:, sample].copy()
    sample_life = lifecycle[:, sample].copy()
    tracks[sample_life != ACTIVE] = np.nan
    arrays = {
        "positions_mm": positions,
        "lifecycle": lifecycle,
        "active_tracks_mm": tracks,
        "sample_cuts": cuts,
        "sample_positions_mm": positions[:, sample].copy(),
        "sample_lifecycle": sample_life,
        "active_offsets": np.asarray(offsets, dtype="<i4"),
        "active_indices": np.concatenate(active_rows),
        "active_xyz_mm": np.concatenate(active_positions),
        "terminal_xyz_mm": terminal_position.astype("<f4"),
        "terminal_time_us": (terminal_time * 1e6).astype("<f8"),
        "terminal_lifecycle": terminal_life,
    }
    meta = {
        "path": str(path.resolve()),
        "manifest_sha256": sha(path / "run.json"),
        "canonical_data_content_hash": context.data_content_hash,
        "particles": n,
        "frames": len(times),
        "all_id_coverage_every_frame": True,
        "counts_active_stuck_escaped": counts,
        "sample_final_counts": [
            int(np.count_nonzero(terminal_life[sample] == code))
            for code in (ACTIVE, STUCK, ESCAPED)
        ],
        "active_saved_rows": int(offsets[-1]),
        "latest_terminal_time_us": float(terminal_time.max() * 1e6),
        "sample_event_spanning_intervals_cut": int(cuts.sum()),
        "failure_events": result.manifest_document()["counts"]["failure_events"],
    }
    return times, ids, arrays, meta, context


def packed(array: np.ndarray) -> dict:
    contiguous = np.ascontiguousarray(array)
    return {
        "dtype": contiguous.dtype.str,
        "shape": list(contiguous.shape),
        "gzip_base64": base64.b64encode(
            gzip.compress(contiguous.tobytes(), compresslevel=6, mtime=0)
        ).decode("ascii"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    sample = np.linspace(0, 49999, 2000, dtype=np.int64)
    shared, web_points, web_tracks, cases = {"sample_indices": sample}, {}, {}, {}
    for case in "AP":
        print(f"Reading saved {case} all50000", flush=True)
        path = args.root / "cases" / f"case{case}" / "main/xyz/h0p5us_d2/result"
        times, ids, arrays, meta, context = read_case(path, sample)
        if "times_s" in shared and not np.array_equal(times, shared["times_s"]):
            raise ValueError("case observation clocks differ")
        shared.update(times_s=times, particle_ids=ids, sample_ids=ids[sample])
        for name in ("positions_mm", "lifecycle", "active_tracks_mm", "sample_cuts"):
            shared[f"{case}_{name}"] = arrays[name]
        point_names = (
            "active_offsets",
            "active_indices",
            "active_xyz_mm",
            "terminal_xyz_mm",
            "terminal_time_us",
            "terminal_lifecycle",
        )
        track_names = ("sample_positions_mm", "sample_lifecycle", "sample_cuts")
        web_points[case] = {name: packed(arrays[name]) for name in point_names}
        web_tracks[case] = {name: packed(arrays[name]) for name in track_names}
        cases[case] = meta
        wire = wire_geometry(context)
        if "wire_segments_mm" in shared and not np.array_equal(wire, shared["wire_segments_mm"]):
            raise ValueError("case display geometries differ")
        shared["wire_segments_mm"] = wire
    np.savez_compressed(args.output / "display_data.npz", **shared)
    metadata = {
        "revision": "saved_ap_xyz_all50000_sample2000_v1",
        "producer_sha256": sha(Path(__file__)),
        "units": "mm",
        "cases": cases,
        "times_s": times.tolist(),
        "source_center_xyz_mm": [160.0, 0.0, 24.5],
        "sample_ids": shared["sample_ids"].tolist(),
        "sample_rule": "2000 evenly spaced stable IDs selected independently of outcomes, same A/P",
        "npz_sha256": sha(args.output / "display_data.npz"),
        "all_id_display": "active=saved finite XYZ; stuck=exact terminal position; escaped=accumulated exact outlet event marker, not post-escape state",
        "path_rule": "sample lines only between consecutive ACTIVE saved points, cutting every recorded wall event interval; no interpolation",
        "display_precision": "float32 mm for positions only; original float64 scientific results unchanged",
        "new_simulation": False,
        "camera": {"yaw": 0.65, "pitch": 0.45, "center_mm": [0, 0, 65], "span_mm": 500},
        "clock_meaning": "121 nonuniform saved observations; no unsaved states; all terminal by2ms, full30ms retained",
        "wire_segments": len(wire),
    }
    (args.output / "metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    common = {"meta": metadata, "wire": packed(wire)}
    (args.output / "web_points.json").write_text(
        json.dumps({**common, "mode": "points", "cases": web_points}, separators=(",", ":")),
        encoding="utf-8",
    )
    (args.output / "web_tracks.json").write_text(
        json.dumps({**common, "mode": "tracks", "cases": web_tracks}, separators=(",", ":")),
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "output": str(args.output),
                "npz_bytes": (args.output / "display_data.npz").stat().st_size,
                "point_web_bytes": (args.output / "web_points.json").stat().st_size,
                "track_web_bytes": (args.output / "web_tracks.json").stat().st_size,
            },
            ensure_ascii=False,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
