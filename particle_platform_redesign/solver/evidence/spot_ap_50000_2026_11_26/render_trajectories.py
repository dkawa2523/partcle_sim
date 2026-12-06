"""Draw saved A/P spot trajectories; no integration or unsaved path reconstruction.

Run with the task-only matplotlib overlay, leaving the solver lock unchanged:
uv run --locked --with matplotlib==3.10.7 python THIS_FILE --root ROOT --output NEW_DIR
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.colors import Normalize
from matplotlib.font_manager import FontProperties, fontManager
from matplotlib.lines import Line2D
from mpl_toolkits.mplot3d.art3d import Line3DCollection

from chamber_particles import open_result
from chamber_particles.lifecycle import ACTIVE

REVISION = "spot_ap_saved_trajectory_figures_v1"
COLORS = {"rz": "#225ea8", "xyz": "#c53642"}
SAMPLE_COUNT = 64


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def configure_fonts() -> None:
    for filename in ("meiryo.ttc", "YuGothM.ttc"):
        path = Path("C:/Windows/Fonts") / filename
        if path.is_file():
            fontManager.addfont(path)
            plt.rcParams["font.family"] = FontProperties(fname=path).get_name()
            break
    plt.rcParams.update({"font.size": 11, "axes.unicode_minus": False, "svg.fonttype": "none"})


def index_rows(ids: np.ndarray, selected: np.ndarray) -> np.ndarray:
    rows = np.searchsorted(ids, selected)
    if np.any(rows >= len(ids)) or not np.array_equal(ids[rows], selected):
        raise ValueError("stable particle identity missing")
    return rows


def paths_from_saved(points: np.ndarray, cuts: np.ndarray) -> list[np.ndarray]:
    """Separate finite consecutive active observations at every recorded event."""
    paths = []
    for row in range(len(points)):
        observed = np.flatnonzero(np.isfinite(points[row]).all(axis=1))
        if observed.size < 2:
            continue
        interrupted = (np.diff(observed) != 1) | cuts[row, observed[:-1]]
        paths.extend(
            points[row, run]
            for run in np.split(observed, np.flatnonzero(interrupted) + 1)
            if run.size >= 2
        )
    return paths


def read_saved(result_path: Path, sample_ids: np.ndarray) -> dict:
    result = open_result(result_path)
    context, final = result.read_context(), result.read_final()
    ids = final.particle_id
    if len(ids) != 50000 or result.manifest_document()["status"] != "complete":
        raise ValueError("expected complete 50000-particle main result")
    times, frames = [], []
    for frame in result.iter_frames():
        positions = np.full((len(ids), result.state_dimension), np.nan)
        keep = (frame.lifecycle == ACTIVE) & np.isfinite(frame.position_m).all(axis=1)
        rows = index_rows(ids, frame.particle_id[keep])
        positions[rows] = frame.position_m[keep] * 1000
        times.append(frame.time_s)
        frames.append(positions)
    points = np.stack(frames, axis=1)
    times = np.asarray(times)
    initial = points[:, 0].copy()
    if not np.isfinite(initial).all():
        raise ValueError("all released particles must be spatially covered at t=0")
    cuts = np.zeros((len(ids), len(times) - 1), dtype=bool)
    event_points, event_kinds = [], []
    sample_rows = index_rows(ids, sample_ids)
    for batch in result.iter_boundary_event_batches(batch_rows=8192):
        rows = index_rows(ids, batch.particle_id)
        intervals = np.searchsorted(times, batch.time_s, side="left") - 1
        eligible = (intervals >= 0) & (intervals < cuts.shape[1])
        cuts[rows[eligible], intervals[eligible]] = True
        selected = np.isin(batch.particle_id, sample_ids)
        event_points.extend(batch.position_m[selected] * 1000)
        event_kinds.extend(batch.outcome[selected].tolist())
    terminal = np.full_like(initial, np.nan)
    outcomes = np.full(len(ids), "unknown", dtype=object)
    event_total = 0
    for batch in result.iter_boundary_event_batches(batch_rows=8192):
        event_total += len(batch.time_s)
        ended = np.isin(batch.outcome, ("stuck", "escaped"))
        rows = index_rows(ids, batch.particle_id[ended])
        terminal[rows] = batch.position_m[ended] * 1000
        outcomes[rows] = batch.outcome[ended]
    if not np.isfinite(terminal).all():
        raise ValueError("all main trajectories require an exact terminal marker")
    rz = (
        points
        if result.state_dimension == 2
        else np.stack((np.hypot(points[:, :, 0], points[:, :, 1]), points[:, :, 2]), axis=-1)
    )
    return {
        "context": context,
        "all_paths": paths_from_saved(rz, cuts),
        "sample_paths": paths_from_saved(rz[sample_rows], cuts[sample_rows]),
        "sample_xyz": points[sample_rows].copy(),
        "sample_cuts": cuts[sample_rows].copy(),
        "initial": initial,
        "terminal": terminal,
        "outcomes": outcomes,
        "sample_rows": sample_rows,
        "sample_events": np.asarray(event_points),
        "sample_event_outcomes": np.asarray(event_kinds),
        "time_s": times,
        "receipt": {
            "result": str(result_path.resolve()),
            "manifest_sha256": digest(result_path / "run.json"),
            "canonical_data_content_hash": context.data_content_hash,
            "state_basis": context.state_basis,
            "particle_count": len(ids),
            "observations": len(times),
            "time_window_s": [float(times[0]), float(times[-1])],
            "all_initial_positions_finite": True,
            "all_terminal_event_positions_finite": True,
            "event_count": event_total,
            "recorded_event_intervals_cut": int(cuts.sum()),
            "active_observation_rows": int(np.isfinite(points).all(axis=2).sum()),
            "all_path_pieces": 0,
        },
    }


def geometry_rz(ax, context) -> None:
    geometry = context.geometry
    lines = geometry.nodes_m[geometry.boundary.line2] * 1000
    on_axis = np.all(lines[:, :, 0] == 0, axis=1)
    ax.add_collection(LineCollection(lines[~on_axis], colors="#576270", linewidths=0.8, zorder=4))
    ax.axvline(0, color="#8a929e", linewidth=0.7, linestyle="--")
    ax.set(xlim=(-4, 254), ylim=(-3, 133), xlabel="r [mm]", ylabel="z [mm]")
    ax.set_aspect("equal", adjustable="box")
    ax.grid(alpha=0.15)


def projected(values: np.ndarray) -> np.ndarray:
    if values.shape[1] == 2:
        return values
    return np.column_stack((np.hypot(values[:, 0], values[:, 1]), values[:, 2]))


def rz_figure(data: dict, destination: Path, *, sampled: bool) -> Path:
    count = SAMPLE_COUNT if sampled else 50000
    fig, axes = plt.subplots(2, 2, figsize=(13.4, 8.7))
    fig.suptitle(f"ケースA / P:粒子軌道のRZ表示(各 {count:,} 粒子)", fontsize=18, y=0.98)
    for row, case in enumerate("AP"):
        for col, mode in enumerate(("rz", "xyz")):
            current, ax = data[case, mode], axes[row, col]
            geometry_rz(ax, current["context"])
            paths = current["sample_paths"] if sampled else current["all_paths"]
            ax.add_collection(
                LineCollection(
                    paths,
                    colors=COLORS[mode],
                    linewidths=0.75 if sampled else 0.18,
                    alpha=0.65 if sampled else 0.012,
                    zorder=2,
                )
            )
            rows = current["sample_rows"] if sampled else np.arange(50000)
            end = projected(current["terminal"][rows])
            fate = current["outcomes"][rows]
            for outcome, marker, color in (("stuck", "o", "#dc7b13"), ("escaped", "^", "#008b78")):
                p = end[fate == outcome]
                ax.scatter(
                    p[:, 0],
                    p[:, 1],
                    s=19 if sampled else 0.8,
                    marker=marker,
                    color=color,
                    alpha=0.9 if sampled else 0.18,
                    zorder=5,
                )
            start = projected(current["initial"][rows])
            ax.scatter(start[:, 0], start[:, 1], color="black", marker="*", s=35, zorder=6)
            motion = "2D RZ" if mode == "rz" else "3D XYZ → (r,z)"
            ax.set_title(f"ケース{case}  |  {motion}", fontsize=13)
    legend = [
        Line2D([], [], color="black", marker="*", linestyle="", label="スポット源"),
        Line2D([], [], color="#dc7b13", marker="o", linestyle="", label="停止位置(event)"),
        Line2D([], [], color="#008b78", marker="^", linestyle="", label="流出位置(event)"),
    ]
    fig.legend(
        handles=legend, loc="lower center", ncol=3, bbox_to_anchor=(0.5, 0.065), frameon=False
    )
    caption = (
        "同じ固定64 IDの例示。独立Brownian軌道の一致判定には使いません。"
        if sampled
        else "全50,000 IDを使用。線の濃さは計算粒子の表示重なりで、物理濃度ではありません。"
    )
    fig.text(0.5, 0.045, caption, ha="center", fontsize=10)
    fig.text(
        0.5,
        0.023,
        "保存active位置の直線接続のみ。記録wall event・欠測で分断。未保存の反射/RZ軸foldは復元していません。",
        ha="center",
        fontsize=9,
    )
    fig.subplots_adjust(left=0.06, right=0.98, bottom=0.17, top=0.9, hspace=0.36, wspace=0.15)
    path = destination / (
        "trajectories_rz_sample64.png" if sampled else "trajectories_rz_all50000.png"
    )
    fig.savefig(path, dpi=170)
    if sampled:
        fig.savefig(path.with_suffix(".svg"))
    plt.close(fig)
    return path


def geometry_corners(context) -> list[np.ndarray]:
    geometry = context.geometry
    adjacent = {}
    for first, last in geometry.boundary.line2:
        adjacent.setdefault(int(first), []).append(int(last))
        adjacent.setdefault(int(last), []).append(int(first))
    corners = []
    for node, neighbors in adjacent.items():
        point = geometry.nodes_m[node]
        if point[0] == 0 or len(neighbors) != 2:
            continue
        first, last = geometry.nodes_m[neighbors] - point
        cross = first[0] * last[1] - first[1] * last[0]
        if abs(cross) > 1e-8 * np.linalg.norm(first) * np.linalg.norm(last):
            corners.append(point * 1000)
    return corners


def geometry_xyz(ax, context) -> None:
    lines = context.geometry.nodes_m[context.geometry.boundary.line2] * 1000
    lines = lines[np.any(lines[:, :, 0] != 0, axis=1)]
    wire = []
    for theta in np.linspace(0, 2 * np.pi, 8, endpoint=False):
        wire.extend(
            np.stack(
                (lines[:, :, 0] * np.cos(theta), lines[:, :, 0] * np.sin(theta), lines[:, :, 1]),
                axis=-1,
            )
        )
    ax.add_collection3d(Line3DCollection(wire, colors="#a7adb6", linewidths=0.35, alpha=0.45))
    # Rings at geometric corners; each is a display curve, not a collision mesh.
    for radius, height in geometry_corners(context):
        theta = np.linspace(0, 2 * np.pi, 100)
        ax.plot(
            radius * np.cos(theta),
            radius * np.sin(theta),
            np.full(100, height),
            color="#9ba3af",
            linewidth=0.55,
            alpha=0.7,
        )
    ax.set(
        xlim=(-255, 255),
        ylim=(-255, 255),
        zlim=(-3, 133),
        xlabel="x [mm]",
        ylabel="y [mm]",
        zlabel="z [mm]",
    )
    ax.set_box_aspect((510, 510, 136))
    ax.set_xticks((-200, 0, 200))
    ax.set_yticks((-200, 0, 200))
    ax.set_zticks((0, 65, 130))
    ax.tick_params(labelsize=9, pad=1)
    ax.view_init(elev=25, azim=-65)
    ax.grid(alpha=0.15)


def xyz_figure(data: dict, destination: Path) -> Path:
    fig = plt.figure(figsize=(14.5, 7.3))
    fig.suptitle("実XYZ粒子軌道:局所スポットからの3D輸送(各64 / 50,000粒子)", fontsize=18, y=0.96)
    norm, artist = Normalize(0, 500), None
    for col, case in enumerate("AP", start=1):
        current = data[case, "xyz"]
        ax = fig.add_subplot(1, 2, col, projection="3d")
        geometry_xyz(ax, current["context"])
        xyz, cuts, times = current["sample_xyz"], current["sample_cuts"], current["time_s"]
        valid = np.isfinite(xyz).all(axis=2)
        left, clock = np.nonzero(valid[:, :-1] & valid[:, 1:] & ~cuts)
        segments = np.stack((xyz[left, clock], xyz[left, clock + 1]), axis=1)
        artist = Line3DCollection(segments, cmap="viridis", norm=norm, linewidths=1.1, alpha=0.85)
        artist.set_array((times[clock] + times[clock + 1]) * 0.5e6)
        ax.add_collection3d(artist)
        rows = current["sample_rows"]
        terminal, outcomes = current["terminal"][rows], current["outcomes"][rows]
        for outcome, marker, color in (("stuck", "o", "#dc7b13"), ("escaped", "^", "#008b78")):
            p = terminal[outcomes == outcome]
            ax.scatter(*p.T, s=20, marker=marker, color=color, depthshade=False)
        events = current["sample_events"][current["sample_event_outcomes"] == "reflected"]
        ax.scatter(
            *events.T,
            s=12,
            marker="o",
            facecolors="none",
            edgecolors="#6d7280",
            linewidths=0.65,
            depthshade=False,
        )
        ax.scatter(*current["initial"][rows].T, s=50, marker="*", color="black", depthshade=False)
        ax.set_title(f"ケース{case}  |  背景・壁は軸対称、粒子はXYZ運動", fontsize=12, pad=8)
    color_axes = fig.add_axes((0.915, 0.30, 0.012, 0.42))
    bar = fig.colorbar(artist, cax=color_axes, extend="max")
    bar.set_label("保存線分の時刻 [µs](500以上は上限色)")
    handles = [
        Line2D([], [], color="black", marker="*", linestyle="", label="源"),
        Line2D(
            [],
            [],
            color="#6d7280",
            marker="o",
            markerfacecolor="none",
            linestyle="",
            label="記録された反射",
        ),
        Line2D([], [], color="#dc7b13", marker="o", linestyle="", label="停止"),
        Line2D([], [], color="#008b78", marker="^", linestyle="", label="流出"),
    ]
    fig.legend(
        handles=handles, loc="lower center", bbox_to_anchor=(0.47, 0.10), ncol=4, frameon=False
    )
    fig.text(
        0.47,
        0.055,
        "全ケースで同じ固定64 ID。保存点間の線は表示用で、未保存Brownian経路・反射は復元しません。",
        ha="center",
        fontsize=10,
    )
    fig.text(
        0.47,
        0.025,
        "灰線:RZ境界を回転した表示形状。x / y / z は同一の長さ尺度。全計算窓0-30 ms、終端後の重複点は省略。",
        ha="center",
        fontsize=9,
    )
    fig.subplots_adjust(left=0.01, right=0.85, top=0.84, bottom=0.20, wspace=0.16)
    path = destination / "trajectories_xyz_sample64.png"
    fig.savefig(path, dpi=180)
    fig.savefig(path.with_suffix(".svg"))
    plt.close(fig)
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    configure_fonts()
    sample_ids = np.linspace(1, 50000, SAMPLE_COUNT, dtype=np.int64)
    data = {}
    for case in "AP":
        for mode in ("rz", "xyz"):
            path = args.root / "cases" / f"case{case}" / "main" / mode / "h0p5us_d2" / "result"
            print(f"Reading {case}/{mode}", flush=True)
            current = read_saved(path, sample_ids)
            current["receipt"]["all_path_pieces"] = len(current["all_paths"])
            data[case, mode] = current
    figures = [
        xyz_figure(data, args.output),
        rz_figure(data, args.output, sampled=True),
        rz_figure(data, args.output, sampled=False),
    ]
    receipt = {
        "revision": REVISION,
        "renderer_sha256": digest(Path(__file__)),
        "matplotlib": matplotlib.__version__,
        "numpy": np.__version__,
        "sample_selection": "64 evenly spaced stable IDs, selected before viewing outcomes",
        "particle_ids": sample_ids.tolist(),
        "unit": "mm",
        "axis_limits_mm": {
            "rz": [[-4, 254], [-3, 133]],
            "xyz": [[-255, 255], [-255, 255], [-3, 133]],
        },
        "xyz_line_time_color_us": [0, 500],
        "simulation_rerun": False,
        "path_rule": "Consecutive finite ACTIVE saved positions only; every recorded event interval is cut; exact terminal/reflection events are standalone markers. No interpolation or unsaved axis-fold inference.",
        "limits": [
            "Curved Brownian motion between saved positions is unobserved",
            "RZ axis folds have no per-particle event ledger; projected chords are illustrative",
            "Individual stochastic paths are not an agreement metric",
        ],
        "sources": {f"{case}_{mode}": current["receipt"] for (case, mode), current in data.items()},
        "figures": {p.name: digest(p) for p in figures},
    }
    (args.output / "receipt.json").write_text(
        json.dumps(receipt, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    body = "\n".join(
        f'<h2>{p.stem}</h2><a href="{p.name}"><img style="width:100%;max-width:1500px" src="{p.name}"></a>'
        for p in figures
    )
    (args.output / "index.html").write_text(
        '<!doctype html><meta charset="utf-8"><title>A/P 粒子軌道</title><h1>A/P 保存粒子軌道</h1><p>3D・個別比較は同じ64 ID、全粒子比較は各50,000 ID。保存点の表示で、再計算はしていません。</p>'
        + body
        + '<p><a href="receipt.json">表示条件と来歴</a></p>',
        encoding="utf-8",
    )
    print(
        json.dumps(
            {"output": str(args.output), "figures": [str(p) for p in figures]}, ensure_ascii=False
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
