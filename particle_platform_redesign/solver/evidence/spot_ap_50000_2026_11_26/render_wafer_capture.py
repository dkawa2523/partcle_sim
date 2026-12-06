"""Plot actual saved XYZ wafer captures, separating front flat face and bevel.

uv run --locked --with matplotlib==3.10.7 python THIS_FILE --root ROOT --output NEW_DIR
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Wedge
from render_trajectories import configure_fonts

from chamber_particles import open_result
from chamber_particles.lifecycle import STUCK

COLORS = {"A": "#2369a9", "P": "#c53642"}
REVISION = "ap_actual_xyz_wafer_front_capture_v1"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def native_wafer_evidence(case: str) -> dict:
    path = Path(f".artifacts/case_ap_vigus_repair_20261122/native/case{case}_inventory.jsonl")
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            record = json.loads(line)
            if record.get("path") == "comp1/physics/ptp/srg3":
                if "Wafer" not in record["label"] or not {6, 28}.issubset(record["selection"]):
                    raise ValueError("native wafer surface identity differs")
                return {
                    "path": str(path.resolve()),
                    "sha256": sha(path),
                    "line": line_number,
                    "node": record["path"],
                    "label": record["label"],
                    "selection": record["selection"],
                }
    raise ValueError("missing bound native wafer identification")


def read_wafer(root: Path, case: str) -> dict:
    path = root / "cases" / f"case{case}" / "main/xyz/h0p5us_d2/result"
    result = open_result(path)
    context, final = result.read_context(), result.read_final()
    if context.state_basis != "cartesian_xyz" or len(final.particle_id) != 50000:
        raise ValueError("expected complete actual XYZ 50000-particle experiment")
    if not np.all(final.model_weight == 1):
        raise ValueError("this count map assumes the registered unit model weights")
    geometry = context.geometry
    facets = geometry.nodes_m[geometry.boundary.line2]
    wafer = geometry.boundary.boundary_id == 6
    z_top = float(facets[wafer, :, 1].max())
    roundoff_m = 64 * np.finfo(float).eps * max(1.0, float(abs(facets).max()))
    flat = wafer & np.all(abs(facets[:, :, 1] - z_top) <= roundoff_m, axis=1)
    radius_mm = float(facets[flat, :, 0].max() * 1000)
    outside_radius_mm = float(facets[wafer, :, 0].max() * 1000)
    records = []
    for batch in result.iter_boundary_event_batches(batch_rows=8192):
        selected = np.isin(batch.boundary_id, (6, 28)) & (batch.outcome == "stuck")
        for index in np.flatnonzero(selected):
            facet = int(batch.primary_facet_id[index])
            if (
                geometry.boundary.boundary_id[facet] != batch.boundary_id[index]
                or batch.candidate_offset[index + 1] - batch.candidate_offset[index] != 1
            ):
                raise ValueError("wafer event has ambiguous surface ownership")
            x, y, z = batch.position_m[index] * 1000
            records.append(
                {
                    "particle_id": int(batch.particle_id[index]),
                    "surface": "side"
                    if batch.boundary_id[index] == 28
                    else "flat_top"
                    if flat[facet]
                    else "bevel",
                    "x_mm": float(x),
                    "y_mm": float(y),
                    "z_mm": float(z),
                    "radius_mm": float(np.hypot(x, y)),
                    "capture_age_us": float(batch.time_s[index] * 1e6),
                    "boundary_id": int(batch.boundary_id[index]),
                    "primary_facet_id": facet,
                }
            )
    if len({row["particle_id"] for row in records}) != len(records):
        raise ValueError("duplicate terminal wafer capture")
    records.sort(key=lambda row: row["particle_id"])
    ids = np.asarray([row["particle_id"] for row in records])
    rows = np.searchsorted(final.particle_id, ids)
    if not np.array_equal(final.particle_id[rows], ids) or not np.all(
        final.lifecycle[rows] == STUCK
    ):
        raise ValueError("terminal events and final wafer lifecycle differ")
    positions = np.asarray([[row[name] for name in ("x_mm", "y_mm", "z_mm")] for row in records])
    surface = np.asarray([row["surface"] for row in records])
    front = surface == "flat_top"
    front_position = positions[front]
    radial = np.hypot(front_position[:, 0], front_position[:, 1])
    if (
        np.any(radial > radius_mm)
        or np.max(abs(front_position[:, 2] - z_top * 1000)) > roundoff_m * 1000
    ):
        raise ValueError("selected flat top coordinates do not lie on the defined face")
    xy_edges = np.arange(-150.0, 150.1, 5.0)
    grid, _, _ = np.histogram2d(
        front_position[:, 0], front_position[:, 1], bins=(xy_edges, xy_edges)
    )
    radial_edges = np.append(np.arange(0.0, radius_mm, 5.0), radius_mm)
    radial_counts, _ = np.histogram(radial, bins=radial_edges)
    annular_area_mm2 = np.pi * np.diff(radial_edges**2)
    if grid.sum() != front.sum() or radial_counts.sum() != front.sum():
        raise ValueError("spatial bins do not cover every selected wafer capture")
    return {
        "case": case,
        "records": records,
        "positions": positions,
        "front": front,
        "surface": surface,
        "radius_mm": radius_mm,
        "outside_radius_mm": outside_radius_mm,
        "xy_edges_mm": xy_edges,
        "xy_counts": grid,
        "radial_edges_mm": radial_edges,
        "radial_counts": radial_counts,
        "annular_area_mm2": annular_area_mm2,
        "metadata": {
            "result": str(path.resolve()),
            "manifest_sha256": sha(path / "run.json"),
            "canonical_data_content_hash": context.data_content_hash,
            "native_wafer_evidence": native_wafer_evidence(case),
            "selected_boundary_ids": [6, 28],
            "flat_facet_ids": np.flatnonzero(flat).tolist(),
            "bevel_facet_ids": np.flatnonzero(wafer & ~flat).tolist(),
            "flat_z_mm": z_top * 1000,
            "flat_radius_mm": radius_mm,
            "outside_radius_mm": outside_radius_mm,
            "flat_count": int(front.sum()),
            "bevel_count": int(np.count_nonzero(surface == "bevel")),
            "side_count": int(np.count_nonzero(surface == "side")),
            "boundary6_total": int(np.count_nonzero(surface != "side")),
            "all_selected_wafer_count": len(records),
            "released_particles": len(final.particle_id),
            "flat_fraction_of_released_percent": float(front.sum() / len(final.particle_id) * 100),
            "flat_positive_x_count": int(np.count_nonzero(front_position[:, 0] > 0)),
            "flat_radius_median_mm": float(np.median(radial)),
            "roundoff_geometry_tolerance_m": roundoff_m,
            "final_event_position_max_error_mm": float(
                np.max(abs(final.position_m[rows] * 1000 - positions))
            ),
            "failure_events": result.manifest_document()["counts"]["failure_events"],
        },
    }


def base_xy(ax, data: dict) -> None:
    radius, outside = data["radius_mm"], data["outside_radius_mm"]
    ax.add_patch(
        Wedge(
            (0, 0),
            outside,
            0,
            360,
            width=outside - radius,
            facecolor="#ededed",
            edgecolor="none",
            zorder=1,
        )
    )
    ax.add_patch(Circle((0, 0), outside, fill=False, linewidth=1.0, edgecolor="#4b5563", zorder=5))
    ax.add_patch(
        Circle(
            (0, 0), radius, fill=False, linewidth=0.7, edgecolor="#7b8792", linestyle="--", zorder=5
        )
    )
    ax.scatter([160], [0], color="black", marker="*", s=85, zorder=6)
    ax.set(xlim=(-174, 174), ylim=(-166, 166), xlabel="x [mm]", ylabel="y [mm]")
    ax.set_aspect("equal", adjustable="box")
    ax.set_xticks((-150, -75, 0, 75, 150))
    ax.set_yticks((-150, -75, 0, 75, 150))
    ax.grid(alpha=0.13, zorder=0)


def save_figure(fig, destination: Path, stem: str) -> list[Path]:
    paths = [destination / f"{stem}.png", destination / f"{stem}.svg"]
    fig.savefig(paths[0], dpi=180)
    fig.savefig(paths[1])
    plt.close(fig)
    return paths


def scatter_figure(data: dict, destination: Path) -> list[Path]:
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 6.7))
    fig.suptitle("ウェハーの停止位置:上面からの実XY表示", fontsize=18, y=0.97)
    for ax, case in zip(axes, "AP", strict=True):
        current = data[case]
        base_xy(ax, current)
        for surface, marker, color in (
            ("flat_top", ".", "#2369a9"),
            ("bevel", ".", "#dd7a20"),
            ("side", ".", "#8b4fa3"),
        ):
            points = current["positions"][current["surface"] == surface]
            ax.scatter(
                points[:, 0], points[:, 1], s=4, color=color, marker=marker, alpha=0.62, zorder=3
            )
        meta = current["metadata"]
        ax.set_title(
            f"ケース{case}: 上面 {meta['flat_count']:,} / 面取り {meta['bevel_count']:,} / 側面 {meta['side_count']:,} 個",
            fontsize=12,
        )
    handles = [
        Line2D([], [], color="#2369a9", marker=".", linestyle="", label="平坦上面 (z=22 mm)"),
        Line2D([], [], color="#dd7a20", marker=".", linestyle="", label="外周面取り"),
        Line2D([], [], color="#8b4fa3", marker=".", linestyle="", label="ウェハー側面"),
        Line2D(
            [], [], color="black", marker="*", linestyle="", label="発生中心のXY投影 (z=24.5 mm)"
        ),
    ]
    fig.legend(
        handles=handles, loc="lower center", ncol=2, bbox_to_anchor=(0.5, 0.055), frameon=False
    )
    fig.text(
        0.5,
        0.02,
        "ウェハー境界6/28の停止粒子を一度ずつ表示。回転複製・間引きなし。灰色帯は面取りのXY範囲。",
        ha="center",
        fontsize=10,
    )
    fig.subplots_adjust(left=0.06, right=0.98, top=0.87, bottom=0.23, wspace=0.20)
    return save_figure(fig, destination, "wafer_capture_xy")


def heatmap_figure(data: dict, destination: Path) -> list[Path]:
    fig, axes = plt.subplots(1, 2, figsize=(13.8, 7.0))
    fig.suptitle("ウェハー平坦上面の停止分布 (5 mm格子・共通色目盛)", fontsize=18, y=0.97)
    norm, artist = Normalize(0, max(current["xy_counts"].max() for current in data.values())), None
    for ax, case in zip(axes, "AP", strict=True):
        current = data[case]
        base_xy(ax, current)
        artist = ax.pcolormesh(
            current["xy_edges_mm"],
            current["xy_edges_mm"],
            current["xy_counts"].T,
            cmap="YlOrRd",
            norm=norm,
            shading="flat",
            zorder=2,
        )
        clip = Circle((0, 0), current["radius_mm"], transform=ax.transData)
        artist.set_clip_path(clip)
        ax.set_title(
            f"ケース{case}: {current['metadata']['flat_count']:,} 個 / 放出50,000個", fontsize=12
        )
    color_axes = fig.add_axes((0.91, 0.27, 0.014, 0.48))
    bar = fig.colorbar(artist, cax=color_axes)
    bar.set_label("格子内の計算粒子数 [個]")
    fig.text(
        0.47,
        0.095,
        "対象:z=22 mm、r=0-148.5 mmの平坦面。面取り・側面・holder面は含みません。",
        ha="center",
        fontsize=10,
    )
    fig.text(
        0.47,
        0.055,
        "5\u00d75 mm格子の実個数。円周端は部分格子のため面積が小さく、面密度図ではありません。",
        ha="center",
        fontsize=10,
    )
    fig.text(
        0.47,
        0.023,
        "黒い星はウェハー外にある発生中心のXY投影。平滑化・回転対称化はしていません。",
        ha="center",
        fontsize=9,
    )
    fig.subplots_adjust(left=0.055, right=0.865, top=0.86, bottom=0.19, wspace=0.18)
    return save_figure(fig, destination, "wafer_top_xy_counts_5mm")


def radial_figure(data: dict, destination: Path) -> list[Path]:
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 5.2))
    fig.suptitle("ウェハー平坦上面:半径方向の停止分布", fontsize=17, y=0.98)
    for case, current in data.items():
        edges, counts = current["radial_edges_mm"], current["radial_counts"]
        axes[0].stairs(
            counts, edges, color=COLORS[case], label=f"ケース{case}", linewidth=1.7, baseline=None
        )
        axes[1].stairs(
            counts / current["annular_area_mm2"],
            edges,
            color=COLORS[case],
            label=f"ケース{case}",
            linewidth=1.7,
            baseline=None,
        )
    for ax in axes:
        ax.set(xlim=(0, data["A"]["radius_mm"]), ylim=(0, None), xlabel="半径 r [mm]")
        ax.grid(alpha=0.20)
        ax.legend(frameon=False)
    axes[0].set(title="環状区間ごとの停止個数", ylabel="計算粒子数 [個]")
    axes[1].set(title="環状面積で規格化", ylabel="計算粒子数 / mm²")
    fig.text(
        0.5,
        0.075,
        "幅5 mm (最後は145-148.5 mm)。面積はπ(r外²-r内²)。全方位を集計するため方位の偏りは別のXY図を参照。",
        ha="center",
        fontsize=9,
    )
    fig.text(
        0.5,
        0.025,
        "各50,000計算粒子・重み1の数値停止。実機の付着密度・fluxを認定する値ではありません。",
        ha="center",
        fontsize=9,
    )
    fig.subplots_adjust(left=0.08, right=0.98, top=0.82, bottom=0.24, wspace=0.27)
    return save_figure(fig, destination, "wafer_top_radial_distribution")


def export_tables(data: dict, output: Path) -> None:
    for case, current in data.items():
        with (output / f"case{case}_wafer_capture_points.csv").open(
            "w", encoding="utf-8", newline=""
        ) as stream:
            writer = csv.DictWriter(stream, fieldnames=list(current["records"][0]))
            writer.writeheader()
            writer.writerows(current["records"])
        with (output / f"case{case}_radial_bins.csv").open(
            "w", encoding="utf-8", newline=""
        ) as stream:
            writer = csv.writer(stream)
            writer.writerow(
                ("r_inner_mm", "r_outer_mm", "count", "annular_area_mm2", "model_count_per_mm2")
            )
            edges = current["radial_edges_mm"]
            for inner, outer, count, area in zip(
                edges[:-1],
                edges[1:],
                current["radial_counts"],
                current["annular_area_mm2"],
                strict=True,
            ):
                writer.writerow((inner, outer, int(count), area, count / area))
        np.savetxt(
            output / f"case{case}_xy_5mm_counts.csv",
            current["xy_counts"].T.astype(int),
            fmt="%d",
            delimiter=",",
            header="rows=y bins, columns=x bins; edges -150:5:150 mm; flat face only",
            comments="# ",
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    configure_fonts()
    data = {case: read_wafer(args.root, case) for case in "AP"}
    if data["A"]["radius_mm"] != data["P"]["radius_mm"]:
        raise ValueError("wafer face limits differ between A/P")
    figures = [
        *scatter_figure(data, args.output),
        *heatmap_figure(data, args.output),
        *radial_figure(data, args.output),
    ]
    export_tables(data, args.output)
    receipt = {
        "revision": REVISION,
        "renderer_sha256": sha(Path(__file__)),
        "font_helper_sha256": sha(Path(__file__).with_name("render_trajectories.py")),
        "matplotlib": matplotlib.__version__,
        "new_simulation": False,
        "selection": "terminal stuck on native physical-wafer boundaries6/28; primary-facet membership separates z22mm flat front, bevel and side28; excludes holder/electrical-group face29",
        "cases": {case: current["metadata"] for case, current in data.items()},
        "units": "mm",
        "xy_bin_width_mm": 5,
        "xy_count_not_area_density": True,
        "xy_axis_limits_mm": [[-174, 174], [-166, 166]],
        "radial_normalization": "actual flat annular area pi*(r_outer^2-r_inner^2), including shorter final interval",
        "sampling": "all selected particles, one terminal event per ID, no angular copies or smoothing",
        "figures": {p.name: sha(p) for p in figures},
        "limits": [
            "numerical capture only, not experimental adhesion or flux",
            "the radial plot integrates over azimuth and hides its asymmetry",
            "XY edge count cells have partial area; heatmap shows raw counts not density",
        ],
    }
    (args.output / "receipt.json").write_text(
        json.dumps(receipt, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    images = "\n".join(
        f'<p><a href="{p.name}"><img src="{p.name}" style="width:100%;max-width:1400px"></a></p>'
        for p in figures
        if p.suffix == ".png"
    )
    (args.output / "index.html").write_text(
        '<!doctype html><meta charset="utf-8"><title>ウェハー停止分布</title><h1>A/P ウェハー停止分布</h1><p>実XYZ停止座標、各50,000粒子の保存計算。平坦上面と外周面取りを区別。</p>'
        + images
        + '<p><a href="receipt.json">抽出条件・来歴</a></p>',
        encoding="utf-8",
    )
    print(
        json.dumps(
            {case: current["metadata"] for case, current in data.items()}, ensure_ascii=False
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
