"""Static/GIF companions for the saved A/P all-particle 3D display.

Uses the display-only NPZ prepared by the parent exporter. It never integrates
particles, interpolates snapshots, or creates missing boundary motion.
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
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D
from mpl_toolkits.mplot3d.art3d import Line3DCollection
from PIL import Image, ImageDraw, ImageFont
from render_trajectories import configure_fonts

WIDTH, HEIGHT = 1600, 900
PANEL_WIDTH = WIDTH // 2
COLORS = {1: "#2563eb", 2: "#dc7b13", 3: "#008b78"}
PALETTE = [
    (255, 255, 255),
    (37, 99, 235),
    (220, 123, 19),
    (0, 139, 120),
    (207, 214, 223),
    (23, 32, 51),
    (104, 117, 135),
    (235, 238, 242),
]


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def project(points: np.ndarray, panel: int) -> np.ndarray:
    relative = (points - np.asarray((0.0, 0.0, 65.0))) / 500
    yaw, pitch = 0.65, 0.45
    x = np.cos(yaw) * relative[..., 0] - np.sin(yaw) * relative[..., 1]
    depth = np.sin(yaw) * relative[..., 0] + np.cos(yaw) * relative[..., 1]
    y = np.cos(pitch) * relative[..., 2] - np.sin(pitch) * depth
    scale = 660.0
    return np.stack((PANEL_WIDTH * (panel + 0.5) + scale * x, 430 - scale * y), axis=-1)


def font(size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype("C:/Windows/Fonts/meiryo.ttc", size)


def geometry_background(wire: np.ndarray) -> Image.Image:
    image = Image.new("P", (WIDTH, HEIGHT), 0)
    image.putpalette(
        [component for color in PALETTE for component in color] + [0] * (768 - 3 * len(PALETTE))
    )
    draw = ImageDraw.Draw(image)
    draw.text(
        (WIDTH // 2, 18),
        "実XYZ 3D粒子アニメーション: 全50,000粒子 / ケース",
        font=font(25),
        fill=5,
        anchor="mt",
    )
    draw.line(((800, 100), (800, 730)), fill=7, width=1)
    for panel, case in enumerate("AP"):
        for segment in project(wire, panel):
            draw.line([tuple(point) for point in segment], fill=4, width=1)
        draw.text(
            (PANEL_WIDTH * (panel + 0.5), 87), f"ケース{case}", font=font(24), fill=5, anchor="mt"
        )
        origin = np.asarray((-250.0, -250.0, 0.0))
        for endpoint, label in (
            (np.add(origin, (100, 0, 0)), "x"),
            (np.add(origin, (0, 100, 0)), "y"),
            (np.add(origin, (0, 0, 100)), "z"),
        ):
            points = project(np.stack((origin, endpoint)), panel)
            draw.line([tuple(point) for point in points], fill=6, width=2)
            draw.text(tuple(points[-1]), label, font=font(16), fill=5)
    legend = ((1, "運動中の保存位置"), (2, "累積停止位置"), (3, "流出済みの記録位置"))
    for index, (color, label) in enumerate(legend):
        x = 180 + 420 * index
        draw.ellipse((x, 765, x + 10, 775), fill=color)
        draw.text((x + 18, 757), label, font=font(19), fill=5)
    draw.text(
        (WIDTH // 2, 805),
        "軌道線なし・粒子の間引きなし。各時刻で全50,000 IDを表現。重なる点も省いていません。",
        font=font(18),
        fill=5,
        anchor="mt",
    )
    draw.text(
        (WIDTH // 2, 837),
        "保存121時刻を順送り (表示間隔100 ms/枚・物理時間の速度は非一定)。未保存区間を補間していません。",
        font=font(17),
        fill=5,
        anchor="mt",
    )
    draw.text(
        (WIDTH // 2, 867),
        "ジオメトリーとXYZは同じ長さ尺度 [mm]。流出点は現在の室内位置ではなく、outlet eventの記録位置です。",
        font=font(16),
        fill=5,
        anchor="mt",
    )
    return image


def add_particles(image: Image.Image, positions: np.ndarray, life: np.ndarray, panel: int) -> None:
    if positions.shape != (50000, 3) or not np.isfinite(positions).all():
        raise ValueError("every all-particle frame requires 50000 finite display positions")
    if not np.isin(life, (1, 2, 3)).all():
        raise ValueError("unexpected lifecycle in the completed all-time-zero spot cohort")
    points = np.rint(project(positions, panel)).astype(int)
    if (
        np.any(points[:, 0] < panel * PANEL_WIDTH)
        or np.any(points[:, 0] >= (panel + 1) * PANEL_WIDTH)
        or np.any(points[:, 1] < 120)
        or np.any(points[:, 1] >= 730)
    ):
        raise ValueError("static camera clips a particle; do not hide it")
    pixels = np.asarray(image).copy()
    for state in (2, 3, 1):
        selected = points[life == state]
        for dx, dy in ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)):
            pixels[selected[:, 1] + dy, selected[:, 0] + dx] = state
    image.frombytes(pixels.tobytes())
    draw = ImageDraw.Draw(image)
    source = project(np.asarray((160.0, 0.0, 24.5)), panel)
    angles = np.arange(11) * np.pi / 5 - np.pi / 2
    radii = np.where(np.arange(11) % 2 == 0, 7, 3)
    star = np.column_stack((source[0] + radii * np.cos(angles), source[1] + radii * np.sin(angles)))
    draw.line([tuple(point) for point in star], fill=5, width=1)
    counts = np.bincount(life, minlength=4)
    message = f"運動 {counts[1]:,} / 停止 {counts[2]:,} / 流出記録 {counts[3]:,} = 50,000"
    draw.text((PANEL_WIDTH * (panel + 0.5), 713), message, font=font(18), fill=5, anchor="mt")


def dot_companions(data, output: Path) -> dict:
    times = data["times_s"]
    background = geometry_background(data["wire_segments_mm"])
    frames = []
    counts = {}
    for index, time in enumerate(times):
        image = background.copy()
        draw = ImageDraw.Draw(image)
        draw.text(
            (WIDTH // 2, 55),
            f"保存時刻 t = {time * 1e6:,.0f} µs  |  {index + 1}/{len(times)}",
            font=font(20),
            fill=5,
            anchor="mt",
        )
        for panel, case in enumerate("AP"):
            add_particles(
                image, data[f"{case}_positions_mm"][index], data[f"{case}_lifecycle"][index], panel
            )
        frames.append(image)
    gif = output / "all50000_particles_no_lines.gif"
    frames[0].save(
        gif,
        save_all=True,
        append_images=frames[1:],
        duration=100,
        loop=0,
        optimize=False,
        disposal=2,
    )
    snapshot = int(np.argmin(abs(times - 100e-6)))
    frames[snapshot].convert("RGB").save(output / "all50000_particles_snapshot100us.png")
    frames[0].convert("RGB").save(output / "all50000_particles_initial.png")
    frames[-1].convert("RGB").save(output / "all50000_particles_final.png")
    for case in "AP":
        counts[case] = [
            np.bincount(row, minlength=4)[1:4].tolist() for row in data[f"{case}_lifecycle"]
        ]
    return {
        "saved_frames": len(times),
        "display_interval_ms": 100,
        "loop": True,
        "sampling": "all50000 IDs in every case and every frame, no particle decimation",
        "draw_attempts_per_case_frame": 50000,
        "counts_active_stuck_escape_marker": counts,
        "source_dot_pixel_overlap": "overlap is physical projection, not sampling",
        "physical_saved_clock_s": times.tolist(),
        "snapshot_actual_time_s": float(times[snapshot]),
    }


def plot_geometry(ax, wire: np.ndarray) -> None:
    ax.add_collection3d(Line3DCollection(wire, colors="#aeb7c3", linewidths=0.3, alpha=0.42))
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


def track_poster(data, output: Path) -> dict:
    configure_fonts()
    times, sample = data["times_s"], data["sample_indices"]
    if len(sample) != 2000 or np.unique(sample).size != 2000:
        raise ValueError("track display requires the exact2000 distinct parent sample")
    highlights = np.linspace(0, len(sample) - 1, 20, dtype=int)
    fig = plt.figure(figsize=(14.5, 7.3))
    fig.suptitle("実XYZ粒子軌道: 2,000 IDを表示・20 IDを強調", fontsize=18, y=0.96)
    norm, artist, details = Normalize(0, 500), None, {}
    for column, case in enumerate("AP", start=1):
        ax = fig.add_subplot(1, 2, column, projection="3d")
        plot_geometry(ax, data["wire_segments_mm"])
        xyz = data[f"{case}_active_tracks_mm"]
        valid = np.isfinite(xyz).all(axis=2)
        frame, particle = np.nonzero(valid[:-1] & valid[1:] & ~data[f"{case}_sample_cuts"])
        segments = np.stack((xyz[frame, particle], xyz[frame + 1, particle]), axis=1)
        ax.add_collection3d(
            Line3DCollection(segments, colors="#607e99", linewidths=0.3, alpha=0.14)
        )
        selected = np.isin(particle, highlights)
        artist = Line3DCollection(
            segments[selected], cmap="viridis", norm=norm, linewidths=1.5, alpha=0.95
        )
        artist.set_array((times[frame[selected]] + times[frame[selected] + 1]) * 0.5e6)
        ax.add_collection3d(artist)
        final = data[f"{case}_positions_mm"][-1, sample]
        life = data[f"{case}_lifecycle"][-1, sample]
        for state, marker in ((2, "o"), (3, "^")):
            points = final[life == state]
            ax.scatter(
                *points.T, color=COLORS[state], s=2.6, alpha=0.24, marker=marker, depthshade=False
            )
        for state, marker in ((2, "o"), (3, "^")):
            selected_final = highlights[life[highlights] == state]
            points = final[selected_final]
            ax.scatter(
                *points.T, color=COLORS[state], s=24, alpha=1, marker=marker, depthshade=False
            )
        initial = data[f"{case}_positions_mm"][0, sample]
        ax.scatter(*initial.T, color="black", s=25, marker="*", depthshade=False)
        ax.set_title(f"ケース{case}: 同じ2,000粒子の保存軌道", fontsize=12, pad=8)
        details[case] = {
            "sample_ids": data["sample_ids"].tolist(),
            "highlight_ids": data["sample_ids"][highlights].tolist(),
            "valid_saved_chords": len(segments),
            "highlight_saved_chords": int(selected.sum()),
            "final_stuck": int(np.count_nonzero(life == 2)),
            "final_escape_markers": int(np.count_nonzero(life == 3)),
        }
    cax = fig.add_axes((0.915, 0.30, 0.012, 0.42))
    bar = fig.colorbar(artist, cax=cax, extend="max")
    bar.set_label("強調線分の保存時刻 [µs] (500以上は上限色)")
    handles = [
        Line2D([], [], color="#607e99", linewidth=0.8, label="全2,000 IDの有効保存線分"),
        Line2D([], [], color="#249488", linewidth=2, label="20 IDの強調例"),
        Line2D([], [], color=COLORS[2], marker="o", linestyle="", label="停止"),
        Line2D([], [], color=COLORS[3], marker="^", linestyle="", label="流出記録"),
    ]
    fig.legend(
        handles=handles, loc="lower center", bbox_to_anchor=(0.47, 0.10), ncol=4, frameon=False
    )
    fig.text(
        0.47,
        0.055,
        "表示のみ2,000 IDへ制限。細線も含め全選択IDの開始点・終端点を表示し、20 IDを見やすく強調。",
        ha="center",
        fontsize=9,
    )
    fig.text(
        0.47,
        0.025,
        "保存active点同士のみ接続し、壁event・欠測で分断。未保存Brownian経路・反射を復元していません。",
        ha="center",
        fontsize=9,
    )
    fig.subplots_adjust(left=0.01, right=0.85, top=0.84, bottom=0.20, wspace=0.16)
    fig.savefig(output / "trajectories2000_geometry.png", dpi=180)
    fig.savefig(output / "trajectories2000_geometry.svg")
    plt.close(fig)
    return details


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    data = dict(np.load(args.data, allow_pickle=False))
    animation = dot_companions(data, args.output)
    tracks = track_poster(data, args.output)
    record = {
        "revision": "saved_ap_all50000_gif_and2000_poster_v1",
        "renderer_sha256": sha(Path(__file__)),
        "display_data_sha256": sha(args.data),
        "animation": animation,
        "track_poster": tracks,
        "new_simulation": False,
        "camera_gif": {"yaw_rad": 0.65, "pitch_rad": 0.45, "center_mm": [0, 0, 65], "span_mm": 500},
        "files": {path.name: sha(path) for path in args.output.iterdir() if path.is_file()},
    }
    (args.output / "static_receipt.json").write_text(
        json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "output": str(args.output),
                "gif_frames": animation["saved_frames"],
                "new_simulation": False,
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
