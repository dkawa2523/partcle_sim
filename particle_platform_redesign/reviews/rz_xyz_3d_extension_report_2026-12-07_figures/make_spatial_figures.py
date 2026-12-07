"""Spatial mesh and distribution figures for the 3D extension report (2026-12-07).

Run from ``particle_platform_redesign/solver``:

    uv run --locked --with matplotlib python ../reviews/rz_xyz_3d_extension_report_2026-12-07_figures/make_spatial_figures.py

Inputs are the saved 50,000-particle case A inputs/results (RZ and XYZ) under the
Git-ignored ``.artifacts/spot_ap_50000_20261126`` and the bundled display
surface mesh.  Nothing is recomputed by the solver.
"""

from __future__ import annotations

import json
from pathlib import Path

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, LogNorm
from matplotlib.tri import Triangulation
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

OUT = Path(__file__).resolve().parent
BASE = Path(".artifacts/spot_ap_50000_20261126/cases/caseA/main")
SURFACE = Path("evidence/spot_ap_50000_2026_11_26/results/views/caseA_xyz/surface_mesh.json")
RZ, XYZ = "#257de0", "#f47230"
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUES = LinearSegmentedColormap.from_list(
    "blue_ramp", ["#eef5fe", "#cce3fd", "#84b9f3", "#338ced", "#1757ac", "#0e3d7e"]
)
STUCK, ESCAPED = 2, 3
MM = 1e3

plt.rcParams.update(
    {
        "font.family": ["Yu Gothic", "Meiryo", "MS Gothic", "sans-serif"],
        "font.size": 10,
        "text.color": INK,
        "axes.labelcolor": INK2,
        "axes.edgecolor": AXIS,
        "xtick.color": INK2,
        "ytick.color": INK2,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.titlesize": 10.5,
        "axes.titlelocation": "left",
        "legend.frameon": False,
        "figure.dpi": 150,
        "savefig.bbox": "tight",
        "savefig.facecolor": "white",
    }
)


def save(fig, name: str) -> None:
    fig.savefig(OUT / name)
    plt.close(fig)


def suptitle(fig, text: str) -> None:
    fig.suptitle(text, x=0.02, ha="left", fontweight="bold", fontsize=11)


with h5py.File(BASE / "xyz/h0p5us_d2/case.h5", "r") as case:
    nodes = case["geometry/nodes_m"][:] * MM
    cells = case["geometry/cells/tri3"][:]
    lines = case["geometry/boundary/line2"][:]
    group = case["geometry/boundary/group_id"][:]
    group_names = [name.decode() for name in case["geometry/groups/names"][:]]
    electric = case["fields/electric_field/values"][:]
    electron_density = case["fields/electron_density/values"][:].reshape(-1)
    source = case["sources/particles/position_m"][:] * MM
with h5py.File(BASE / "xyz/h0p5us_d2/result/final.h5", "r") as final:
    xyz_final = final["particles/position_m"][:] * MM
    xyz_life = final["particles/lifecycle"][:]
with h5py.File(BASE / "rz/h0p5us_d2/result/final.h5", "r") as final:
    rz_final = final["particles/position_m"][:] * MM
    rz_life = final["particles/lifecycle"][:]

mesh = Triangulation(nodes[:, 0], nodes[:, 1], cells)
source_r = np.hypot(source[:, 0], source[:, 1])
spot = (float(source_r.mean()), float(source[:, 2].mean()))
edge = nodes[cells[:, [1, 2, 0]]] - nodes[cells]
area = 0.5 * np.abs(edge[:, 0, 0] * edge[:, 1, 1] - edge[:, 0, 1] * edge[:, 1, 0])
size = np.sqrt(area)
group_style = {"wall": (INK, 1.4), "outlet": ("#00b894", 2.4), "inlet_adhesion": ("#6a4ce2", 2.4)}
group_label = {"wall": "壁（wall）", "outlet": "流出口（outlet）", "inlet_adhesion": "inlet／付着面"}


def draw_boundaries(ax, labels: bool = False) -> None:
    for index, name in enumerate(group_names):
        color, width = group_style[name]
        for count, pair in enumerate(lines[group == index]):
            ax.plot(nodes[pair, 0], nodes[pair, 1], color=color, lw=width, solid_capstyle="round",
                    label=group_label[name] if labels and count == 0 else None)


def rz_axes(ax, title: str) -> None:
    ax.set_aspect("equal")
    ax.set_xlabel("r [mm]")
    ax.set_ylabel("z [mm]")
    ax.set_title(title)


# --- Figure 8: RZ computational mesh --------------------------------------------
fig, axes = plt.subplots(2, 1, figsize=(9, 9.2), height_ratios=[1, 1.15])
axes[0].triplot(mesh, color="#84b9f3", lw=0.35)
draw_boundaries(axes[0], labels=True)
axes[0].plot(*spot, marker="o", ms=7, color=XYZ, mec="white", mew=1.5, ls="", label="粒子源（1 mm角のspot）")
rz_axes(axes[0], f"全体：{len(nodes):,}節点・{len(cells):,}三角形・境界線分{len(lines)}本")
axes[0].legend(loc="upper right", ncol=2, fontsize=9)
axes[0].set_ylim(-4, 162)
half = 14.0
box = (spot[0] - half, spot[0] + half, spot[1] - half * 0.55, spot[1] + half * 0.55)
axes[0].plot([box[0], box[1], box[1], box[0], box[0]], [box[2], box[2], box[3], box[3], box[2]],
             color=XYZ, lw=1.2)
axes[1].triplot(mesh, color="#519ced", lw=0.6)
draw_boundaries(axes[1])
axes[1].scatter(source_r[::25], source[::25, 2], s=2, color=XYZ, linewidths=0)
axes[1].set_xlim(box[0], box[1])
axes[1].set_ylim(box[2], box[3])
rz_axes(axes[1], "粒子源付近の拡大（橙の枠内。橙の点は粒子源の初期位置）")
suptitle(fig, "図8　計算に使う空間メッシュ：RZ断面（ケースA）")
fig.tight_layout()
save(fig, "fig8_rz_mesh.png")

# --- Figure 9: local cell size --------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.9), width_ratios=[1.7, 1])
image = axes[0].tripcolor(mesh, facecolors=size, cmap=BLUES.reversed(), norm=LogNorm(size.min(), size.max()))
draw_boundaries(axes[0])
rz_axes(axes[0], "cell寸法 √(面積) の空間分布（濃いほど細かい）")
bar = fig.colorbar(image, ax=axes[0], shrink=0.85, pad=0.02)
bar.set_label("cell寸法 [mm]")
bins = np.geomspace(size.min(), size.max(), 30)
axes[1].hist(size, bins=bins, color=RZ, edgecolor="white", linewidth=1)
axes[1].axvline(np.median(size), color=INK, lw=1.2)
axes[1].annotate(f"中央値 {np.median(size):.2f} mm", (np.median(size), 1), xycoords=("data", "axes fraction"),
                 xytext=(-6, -12), textcoords="offset points", fontsize=9, ha="right")
axes[1].set_xscale("log")
axes[1].set_xlabel("cell寸法 [mm]")
axes[1].set_ylabel("三角形の数")
axes[1].set_title(f"寸法の分布（最小 {size.min():.2f}、最大 {size.max():.2f} mm）")
axes[1].grid(axis="y", color=GRID, lw=0.8)
axes[1].set_axisbelow(True)
suptitle(fig, "図9　メッシュの粗密")
fig.tight_layout()
save(fig, "fig9_mesh_cell_size.png")

# --- Figure 10: revolved display surface mesh -----------------------------------
surface = json.loads(SURFACE.read_text(encoding="utf-8"))
vertices = np.asarray(surface["vertices_m"]) * MM
triangles = np.asarray(surface["triangles"])
surface_group = np.asarray(surface["group_id"])
sector = np.asarray(surface["angular_sector"])
sectors = int(surface["angular_sectors"])
shown = sector < sectors * 3 // 4  # remove one quarter to show the interior
fig = plt.figure(figsize=(8.6, 6.2))
ax = fig.add_subplot(projection="3d")
face = {"wall": "#cce3fd", "outlet": "#00b894", "inlet_adhesion": "#6a4ce2"}
for index, name in enumerate(surface["group_names"]):
    pick = shown & (surface_group == index)
    ax.add_collection3d(Poly3DCollection(vertices[triangles[pick]], facecolor=face[name], linewidth=0,
                                         alpha=0.3 if name == "wall" else 0.9))
# Wireframe of the display mesh: the RZ outline at each sector angle, plus rings at outline corners.
outline = nodes[lines]
last = sectors * 3 // 4
for k in range(last + 1):
    angle = 2 * np.pi * k / sectors
    cut = k in (0, last)
    for pair in outline:
        ax.plot(pair[:, 0] * np.cos(angle), pair[:, 0] * np.sin(angle), pair[:, 1],
                color=INK if cut else "#1757ac", lw=1.1 if cut else 0.5)
direction = outline[:, 1] - outline[:, 0]
heading = np.degrees(np.arctan2(direction[:, 1], direction[:, 0]))
turn = {}
for (start, stop), value in zip(lines, heading, strict=True):
    turn.setdefault(int(start), []).append(value)
    turn.setdefault(int(stop), []).append(value)
corners = [n for n, v in turn.items() if len(v) == 2 and 25 < abs((v[0] - v[1] + 180) % 360 - 180) < 155]
arc = np.linspace(0, 2 * np.pi * last / sectors, last + 1)
for node in corners:
    radius, height = nodes[node]
    if radius > 0:
        ax.plot(radius * np.cos(arc), radius * np.sin(arc), np.full_like(arc, height), color="#1757ac", lw=0.5)
ax.scatter(*source[::200].T, s=30, color=XYZ, depthshade=False, zorder=10)
limit = float(np.abs(vertices[:, :2]).max())
ax.set(xlim=(-limit, limit), ylim=(-limit, limit), zlim=(0, vertices[:, 2].max()))
ax.set_box_aspect((1, 1, vertices[:, 2].max() / (2 * limit)))
ax.view_init(elev=28, azim=-58)
ax.set_xlabel("x [mm]")
ax.set_ylabel("y [mm]")
ax.set_zlabel("z [mm]")
ax.set_title(
    f"図10　表示・交換用の回転surface mesh：方位{sectors}分割、{len(vertices):,}頂点・{len(triangles):,}三角形\n"
    "（1/4を除いて内部を表示。水色＝壁、緑＝流出口、紫＝inlet／付着面、橙＝粒子源）",
    fontweight="bold", fontsize=10.5,
)
save(fig, "fig10_revolved_surface_mesh.png")

# --- Figure 11: background field distribution -----------------------------------
fig, axes = plt.subplots(2, 1, figsize=(9, 8.4))
magnitude = np.hypot(electric[:, 0], electric[:, 1])
for ax, values, label, title, norm in (
    (axes[0], np.clip(magnitude, 1.0, None), "|E| [V/m]", "電場の大きさ |E|（log色、1 V/m未満は下端色）",
     LogNorm(1.0, magnitude.max())),
    (axes[1], electron_density / 1e15, "電子密度 [10¹⁵ 1/m³]", "電子密度（線形色）", None),
):
    image = ax.tripcolor(mesh, values, cmap=BLUES, norm=norm, shading="gouraud")
    draw_boundaries(ax)
    ax.plot(*spot, marker="o", ms=7, color=XYZ, mec="white", mew=1.5)
    rz_axes(ax, f"{title}。橙＝粒子源")
    fig.colorbar(image, ax=ax, shrink=0.85, pad=0.02).set_label(label)
suptitle(fig, "図11　背景場の空間分布：RZ断面の節点値（3Dでも同じ配列を参照）")
fig.tight_layout()
save(fig, "fig11_field_distribution.png")

# --- Figure 12: where particles stop, 2D vs 3D ----------------------------------
xyz_stuck = xyz_final[xyz_life == STUCK]
rz_stuck = rz_final[rz_life == STUCK]
xyz_r = np.hypot(xyz_stuck[:, 0], xyz_stuck[:, 1])
fig, axes = plt.subplots(2, 1, figsize=(9, 8.4))
for ax, r, z, name, count in (
    (axes[0], rz_stuck[:, 0], rz_stuck[:, 1], "2D（RZ）", len(rz_stuck)),
    (axes[1], xyz_r, xyz_stuck[:, 2], "3D（XYZ）をRZへ射影", len(xyz_stuck)),
):
    ax.triplot(mesh, color="#e7e7e7", lw=0.25)
    draw_boundaries(ax)
    hist = ax.hexbin(r, z, gridsize=(125, 37), extent=(0, 250, 0, 130), cmap=BLUES, norm=LogNorm(1, 5000),
                     mincnt=1, linewidths=0)
    ax.plot(*spot, marker="o", ms=7, color=XYZ, mec="white", mew=1.5)
    rz_axes(ax, f"{name}：停止 {count:,} 粒子の位置（橙＝粒子源）")
    fig.colorbar(hist, ax=ax, shrink=0.85, pad=0.02).set_label("粒子数／bin")
suptitle(fig, "図12　停止位置の空間分布（RZ断面、50,000粒子・30 ms）")
fig.tight_layout()
save(fig, "fig12_stop_positions_rz.png")

# --- Figure 13: XY distribution of the 3D result --------------------------------
theta = np.degrees(np.arctan2(xyz_stuck[:, 1], xyz_stuck[:, 0]))
fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.6), width_ratios=[1, 1.05])
hist = axes[0].hexbin(xyz_stuck[:, 0], xyz_stuck[:, 1], gridsize=70, extent=(-250, 250, -250, 250), cmap=BLUES,
                      norm=LogNorm(1, 5000), mincnt=1, linewidths=0)
circle = np.linspace(0, 2 * np.pi, 361)
axes[0].plot(250 * np.cos(circle), 250 * np.sin(circle), color=INK, lw=1.2)
axes[0].plot(source[:, 0].mean(), source[:, 1].mean(), marker="o", ms=7, color=XYZ, mec="white", mew=1.5)
axes[0].set_aspect("equal")
axes[0].set_xlabel("x [mm]")
axes[0].set_ylabel("y [mm]")
axes[0].set_title("上から見た停止位置（全z・全面の射影。橙＝粒子源）")
fig.colorbar(hist, ax=axes[0], shrink=0.85, pad=0.02).set_label("粒子数／bin")
axes[1].hist(theta, bins=np.arange(-180, 181, 10), color=XYZ, edgecolor="white", linewidth=1)
axes[1].set_yscale("log")
axes[1].set_xticks(np.arange(-180, 181, 60))
axes[1].set_xlabel("停止位置の方位角 θ [度]（粒子源は θ = 0）")
axes[1].set_ylabel("粒子数／10度（log）")
inside = float(np.mean(np.abs(theta) <= 30))
axes[1].set_title(f"方位角の分布：±30度以内に {inside:.1%}")
axes[1].grid(axis="y", color=GRID, lw=0.8)
axes[1].set_axisbelow(True)
suptitle(fig, "図13　3Dで得られる方位方向の広がり（2Dでは表現できない量）")
fig.tight_layout()
save(fig, "fig13_stop_positions_xy.png")

# --- Figure 14: radial distribution, 2D vs 3D -----------------------------------
bins = np.arange(0, 251, 5)
fig, ax = plt.subplots(figsize=(8, 3.8))
ax.hist(rz_stuck[:, 0], bins=bins, histtype="step", color=RZ, lw=2, label=f"2D（RZ）：停止 {len(rz_stuck):,}")
ax.hist(xyz_r, bins=bins, histtype="step", color=XYZ, lw=2, label=f"3D（XYZ）：停止 {len(xyz_stuck):,}")
ax.axvline(spot[0], color=INK2, lw=1, ls=":")
ax.annotate("粒子源の半径", (spot[0], 0.12), xycoords=("data", "axes fraction"), xytext=(5, 0),
            textcoords="offset points", fontsize=9, color=INK2)
ax.set_yscale("log")
ax.set_xlabel("停止位置の半径 r [mm]")
ax.set_ylabel("粒子数／5 mm（log）")
ax.set_title("図14　停止位置の半径分布：2Dと3Dの比較（全z・全面）", fontweight="bold", fontsize=11)
ax.grid(axis="y", color=GRID, lw=0.8)
ax.set_axisbelow(True)
ax.legend(loc="upper left")
save(fig, "fig14_stop_radius_2d_vs_3d.png")

summary = {
    "mesh": {"nodes": len(nodes), "triangles": len(cells), "boundary_segments": len(lines),
             "boundary_segments_by_group": {n: int((group == i).sum()) for i, n in enumerate(group_names)},
             "cell_size_mm": {"min": float(size.min()), "median": float(np.median(size)), "max": float(size.max())},
             "extent_mm": {"r": float(nodes[:, 0].max()), "z": float(nodes[:, 1].max())}},
    "surface_mesh": {"angular_sectors": sectors, "vertices": len(vertices), "triangles": len(triangles),
                     "max_chord_deviation_mm": surface["max_chord_deviation_m"] * MM},
    "source_spot_mm": {"r": spot[0], "z": spot[1], "r_span": float(np.ptp(source_r)), "z_span": float(np.ptp(source[:, 2]))},
    "stuck": {"rz": len(rz_stuck), "xyz": len(xyz_stuck)},
    "xyz_theta_deg": {"within_30": inside, "within_90": float(np.mean(np.abs(theta) <= 90)),
                      "p05": float(np.percentile(theta, 5)), "p95": float(np.percentile(theta, 95))},
    "stuck_radius_mm_median": {"rz": float(np.median(rz_stuck[:, 0])), "xyz": float(np.median(xyz_r))},
    "field_range": {"E_V_m": [float(magnitude.min()), float(magnitude.max())],
                    "electron_density_m3": [float(electron_density.min()), float(electron_density.max())]},
}
(OUT / "spatial_figure_data.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False), encoding="utf-8")
print(json.dumps(summary, indent=1))
