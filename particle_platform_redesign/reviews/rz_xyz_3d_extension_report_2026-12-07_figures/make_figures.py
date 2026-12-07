"""Figures for the RZ-field/XYZ-particle extension report (2026-12-07).

Run from ``particle_platform_redesign/solver``:

    uv run --locked --with matplotlib python ../reviews/rz_xyz_3d_extension_report_2026-12-07_figures/make_figures.py

Measured inputs are the four 50,000-particle A/P ``run.json`` manifests under
``.artifacts/spot_ap_50000_20261126`` (Git-ignored).  Memory extrapolation calls
the solver's own ``plan_cpu_memory``; the direct-3D mesh sizes are a rough
estimate for a capability that is not implemented.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np

from chamber_particles.cpu import plan_cpu_memory

OUT = Path(__file__).resolve().parent
RUNS = Path(".artifacts/spot_ap_50000_20261126/cases")
RZ, XYZ = "#257de0", "#f47230"
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
N0 = 50_000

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
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "axes.axisbelow": True,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "legend.frameon": False,
        "figure.dpi": 150,
        "savefig.bbox": "tight",
        "savefig.facecolor": "white",
    }
)


def load(case: str, mode: str) -> dict:
    path = RUNS / f"case{case}/main/{mode}/h0p5us_d2/result/run.json"
    return json.loads(path.read_text(encoding="utf-8"))


def save(fig, name: str) -> None:
    fig.savefig(OUT / name)
    plt.close(fig)


runs = {(c, m): load(c, m) for c in "AP" for m in ("rz", "xyz")}
plan = {m: runs[("A", m)]["memory_plan"] for m in ("rz", "xyz")}
comp = {m: plan[m]["components"] for m in ("rz", "xyz")}

# --- Figure 1: bytes per particle (or per event row), 2D vs 3D -------------------
per_particle = [
    ("常駐state", lambda m: comp[m]["resident_state"] / N0),
    ("粒子schedule", lambda m: comp[m]["particle_schedule"] / N0),
    ("出力buffer", lambda m: comp[m]["output_buffer"] / N0),
    ("replay work", lambda m: comp[m]["replay_work"] / N0),
    ("物理runtime", lambda m: comp[m]["physics_runtime"] / N0),
    ("stage合成work", lambda m: plan[m]["stage_composition_work_bytes_per_particle"]),
    ("proposal replay", lambda m: plan[m]["proposal_replay_work_bytes_per_particle"]),
    ("release work", lambda m: plan[m]["release_work_bytes_per_particle"]),
    ("event staging（1行）", lambda m: plan[m]["event_staging_bytes_per_row"]),
    ("Brownian tree work", lambda m: plan[m]["stochastic_tree_work_bytes_per_particle"]),
    ("event work", lambda m: plan[m]["event_work_bytes_per_particle"]),
    ("proposal scratch", lambda m: plan[m]["scratch_bytes_per_particle"]),
]
labels = [name for name, _ in per_particle]
rz_values = np.array([fn("rz") for _, fn in per_particle])
xyz_values = np.array([fn("xyz") for _, fn in per_particle])
fig, ax = plt.subplots(figsize=(8, 5.2))
y = np.arange(len(labels))
ax.barh(y - 0.19, rz_values, 0.36, color=RZ, label="2D（RZ）")
ax.barh(y + 0.19, xyz_values, 0.36, color=XYZ, label="3D（XYZ）")
for i, (a, b) in enumerate(zip(rz_values, xyz_values, strict=True)):
    ax.text(max(a, b) + 30, i, f"{a:.0f} → {b:.0f}（×{b / a:.2f}）", va="center", fontsize=8.5)
ax.set_yticks(y, labels)
ax.invert_yaxis()
ax.set_xlim(0, 3100)
ax.set_xlabel("bytes／粒子（event stagingは1 event行あたり）")
ax.set_title("図1　配列幅の増加：1粒子あたりのbyte数（ケースA、Brownian＋連続帯電）")
ax.grid(axis="y", visible=False)
ax.legend(loc="center right")
save(fig, "fig1_bytes_per_particle.png")

# --- Figure 2: composition of the 50,000-particle / 8-worker plan ---------------
groups = {
    "形状query scratch\n（親＋worker分）": ["geometry_query_scratch", "process_private_query"],
    "worker私有scratch\n・受渡し": [
        "process_private_scratch_and_handoff",
        "process_handoff_serialization",
        "slab_proposal_scratch",
        "slab_stage_composition_work",
        "slab_proposal_replay_work",
        "slab_stochastic_tree_work",
        "slab_event_work",
        "slab_release_work",
        "slab_event_staging",
        "slab_failure_staging",
        "slab_certificate_work",
        "slab_dense_path",
    ],
    "粒子数に比例\n（state・schedule等）": [
        "resident_state",
        "particle_schedule",
        "active_index",
        "physics_runtime",
        "output_buffer",
        "replay_work",
        "process_shared_transport",
    ],
    "場・形状・入力・writer": [
        "canonical_data",
        "field_runtime",
        "prepared_geometry",
        "writer_reserve",
        "result_context_validation",
        "process_transport_page_padding",
        "probe_index",
    ],
    "安全余裕（12.5%）": ["safety_margin"],
}
assert {k for v in groups.values() for k in v} == set(comp["xyz"])
fig, ax = plt.subplots(figsize=(8, 3.8))
y = np.arange(len(groups))
for offset, mode, color, label in ((-0.19, "rz", RZ, "2D（RZ）"), (0.19, "xyz", XYZ, "3D（XYZ）")):
    values = [sum(comp[mode][k] for k in keys) / 1e6 for keys in groups.values()]
    ax.barh(y + offset, values, 0.36, color=color, label=label)
    for i, value in enumerate(values):
        ax.text(value + 4, i + offset, f"{value:.0f}", va="center", fontsize=8.5)
ax.set_yticks(y, list(groups))
ax.invert_yaxis()
ax.set_xlabel("計画メモリ [MB = 10⁶ byte]")
ax.set_title(
    f"図2　計画メモリの内訳：50,000粒子・8 worker"
    f"（合計 2D {plan['rz']['planned_bytes'] / 1e6:.0f} MB → 3D {plan['xyz']['planned_bytes'] / 1e6:.0f} MB）"
)
ax.grid(axis="y", visible=False)
ax.legend(loc="lower right")
save(fig, "fig2_memory_plan_composition.png")


# --- Figure 3: planner extrapolation over particle count ------------------------
def planned_mb(mode: str, particles: int, workers: int) -> float:
    p, c = plan[mode], comp[mode]
    source_bytes = 124 if mode == "xyz" else 108  # realized source row in canonical data
    per = lambda name, fixed=0: (c[name] - fixed) // N0 * particles + fixed  # noqa: E731
    result = plan_cpu_memory(
        limit_bytes=1 << 40,
        particle_count=particles,
        canonical_data_bytes=c["canonical_data"] - source_bytes * N0 + source_bytes * particles,
        prepared_geometry_bytes=c["prepared_geometry"],
        particle_schedule_bytes=per("particle_schedule"),
        physics_runtime_bytes=per("physics_runtime", c["physics_runtime"] % N0),
        probe_index_bytes=0,
        output_buffer_bytes=(c["output_buffer"] // N0 - 9) * particles,
        replay_work_bytes=per("replay_work", 8),
        writer_reserve_bytes=c["writer_reserve"],
        requires_stage_evaluation=True,
        geometry_query_scratch_bytes=c["geometry_query_scratch"],
        stage_composition_work_bytes_per_particle=p["stage_composition_work_bytes_per_particle"],
        proposal_replay_work_bytes_per_particle=p["proposal_replay_work_bytes_per_particle"],
        dense_path_bytes_per_particle=p["dense_path_bytes_per_particle"],
        stochastic_tree_work_bytes_per_particle=p["stochastic_tree_work_bytes_per_particle"],
        event_work_bytes_per_particle=p["event_work_bytes_per_particle"],
        certificate_work_bytes_per_particle=p["certificate_work_bytes_per_particle"],
        release_work_bytes_per_particle=p["release_work_bytes_per_particle"],
        event_candidate_capacity=p["event_candidate_capacity"],
        event_staging_capacity=p["event_staging_capacity"],
        event_staging_bytes_per_row=p["event_staging_bytes_per_row"],
        event_staging_fixed_bytes=p["event_staging_fixed_bytes"],
        failure_staging_bytes_per_particle=p["failure_staging_bytes_per_particle"],
        field_runtime_bytes=c["field_runtime"],
        geometry_preparation_transient_bytes=p["geometry_preparation_transient_bytes"],
        field_preparation_transient_bytes=p["field_preparation_transient_bytes"],
        worker_count=workers,
        result_context_bytes=c["result_context_validation"],
        state_dimension=3 if mode == "xyz" else 2,
    )
    return result.planned_bytes / 1e6


counts = [1_000, 10_000, 50_000, 100_000, 1_000_000]
table = {
    (mode, workers): [planned_mb(mode, n, workers) for n in counts]
    for mode in ("rz", "xyz")
    for workers in (1, 8)
}
check = {mode: planned_mb(mode, N0, 8) for mode in ("rz", "xyz")}
fig, ax = plt.subplots(figsize=(8, 4.2))
styles = {("rz", 1): (RZ, "--"), ("xyz", 1): (XYZ, "--"), ("rz", 8): (RZ, "-"), ("xyz", 8): (XYZ, "-")}
names = {"rz": "2D（RZ）", "xyz": "3D（XYZ）"}
for key, (color, line) in styles.items():
    ax.plot(counts, table[key], line, color=color, lw=2, marker="o", ms=5,
            label=f"{names[key[0]]}・{key[1]} worker")
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlabel("粒子数")
ax.set_ylabel("計画メモリ [MB]")
ax.set_title("図3　粒子数に対する計画メモリ（solverのplannerによる外挿）")
ax.annotate(f"{table[('xyz', 8)][-1] / 1e3:.2f} GB", (counts[-1], table[("xyz", 8)][-1]),
            textcoords="offset points", xytext=(-6, 8), ha="right", fontsize=9)
ax.annotate(f"{table[('xyz', 1)][-1] / 1e3:.2f} GB", (counts[-1], table[("xyz", 1)][-1]),
            textcoords="offset points", xytext=(-34, 12), ha="right", fontsize=9)
ax.legend()
save(fig, "fig3_memory_vs_particles.png")

# --- Figure 4: measured wall time and event refinement --------------------------
fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.6))
x = np.arange(2)
panels = (
    ("実行時間 [s]", lambda r: r_wall[r], "{:.0f}"),
    ("event細分回数 [万回]", lambda r: runs[r]["event_refinement"]["refinements"] / 1e4, "{:.0f}"),
)
performance = json.loads(
    Path("evidence/spot_ap_50000_2026_11_26/results/performance_main.json").read_text(encoding="utf-8")
)
r_wall = {(row["case"], row["mode"]): row["wall_s_cli_including_startup_output"] for row in performance["rows"]}
for ax, (title, value, fmt) in zip(axes, panels, strict=True):
    for offset, mode, color in ((-0.19, "rz", RZ), (0.19, "xyz", XYZ)):
        values = [value((case, mode)) for case in "AP"]
        ax.bar(x + offset, values, 0.36, color=color, label=names[mode])
        for i, v in enumerate(values):
            ax.text(i + offset, v, fmt.format(v), ha="center", va="bottom", fontsize=9)
    ax.set_xticks(x, ["ケースA", "ケースP"])
    ax.set_title(title, fontweight="normal")
    ax.grid(axis="x", visible=False)
fig.legend(*axes[0].get_legend_handles_labels(), loc="upper right", ncol=2)
fig.suptitle("図4　実測：50,000粒子・8 worker・h = 0.5 µs（30 ms、Brownian＋壁）",
             x=0.02, ha="left", fontweight="bold", fontsize=11)
fig.tight_layout()
save(fig, "fig4_measured_cost.png")

# --- Figure 5: wall scattering law, 2D vs 3D ------------------------------------
mu = np.linspace(0, 0.995, 400)
fig, ax = plt.subplots(figsize=(7, 3.6))
ax.plot(mu, 2 / (np.pi * np.sqrt(1 - mu**2)), color=RZ, lw=2, label="2D isotropic（半円の角度一様）")
ax.plot(mu, np.ones_like(mu), color=XYZ, lw=2, label="3D isotropic_hemisphere（立体角一様）")
ax.set_ylim(0, 4)
ax.set_xlabel("μ = 反射方向と内向き法線のcos")
ax.set_ylabel("確率密度 p(μ)")
ax.set_title("図5　壁での散乱方向の分布：2Dと3Dは別のlaw（解析式）")
ax.legend(loc="upper left")
save(fig, "fig5_wall_scattering_law.png")

# --- Figure 6: source sampling measure ------------------------------------------
rng = np.random.default_rng(20261207)
inner, outer, samples = 1.0, 2.0, 20_000
radius = np.sqrt(inner**2 + rng.random(samples) * (outer**2 - inner**2))
r = np.linspace(inner, outer, 200)
fig, ax = plt.subplots(figsize=(7, 3.6))
ax.hist(radius, bins=20, density=True, color="#f9b999", edgecolor="white", linewidth=1.5,
        label="体積一様の標本（numpy、20,000点）")
ax.plot(r, 2 * r / (outer**2 - inner**2), color=XYZ, lw=2, label="体積一様：p(r) = 2r/(Ro²−Ri²)")
ax.plot(r, np.full_like(r, 1 / (outer - inner)), color=RZ, lw=2, label="RZ断面で面積一様（誤り）")
ax.set_xlabel("半径 r [m]")
ax.set_ylabel("確率密度 p(r)")
ax.set_ylim(0, 1.6)
ax.set_title("図6　3D分布の生成：数密度一定のannulus（Ri=1, Ro=2）の半径分布")
ax.legend(loc="upper left")
save(fig, "fig6_source_radial_measure.png")

# --- Figure 7: direct-3D mesh size estimate (not implemented) -------------------
nodes, triangles, scalars, vectors = 7_752, 15_116, 20, 7
sectors = np.array([24, 36, 72, 180, 360])
rz_field_mb = nodes * (scalars + 2 * vectors) * 8 / 1e6
field_mb = nodes * sectors * (scalars + 3 * vectors) * 8 / 1e6
tet_mb = 3 * triangles * sectors * 4 * 8 / 1e6
fig, ax = plt.subplots(figsize=(7.4, 3.8))
ax.plot(sectors, field_mb + tet_mb, color=XYZ, lw=2, marker="o", ms=5,
        label="回転した3D volume mesh（場＋tet4接続、概算）")
ax.axhline(rz_field_mb + triangles * 3 * 8 / 1e6, color=RZ, lw=2, label="現行：RZ meshをそのまま参照")
for k, value in zip(sectors, field_mb + tet_mb, strict=True):
    ax.annotate(f"{value:.0f}", (k, value), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=9)
ax.annotate(f"{rz_field_mb + triangles * 3 * 8 / 1e6:.1f} MB", (sectors[-1], rz_field_mb),
            textcoords="offset points", xytext=(0, 8), ha="right", fontsize=9)
ax.set_yscale("log")
ax.set_xscale("log")
ax.set_xticks(sectors, [str(k) for k in sectors])
ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
ax.set_xlabel("方位分割数 K")
ax.set_ylabel("場＋mesh配列 [MB]")
ax.set_title("図7　もし3D volume meshへ展開した場合の配列量（概算、未実装）")
ax.legend(loc="center right")
save(fig, "fig7_direct_3d_mesh_estimate.png")

summary = {
    "planner_check_mb_at_50000_w8": check,
    "recorded_plan_mb_at_50000_w8": {m: plan[m]["planned_bytes"] / 1e6 for m in plan},
    "particle_counts": counts,
    "planned_mb": {f"{mode}_w{workers}": values for (mode, workers), values in table.items()},
    "direct_3d_estimate": {
        "sectors": sectors.tolist(),
        "nodes": (nodes * sectors).tolist(),
        "tets": (3 * triangles * sectors).tolist(),
        "field_mb": field_mb.tolist(),
        "tet_connectivity_mb": tet_mb.tolist(),
        "rz_field_mb": rz_field_mb,
    },
    "per_particle_bytes": {name: [float(a), float(b)] for name, a, b in zip(labels, rz_values, xyz_values, strict=True)},
}
(OUT / "figure_data.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False), encoding="utf-8")
print(json.dumps(summary, indent=1, ensure_ascii=False))
