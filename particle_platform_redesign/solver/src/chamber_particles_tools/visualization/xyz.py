"""Portable bounded XYZ display, independent of simulation and field inputs."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from chamber_particles.lifecycle import ACTIVE, HELD, NAMES, STUCK

from ..revolved_surface import revolve_surface
from ..selection import ResultCohort


def validate_revolution_angles(context, angles_rad: tuple[float, ...]) -> tuple[float, ...]:
    """Require an explicit, bounded geometric display of saved meridional paths."""
    if context.state_basis != "cylindrical_rz":
        raise ValueError("saved-path revolution requires a meridional RZ result")
    values = np.asarray(angles_rad, dtype=np.float64)
    if values.ndim != 1 or not 1 <= values.size <= 64 or not np.isfinite(values).all():
        raise ValueError("revolution angles require 1 to 64 finite radians")
    values = np.mod(values, 2 * np.pi)
    if np.unique(values).size != values.size:
        raise ValueError("revolution angles must be distinct modulo 2*pi")
    return tuple(map(float, values))


def _display_rows(cohort: ResultCohort, limit: int) -> tuple[np.ndarray, int]:
    final = cohort.final
    eligible = np.flatnonzero(
        cohort.selected
        & (final.kinematics_valid == 1)
        & np.isfinite(final.position_m).all(axis=1)
        & np.isin(final.lifecycle, (ACTIVE, STUCK, HELD))
    )
    rows = (
        eligible[np.linspace(0, eligible.size - 1, min(eligible.size, limit), dtype=np.int64)]
        if eligible.size
        else eligible
    )
    return rows, int(eligible.size)


def _identity_payload(cohort: ResultCohort, rows: np.ndarray, eligible: int) -> dict:
    lifecycle_counts = {
        name: int(np.count_nonzero(cohort.selected & (cohort.final.lifecycle == code)))
        for code, name in NAMES.items()
    }
    return {
        "parent_particle_ids": cohort.final.particle_id[rows].tolist(),
        "parent_model_weights": cohort.final.model_weight[rows].tolist(),
        "eligible_particles": eligible,
        "selected_particles": int(cohort.selected_ids.size),
        "selected_model_weight": float(cohort.final.model_weight[cohort.selected].sum()),
        "selected_lifecycle_counts": lifecycle_counts,
        "invalid_spatial_state_particles": (
            sum(lifecycle_counts[name] for name in ("active", "stuck", "held")) - eligible
        ),
        "result_manifest_sha256": cohort.result.manifest_sha256,
    }


def write_xyz_view(
    cohort: ResultCohort,
    destination: Path,
    *,
    sectors: int,
    triangle_limit: int,
    particle_limit: int,
    trajectory_limit: int,
    particle_id: int | None,
    trajectory_source: str,
    breaks: set[int],
) -> dict[str, object]:
    """Display actual saved Cartesian positions; samples do not change the cohort."""
    rows, eligible = _display_rows(cohort, particle_limit)
    payload = {
        **_identity_payload(cohort, rows, eligible),
        "particles": cohort.final.position_m[rows].tolist(),
        "particle_ids": cohort.final.particle_id[rows].tolist(),
        "lifecycle": cohort.final.lifecycle[rows].tolist(),
        "tracks": [_track(cohort, particle_id, trajectory_source, trajectory_limit)],
        "track_breaks": sorted(breaks),
        "displayed_particles": int(rows.size),
        "particle_id": particle_id,
        "display_kind": "saved_xyz",
        "caption": "Actual saved XYZ states; display sampling preserves the selected computational population.",
    }
    return _publish_view(payload, cohort, destination, sectors, triangle_limit)


def write_revolved_path_view(
    cohort: ResultCohort,
    destination: Path,
    *,
    angles_rad: tuple[float, ...],
    sectors: int,
    triangle_limit: int,
    particle_limit: int,
    trajectory_limit: int,
    particle_id: int | None,
    trajectory_source: str,
    breaks: set[int],
) -> dict[str, object]:
    """Embed each saved RZ row/path at fixed angles, without solving new motion."""
    angles = validate_revolution_angles(cohort.context, angles_rad)
    copies = len(angles)
    if copies > min(particle_limit, trajectory_limit):
        raise ValueError("display point limits must accommodate all requested revolution angles")
    rows, eligible = _display_rows(cohort, particle_limit // copies)
    track = _track(cohort, particle_id, trajectory_source, trajectory_limit // copies)
    positions = cohort.final.position_m[rows]
    particles = [
        [float(r * np.cos(angle)), float(r * np.sin(angle)), float(z)]
        for angle in angles
        for r, z in positions
    ]
    tracks = [
        [
            None if p is None else [p[0], p[1] * np.cos(angle), p[1] * np.sin(angle), p[2], p[3]]
            for p in track
        ]
        for angle in angles
    ]
    payload = {
        **_identity_payload(cohort, rows, eligible),
        "particles": particles,
        "particle_ids": cohort.final.particle_id[rows].tolist() * copies,
        "lifecycle": cohort.final.lifecycle[rows].tolist() * copies,
        "tracks": tracks,
        "track_breaks": sorted(breaks),
        "displayed_particles": int(rows.size),
        "displayed_points": len(particles),
        "particle_id": particle_id,
        "display_kind": "saved_rz_static_angle_revolution",
        "angles_rad": list(angles),
        "angular_copies": copies,
        "caption": "Display only: saved RZ paths embedded at fixed explicit angles. Copies retain parent identity and weight; they are not independent particles or a 3D trajectory simulation. No missing azimuthal motion is inferred.",
    }
    return _publish_view(payload, cohort, destination, sectors, triangle_limit)


def _publish_view(
    payload: dict, cohort: ResultCohort, destination: Path, sectors: int, triangle_limit: int
) -> dict[str, object]:
    mesh = revolve_surface(cohort.context, sectors, triangle_limit)
    payload["mesh"] = mesh
    (destination / "surface_mesh.json").write_text(
        json.dumps(mesh, allow_nan=False), encoding="utf-8"
    )
    encoded = json.dumps(payload, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    (destination / "index.html").write_text(_HTML.replace("__PAYLOAD__", encoded), encoding="utf-8")
    return {
        "display_kind": payload["display_kind"],
        "displayed_parent_particles": payload["displayed_particles"],
        "displayed_points": len(payload["particles"]),
        "eligible_particles": payload["eligible_particles"],
        "selected_lifecycle_counts": payload["selected_lifecycle_counts"],
        "invalid_spatial_state_particles": payload["invalid_spatial_state_particles"],
        "angular_copies": payload.get("angular_copies", 1),
        "angles_rad": payload.get("angles_rad"),
        "surface_vertices": len(mesh["vertices_m"]),
        "surface_triangles": len(mesh["triangles"]),
        "max_chord_deviation_m": mesh["max_chord_deviation_m"],
        "selection": "evenly spaced parents in canonical particle-ID order; display copies do not change counts or weights",
        "trajectory_meaning": payload["caption"],
    }


def _track(cohort: ResultCohort, particle: int | None, source: str, limit: int) -> list:
    if particle is None or source not in ("frames", "probes"):
        return []
    frames = cohort.result.iter_probes() if source == "probes" else cohort.result.iter_frames()
    track = []
    for frame in frames:
        if len(track) >= limit:
            break
        rows = np.flatnonzero(frame.particle_id == particle)
        point = None
        if rows.size:
            row = int(rows[0])
            if (
                frame.lifecycle[row] in (ACTIVE, STUCK, HELD)
                and np.isfinite(frame.position_m[row]).all()
            ):
                point = [
                    float(frame.time_s),
                    *map(float, frame.position_m[row]),
                    int(frame.lifecycle[row]),
                ]
        track.append(point)
    return track


_HTML = """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>XYZ particle trajectories</title><style>
body{font:15px system-ui;margin:0;background:#f8fafc;color:#172033;display:flex;flex-direction:column;height:100vh}header,footer{padding:12px 20px;flex-shrink:0}
header{border-bottom:1px solid #cbd5e1}h1{font-size:20px;margin:0 0 8px}p{margin:6px 0}button{margin-right:6px;padding:6px 12px}
canvas{display:block;width:100%;height:0;min-height:180px;flex:1;background:white;touch-action:none}footer{font-size:12px;overflow-wrap:anywhere}
</style><header><h1 id="heading">XYZ particle trajectories in a revolved RZ geometry</h1>
<div><button data-view="3d">3D</button><button data-view="xy">XY</button><button data-view="xz">XZ</button><button data-view="yz">YZ</button><button id="reset">Reset</button></div>
<p id="coverage"></p><p id="eligibility"></p><p id="meaning"></p><p>Drag to rotate; wheel to zoom. Blue: active; red: numerically stuck; purple: held. Black: selected saved trajectory.</p>
<p>Geometry triangles are for display. Saved-position lines do not reconstruct unsaved bounces or Brownian paths. <a href="population.svg">RZ final population</a> · <a href="boundary_events.svg">Observed boundary events (RZ)</a> · <a href="trajectory.svg">Saved trajectory (RZ)</a> · <a href="surface_mesh.json">Display mesh and facet IDs</a></p></header>
<canvas aria-label="Interactive XYZ particle and geometry view"></canvas><footer id="identity"></footer>
<script type="application/json" id="data">__PAYLOAD__</script><script>
"use strict";
const d=JSON.parse(document.getElementById("data").textContent),c=document.querySelector("canvas"),ctx=c.getContext("2d");
document.getElementById("coverage").textContent=`Final spatial points: showing ${d.displayed_particles} of ${d.eligible_particles} eligible parent particles (${d.selected_particles} selected); saved trajectory parent ${d.particle_id===null?"not requested":d.particle_id}.`;
const counts=d.selected_lifecycle_counts;
document.getElementById("eligibility").textContent=`Eligible final states are active, numerically stuck or held with valid finite positions. Excluded: ${counts.escaped} escaped, ${counts.failed} failed, ${counts.pending} not yet released, and ${d.invalid_spatial_state_particles} active/stuck/held rows without valid finite positions. Use the observed-event and saved-trajectory views below for recorded earlier states.`;
if(d.display_kind==="saved_rz_static_angle_revolution"){document.getElementById("heading").textContent="Saved RZ paths at fixed angles: display only";document.title="Saved RZ path revolution: display only";}
document.getElementById("meaning").textContent=d.caption+(d.display_kind==="saved_rz_static_angle_revolution"?` Angles [rad]: ${d.angles_rad.join(", ")}; ${d.angular_copies} display copies per displayed parent.`:"");
document.getElementById("identity").textContent=`SI coordinates [m]. ${d.result_manifest_sha256}`;
const points=d.mesh.vertices_m.concat(d.particles),lo=[Infinity,Infinity,Infinity],hi=[-Infinity,-Infinity,-Infinity];
for(const p of points)for(let k=0;k<3;k++){lo[k]=Math.min(lo[k],p[k]);hi[k]=Math.max(hi[k],p[k]);}
const center=lo.map((v,k)=>(v+hi[k])/2),span=Math.max(...hi.map((v,k)=>v-lo[k]))||1;
let yaw=.65,pitch=.45,zoom=1,view="3d",drag=null;
function project(p){const q=p.map((v,k)=>(v-center[k])/span);let a,b;
if(view==="xy"){a=q[0];b=q[1];}else if(view==="xz"){a=q[0];b=q[2];}else if(view==="yz"){a=q[1];b=q[2];}
else{a=Math.cos(yaw)*q[0]-Math.sin(yaw)*q[1];const depth=Math.sin(yaw)*q[0]+Math.cos(yaw)*q[1];b=Math.cos(pitch)*q[2]-Math.sin(pitch)*depth;}
const s=Math.min(c.clientWidth,c.clientHeight)*.8*zoom;return[c.clientWidth/2+s*a,c.clientHeight/2-s*b];}
function line(a,b,color,width){const p=project(a),q=project(b);ctx.strokeStyle=color;ctx.lineWidth=width;ctx.beginPath();ctx.moveTo(...p);ctx.lineTo(...q);ctx.stroke();}
function draw(){const ratio=window.devicePixelRatio||1;c.width=Math.round(c.clientWidth*ratio);c.height=Math.round(c.clientHeight*ratio);ctx.setTransform(ratio,0,0,ratio,0,0);ctx.clearRect(0,0,c.clientWidth,c.clientHeight);
ctx.globalAlpha=.35;for(const t of d.mesh.triangles){const v=t.map(i=>d.mesh.vertices_m[i]);for(let j=0;j<3;j++)line(v[j],v[(j+1)%3],"#64748b",.6);}ctx.globalAlpha=1;
const colors={1:"#2563eb",2:"#dc2626",5:"#7c3aed"};for(let i=0;i<d.particles.length;i++){const p=project(d.particles[i]);ctx.fillStyle=colors[d.lifecycle[i]]||"#334155";ctx.beginPath();ctx.arc(...p,2.6,0,2*Math.PI);ctx.fill();}
const breaks=new Set(d.track_breaks);for(const track of d.tracks)for(let i=0;i<track.length;i++){const p=track[i];if(!p)continue;const xyz=p.slice(1,4),previous=i?track[i-1]:null;if(previous&&!breaks.has(i)&&previous[4]===1&&p[4]===1)line(previous.slice(1,4),xyz,"#0f172a",1.7);const xy=project(xyz);ctx.fillStyle="#0f172a";ctx.beginPath();ctx.arc(...xy,2,0,2*Math.PI);ctx.fill();}
ctx.fillStyle="#172033";ctx.fillText(view==="3d"?"Cartesian XYZ · orthographic 3D":view.toUpperCase()+" projection",12,22);}
c.addEventListener("pointerdown",e=>{drag=[e.clientX,e.clientY];c.setPointerCapture(e.pointerId);});c.addEventListener("pointerup",()=>drag=null);
c.addEventListener("pointermove",e=>{if(!drag||view!=="3d")return;yaw+=(e.clientX-drag[0])*.008;pitch+=(e.clientY-drag[1])*.008;drag=[e.clientX,e.clientY];draw();});
c.addEventListener("wheel",e=>{e.preventDefault();zoom=Math.min(20,Math.max(.1,zoom*Math.exp(-e.deltaY*.001)));draw();},{passive:false});
for(const b of document.querySelectorAll("[data-view]"))b.addEventListener("click",()=>{view=b.dataset.view;draw();});
document.getElementById("reset").addEventListener("click",()=>{yaw=.65;pitch=.45;zoom=1;view="3d";draw();});window.addEventListener("resize",draw);draw();
</script></html>"""
