"""Run an explicitly altered A/P native 3DOF companion on source loadCopy.

The historical extraction is reused for source identity and static backgrounds.
This external evidence producer never saves the original or solves backgrounds.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np

SOLVER = Path(__file__).resolve().parents[2]
HISTORICAL = SOLVER / ".artifacts/case_ap_vigus_repair_20261122/native"
BIN = Path("C:/Program Files/COMSOL/COMSOL64/Multiphysics_copy1/bin/win64")
ROOT = SOLVER / ".artifacts/rz_xyz_goal_2026_11_26/native_xyz"


def sha256(path: Path) -> str:
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def collect(output: Path) -> dict:
    """Capture the actual COMSOL server log, where serverLog writes readbacks."""
    output = output.resolve()
    receipt_path = output / "receipt.json"
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    records, environment_logs = [], []
    captured = receipt.get("environment_logs", [])
    paths = (
        [output / item["copy"] for item in captured]
        if captured
        else (Path.home() / ".comsol/v64/logs").glob("batch*.log")
    )
    for path in paths:
        if not captured and path.stat().st_mtime < output.stat().st_ctime:
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        if '"kind":"native_xyz_start"' not in text:
            continue
        starts = [
            json.loads(line.split("CASE_AP_REPAIR_JSON|", 1)[1].rsplit(" [com.comsol.", 1)[0])
            for line in text.splitlines()
            if '"kind":"native_xyz_start"' in line
        ]
        if any(
            record.get("output_directory") not in (None, output.as_posix()) for record in starts
        ):
            continue
        scoped = []
        for line in text.splitlines():
            if "CASE_AP_REPAIR_JSON|" not in line:
                continue
            value = line.split("CASE_AP_REPAIR_JSON|", 1)[1].rsplit(" [com.comsol.", 1)[0]
            record = json.loads(value)
            if record["case"] == receipt["case"]:
                scoped.append(record)
        if not scoped:
            continue
        if captured:
            environment_logs.append(next(item for item in captured if item["copy"] == path.name))
        else:
            destination = output / ("server_" + path.name)
            shutil.copyfile(path, destination)
            environment_logs.append(
                {"source": str(path), "copy": destination.name, "sha256": sha256(destination)}
            )
        records.extend(scoped)
    receipt["environment_logs"] = environment_logs
    receipt["native_success_marker"] = any(
        record.get("kind") == "native_xyz_complete" for record in records
    )
    receipt["solve_success_marker"] = any(
        record.get("kind") == "xyz_solve_complete" for record in records
    )
    receipt["readback_record_count"] = len(records)
    if (output / "particles_wide.csv").exists():
        receipt["particle_export"] = normalize_particles(output, records, receipt["case"])
    (output / "readback.jsonl").write_text(
        "".join(json.dumps(record) + "\n" for record in records), encoding="utf-8"
    )
    receipt_path.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    return receipt


def normalize_particles(output: Path, records: list[dict], case: str) -> dict:
    """Normalize only the actually exported native expressions and frame blocks."""
    exports = [record for record in records if record.get("kind") == "xyz_particle_export"]
    if len(exports) != 1:
        raise ValueError("Particle export needs one actual typed export readback")
    columns = exports[0]["columns"]
    raw = np.loadtxt(output / "particles_wide.csv", delimiter=",", comments="%", ndmin=2)
    if raw.shape[1] % len(columns):
        raise ValueError("Native export width does not match its observed expression count")
    frames = raw.reshape(raw.shape[0], -1, len(columns)).transpose(1, 0, 2)
    offsets = {name: index for index, name in enumerate(columns)}
    ids = frames[:, :, offsets["particle_id"]]
    if (
        not np.array_equal(ids, np.broadcast_to(ids[0], ids.shape))
        or len(np.unique(ids[0])) != ids.shape[1]
    ):
        raise ValueError("Native particle identity is not stable and unique across frames")
    times = frames[:, :, offsets["time_s"]]
    if not np.array_equal(times, np.broadcast_to(times[:, :1], times.shape)):
        raise ValueError("Native export does not share the stated clock within a frame")
    flat = frames.reshape(-1, len(columns))
    np.savetxt(
        output / "particles_long.csv",
        flat,
        delimiter=",",
        header=",".join(columns),
        comments="",
        fmt="%.17g",
    )
    original_path = HISTORICAL / f"case{case}_particles_initial.csv"
    original = np.genfromtxt(original_path, delimiter=",", names=True)
    original_ids = original["particle_id"]
    if len(np.unique(original_ids)) != len(original_ids) or set(ids[0]) != set(original_ids):
        raise ValueError("Native companion changed the realized particle ID set")
    original_lookup = {particle: index for index, particle in enumerate(original_ids)}
    original = original[[original_lookup[particle] for particle in ids[0]]]
    retained = (
        "r_m",
        "z_m",
        "vr_m_s",
        "vz_m_s",
        "charge_number",
        "release_time_s",
        "mass_kg",
        "drag_diameter_m",
        "electrostatic_radius_m",
    )
    initial_delta = {
        name: float(np.max(np.abs(frames[0, :, offsets[name]] - original[name])))
        for name in retained
    }
    phi, r = flat[:, offsets["phi_rad"]], flat[:, offsets["r_m"]]
    vr, vp = flat[:, offsets["vr_m_s"]], flat[:, offsets["vphi_m_s"]]
    return {
        "columns": columns,
        "raw_sha256": sha256(output / "particles_wide.csv"),
        "long_sha256": sha256(output / "particles_long.csv"),
        "frame_count": int(frames.shape[0]),
        "particle_count": int(ids.shape[1]),
        "times_s": times[:, 0].tolist(),
        "initial_reference_sha256": sha256(original_path),
        "initial_max_absolute_difference": initial_delta,
        "initial_vphi_m_s_min_max": [
            float(np.min(frames[0, :, offsets["vphi_m_s"]])),
            float(np.max(frames[0, :, offsets["vphi_m_s"]])),
        ],
        "initial_phi_rad_min_max": [
            float(np.min(frames[0, :, offsets["phi_rad"]])),
            float(np.max(frames[0, :, offsets["phi_rad"]])),
        ],
        "nonfinite_counts": {
            name: int(np.count_nonzero(~np.isfinite(flat[:, index])))
            for index, name in enumerate(columns)
        },
        "status_counts_by_frame": [
            {
                str(status): int(np.count_nonzero(frame[:, offsets["native_status"]] == status))
                for status in np.unique(frame[:, offsets["native_status"]])
            }
            for frame in frames
        ],
        "xyz_alias_max_absolute_reconstruction_difference": {
            "x_m": float(np.max(np.abs(flat[:, offsets["x_m"]] - r * np.cos(phi)))),
            "y_m": float(np.max(np.abs(flat[:, offsets["y_m"]] - r * np.sin(phi)))),
            "vx_m_s": float(
                np.max(np.abs(flat[:, offsets["vx_m_s"]] - (vr * np.cos(phi) - vp * np.sin(phi))))
            ),
            "vy_m_s": float(
                np.max(np.abs(flat[:, offsets["vy_m_s"]] - (vr * np.sin(phi) + vp * np.cos(phi))))
            ),
        },
    }


def native_pair_sensitivity(primary: Path, refined: Path) -> dict:
    """Describe two executed native step levels without claiming an error bound."""
    left = np.genfromtxt(primary / "particles_long.csv", delimiter=",", names=True)
    right = np.genfromtxt(refined / "particles_long.csv", delimiter=",", names=True)
    left = np.sort(left, order=("time_s", "particle_id"))
    right = np.sort(right, order=("time_s", "particle_id"))
    for name in ("time_s", "particle_id", "native_status"):
        if not np.array_equal(left[name], right[name]):
            raise ValueError(f"Native levels differ in their {name} coverage")
    result = {
        "scope": "two-level empirical native time-step sensitivity; not a certified bound or observed order",
        "primary": str(primary),
        "refined": str(refined),
        "primary_long_sha256": sha256(primary / "particles_long.csv"),
        "refined_long_sha256": sha256(refined / "particles_long.csv"),
        "row_count": int(left.size),
        "metrics": {},
    }
    for name, columns in (
        ("position_m", ("x_m", "y_m", "z_m")),
        ("velocity_m_s", ("vx_m_s", "vy_m_s", "vz_m_s")),
        ("charge_number", ("charge_number",)),
        ("phi_rad", ("phi_rad",)),
    ):
        difference = np.column_stack([right[column] - left[column] for column in columns])
        norm = np.linalg.norm(difference, axis=1)
        result["metrics"][name] = {
            "rms": float(np.sqrt(np.mean(norm**2))),
            "maximum": float(np.max(norm)),
            "final_rms": float(np.sqrt(np.mean(norm[left["time_s"] == left["time_s"].max()] ** 2))),
        }
    return result


def initial_stage_readout(candidate_path: Path, native_directory: Path, output: Path) -> dict:
    """Bounded actual-stage diagnostic, not an independent physics oracle."""
    from chamber_particles import load_case
    from chamber_particles.preparation import prepare_run

    case = load_case(candidate_path)
    prepared = prepare_run(case)
    schedule, dynamics = prepared.transport.schedule, prepared.transport.dynamics
    native_path = native_directory / "particles_long.csv"
    native = np.genfromtxt(native_path, delimiter=",", names=True)
    native = np.sort(native[native["time_s"] == 0.0], order="particle_id")
    if not np.array_equal(native["particle_id"], schedule.particle_id):
        raise ValueError("Initial native/candidate particle IDs differ")
    native_position = np.column_stack((native["x_m"], native["y_m"], native["z_m"]))
    native_velocity = np.column_stack((native["vx_m_s"], native["vy_m_s"], native["vz_m_s"]))
    if not np.array_equal(native["charge_number"], schedule.charge_number):
        raise ValueError("Initial native/candidate charge differs")
    ids = np.arange(schedule.particle_count, dtype=np.int64)
    evaluation = dynamics(
        ids, np.zeros(ids.size), native_position, native_velocity, native["charge_number"]
    )
    candidate_acceleration = evaluation.acceleration_m_s2.copy()
    candidate_charge_rate = evaluation.charge_rate_number_s.copy()
    sampled = {
        name: value[: ids.size].copy()
        for name, value in dynamics.field_workspace.sampled_values.items()
    }
    phi = native["phi_rad"]
    ar, ap = native["acceleration_r_m_s2"], native["acceleration_phi_m_s2"]
    native_acceleration = np.column_stack(
        (
            ar * np.cos(phi) - ap * np.sin(phi),
            ar * np.sin(phi) + ap * np.cos(phi),
            native["acceleration_z_m_s2"],
        )
    )

    def metric(candidate: np.ndarray, reference: np.ndarray) -> dict:
        difference = np.asarray(candidate) - np.asarray(reference)
        reference_norm = float(np.linalg.norm(reference))
        norm = np.linalg.norm(difference.reshape(ids.size, -1), axis=1)
        return {
            "rms": float(np.sqrt(np.mean(norm**2))),
            "maximum": float(np.max(norm)),
            "relative_l2": float(np.linalg.norm(difference) / reference_norm)
            if reference_norm
            else None,
        }

    label = json.loads((native_directory / "receipt.json").read_text(encoding="utf-8"))["case"]
    probe_path = HISTORICAL / f"case{label}_source_probe.csv"
    probe_receipt = json.loads(
        (HISTORICAL / f"case{label}_source_probe_receipt.json").read_text(encoding="utf-8")
    )
    if sha256(probe_path) != probe_receipt["normalized_csv_sha256"]:
        raise ValueError("Retained native source primitive probe hash changed")
    probe = np.sort(np.genfromtxt(probe_path, delimiter=",", names=True), order="point_id")
    if not np.array_equal(probe["point_id"], schedule.particle_id):
        raise ValueError("Native primitive probe is not bound to the same source IDs")
    primitive_pairs = {
        "gas_velocity": (
            sampled["gas_velocity"],
            np.column_stack((probe["gas_velocity_r_m_s"], probe["gas_velocity_z_m_s"])),
        ),
        "electric_field": (
            sampled["electric_field"],
            np.column_stack((probe["electric_r_V_m"], probe["electric_z_V_m"])),
        ),
        "gas_temperature": (sampled["gas_temperature"], probe["gas_temperature_K"][:, None]),
        "gas_density": (sampled["gas_density"], probe["gas_density_kg_m3"][:, None]),
        "gas_viscosity": (sampled["gas_viscosity"], probe["gas_viscosity_Pa_s"][:, None]),
        "gas_thermal_conductivity": (
            sampled["gas_thermal_conductivity"],
            probe["gas_thermal_conductivity_W_m_K"][:, None],
        ),
        "temperature_gradient": (
            sampled["temperature_gradient"],
            np.column_stack((probe["grad_temperature_r_K_m"], probe["grad_temperature_z_K_m"])),
        ),
        "gradient_e_squared": (
            sampled["gradient_e_squared"],
            np.column_stack(
                (probe["grad_electric_squared_r_V2_m3"], probe["grad_electric_squared_z_V2_m3"])
            ),
        ),
    }
    k_b, elementary = 1.380649e-23, 1.602176634e-19
    mean_path = probe["gas_viscosity_Pa_s"] * np.sqrt(
        np.pi / (2 * probe["gas_density_kg_m3"] * probe["gas_pressure_Pa"])
    )
    kn = mean_path / schedule.drag_diameter_m
    slip = 1 + kn * (probe["CMD_C1"] + probe["CMD_C2"] * np.exp(-probe["CMD_C3"] / kn))
    friction = (
        schedule.mass_kg
        * 18
        * probe["gas_viscosity_Pa_s"]
        / (probe["particle_density_kg_m3"] * schedule.drag_diameter_m**2 * slip)
    )
    alpha = elementary / (probe["capacitance_F"] * probe["electron_temperature_V"])
    beta_z = elementary**2 / (probe["capacitance_F"] * k_b * probe["ion_temperature_K"])
    electron = case.spec.physics.models["charge"]["electron_rate_reference_number_s"] * np.exp(
        sampled["reference_electron_offset"][:, 0]
    )
    probe_charge_rate = -probe["electron_collection_rate_s_inv"] * np.exp(
        alpha * native["charge_number"]
    ) + probe["ion_collection_rate_s_inv"] * (1 - beta_z * native["charge_number"])
    coefficient_pairs = {
        "mean_free_path_m": (sampled["gas_mean_free_path"][:, 0], mean_path),
        "friction_kg_s": (sampled["reference_friction"][:, 0], friction),
        "electron_rate_number_s": (electron, probe["electron_collection_rate_s_inv"]),
        "ion_rate_number_s": (
            sampled["reference_ion_rate"][:, 0],
            probe["ion_collection_rate_s_inv"],
        ),
        "alpha": (sampled["reference_alpha"][:, 0], alpha),
        "beta_z": (sampled["reference_beta_z"][:, 0], beta_z),
    }
    electric_difference = sampled["electric_field"] - primitive_pairs["electric_field"][1]
    capped_charge = np.clip(
        native["charge_number"],
        -float(case.spec.physics.models["electric"]["maximum_abs_charge_number"]),
        float(case.spec.physics.models["electric"]["maximum_abs_charge_number"]),
    )
    electric_difference_xyz = np.column_stack(
        (
            electric_difference[:, 0] * np.cos(phi),
            electric_difference[:, 0] * np.sin(phi),
            electric_difference[:, 1],
        )
    )
    coulomb_acceleration_difference = (
        elementary * capped_charge[:, None] / schedule.mass_kg[:, None] * electric_difference_xyz
    )
    total_acceleration_difference = candidate_acceleration - native_acceleration
    charge_difference_electron = -(
        electron * np.exp(sampled["reference_alpha"][:, 0] * native["charge_number"])
        - probe["electron_collection_rate_s_inv"] * np.exp(alpha * native["charge_number"])
    )
    charge_difference_ion = sampled["reference_ion_rate"][:, 0] * (
        1 - sampled["reference_beta_z"][:, 0] * native["charge_number"]
    ) - probe["ion_collection_rate_s_inv"] * (1 - beta_z * native["charge_number"])
    output.mkdir(parents=True, exist_ok=True)
    columns = [
        "particle_id",
        "x_m",
        "y_m",
        "z_m",
        "vx_m_s",
        "vy_m_s",
        "vz_m_s",
        "charge_number",
        "candidate_ax_m_s2",
        "candidate_ay_m_s2",
        "candidate_az_m_s2",
        "native_ax_m_s2",
        "native_ay_m_s2",
        "native_az_m_s2",
        "candidate_charge_rate_s_inv",
        "native_charge_rate_s_inv",
    ]
    rows = np.column_stack(
        (
            schedule.particle_id,
            native_position,
            native_velocity,
            native["charge_number"],
            candidate_acceleration,
            native_acceleration,
            candidate_charge_rate,
            native["charge_rate_s_inv"],
        )
    )
    csv_path = output / f"case{label}_initial_stage.csv"
    np.savetxt(csv_path, rows, delimiter=",", header=",".join(columns), comments="", fmt="%.17g")
    result = {
        "scope": "actual candidate StageDynamics at exact native initial XYZ/v/Z, using production prepare; wiring diagnostic, not independent formula verification",
        "case": label,
        "candidate_case": str(candidate_path),
        "candidate_case_sha256": sha256(candidate_path),
        "native_long_sha256": sha256(native_path),
        "retained_native_probe_sha256": sha256(probe_path),
        "probe_scope": "hash-bound original saved static background at exact same realized IDs/RZ source points; current 3DOF native total force/rate exported separately",
        "rows": int(ids.size),
        "source_position_difference_m": metric(schedule.position_m, native_position),
        "source_velocity_difference_m_s": metric(schedule.velocity_m_s, native_velocity),
        "probe_position_difference_m": metric(
            np.column_stack((probe["r_m"], probe["z_m"])),
            np.column_stack((native["r_m"], native["z_m"])),
        ),
        "status": {
            "support_inside": int(np.count_nonzero(evaluation.support_inside)),
            "applicable": int(np.count_nonzero(evaluation.applicability_inside)),
            "numerical_failure": int(np.count_nonzero(evaluation.numerical_status)),
        },
        "acceleration_m_s2": metric(candidate_acceleration, native_acceleration),
        "charge_rate_s_inv": metric(candidate_charge_rate, native["charge_rate_s_inv"]),
        "probe_reconstructed_vs_current_native_charge_rate_s_inv": metric(
            probe_charge_rate, native["charge_rate_s_inv"]
        ),
        "primitive_differences": {name: metric(*pair) for name, pair in primitive_pairs.items()},
        "coefficient_differences": {
            name: metric(*pair) for name, pair in coefficient_pairs.items()
        },
        "initial_difference_decomposition": {
            "meaning": "same-state additive identities from observed primitives; does not attribute the full trajectory residual or certify physical models",
            "coulomb_from_electric_transfer_m_s2": metric(
                coulomb_acceleration_difference, np.zeros_like(coulomb_acceleration_difference)
            ),
            "remaining_acceleration_after_coulomb_delta_m_s2": metric(
                total_acceleration_difference - coulomb_acceleration_difference,
                np.zeros_like(total_acceleration_difference),
            ),
            "electron_contribution_to_charge_rate_difference_s_inv": metric(
                charge_difference_electron, np.zeros(ids.size)
            ),
            "ion_contribution_to_charge_rate_difference_s_inv": metric(
                charge_difference_ion, np.zeros(ids.size)
            ),
            "charge_rate_difference_reconstruction_residual_s_inv": metric(
                candidate_charge_rate - native["charge_rate_s_inv"],
                charge_difference_electron + charge_difference_ion,
            ),
        },
        "csv": csv_path.name,
        "csv_sha256": sha256(csv_path),
        "producer_sha256": sha256(Path(__file__)),
    }
    (output / f"case{label}_initial_stage.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    return result


def java_source(
    case: str, source: Path, output: Path, *, solve: bool, step_us: float, wall_counter: bool
) -> str:
    # Java string literals are emitted as JSON strings; these are not shell code.
    source_literal, output_literal = json.dumps(source.as_posix()), json.dumps(output.as_posix())
    return (
        r"""
import com.comsol.model.*;
import com.comsol.model.physics.*;
import com.comsol.model.util.ModelUtil;
import java.util.Arrays;

public final class NativeXYZCompanion {
  static final String CASE = "@CASE@";
  static final String OUT = @OUT@;
  static final String PT = CASE.equals("A") ? "fptas" : "fpt";
  static void emit(Object... data) { InspectCaseAPRepair.emit(data); }
  static void require(boolean condition,String text) { if(!condition)throw new IllegalStateException(text); }
  static void snapshot(Model m,String scope) {
    Physics p=m.component("comp1").physics(PT);
    for(String name:new String[]{"Formulation","IncludeOutOfPlane"})
      InspectCaseAPRepair.params(scope+"/physics/"+PT+"/prop/"+name,p.prop(name),"PhysicsProp",name);
    for(String name:new String[]{"relg1","bf1","hitcount","wall1","outpump","outin","axi1"})
      InspectCaseAPRepair.physicsFeature(scope+"/physics/"+PT+"/"+name,p.feature(name),false);
    InspectCaseAPRepair.props(scope+"/dataset/partVigusLaw",m.result().dataset("partVigusLaw"),"Particle","partVigusLaw");
    SolverFeature time=m.sol("sol37").feature("t1");
    for(String name:new String[]{"tlist","tstepping","rktimestep","erkorder","timemethodexp","rtol","odesolvertype","timemethod","tstepsgenalpha","timestepgenalpha","rhoinf","consistent"})
      emit("kind","solver_control","scope",scope,"name",name,"readback",InspectCaseAPRepair.property(time,name));
    for(String tag:p.feature().tags())
      emit("kind","feature_activation","scope",scope,"feature",tag,"type",p.feature(tag).getType(),"active",p.feature(tag).isActive());
  }
  static void export(Model m) {
    String charge=CASE.equals("A")?"ZAS":"ZP";
    String[] expr={"t",PT+".pidx","r","z",PT+".vr",PT+".vphi",PT+".vz",charge,"particlestatus",PT+".rti",PT+".st",PT+".mp",PT+".dp",PT+".rp",PT+".Ftr/"+PT+".mp",PT+".Ftphi/"+PT+".mp",PT+".Ftz/"+PT+".mp",PT+".auxq.R",CASE.equals("A")?"q3phi":"qphi",PT+".qx",PT+".qy",PT+".vx",PT+".vy"};
    String[] unit={"s","1","m","m","m/s","m/s","m/s","1","1","s","s","kg","m","m","m/s^2","m/s^2","m/s^2","1/s","rad","m","m","m/s","m/s"};
    String[] names={"time_s","particle_id","r_m","z_m","vr_m_s","vphi_m_s","vz_m_s","charge_number","native_status","release_time_s","stop_time_s","mass_kg","drag_diameter_m","electrostatic_radius_m","acceleration_r_m_s2","acceleration_phi_m_s2","acceleration_z_m_s2","charge_rate_s_inv","phi_rad","x_m","y_m","vx_m_s","vy_m_s"};
    if(@COUNTER@) {
      String variable=m.component("comp1").physics(PT).feature("hitcount").getString("fieldVariableName");
      require(!variable.isEmpty(),"Observed hitcount auxiliary variable must be named");
      expr=Arrays.copyOf(expr,expr.length+1);expr[expr.length-1]=variable;
      unit=Arrays.copyOf(unit,unit.length+1);unit[unit.length-1]="1";
      names=Arrays.copyOf(names,names.length+1);names[names.length-1]="native_wall_count";
      emit("kind","wall_counter_export_binding","feature","hitcount","observed_variable",variable,"unit","1");
    }
    m.result().export().create("nativeXYZ","Data");ExportFeature e=m.result().export("nativeXYZ");
    e.set("data","partVigusLaw");e.set("expr",expr);e.set("unit",unit);e.set("descr",names);
    e.set("filename",OUT+"/particles_wide.csv");e.set("header",true);e.set("fullprec",true);e.set("includecoords",false);e.set("includenan",true);e.set("struct","spreadsheet");e.set("innerinput","all");e.set("outerinput","all");e.run();
    emit("kind","xyz_particle_export","expressions",expr,"columns",names,"units",e.getStringArray("unit"),"dataset","partVigusLaw","solution","sol37");
  }
  public static void main(String[] arguments) throws Exception {
    InspectCaseAPRepair.currentCase=CASE;Model m=null;
    try {
      ModelUtil.showProgress(false);
      emit("kind","native_xyz_start","reader_version",ModelUtil.getComsolVersion(),"output_directory",OUT,"solve_requested",@SOLVE@,"source_save",false,"background_solve",false);
      m=ModelUtil.loadCopy("NativeXYZ"+CASE,@SOURCE@);
      snapshot(m,"original_loaded");
      Physics p=m.component("comp1").physics(PT);
      emit("kind","out_of_plane_allowed","values",p.prop("IncludeOutOfPlane").getAllowedPropertyValues("IncludeOutOfPlane"));
      String background=CASE.equals("A")?"sol26":"sol2";
      require(background.equals(m.sol("sol37").feature("v1").getString("notsol")),"Saved background binding changed");
      double[] backgroundParameters=m.sol(background).getPVals();int[] backgroundSize=m.sol(background).getSize();
      p.prop("IncludeOutOfPlane").set("IncludeOutOfPlane","1");
      String[] velocity=p.feature("relg1").getStringArray("v0");
      require(velocity.length==3,"Release velocity must have r/phi/z components");
      velocity[1]="1[m/s]";p.feature("relg1").set("v0",velocity);
      p.feature("bf1").active(false);
      m.study("stdVigusLaw").feature("time").set("tlist","range(0,1[us],10[us])");
      SolverFeature time=m.sol("sol37").feature("t1");time.set("tlist","range(0,1[us],10[us])");
      time.set("odesolvertype","implicit");time.set("timemethod","genalpha");
      time.set("tstepsgenalpha","manual");time.set("timestepgenalpha","@STEP@[us]");time.set("rhoinf",1.0);
      time.set("consistent","off");time.set("rtol",1e-7);
      snapshot(m,"xyz_configured");
      for(String tag:p.feature().tags())if(p.feature(tag).isActive())
        for(FeatureInfo info:p.feature(tag).featureInfo()) {
          String[][] rows=info.getInfoTable("Expression","recursive","all");
          for(String[] row:rows)if(Arrays.toString(row).contains("phi"))
            emit("kind","azimuthal_equation","feature",tag,"row",row);
        }
      if(@SOLVE@) {
        emit("kind","xyz_solve_start","sequence","sol37.runAll","method","manual_generalized_alpha_rhoinf1","step_us",@STEP@);
        long start=System.nanoTime();m.sol("sol37").runAll();
        emit("kind","xyz_solve_complete","seconds",(System.nanoTime()-start)/1e9,"times_s",m.sol("sol37").getPVals());
        snapshot(m,"xyz_solved");export(m);
      }
      require(Arrays.equals(backgroundParameters,m.sol(background).getPVals())&&Arrays.equals(backgroundSize,m.sol(background).getSize()),"Saved background metadata changed");
      emit("kind","native_xyz_complete","background_metadata_unchanged",true,"source_saved",false,"solved",@SOLVE@);
    } finally {if(m!=null)ModelUtil.remove(m.tag());}
  }
}
""".replace("@CASE@", case)
        .replace("@SOURCE@", source_literal)
        .replace("@OUT@", output_literal)
        .replace("@SOLVE@", str(solve).lower())
        .replace("@STEP@", str(step_us))
        .replace("@COUNTER@", str(wall_counter).lower())
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=("A", "P"))
    parser.add_argument("--solve", action="store_true")
    parser.add_argument("--step-us", type=float, default=1.0)
    parser.add_argument("--wall-counter", action="store_true")
    parser.add_argument("--collect-only", type=Path)
    args = parser.parse_args()
    if args.collect_only:
        print(json.dumps(collect(args.collect_only), indent=2))
        return
    inventory = json.loads((HISTORICAL / "model_inventory.json").read_text(encoding="utf-8"))
    original = inventory["models"][args.case]
    source = Path(original["source_path"])
    before = sha256(source)
    if before != original["sha256_before"]:
        raise ValueError("Original MPH identity differs from the verified extraction")
    label = "solve_genalpha" if args.solve else "inspect"
    if args.wall_counter:
        label += "_counter"
    output = ROOT / f"case{args.case}_{label}_{args.step_us:g}us_{time.time_ns()}"
    output.mkdir(parents=True)
    shutil.copyfile(ROOT / "plan.json", output / "comparison_plan.json")
    shutil.copyfile(Path(__file__), output / "producer.py")
    java = output / "NativeXYZCompanion.java"
    java.write_text(
        java_source(
            args.case,
            source,
            output,
            solve=args.solve,
            step_us=args.step_us,
            wall_counter=args.wall_counter,
        ),
        encoding="utf-8",
    )
    receipt = {
        "scope": "altered native 3DOF pre-event companion",
        "case": args.case,
        "source": str(source),
        "source_sha256_before": before,
        "original_save": False,
        "background_solve": False,
        "requested_native_step_us": args.step_us,
        "solve_requested": args.solve,
        "wall_counter_requested": args.wall_counter,
        "output": str(output),
        "producer_sha256": sha256(Path(__file__)),
        "java_sha256": sha256(java),
        "access_helper_sha256": sha256(HISTORICAL / "InspectCaseAPRepair.class"),
        "comparison_plan": "comparison_plan.json",
        "comparison_plan_sha256": sha256(output / "comparison_plan.json"),
        "invocations": [],
    }
    for command, name in (
        ([str(BIN / "comsolcompile.exe"), "-classpathadd", str(HISTORICAL), str(java)], "compile"),
        (
            [
                str(BIN / "comsolbatch.exe"),
                "-inputfile",
                str(java.with_suffix(".class")),
                "-classpathadd",
                str(HISTORICAL),
                "-nosave",
                "-np",
                "1",
                "-batchlog",
                str(output / "batch.log"),
            ],
            "native",
        ),
    ):
        started = time.monotonic()
        with (output / f"{name}.log").open("w", encoding="utf-8") as log:
            result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=False)
        receipt["invocations"].append(
            {
                "name": name,
                "command": command,
                "exit_code": result.returncode,
                "elapsed_s": time.monotonic() - started,
            }
        )
        (output / "receipt.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
        if result.returncode:
            break
    receipt["source_sha256_after"] = sha256(source)
    receipt["source_unchanged"] = before == receipt["source_sha256_after"]
    log_text = "\n".join(
        path.read_text(encoding="utf-8", errors="replace")
        for path in (output / "native.log", output / "batch.log")
        if path.exists()
    )
    receipt["native_success_marker"] = '"kind":"native_xyz_complete"' in log_text
    receipt["solve_success_marker"] = '"kind":"xyz_solve_complete"' in log_text
    receipt["license_error_observed"] = "license" in log_text.lower() and any(
        text in log_text.lower() for text in ("error", "failed", "expired", "not available")
    )
    (output / "receipt.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    final_receipt = collect(output)
    print(json.dumps(final_receipt, indent=2))
    if not final_receipt["native_success_marker"]:
        raise SystemExit(
            "Native task did not produce its completion readback; inspect retained logs"
        )


if __name__ == "__main__":
    main()
