"""Materialize canonical P1 fields and deterministic probe points for COMSOL.

This utility is external V&V only.  It does not change the candidate input or
production solver.  The generated table lets an isolated COMSOL model-copy
replace its native finite-element field evaluation with the exact node values
used by the canonical P1 candidate.  A companion probe table records the
candidate P1 interpolant at the same release points before any trajectory run.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from chamber_particles.case_format import P1TriLayout, RealizedTableSource, read
from chamber_particles.fields.binding import RequiredFieldMetadata
from chamber_particles.fields.runtime import prepare_required_fields

FIELD_REQUIREMENTS = {
    "gas_velocity": RequiredFieldMetadata("m/s", ("r", "z"), "axisymmetric_rz", "finite"),
    "gas_temperature": RequiredFieldMetadata("K", ("value",), "scalar", "finite"),
    "gas_density": RequiredFieldMetadata("kg/m^3", ("value",), "scalar", "finite"),
    "gas_dynamic_viscosity": RequiredFieldMetadata("Pa*s", ("value",), "scalar", "finite"),
    "electric_field": RequiredFieldMetadata("V/m", ("r", "z"), "axisymmetric_rz", "finite"),
}


def write_sectionwise_p1(
    path: Path,
    nodes: np.ndarray,
    connectivity: np.ndarray,
    function_name: str,
    values: np.ndarray,
) -> None:
    """Write one first-order 2-D function with explicit triangle ownership."""

    with path.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write("%Coordinates\n")
        np.savetxt(stream, nodes, fmt="%.17g", delimiter=" ")
        stream.write("%Elements\n")
        np.savetxt(stream, connectivity + 1, fmt="%d", delimiter=" ")
        stream.write(f"%Data ({function_name})\n")
        np.savetxt(stream, values, fmt="%.17g")


def prepare(candidate_h5: Path, output: Path) -> None:
    """Publish the complete native table set without exposing partial inputs."""
    destination = output.expanduser().resolve()
    if destination.exists():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".p1-tables-", dir=destination.parent) as temporary:
        staging = Path(temporary)
        _write_tables(candidate_h5, staging)
        staging.rename(destination)


def _write_tables(candidate_h5: Path, output: Path) -> None:
    data = read(candidate_h5)
    if len(data.layouts) != 1 or data.coordinate_system != "axisymmetric_rz":
        raise ValueError("matched candidate must have one axisymmetric RZ layout")
    layout = data.layouts[0]
    if not isinstance(layout, P1TriLayout) or layout.connectivity.shape[1] != 3:
        raise ValueError("matched candidate must use a triangular P1 layout")
    connectivity = layout.connectivity
    fields = {field.name: field for field in data.fields}
    nodes = np.asarray(layout.nodes_m, dtype=np.float64)
    prepared_fields = prepare_required_fields(data, FIELD_REQUIREMENTS)
    for name in FIELD_REQUIREMENTS:
        field = fields[name]
        if field.time_s is not None:
            raise ValueError("exact P1 tables require static fields")

    table_path = output / "canonical_p1_fields.csv"
    with table_path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(
            (
                "r_m",
                "z_m",
                "gas_velocity_r_m_per_s",
                "gas_velocity_z_m_per_s",
                "gas_temperature_K",
                "gas_density_kg_per_m3",
                "gas_dynamic_viscosity_Pa_s",
                "electric_field_r_V_per_m",
                "electric_field_z_V_per_m",
            )
        )
        values = (
            fields["gas_velocity"].values,
            fields["gas_temperature"].values,
            fields["gas_density"].values,
            fields["gas_dynamic_viscosity"].values,
            fields["electric_field"].values,
        )
        for row in range(nodes.shape[0]):
            writer.writerow(
                (
                    nodes[row, 0],
                    nodes[row, 1],
                    values[0][row, 0],
                    values[0][row, 1],
                    values[1][row, 0],
                    values[2][row, 0],
                    values[3][row, 0],
                    values[4][row, 0],
                    values[4][row, 1],
                )
            )

    function_columns = {
        "m3v_ugr": values[0][:, 0],
        "m3v_ugz": values[0][:, 1],
        "m3v_Tg": values[1][:, 0],
        "m3v_rhog": values[2][:, 0],
        "m3v_mug": values[3][:, 0],
        "m3v_Er": values[4][:, 0],
        "m3v_Ez": values[4][:, 1],
    }
    for name, column in function_columns.items():
        write_sectionwise_p1(
            output / f"{name}_sectionwise.txt",
            nodes,
            connectivity,
            name,
            column,
        )

    if len(data.sources) != 1:
        raise ValueError("matched candidate must contain one realized table source")
    source = data.sources[0]
    if not isinstance(source, RealizedTableSource):
        raise ValueError("matched candidate release probes must be an internal table")
    if source.particle_id.size == 0:
        raise ValueError("release probe source must be nonempty")
    positions = np.asarray(source.position_m, dtype=np.float64)
    batch = prepared_fields.sample(positions)
    if not bool(batch.support_inside.all()):
        raise ValueError("a release probe lies outside canonical P1 support")

    probe_path = output / "canonical_p1_release_probes.csv"
    with probe_path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(
            (
                "probe_id",
                "r_m",
                "z_m",
                "gas_velocity_r_m_per_s",
                "gas_velocity_z_m_per_s",
                "gas_temperature_K",
                "gas_density_kg_per_m3",
                "gas_dynamic_viscosity_Pa_s",
                "electric_field_r_V_per_m",
                "electric_field_z_V_per_m",
            )
        )
        for row, particle_id in enumerate(source.particle_id):
            writer.writerow(
                (
                    f"p{int(particle_id)}_t0",
                    positions[row, 0],
                    positions[row, 1],
                    batch.values["gas_velocity"][row, 0],
                    batch.values["gas_velocity"][row, 1],
                    batch.values["gas_temperature"][row, 0],
                    batch.values["gas_density"][row, 0],
                    batch.values["gas_dynamic_viscosity"][row, 0],
                    batch.values["electric_field"][row, 0],
                    batch.values["electric_field"][row, 1],
                )
            )

    (output / "table_receipt.json").write_text(
        json.dumps(
            {
                "classification": "external_vv_canonical_p1_table",
                "candidate_input": str(candidate_h5.resolve()),
                "layout": type(layout).__name__,
                "node_count": int(nodes.shape[0]),
                "cell_count": int(connectivity.shape[0]),
                "release_probe_count": int(source.particle_id.size),
                "connectivity_indexing_in_file": "one_based",
                "interpolation_contract": "first_order_triangular_sectionwise",
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog=(
            "Requires one static RZ triangular P1 layout, one nonempty internal table, "
            "and these nodal fields: " + ", ".join(FIELD_REQUIREMENTS)
        ),
    )
    parser.add_argument("candidate_h5", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    prepare(args.candidate_h5, args.output)


if __name__ == "__main__":
    main()
