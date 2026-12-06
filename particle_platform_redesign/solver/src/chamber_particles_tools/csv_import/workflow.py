"""Publish a selected nodal CSV mesh and its fixed-topology field series."""

from __future__ import annotations

import hashlib
import json
from importlib.metadata import version
from pathlib import Path
from typing import Final, Literal, cast

import numpy as np

from chamber_particles.case_format import DataBundle, GeometryData, P1TriLayout, write

from .configuration import AdapterSpecification, parse_configuration
from .field_series import _FieldResult, _read_fields
from .geometry import _build_mesh, _MeshResult

ADAPTER_REVISION: Final = "selected_nodal_csv_adapter_v6"
FIELD_SEMANTICS_REVISION: Final = "explicit_selected_field_lineage_v2"
PRODUCER_VERSION: Final = version("chamber-particles")


def adapt_from_configuration(
    configuration_path: str | Path,
    output_directory: str | Path,
) -> dict[str, object]:
    """Publish a checked selected-field bundle and receipt in a fresh directory."""

    from ..bundle_publication import bundle_publication

    config_path = Path(configuration_path).expanduser().resolve()
    output = Path(output_directory).expanduser().resolve()
    if output.exists():
        raise FileExistsError(output)

    raw = config_path.read_bytes()
    specification = parse_configuration(raw, base_directory=config_path.parent)
    source_contents, source_hashes, aggregate_source_hash = _snapshot_sources(specification)
    mesh = _build_mesh(specification, source_contents)
    field_result = _read_fields(specification, mesh, source_contents)
    provenance = _provenance(
        config_sha256="sha256:" + hashlib.sha256(raw).hexdigest(),
        aggregate_source_hash=aggregate_source_hash,
        source_hashes=source_hashes,
        specification=specification,
        mesh=mesh,
        fields=field_result,
    )
    bundle = DataBundle(
        coordinate_system=cast(
            Literal["cartesian_xy", "axisymmetric_rz"], specification.domain.coordinate_system
        ),
        provenance_json=json.dumps(
            provenance,
            allow_nan=False,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ),
        geometry=GeometryData(
            nodes_m=cast(np.ndarray, mesh.nodes_m),
            boundary=mesh.boundary,
            group_names=mesh.group_names,
            node_external_id=cast(np.ndarray, mesh.node_external_id),
            tri3=cast(np.ndarray, mesh.triangles),
            tri3_domain_id=cast(np.ndarray, mesh.triangle_domain_id),
        ),
        layouts=(
            P1TriLayout(
                specification.domain.layout_name,
                cast(np.ndarray, mesh.nodes_m),
                cast(np.ndarray, mesh.triangles),
                np.ones(mesh.triangles.shape[0], dtype="<u1"),
            ),
        ),
        fields=field_result.fields,
        sources=(),
    )
    with bundle_publication(output) as staging:
        output_info = write(staging / "bundle.h5", bundle)
        result = _report(
            specification,
            mesh,
            field_result,
            output / "bundle.h5",
            output_info.content_hash,
            aggregate_source_hash,
        )
        (staging / "report.json").write_text(
            json.dumps(result, allow_nan=False, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
    return result


def _snapshot_sources(
    specification: AdapterSpecification,
) -> tuple[dict[Path, bytes], dict[str, str], str]:
    source = specification.source
    paths = {
        "vertices": source.vertices,
        "triangles": source.triangles,
        "quadrilaterals": source.quadrilaterals,
        "boundary_edges": source.boundary_edges,
        "field_columns": source.field_columns,
    }
    for item in specification.fields.mappings:
        for index, snapshot in enumerate(item.snapshots):
            paths[f"field_values/{item.name}/{index}"] = snapshot.values
    aggregate = hashlib.sha256()
    result: dict[str, str] = {}
    snapshots: dict[Path, bytes] = {}
    for name, path in sorted(paths.items()):
        if path not in snapshots:
            snapshots[path] = path.read_bytes()
        digest = hashlib.sha256(snapshots[path]).hexdigest()
        result[name] = f"sha256:{digest}"
        encoded = name.encode("utf-8")
        aggregate.update(len(encoded).to_bytes(4, "little"))
        aggregate.update(encoded)
        aggregate.update(bytes.fromhex(digest))
    return snapshots, result, f"sha256:{aggregate.hexdigest()}"


def _provenance(
    *,
    config_sha256: str,
    aggregate_source_hash: str,
    source_hashes: dict[str, str],
    specification: AdapterSpecification,
    mesh: _MeshResult,
    fields: _FieldResult,
) -> dict[str, object]:
    return {
        "producer": "chamber_particles_tools.csv_import",
        "producer_version": PRODUCER_VERSION,
        "source_sha256": aggregate_source_hash,
        "field_semantics_revision": FIELD_SEMANTICS_REVISION,
        "producer_metadata": {
            "provider": specification.provider,
            "adapter_revision": ADAPTER_REVISION,
            "configuration_sha256": config_sha256,
            "source_file_hashes": source_hashes,
            "domain_external_id": specification.domain.external_id,
            "layout": specification.domain.layout_name,
            "quadrilateral_order": specification.domain.quadrilateral_order,
            "excluded_boundary_ids": list(specification.domain.excluded_boundary_ids),
            "boundary_groups": [
                {
                    "name": group.name,
                    "external_ids": list(group.external_ids),
                    "material_id": group.material_id,
                }
                for group in specification.boundary_groups
            ],
            "source_triangle_count": mesh.source_triangle_count,
            "source_quadrilateral_count": mesh.source_quadrilateral_count,
            "p1_triangle_count": int(mesh.triangles.shape[0]),
            "split_diagonal_03_count": mesh.split_diagonal_03_count,
            "split_diagonal_12_count": mesh.split_diagonal_12_count,
            "minimum_triangle_quality": mesh.minimum_triangle_quality,
            "excluded_boundary_count": mesh.excluded_boundary_count,
            "group_facet_counts": mesh.group_counts,
            "coordinate_match_tolerance_m": specification.fields.coordinate_match_tolerance_m,
            "maximum_coordinate_match_distance_m": fields.maximum_match_distance_m,
            "coordinate_system": specification.domain.coordinate_system,
            "field_join_method": fields.join_method,
            "selected_field_lineage": fields.selected_field_lineage,
            "field_snapshots": fields.snapshot_receipts,
            "provider_field_row_count": fields.provider_row_count,
            "selected_domain_field_row_count": fields.selected_row_count,
            "provider_domain_scope": {
                "column": specification.fields.scope_column,
                "mode": specification.fields.scope_mode,
                "evidence": specification.fields.scope_evidence,
            },
            "axis_transformations": fields.axis_transformations,
        },
    }


def _report(
    specification: AdapterSpecification,
    mesh: _MeshResult,
    fields: _FieldResult,
    output: Path,
    output_hash: str,
    source_hash: str,
) -> dict[str, object]:
    return {
        "status": "complete",
        "scope": "selected-field conversion and canonical validation only",
        "adapter_revision": ADAPTER_REVISION,
        "source_sha256": source_hash,
        "output_path": str(output),
        "output_content_hash": output_hash,
        "domain_external_id": specification.domain.external_id,
        "layout": specification.domain.layout_name,
        "node_count": int(mesh.nodes_m.shape[0]),
        "source_triangle_count": mesh.source_triangle_count,
        "source_quadrilateral_count": mesh.source_quadrilateral_count,
        "p1_triangle_count": int(mesh.triangles.shape[0]),
        "split_diagonal_03_count": mesh.split_diagonal_03_count,
        "split_diagonal_12_count": mesh.split_diagonal_12_count,
        "minimum_triangle_quality": mesh.minimum_triangle_quality,
        "physical_boundary_facet_count": int(mesh.boundary.line2.shape[0]),
        "excluded_boundary_facet_count": mesh.excluded_boundary_count,
        "boundary_group_facet_counts": mesh.group_counts,
        "selected_field_row_count": fields.selected_row_count,
        "provider_field_row_count": fields.provider_row_count,
        "unselected_provider_row_count": fields.provider_row_count - fields.selected_row_count,
        "maximum_coordinate_match_distance_m": fields.maximum_match_distance_m,
        "field_join_method": fields.join_method,
        "axis_transformations": fields.axis_transformations,
        "selected_field_lineage": fields.selected_field_lineage,
        "field_snapshots": fields.snapshot_receipts,
        "fields": [field.name for field in fields.fields],
    }
