"""Fixed-topology static or time-series fields joined to selected mesh identities."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from chamber_particles.case_format import FieldData

from .configuration import AdapterSpecification, FieldMapping, FieldSnapshot, FieldSpecification
from .geometry import _MeshResult
from .normalization import _csv_rows, _field_csv_rows, _field_float, _field_identifier


@dataclass(frozen=True, slots=True)
class _FieldResult:
    fields: tuple[FieldData, ...]
    selected_row_count: int
    maximum_match_distance_m: float
    join_method: str
    axis_transformations: list[dict[str, object]]
    selected_field_lineage: list[dict[str, object]]
    provider_row_count: int
    snapshot_receipts: list[dict[str, object]]


@dataclass(frozen=True, slots=True)
class _SnapshotResult:
    values: dict[str, np.ndarray]
    axis_transformations: list[dict[str, object]]
    selected_row_count: int
    maximum_match_distance_m: float
    provider_row_count: int


@dataclass(frozen=True, slots=True)
class _ProviderFieldTable:
    values: np.ndarray
    column_index: dict[str, int]
    node_external_id: np.ndarray | None
    provider_row_count: int


def _read_fields(
    specification: AdapterSpecification,
    mesh: _MeshResult,
    contents: dict[Path, bytes],
) -> _FieldResult:
    names, units, expressions = _read_column_dictionary(
        specification.source.field_columns,
        contents[specification.source.field_columns],
        specification.provider,
    )
    groups: dict[tuple[FieldSnapshot, ...], list[FieldMapping]] = {}
    for item in specification.fields.mappings:
        groups.setdefault(item.snapshots, []).append(item)
    converted: dict[str, FieldData] = {}
    transforms: list[dict[str, object]] = []
    receipts: list[dict[str, object]] = []
    rows_by_path: dict[Path, tuple[int, int]] = {}
    maximum_distance = 0.0
    for snapshots, mappings in groups.items():
        selected = replace(specification.fields, mappings=tuple(mappings))
        index = _field_column_indices(names, units, selected)
        samples: dict[str, list[np.ndarray]] = {item.name: [] for item in mappings}
        for snapshot in snapshots:
            sampled = _read_snapshot(
                specification, selected, mesh, snapshot, contents[snapshot.values], index
            )
            maximum_distance = max(maximum_distance, sampled.maximum_match_distance_m)
            rows_by_path[snapshot.values] = (sampled.selected_row_count, sampled.provider_row_count)
            transforms.extend(sampled.axis_transformations)
            for item in mappings:
                samples[item.name].append(sampled.values[item.name])
                receipts.append(
                    {
                        "field": item.name,
                        "time_s": snapshot.time_s,
                        "source_sha256": "sha256:"
                        + hashlib.sha256(contents[snapshot.values]).hexdigest(),
                        "selected_row_count": sampled.selected_row_count,
                        "provider_row_count": sampled.provider_row_count,
                        "maximum_coordinate_match_distance_m": sampled.maximum_match_distance_m,
                    }
                )
        for item in mappings:
            converted[item.name] = _canonical_field(
                item, samples[item.name], specification.domain.layout_name
            )
    return _FieldResult(
        tuple(converted[item.name] for item in specification.fields.mappings),
        sum(counts[0] for counts in rows_by_path.values()),
        maximum_distance,
        "scoped_node_id"
        if specification.fields.node_id_column is not None
        else "coordinate_bijection",
        transforms,
        [_field_lineage(item, expressions) for item in specification.fields.mappings],
        sum(counts[1] for counts in rows_by_path.values()),
        receipts,
    )


def _canonical_field(item: FieldMapping, samples: list[np.ndarray], layout: str) -> FieldData:
    if item.snapshots[0].time_s is None:
        time_s = None
        values = samples[0]
    else:
        time_s = np.asarray([snapshot.time_s for snapshot in item.snapshots], dtype="<f8")
        values = np.stack(samples)
    return FieldData(
        item.name,
        layout,
        "node",
        item.components,
        item.stored_basis,
        values,
        item.unit,
        time_s=time_s,
    )


def _read_snapshot(
    specification: AdapterSpecification,
    fields: FieldSpecification,
    mesh: _MeshResult,
    snapshot: FieldSnapshot,
    content: bytes,
    index: dict[str, int],
) -> _SnapshotResult:
    field_name = ", ".join(item.name for item in fields.mappings)
    try:
        try:
            text = content.decode("utf-8-sig")
        except UnicodeDecodeError as error:
            raise ValueError("field table is not valid UTF-8") from error
        table = _read_provider_field_table(
            text, fields, index, specification.domain.external_id, label="values"
        )
        column_index = table.column_index
        coordinates = table.values[:, [column_index[name] for name in fields.coordinate_columns]]
        matched, distance = _match_field_rows(
            mesh, table.node_external_id, coordinates, fields.coordinate_match_tolerance_m
        )
        ordered = table.values[matched]
        values: dict[str, np.ndarray] = {}
        transformations: list[dict[str, object]] = []
        for item in fields.mappings:
            field_name = item.name
            _validate_selected_rows(ordered, replace(fields, mappings=(item,)), column_index)
            mapped = _convert_snapshot(item, ordered, column_index)
            receipt = _apply_axis_transform(
                item, mapped, mesh, specification.domain.coordinate_system
            )
            if receipt is not None:
                receipt["time_s"] = snapshot.time_s
                transformations.append(receipt)
            values[item.name] = mapped
    except ValueError as error:
        raise ValueError(
            f"field {field_name}, snapshot {snapshot.values}, time_s={snapshot.time_s}: {error}"
        ) from error
    return _SnapshotResult(
        values, transformations, ordered.shape[0], distance, table.provider_row_count
    )


def _convert_snapshot(item: FieldMapping, ordered: np.ndarray, index: dict[str, int]) -> np.ndarray:
    raw = ordered[:, [index[name] for name in item.columns]]
    with np.errstate(over="ignore", invalid="ignore"):
        mapped = np.ascontiguousarray(raw * item.scale + item.offset, dtype="<f8")
    if not bool(np.isfinite(mapped).all()):
        raise ValueError("conversion produced nonfinite values")
    return mapped


def _validate_selected_rows(
    ordered: np.ndarray, fields: FieldSpecification, index: dict[str, int]
) -> None:
    selected_columns = [index[name] for item in fields.mappings for name in item.columns]
    if not bool(np.isfinite(ordered[:, selected_columns]).all()):
        raise ValueError("selected domain nodes have missing or partially missing primitives")
    if bool((ordered[:, index[fields.inside_column]] != 1.0).any()):
        raise ValueError("selected domain nodes must be inside the exported model domain")


def _field_lineage(item: FieldMapping, expressions: dict[str, str]) -> dict[str, object]:
    return {
        "name": item.name,
        "columns": list(item.columns),
        "components": list(item.components),
        "stored_basis": item.stored_basis,
        "association": "node",
        "unit": item.unit,
        "input_unit": item.input_unit,
        "expressions": [expressions[column] for column in item.columns],
        "conversion": {
            "formula": "canonical = scale * input + offset",
            "scale": item.scale,
            "offset": item.offset,
        },
        "producer_record": item.producer_record,
        "time_representation": "static" if item.snapshots[0].time_s is None else "linear_snapshots",
        "snapshot_times_s": [snapshot.time_s for snapshot in item.snapshots],
    }


def _match_field_rows(
    mesh: _MeshResult,
    provider: np.ndarray | None,
    coordinates: np.ndarray,
    tolerance_m: float,
) -> tuple[np.ndarray, float]:
    if provider is None:
        return _match_coordinates(mesh.nodes_m, coordinates, tolerance_m)
    order = np.argsort(provider)
    sorted_ids = provider[order]
    if np.unique(sorted_ids).size != sorted_ids.size:
        raise ValueError("field node IDs must be unique for a bijection")
    locations = np.searchsorted(sorted_ids, mesh.node_external_id)
    if bool((locations >= sorted_ids.size).any()):
        raise ValueError("field node IDs cannot form a bijection to selected mesh vertex IDs")
    matched = order[locations]
    if not np.array_equal(provider[matched], mesh.node_external_id):
        raise ValueError("field node IDs cannot form a bijection to selected mesh vertex IDs")
    distance = np.linalg.norm(coordinates[matched] - mesh.nodes_m, axis=1)
    maximum = float(np.max(distance, initial=0.0))
    if maximum > tolerance_m:
        raise ValueError("field node ID coordinates disagree with the mesh")
    return matched, maximum


def _apply_axis_transform(
    item: FieldMapping,
    mapped: np.ndarray,
    mesh: _MeshResult,
    coordinate_system: str,
) -> dict[str, object] | None:
    if item.axis_zero_component is None:
        return None
    if coordinate_system != "axisymmetric_rz":
        raise ValueError("axis transformation requires RZ geometry")
    component = item.components.index(item.axis_zero_component)
    axis = mesh.nodes_m[:, 0] == 0.0
    original = mapped[axis, component].copy()
    maximum = float(np.max(np.abs(original), initial=0.0))
    if maximum > item.axis_correction_limit:
        raise ValueError("axis correction exceeds the explicit limit")
    changed_nodes = np.flatnonzero(axis)[original != 0.0]
    affected_cells = np.flatnonzero(np.isin(mesh.triangles, changed_nodes).any(axis=1))
    mapped[axis, component] = 0.0
    return {
        "field": item.name,
        "component": item.axis_zero_component,
        "unit": item.unit,
        "reason": item.axis_reason,
        "limit": item.axis_correction_limit,
        "maximum_abs_correction": maximum,
        "axis_node_external_ids": mesh.node_external_id[axis].tolist(),
        "raw_axis_values": original.tolist(),
        "changed_node_count": int(changed_nodes.size),
        "affected_p1_cell_indices": affected_cells.tolist(),
        "squared_nodal_correction_sum": float(np.dot(original, original)),
        "off_axis_effect": "P1 interpolation changes inside every listed incident cell",
    }


def _read_provider_field_table(
    text: str,
    fields: FieldSpecification,
    index: dict[str, int],
    domain_id: int,
    *,
    label: str,
) -> _ProviderFieldTable:
    rows = _field_csv_rows(text, expected_columns=len(index), label=label)
    identity = {fields.node_id_column}
    if fields.scope_mode == "equals_domain_id":
        identity.add(fields.scope_column)
    physical = {fields.inside_column, *fields.coordinate_columns}
    physical.update(name for item in fields.mappings for name in item.columns)
    if fields.scope_mode == "finite" and fields.scope_column is not None:
        physical.add(fields.scope_column)
    names = [name for name in index if name not in identity or name in physical]
    column_index = dict(zip(names, range(len(names)), strict=True))
    values = np.asarray(
        [
            [_field_float(row[index[name]], f"{label}:{line}: {name}") for name in names]
            for line, row in rows
        ],
        dtype=np.float64,
    )
    selected = np.isfinite(values[:, [column_index[n] for n in fields.coordinate_columns]]).all(
        axis=1
    )
    selected &= _field_scope_mask(rows, values, fields, index, column_index, domain_id, label)
    node_ids = _selected_node_ids(rows, selected, fields.node_id_column, index, label)
    return _ProviderFieldTable(
        np.ascontiguousarray(values[selected]), column_index, node_ids, len(rows)
    )


def _field_scope_mask(
    rows: list[tuple[int, list[str]]],
    values: np.ndarray,
    fields: FieldSpecification,
    index: dict[str, int],
    column_index: dict[str, int],
    domain_id: int,
    label: str,
) -> np.ndarray:
    name = fields.scope_column
    if name is None:
        return np.ones(len(rows), dtype=np.bool_)
    if fields.scope_mode == "finite":
        return np.isfinite(values[:, column_index[name]])
    return np.asarray(
        [
            _field_identifier(row[index[name]], f"{label}:{line}: {name}") == domain_id
            for line, row in rows
        ],
        dtype=np.bool_,
    )


def _selected_node_ids(
    rows: list[tuple[int, list[str]]],
    selected: np.ndarray,
    name: str | None,
    index: dict[str, int],
    label: str,
) -> np.ndarray | None:
    if name is None:
        return None
    identifiers: list[int] = []
    for keep, (line, row) in zip(selected, rows, strict=True):
        if keep:
            value = _field_identifier(row[index[name]], f"{label}:{line}: field node ID {name}")
            if value is None:
                raise ValueError(f"{label}:{line}: selected field node IDs must be finite integers")
            identifiers.append(value)
    return np.asarray(identifiers, dtype=np.int64)


def _field_column_indices(
    names: list[str], units: dict[str, str], fields: FieldSpecification
) -> dict[str, int]:
    required_units = list(zip(fields.coordinate_columns, ("m", "m"), strict=True))
    required_units.append((fields.inside_column, "1"))
    if fields.node_id_column is not None:
        required_units.append((fields.node_id_column, "1"))
    if fields.scope_column is not None:
        scope_unit = (
            "1" if fields.scope_mode == "equals_domain_id" else units.get(fields.scope_column, "")
        )
        required_units.append((fields.scope_column, scope_unit))
    required_units.extend(
        (column, item.input_unit) for item in fields.mappings for column in item.columns
    )
    index = dict(zip(names, range(len(names)), strict=True))
    missing = set(dict(required_units)).difference(index)
    if missing:
        raise ValueError(f"field column dictionary is missing columns: {sorted(missing)}")
    wrong_units = {
        name: (units[name], expected)
        for name, expected in required_units
        if units[name] != expected
    }
    if wrong_units:
        raise ValueError(f"field column units disagree with selected input units: {wrong_units}")
    return index


def _read_column_dictionary(
    path: Path, content: bytes, provider: str
) -> tuple[list[str], dict[str, str], dict[str, str]]:
    names: list[str] = []
    units: dict[str, str] = {}
    expressions: dict[str, str] = {}
    expression_column = "COMSOL_expression" if provider == "comsol" else "expression"
    for row_number, row in _csv_rows(path, content, ("column", expression_column, "unit")):
        name = row["column"]
        if not name or name in units:
            raise ValueError(f"{path}:{row_number}: duplicate or empty column name")
        names.append(name)
        units[name] = row["unit"]
        expressions[name] = row[expression_column]
    if not names:
        raise ValueError(f"{path}: empty field column dictionary")
    return names, units, expressions


def _match_coordinates(
    canonical: np.ndarray, provider: np.ndarray, tolerance_m: float
) -> tuple[np.ndarray, float]:
    if np.unique(provider, axis=0).shape[0] != provider.shape[0]:
        raise ValueError("selected provider coordinates are not unique")
    match = np.empty(canonical.shape[0], dtype=np.int64)
    distance2 = np.empty(canonical.shape[0], dtype=np.float64)
    tolerance2 = tolerance_m * tolerance_m
    for start in range(0, canonical.shape[0], 256):
        end = min(start + 256, canonical.shape[0])
        delta = canonical[start:end, None, :] - provider[None, :, :]
        squared = np.sum(delta * delta, axis=2)
        within = np.count_nonzero(squared <= tolerance2, axis=1)
        if bool((within != 1).any()):
            raise ValueError(
                "each canonical node must have exactly one provider coordinate within tolerance"
            )
        local_match = np.argmin(squared, axis=1)
        match[start:end] = local_match
        distance2[start:end] = squared[np.arange(end - start), local_match]
    maximum = float(np.sqrt(np.max(distance2, initial=0.0)))
    if maximum > tolerance_m:
        raise ValueError(f"provider coordinates exceed match tolerance: {maximum} > {tolerance_m}")
    if np.unique(match).size != match.size:
        raise ValueError("provider-to-canonical coordinate match is not bijective")
    return match, maximum
