"""Strict selected-mesh and per-field snapshot input specification."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Final, cast

from chamber_particles.yaml_input import parse_document

from .normalization import _integer, _nonnegative_number, _number, _positive_number

ADAPTER_FORMAT_VERSION: Final = 5
_EXPECTED_SOURCE_KEYS: Final = {
    "vertices_path",
    "triangles_path",
    "quadrilaterals_path",
    "boundary_edges_path",
    "field_columns_path",
}


@dataclass(frozen=True, slots=True)
class SourceFiles:
    vertices: Path
    triangles: Path
    quadrilaterals: Path
    boundary_edges: Path
    field_columns: Path


@dataclass(frozen=True, slots=True)
class BoundaryGroup:
    name: str
    external_ids: tuple[int, ...]
    material_id: int


@dataclass(frozen=True, slots=True)
class DomainSpecification:
    coordinate_system: str
    external_id: int
    layout_name: str
    quadrilateral_order: str
    excluded_boundary_ids: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class FieldSnapshot:
    time_s: float | None
    values: Path


@dataclass(frozen=True, slots=True)
class FieldMapping:
    name: str
    columns: tuple[str, ...]
    components: tuple[str, ...]
    stored_basis: str
    unit: str
    input_unit: str
    scale: float
    offset: float
    producer_record: dict[str, object]
    axis_zero_component: str | None
    axis_correction_limit: float
    axis_reason: str | None
    snapshots: tuple[FieldSnapshot, ...]


@dataclass(frozen=True, slots=True)
class FieldSpecification:
    coordinate_columns: tuple[str, str]
    inside_column: str
    node_id_column: str | None
    coordinate_match_tolerance_m: float
    mappings: tuple[FieldMapping, ...]
    scope_column: str | None
    scope_mode: str | None
    scope_evidence: str | None


@dataclass(frozen=True, slots=True)
class AdapterSpecification:
    provider: str
    source: SourceFiles
    domain: DomainSpecification
    boundary_groups: tuple[BoundaryGroup, ...]
    fields: FieldSpecification


def parse_configuration(raw: bytes, *, base_directory: Path) -> AdapterSpecification:
    """Parse the strict provider-specific adapter configuration."""

    try:
        document = parse_document(raw)
    except ValueError as error:
        raise ValueError(f"invalid adapter configuration: {error}") from error
    root = _mapping(document, "configuration")
    _exact_keys(
        root,
        {"format_version", "provider", "source", "domain", "boundary_groups", "fields"},
        "configuration",
    )
    if _integer(root["format_version"], "format_version") != ADAPTER_FORMAT_VERSION:
        raise ValueError(f"format_version must be {ADAPTER_FORMAT_VERSION}")
    provider = _text(root["provider"], "provider")
    if provider not in ("csv", "comsol"):
        raise ValueError("provider must be csv or comsol")
    source = _parse_source(_mapping(root["source"], "source"), base_directory)
    domain = _parse_domain(_mapping(root["domain"], "domain"))
    groups = _parse_boundary_groups(root["boundary_groups"], domain.excluded_boundary_ids)
    fields = _parse_fields(_mapping(root["fields"], "fields"), provider, base_directory)
    _validate_selected_meanings(domain, fields)
    return AdapterSpecification(provider, source, domain, groups, fields)


def _validate_selected_meanings(domain: DomainSpecification, fields: FieldSpecification) -> None:
    for item in fields.mappings:
        if item.producer_record["domain_ids"] != [domain.external_id]:
            raise ValueError(
                f"field {item.name} producer domain_ids must match the selected domain"
            )
        if item.stored_basis not in ("scalar", domain.coordinate_system):
            raise ValueError(f"field {item.name} stored_basis does not match the coordinates")
        if item.axis_zero_component is not None and domain.coordinate_system != "axisymmetric_rz":
            raise ValueError("axis transforms require axisymmetric_rz")


def _parse_source(value: dict[str, object], base_directory: Path) -> SourceFiles:
    _exact_keys(value, _EXPECTED_SOURCE_KEYS, "source")

    def resolve(key: str) -> Path:
        path = Path(_text(value[key], f"source.{key}"))
        return (path if path.is_absolute() else base_directory / path).resolve()

    return SourceFiles(
        vertices=resolve("vertices_path"),
        triangles=resolve("triangles_path"),
        quadrilaterals=resolve("quadrilaterals_path"),
        boundary_edges=resolve("boundary_edges_path"),
        field_columns=resolve("field_columns_path"),
    )


def _parse_domain(value: dict[str, object]) -> DomainSpecification:
    _exact_keys(
        value,
        {
            "coordinate_system",
            "external_id",
            "layout_name",
            "quadrilateral_order",
            "excluded_boundary_ids",
        },
        "domain",
    )
    order = _text(value["quadrilateral_order"], "domain.quadrilateral_order")
    if order != "q1_reference":
        raise ValueError("domain.quadrilateral_order must be q1_reference")
    coordinates = _text(value["coordinate_system"], "domain.coordinate_system")
    if coordinates not in ("cartesian_xy", "axisymmetric_rz"):
        raise ValueError("domain.coordinate_system must be cartesian_xy or axisymmetric_rz")
    excluded = _integer_tuple(
        value["excluded_boundary_ids"], "domain.excluded_boundary_ids", dtype="<i4"
    )
    if coordinates == "cartesian_xy" and excluded:
        raise ValueError("Cartesian XY cannot exclude axis boundaries")
    return DomainSpecification(
        coordinate_system=coordinates,
        external_id=_integer(value["external_id"], "domain.external_id", dtype="<i4"),
        layout_name=_name(value["layout_name"], "domain.layout_name"),
        quadrilateral_order=order,
        excluded_boundary_ids=excluded,
    )


def _parse_boundary_groups(
    value: object, excluded_boundary_ids: tuple[int, ...]
) -> tuple[BoundaryGroup, ...]:
    if not isinstance(value, list) or not value:
        raise ValueError("boundary_groups must be a nonempty list")
    groups: list[BoundaryGroup] = []
    names: set[str] = set()
    assigned: set[int] = set(excluded_boundary_ids)
    for index, raw in enumerate(value):
        label = f"boundary_groups[{index}]"
        item = _mapping(raw, label)
        _exact_keys(item, {"name", "external_ids", "material_id"}, label)
        name = _name(item["name"], f"{label}.name")
        ids = _integer_tuple(item["external_ids"], f"{label}.external_ids", dtype="<i4")
        if not ids:
            raise ValueError(f"{label}.external_ids must not be empty")
        overlap = assigned.intersection(ids)
        if name in names or overlap:
            raise ValueError(
                f"duplicate boundary group name or external ID: {name}, {sorted(overlap)}"
            )
        names.add(name)
        assigned.update(ids)
        groups.append(
            BoundaryGroup(
                name, ids, _integer(item["material_id"], f"{label}.material_id", dtype="<i4")
            )
        )
    return tuple(groups)


def _parse_fields(
    value: dict[str, object], provider: str, base_directory: Path
) -> FieldSpecification:
    _exact_keys(
        value,
        {
            "coordinate_columns",
            "inside_column",
            "node_id_column",
            "domain_scope",
            "coordinate_match_tolerance_m",
            "mappings",
        },
        "fields",
    )
    raw_mappings = value["mappings"]
    if not isinstance(raw_mappings, list) or not raw_mappings:
        raise ValueError("fields.mappings must be a nonempty list")
    mappings = tuple(
        _parse_field_mapping(
            _mapping(raw, f"fields.mappings[{index}]"), index, provider, base_directory
        )
        for index, raw in enumerate(raw_mappings)
    )
    if len({item.name for item in mappings}) != len(mappings):
        raise ValueError("fields.mappings must have unique canonical names")
    node_column = value["node_id_column"]
    scope_column, scope_mode, scope_evidence = _parse_domain_scope(value["domain_scope"])
    return FieldSpecification(
        _name_pair(value["coordinate_columns"], "fields.coordinate_columns"),
        _name(value["inside_column"], "fields.inside_column"),
        None if node_column is None else _name(node_column, "fields.node_id_column"),
        _positive_number(
            value["coordinate_match_tolerance_m"], "fields.coordinate_match_tolerance_m"
        ),
        mappings,
        scope_column,
        scope_mode,
        scope_evidence,
    )


def _parse_domain_scope(value: object) -> tuple[str | None, str | None, str | None]:
    if value is None:
        return None, None, None
    item = _mapping(value, "fields.domain_scope")
    _exact_keys(item, {"column", "mode", "evidence"}, "fields.domain_scope")
    mode = _text(item["mode"], "fields.domain_scope.mode")
    if mode not in ("finite", "equals_domain_id"):
        raise ValueError("domain_scope.mode must be finite or equals_domain_id")
    return (
        _name(item["column"], "fields.domain_scope.column"),
        mode,
        _text(item["evidence"], "fields.domain_scope.evidence"),
    )


def _parse_field_mapping(
    value: dict[str, object], index: int, provider: str, base_directory: Path
) -> FieldMapping:
    label = f"fields.mappings[{index}]"
    _exact_keys(
        value,
        {
            "name",
            "columns",
            "components",
            "stored_basis",
            "association",
            "unit",
            "input_unit",
            "scale",
            "offset",
            "producer_record",
            "axis_transform",
            "snapshots",
        },
        label,
    )
    if value["association"] != "node":
        raise ValueError(f"{label}: only node association is supported")
    columns = _names(value["columns"], f"{label}.columns")
    components = _names(value["components"], f"{label}.components")
    if len(columns) != len(components):
        raise ValueError(f"{label}: columns/components lengths differ")
    producer = _parse_producer_record(_mapping(value["producer_record"], label), label, provider)
    snapshots = _parse_snapshots(value["snapshots"], label, base_directory)
    representation = cast(dict[str, object], producer["time"])["representation"]
    expected = "static" if snapshots[0].time_s is None else "linear_snapshots"
    if representation != expected:
        raise ValueError(f"{label}: producer time representation must be {expected}")
    component, limit, reason = _parse_axis_transform(value["axis_transform"], components, label)
    return FieldMapping(
        _name(value["name"], f"{label}.name"),
        columns,
        components,
        _text(value["stored_basis"], f"{label}.stored_basis"),
        _text(value["unit"], f"{label}.unit"),
        _text(value["input_unit"], f"{label}.input_unit"),
        _positive_number(value["scale"], f"{label}.scale"),
        _number(value["offset"], f"{label}.offset"),
        producer,
        component,
        limit,
        reason,
        snapshots,
    )


def _parse_snapshots(value: object, label: str, base_directory: Path) -> tuple[FieldSnapshot, ...]:
    if not isinstance(value, list) or not value:
        raise ValueError(f"{label}.snapshots must be a nonempty list")
    result: list[FieldSnapshot] = []
    for index, raw in enumerate(value):
        scope = f"{label}.snapshots[{index}]"
        item = _mapping(raw, scope)
        _exact_keys(item, {"time_s", "values_path"}, scope)
        time_s = None if item["time_s"] is None else _number(item["time_s"], f"{scope}.time_s")
        path = Path(_text(item["values_path"], f"{scope}.values_path"))
        result.append(
            FieldSnapshot(time_s, (path if path.is_absolute() else base_directory / path).resolve())
        )
    if len(result) == 1:
        if result[0].time_s is not None:
            raise ValueError(f"{label}: static data require one snapshot with time_s: null")
    else:
        previous: float | None = None
        for item in result:
            if item.time_s is None or (previous is not None and item.time_s <= previous):
                raise ValueError(f"{label}: snapshot times must be finite and strictly increasing")
            previous = item.time_s
    return tuple(result)


def _parse_producer_record(
    value: dict[str, object], label: str, provider: str
) -> dict[str, object]:
    required = {
        "producer",
        "time",
        "domain_ids",
        "side",
        "recovery",
        "continuity",
        "authority",
        "topology",
        "support",
        "evidence",
    }
    if provider == "comsol":
        required.update({"dataset", "solution", "member"})
    missing = required.difference(value)
    if missing:
        raise ValueError(f"{label}.producer_record missing keys: {sorted(missing)}")
    if value["topology"] != "fixed" or value["support"] != "full_selected_domain":
        raise ValueError(
            f"{label}: only fixed topology and full selected-domain support are supported"
        )
    time = _mapping(value["time"], f"{label}.producer_record.time")
    if time.get("representation") not in ("static", "linear_snapshots"):
        raise ValueError(f"{label}: time representation must be static or linear_snapshots")
    _text(time.get("selection"), f"{label}.producer_record.time.selection")
    if provider == "comsol":
        member = _mapping(value["member"], f"{label}.producer_record.member")
        if not member:
            raise ValueError(
                f"{label}.producer_record.member must state a selection or its absence"
            )
    if value["continuity"] != "continuous" or value["side"] != "domain":
        raise ValueError(f"{label}: one-sided/discontinuous fields are not supported")
    _integer_tuple(value["domain_ids"], f"{label}.producer_record.domain_ids")
    for key in ("producer", "recovery", "authority", "evidence"):
        _text(value[key], f"{label}.producer_record.{key}")
    if provider == "comsol":
        for key in ("dataset", "solution"):
            _text(value[key], f"{label}.producer_record.{key}")
    try:
        json.dumps(value, allow_nan=False)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{label}.producer_record must be finite JSON data") from error
    return value


def _parse_axis_transform(
    value: object, components: tuple[str, ...], label: str
) -> tuple[str | None, float, str | None]:
    if value is None:
        return None, 0.0, None
    item = _mapping(value, f"{label}.axis_transform")
    _exact_keys(item, {"component", "max_abs_correction", "reason"}, f"{label}.axis_transform")
    component = _name(item["component"], f"{label}.axis_transform.component")
    if component not in components:
        raise ValueError(f"{label}: axis transform component is absent")
    return (
        component,
        _nonnegative_number(item["max_abs_correction"], f"{label}.max_abs_correction"),
        _text(item["reason"], f"{label}.axis_transform.reason"),
    )


def _mapping(value: object, label: str) -> dict[str, object]:
    if not isinstance(value, dict) or not all(isinstance(key, str) for key in value):
        raise ValueError(f"{label} must be a mapping with string keys")
    return cast(dict[str, object], value)


def _exact_keys(value: dict[str, object], expected: set[str], label: str) -> None:
    actual = set(value)
    if actual != expected:
        raise ValueError(
            f"{label} keys differ; missing={sorted(expected - actual)}, unknown={sorted(actual - expected)}"
        )


def _text(value: object, label: str) -> str:
    if not isinstance(value, str) or not value or "\x00" in value:
        raise ValueError(f"{label} must be a nonempty string without NUL")
    return value


def _name(value: object, label: str) -> str:
    text = _text(value, label)
    if not text[0].isalpha() or not all(
        character.isalnum() or character == "_" for character in text
    ):
        raise ValueError(f"{label} must be an identifier-like name")
    return text


def _integer_tuple(value: object, label: str, *, dtype: str = "<i8") -> tuple[int, ...]:
    if not isinstance(value, list):
        raise ValueError(f"{label} must be a list")
    result = tuple(_integer(item, f"{label}[]", dtype=dtype) for item in value)
    if len(set(result)) != len(result):
        raise ValueError(f"{label} must not contain duplicates")
    return result


def _name_pair(value: object, label: str) -> tuple[str, str]:
    if not isinstance(value, list) or len(value) != 2:
        raise ValueError(f"{label} must contain exactly two names")
    return _name(value[0], f"{label}[0]"), _name(value[1], f"{label}[1]")


def _names(value: object, label: str) -> tuple[str, ...]:
    if not isinstance(value, list) or not value:
        raise ValueError(f"{label} must be a nonempty list")
    result = tuple(_name(item, f"{label}[]") for item in value)
    if len(set(result)) != len(result):
        raise ValueError(f"{label} must contain unique names")
    return result
