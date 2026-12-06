"""Selected topology, Q1-to-P1 transfer geometry, and physical boundary ownership."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from chamber_particles.case_format import BoundaryData

from .configuration import AdapterSpecification, BoundaryGroup
from .normalization import _csv_float, _csv_int, _csv_rows

type _BoundaryOwner = tuple[int, tuple[int, int]]
type _BoundaryRow = tuple[int, int, int, int, int, int]


@dataclass(frozen=True, slots=True)
class _BoundaryRecord:
    external_id: int
    first_node: int
    second_node: int
    boundary_id: int


@dataclass(frozen=True, slots=True)
class _MeshResult:
    nodes_m: np.ndarray
    node_external_id: np.ndarray
    triangles: np.ndarray
    triangle_domain_id: np.ndarray
    boundary: BoundaryData
    group_names: tuple[str, ...]
    source_triangle_count: int
    source_quadrilateral_count: int
    split_diagonal_03_count: int
    split_diagonal_12_count: int
    minimum_triangle_quality: float
    excluded_boundary_count: int
    group_counts: dict[str, int]


def _build_mesh(specification: AdapterSpecification, contents: dict[Path, bytes]) -> _MeshResult:
    vertices = _read_vertices(
        specification.source.vertices,
        contents[specification.source.vertices],
        specification.domain.coordinate_system,
    )
    source_triangles = _read_cells(
        specification.source.triangles,
        contents[specification.source.triangles],
        id_column="triangle_id",
        node_columns=("node1_id", "node2_id", "node3_id"),
        domain_id=specification.domain.external_id,
    )
    source_quads = _read_cells(
        specification.source.quadrilaterals,
        contents[specification.source.quadrilaterals],
        id_column="quadrilateral_id",
        node_columns=("node1_id", "node2_id", "node3_id", "node4_id"),
        domain_id=specification.domain.external_id,
    )
    if not source_triangles and not source_quads:
        raise ValueError(f"domain {specification.domain.external_id} has no volume cells")
    used_external_ids = sorted(
        {node for _cell_id, nodes in (*source_triangles, *source_quads) for node in nodes}
    )
    missing = set(used_external_ids).difference(vertices)
    if missing:
        raise ValueError(f"volume cells reference unknown vertices: {sorted(missing)[:8]}")
    external_to_local = {external: local for local, external in enumerate(used_external_ids)}
    nodes = np.asarray([vertices[node] for node in used_external_ids], dtype="<f8")
    triangles: list[tuple[int, int, int]] = []
    for _cell_id, external_nodes in source_triangles:
        local = (
            external_to_local[external_nodes[0]],
            external_to_local[external_nodes[1]],
            external_to_local[external_nodes[2]],
        )
        triangles.append(_counter_clockwise_triangle(local, nodes))
    split_03 = 0
    split_12 = 0
    for _cell_id, external_nodes in source_quads:
        local = tuple(external_to_local[node] for node in external_nodes)
        first, second, choice = _split_q1_quad(local, external_nodes, nodes)
        triangles.extend((first, second))
        if choice == "03":
            split_03 += 1
        else:
            split_12 += 1
    connectivity = np.ascontiguousarray(np.asarray(triangles, dtype="<i8"))
    minimum_quality = min(
        _triangle_quality((int(cell[0]), int(cell[1]), int(cell[2])), nodes)
        for cell in connectivity
    )
    boundary, names, excluded_count, group_counts = _build_boundary(
        specification,
        connectivity,
        nodes,
        used_external_ids,
        contents[specification.source.boundary_edges],
    )
    return _MeshResult(
        nodes_m=np.ascontiguousarray(nodes),
        node_external_id=np.asarray(used_external_ids, dtype="<i8"),
        triangles=connectivity,
        triangle_domain_id=np.full(
            connectivity.shape[0], specification.domain.external_id, dtype="<i4"
        ),
        boundary=boundary,
        group_names=names,
        source_triangle_count=len(source_triangles),
        source_quadrilateral_count=len(source_quads),
        split_diagonal_03_count=split_03,
        split_diagonal_12_count=split_12,
        minimum_triangle_quality=minimum_quality,
        excluded_boundary_count=excluded_count,
        group_counts=group_counts,
    )


def _read_vertices(
    path: Path, content: bytes, coordinate_system: str
) -> dict[int, tuple[float, float]]:
    coordinates = ("r_m", "z_m") if coordinate_system == "axisymmetric_rz" else ("x_m", "y_m")
    rows = _csv_rows(path, content, ("vertex_id", *coordinates))
    result: dict[int, tuple[float, float]] = {}
    for row_number, row in rows:
        identifier = _csv_int(row["vertex_id"], path, row_number, "vertex_id")
        coordinate = (
            _csv_float(row[coordinates[0]], path, row_number, coordinates[0]),
            _csv_float(row[coordinates[1]], path, row_number, coordinates[1]),
        )
        if identifier in result:
            raise ValueError(f"{path}: duplicate vertex_id {identifier}")
        if coordinate_system == "axisymmetric_rz" and coordinate[0] < 0.0:
            raise ValueError(f"{path}: radial coordinate must be nonnegative")
        result[identifier] = coordinate
    if not result:
        raise ValueError(f"{path}: no vertices")
    return result


def _read_cells(
    path: Path,
    content: bytes,
    *,
    id_column: str,
    node_columns: tuple[str, ...],
    domain_id: int,
) -> list[tuple[int, tuple[int, ...]]]:
    required = (id_column, *node_columns, "domain_id")
    selected: list[tuple[int, tuple[int, ...]]] = []
    seen: set[int] = set()
    for row_number, row in _csv_rows(path, content, required):
        cell_id = _csv_int(row[id_column], path, row_number, id_column)
        if cell_id in seen:
            raise ValueError(f"{path}: duplicate {id_column} {cell_id}")
        seen.add(cell_id)
        if _csv_int(row["domain_id"], path, row_number, "domain_id") == domain_id:
            nodes = tuple(_csv_int(row[name], path, row_number, name) for name in node_columns)
            if len(set(nodes)) != len(nodes):
                raise ValueError(f"{path}: cell {cell_id} repeats a node")
            selected.append((cell_id, nodes))
    selected.sort(key=lambda item: item[0])
    return selected


def _counter_clockwise_triangle(
    nodes: tuple[int, int, int], coordinates: np.ndarray
) -> tuple[int, int, int]:
    first, second, third = coordinates[np.asarray(nodes, dtype=np.int64)]
    area2 = _cross(second - first, third - first)
    if not math.isfinite(area2) or area2 == 0.0:
        raise ValueError("volume mesh contains a degenerate triangle")
    return nodes if area2 > 0.0 else (nodes[0], nodes[2], nodes[1])


def _split_q1_quad(
    local: tuple[int, ...], external: tuple[int, ...], coordinates: np.ndarray
) -> tuple[tuple[int, int, int], tuple[int, int, int], str]:
    if len(local) != 4:
        raise ValueError("quadrilateral must have four nodes")
    polygon = (local[0], local[1], local[3], local[2])
    points = coordinates[np.asarray(polygon, dtype=np.int64)]
    signs = [
        _cross(
            points[(index + 1) % 4] - points[index],
            points[(index + 2) % 4] - points[(index + 1) % 4],
        )
        for index in range(4)
    ]
    if not all(math.isfinite(value) and value > 0.0 for value in signs):
        raise ValueError("quadrilateral is not a nondegenerate convex Q1 cell")
    candidates = {
        "03": ((local[0], local[1], local[3]), (local[0], local[3], local[2])),
        "12": ((local[0], local[1], local[2]), (local[1], local[3], local[2])),
    }
    scores = {
        name: min(_triangle_quality(item, coordinates) for item in pair)
        for name, pair in candidates.items()
    }
    if scores["03"] == scores["12"]:
        diagonal_03 = tuple(sorted((external[0], external[3])))
        diagonal_12 = tuple(sorted((external[1], external[2])))
        choice = "03" if diagonal_03 < diagonal_12 else "12"
    else:
        choice = "03" if scores["03"] > scores["12"] else "12"
    first, second = candidates[choice]
    return (
        _counter_clockwise_triangle(first, coordinates),
        _counter_clockwise_triangle(second, coordinates),
        choice,
    )


def _triangle_quality(nodes: tuple[int, int, int], coordinates: np.ndarray) -> float:
    points = coordinates[np.asarray(nodes, dtype=np.int64)]
    area2 = abs(_cross(points[1] - points[0], points[2] - points[0]))
    denominator = sum(
        float(
            np.dot(points[(index + 1) % 3] - points[index], points[(index + 1) % 3] - points[index])
        )
        for index in range(3)
    )
    if (
        not math.isfinite(area2)
        or not math.isfinite(denominator)
        or area2 <= 0.0
        or denominator <= 0.0
    ):
        raise ValueError("quadrilateral split produced a degenerate triangle")
    return 2.0 * math.sqrt(3.0) * area2 / denominator


def _build_boundary(
    specification: AdapterSpecification,
    triangles: np.ndarray,
    coordinates: np.ndarray,
    external_nodes: list[int],
    boundary_content: bytes,
) -> tuple[BoundaryData, tuple[str, ...], int, dict[str, int]]:
    perimeter = _perimeter_edges(triangles)
    exported_by_edge = _exported_boundary_map(
        specification.source.boundary_edges, boundary_content, specification.provider
    )
    group_by_external = _boundary_group_map(specification.boundary_groups)
    rows, excluded_count, group_counts = _collect_boundary_rows(
        perimeter,
        exported_by_edge,
        group_by_external,
        set(specification.domain.excluded_boundary_ids),
        specification.boundary_groups,
        external_nodes,
        coordinates,
        specification.domain.coordinate_system,
    )
    boundary = _make_boundary_data(rows, specification.boundary_groups)
    names = tuple(group.name for group in specification.boundary_groups)
    return boundary, names, excluded_count, group_counts


def _perimeter_edges(triangles: np.ndarray) -> dict[tuple[int, int], _BoundaryOwner]:
    incidence: dict[tuple[int, int], list[_BoundaryOwner]] = {}
    for cell_index, triangle in enumerate(triangles):
        for local_edge in range(3):
            edge = (int(triangle[local_edge]), int(triangle[(local_edge + 1) % 3]))
            key = (min(edge), max(edge))
            incidence.setdefault(key, []).append((cell_index, edge))
    if any(len(owners) not in (1, 2) for owners in incidence.values()):
        raise ValueError("volume mesh is non-manifold")
    return {edge: owners[0] for edge, owners in incidence.items() if len(owners) == 1}


def _exported_boundary_map(
    path: Path, content: bytes, provider: str
) -> dict[tuple[int, int], _BoundaryRecord]:
    exported_by_edge: dict[tuple[int, int], _BoundaryRecord] = {}
    for record in _read_boundaries(path, content, provider):
        key = (
            min(record.first_node, record.second_node),
            max(record.first_node, record.second_node),
        )
        if key in exported_by_edge:
            raise ValueError(f"duplicate exported boundary edge {key}")
        exported_by_edge[key] = record
    return exported_by_edge


def _boundary_group_map(
    groups: tuple[BoundaryGroup, ...],
) -> dict[int, tuple[int, BoundaryGroup]]:
    group_by_external: dict[int, tuple[int, BoundaryGroup]] = {}
    for group_id, group in enumerate(groups):
        for external_id in group.external_ids:
            group_by_external[external_id] = (group_id, group)
    return group_by_external


def _collect_boundary_rows(
    perimeter: dict[tuple[int, int], _BoundaryOwner],
    exported_by_edge: dict[tuple[int, int], _BoundaryRecord],
    group_by_external: dict[int, tuple[int, BoundaryGroup]],
    excluded: set[int],
    groups: tuple[BoundaryGroup, ...],
    external_nodes: list[int],
    coordinates: np.ndarray,
    coordinate_system: str,
) -> tuple[list[_BoundaryRow], int, dict[str, int]]:
    rows: list[_BoundaryRow] = []
    group_counts = {group.name: 0 for group in groups}
    excluded_count = 0
    encountered_ids: set[int] = set()
    for local_edge, (owner_index, oriented_edge) in perimeter.items():
        external_edge = tuple(
            sorted((external_nodes[local_edge[0]], external_nodes[local_edge[1]]))
        )
        if external_edge not in exported_by_edge:
            raise ValueError(
                f"domain perimeter edge is absent from boundary export: {external_edge}"
            )
        record = exported_by_edge[external_edge]
        encountered_ids.add(record.boundary_id)
        is_axis = bool(
            coordinate_system == "axisymmetric_rz"
            and coordinates[local_edge[0], 0] == 0.0
            and coordinates[local_edge[1], 0] == 0.0
        )
        if record.boundary_id in excluded:
            if not is_axis:
                raise ValueError(
                    f"excluded boundary ID {record.boundary_id} contains a non-axis facet"
                )
            excluded_count += 1
            continue
        if is_axis:
            raise ValueError(
                f"axis facet {external_edge} must belong to an explicitly excluded boundary ID"
            )
        try:
            group_id, group = group_by_external[record.boundary_id]
        except KeyError as error:
            raise ValueError(
                f"boundary ID {record.boundary_id} is neither grouped nor explicitly excluded"
            ) from error
        rows.append(
            (
                owner_index,
                oriented_edge[0],
                oriented_edge[1],
                record.external_id,
                record.boundary_id,
                group_id,
            )
        )
        group_counts[group.name] += 1
    configured_ids = set(group_by_external).union(excluded)
    if encountered_ids != configured_ids:
        raise ValueError(
            "configured boundary IDs do not exactly match the selected domain perimeter: "
            f"unused={sorted(configured_ids - encountered_ids)}, "
            f"unconfigured={sorted(encountered_ids - configured_ids)}"
        )
    if not rows:
        raise ValueError("no physical boundary facets remain after exclusions")
    empty = [name for name, count in group_counts.items() if count == 0]
    if empty:
        raise ValueError(f"configured boundary groups have no domain perimeter facets: {empty}")
    rows.sort(key=lambda item: (item[3], item[0], item[1], item[2]))
    return rows, excluded_count, group_counts


def _make_boundary_data(
    rows: list[_BoundaryRow], groups: tuple[BoundaryGroup, ...]
) -> BoundaryData:
    owner = np.asarray([item[0] for item in rows], dtype="<i8")
    line = np.asarray([[item[1], item[2]] for item in rows], dtype="<i8")
    external_id = np.asarray([item[3] for item in rows], dtype="<i8")
    boundary_id = np.asarray([item[4] for item in rows], dtype="<i4")
    group_id = np.asarray([item[5] for item in rows], dtype="<i4")
    material_by_group = np.asarray([group.material_id for group in groups], dtype="<i4")
    return BoundaryData(
        line2=np.ascontiguousarray(line),
        boundary_id=np.ascontiguousarray(boundary_id),
        group_id=np.ascontiguousarray(group_id),
        material_id=np.ascontiguousarray(material_by_group[group_id], dtype="<i4"),
        owner_cell_type=np.ones(len(rows), dtype="<u1"),
        owner_cell_local_index=np.ascontiguousarray(owner),
        orientation=np.ones(len(rows), dtype="<i1"),
        external_id=np.ascontiguousarray(external_id),
    )


def _read_boundaries(path: Path, content: bytes, provider: str) -> list[_BoundaryRecord]:
    boundary_column = "comsol_boundary_id" if provider == "comsol" else "boundary_id"
    required = (
        "boundary_edge_id",
        "node1_id",
        "node2_id",
        boundary_column,
    )
    if provider == "comsol":
        required = (*required[:-1], "mphtxt_boundary_index", boundary_column)
    records: list[_BoundaryRecord] = []
    seen_ids: set[int] = set()
    for row_number, row in _csv_rows(path, content, required):
        external_id = _csv_int(row["boundary_edge_id"], path, row_number, "boundary_edge_id")
        if external_id in seen_ids:
            raise ValueError(f"{path}: duplicate boundary_edge_id {external_id}")
        seen_ids.add(external_id)
        records.append(
            _BoundaryRecord(
                external_id,
                _csv_int(row["node1_id"], path, row_number, "node1_id"),
                _csv_int(row["node2_id"], path, row_number, "node2_id"),
                _csv_int(row[boundary_column], path, row_number, boundary_column, dtype="<i4"),
            )
        )
    return records


def _cross(first: np.ndarray, second: np.ndarray) -> float:
    return float(first[0] * second[1] - first[1] * second[0])
