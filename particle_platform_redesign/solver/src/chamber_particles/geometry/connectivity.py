"""Volume incidence, physical-boundary coverage and robust planar topology audits."""

from __future__ import annotations

from fractions import Fraction

import numpy as np

from ..case_format import CoordinateSystem, GeometryData
from .aabb_index import (
    _BvhArrays,
    _candidate_facet_pairs,
)
from .domain import (
    FloatArray,
    GeometryPreparationError,
    Int64Array,
)


def _volume_edge_incidence(
    geometry: GeometryData,
) -> dict[tuple[int, int], list[tuple[int, int]]]:
    incidence: dict[tuple[int, int], list[tuple[int, int]]] = {}
    for cells in (geometry.tri3, geometry.quad4):
        if cells is None:
            continue
        for cell in cells:
            for index, first_value in enumerate(cell):
                first = int(first_value)
                second = int(cell[(index + 1) % cell.size])
                key = (min(first, second), max(first, second))
                incidence.setdefault(key, []).append((first, second))
    return incidence


def _audit_volume_edges(incidence: dict[tuple[int, int], list[tuple[int, int]]]) -> None:
    for key, directed_edges in incidence.items():
        if len(directed_edges) > 2:
            raise GeometryPreparationError(f"non-manifold volume edge {key}")
        if len(directed_edges) == 2 and directed_edges[0] == directed_edges[1]:
            raise GeometryPreparationError(f"same-direction incidence on volume edge {key}")


def _audit_boundary_inventory(
    geometry: GeometryData,
    coordinate_system: CoordinateSystem,
    incidence: dict[tuple[int, int], list[tuple[int, int]]],
) -> None:
    physical_edges: set[tuple[int, int]] = set()
    for line in geometry.boundary.line2:
        first = int(line[0])
        second = int(line[1])
        key = (min(first, second), max(first, second))
        if key in physical_edges:
            raise GeometryPreparationError(f"duplicate boundary edge {key}")
        physical_edges.add(key)
        if _is_rz_axis_seam(geometry.nodes_m, key, coordinate_system):
            raise GeometryPreparationError(f"RZ axis seam cannot be a material boundary: {key}")
        edge_cells = incidence.get(key)
        if edge_cells is None:
            raise GeometryPreparationError(f"boundary edge {key} is not a volume-cell edge")
        if len(edge_cells) != 1:
            raise GeometryPreparationError(f"internal volume edge cannot be a boundary: {key}")

    if not physical_edges:
        return
    for key, edge_cells in incidence.items():
        if len(edge_cells) != 1:
            continue
        if _is_rz_axis_seam(geometry.nodes_m, key, coordinate_system):
            continue
        if key not in physical_edges:
            raise GeometryPreparationError(f"exterior volume edge is missing a boundary: {key}")


def _is_rz_axis_seam(
    nodes_m: FloatArray,
    edge: tuple[int, int],
    coordinate_system: CoordinateSystem,
) -> bool:
    return coordinate_system == "axisymmetric_rz" and (
        float(nodes_m[edge[0], 0]) == 0.0 and float(nodes_m[edge[1], 0]) == 0.0
    )


def _audit_boundary_geometry(
    geometry: GeometryData,
    coordinate_system: CoordinateSystem,
    start_m: FloatArray,
    end_m: FloatArray,
    bvh: _BvhArrays,
) -> None:
    if geometry.boundary.line2.shape[0] == 0:
        return
    degree = np.bincount(
        geometry.boundary.line2.reshape(-1),
        minlength=geometry.nodes_m.shape[0],
    )
    for node_id_value in np.flatnonzero(degree):
        node_id = int(node_id_value)
        node_degree = int(degree[node_id])
        on_rz_axis = (
            coordinate_system == "axisymmetric_rz" and float(geometry.nodes_m[node_id, 0]) == 0.0
        )
        if node_degree == 2 or (on_rz_axis and node_degree == 1):
            continue
        raise GeometryPreparationError(
            f"non-manifold boundary vertex {node_id} has degree {node_degree}"
        )

    lines = geometry.boundary.line2
    for first, second in _candidate_facet_pairs(start_m, end_m, bvh):
        shared = {int(value) for value in lines[first]}.intersection(
            int(value) for value in lines[second]
        )
        if shared:
            shared_node = next(iter(shared))
            if _adjacent_facets_overlap(lines[first], lines[second], shared_node, geometry.nodes_m):
                raise GeometryPreparationError(
                    f"boundary self-intersection between facets {first} and {second}"
                )
            continue
        if _segments_intersect(start_m[first], end_m[first], start_m[second], end_m[second]):
            raise GeometryPreparationError(
                f"boundary self-intersection between facets {first} and {second}"
            )


def _adjacent_facets_overlap(
    first_line: Int64Array,
    second_line: Int64Array,
    shared_node: int,
    nodes_m: FloatArray,
) -> bool:
    first_other = next(int(value) for value in first_line if int(value) != shared_node)
    second_other = next(int(value) for value in second_line if int(value) != shared_node)
    shared = nodes_m[shared_node]
    first = nodes_m[first_other]
    second = nodes_m[second_other]
    if _orientation_sign(shared, first, second) != 0:
        return False
    return _dot_sign(shared, first, second) >= 0


def _segments_intersect(
    first_start: FloatArray,
    first_end: FloatArray,
    second_start: FloatArray,
    second_end: FloatArray,
) -> bool:
    orientations = (
        _orientation_sign(first_start, first_end, second_start),
        _orientation_sign(first_start, first_end, second_end),
        _orientation_sign(second_start, second_end, first_start),
        _orientation_sign(second_start, second_end, first_end),
    )
    if orientations[0] == 0 and _point_in_segment_box(second_start, first_start, first_end):
        return True
    if orientations[1] == 0 and _point_in_segment_box(second_end, first_start, first_end):
        return True
    if orientations[2] == 0 and _point_in_segment_box(first_start, second_start, second_end):
        return True
    if orientations[3] == 0 and _point_in_segment_box(first_end, second_start, second_end):
        return True
    return orientations[0] != orientations[1] and orientations[2] != orientations[3]


def _point_in_segment_box(point: FloatArray, start: FloatArray, end: FloatArray) -> bool:
    return bool(np.all(point >= np.minimum(start, end)) and np.all(point <= np.maximum(start, end)))


def _orientation_sign(first: FloatArray, second: FloatArray, third: FloatArray) -> int:
    first_x = Fraction.from_float(float(first[0]))
    first_y = Fraction.from_float(float(first[1]))
    second_x = Fraction.from_float(float(second[0]))
    second_y = Fraction.from_float(float(second[1]))
    third_x = Fraction.from_float(float(third[0]))
    third_y = Fraction.from_float(float(third[1]))
    determinant = (second_x - first_x) * (third_y - first_y) - (second_y - first_y) * (
        third_x - first_x
    )
    return int(determinant > 0) - int(determinant < 0)


def _dot_sign(origin: FloatArray, first: FloatArray, second: FloatArray) -> int:
    origin_x = Fraction.from_float(float(origin[0]))
    origin_y = Fraction.from_float(float(origin[1]))
    first_x = Fraction.from_float(float(first[0]))
    first_y = Fraction.from_float(float(first[1]))
    second_x = Fraction.from_float(float(second[0]))
    second_y = Fraction.from_float(float(second[1]))
    product = (first_x - origin_x) * (second_x - origin_x) + (first_y - origin_y) * (
        second_y - origin_y
    )
    return int(product > 0) - int(product < 0)
