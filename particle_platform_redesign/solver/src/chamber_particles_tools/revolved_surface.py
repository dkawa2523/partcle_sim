"""Display-only revolution of canonical RZ facets, with source facet identity."""

from __future__ import annotations

from typing import TypedDict

import numpy as np

from chamber_particles.output import ResultContext


class RevolvedSurface(TypedDict):
    vertices_m: list[list[float]]
    triangles: list[list[int]]
    facet_id: list[int]
    angular_sector: list[int]
    boundary_id: list[int]
    group_id: list[int]
    group_names: list[str]
    material_id: list[int]
    angular_sectors: int
    max_chord_deviation_m: float
    meaning: str


def revolve_surface(context: ResultContext, sectors: int, triangle_limit: int) -> RevolvedSurface:
    """Build a closed angular seam without capping openings or adding an axis wall."""
    if isinstance(sectors, bool) or not isinstance(sectors, int) or sectors < 3:
        raise ValueError("surface_angular_sectors must be an integer >=3")
    if (
        isinstance(triangle_limit, bool)
        or not isinstance(triangle_limit, int)
        or triangle_limit < 1
    ):
        raise ValueError("max_surface_triangles must be a positive integer")
    if context.coordinate_system != "axisymmetric_rz":
        raise ValueError("surface revolution requires axisymmetric RZ geometry")
    geometry = context.geometry
    boundary = geometry.boundary
    nodes = geometry.nodes_m
    nonaxis = np.any(nodes[boundary.line2, 0] != 0, axis=1)
    triangle_count = int(np.count_nonzero(nodes[boundary.line2[nonaxis], 0])) * sectors
    if triangle_count > triangle_limit:
        raise ValueError(
            "revolved display surface exceeds max_surface_triangles; reduce angular sectors or raise the explicit display limit"
        )
    vertices, rings = _surface_vertices(nodes, boundary.line2[nonaxis], sectors)
    triangles: list[list[int]] = []
    facets, angular_sectors = [], []
    for facet in np.flatnonzero(nonaxis):
        first, last = map(int, boundary.line2[facet])
        a, b = rings[first], rings[last]
        tangent = nodes[last] - nodes[first]
        normal_rz = boundary.orientation[facet] * np.asarray([tangent[1], -tangent[0]])
        for sector in range(sectors):
            following = (sector + 1) % sectors
            face = (
                ([a[0], b[sector], b[following]],)
                if len(a) == 1
                else (
                    ([a[sector], b[0], a[following]],)
                    if len(b) == 1
                    else (
                        [a[sector], b[sector], b[following]],
                        [a[sector], b[following], a[following]],
                    )
                )
            )
            angle = 2 * np.pi * (sector + 0.5) / sectors
            normal = np.asarray(
                [normal_rz[0] * np.cos(angle), normal_rz[0] * np.sin(angle), normal_rz[1]]
            )
            for indices in face:
                triangles.append(_oriented_triangle(vertices, indices, normal))
                facets.append(int(facet))
                angular_sectors.append(sector)
    facet_index = np.asarray(facets, dtype=np.int64)
    return {
        "vertices_m": vertices,
        "triangles": triangles,
        "facet_id": facets,
        "angular_sector": angular_sectors,
        "boundary_id": boundary.boundary_id[facet_index].tolist(),
        "group_id": boundary.group_id[facet_index].tolist(),
        "group_names": list(geometry.group_names),
        "material_id": boundary.material_id[facet_index].tolist(),
        "angular_sectors": sectors,
        "max_chord_deviation_m": float(2 * nodes[:, 0].max() * np.sin(np.pi / (2 * sectors)) ** 2),
        "meaning": "display/exchange triangles only; source RZ facets define calculation hits; no automatic opening caps",
    }


def _surface_vertices(
    nodes: np.ndarray, facets: np.ndarray, sectors: int
) -> tuple[list[list[float]], dict[int, list[int]]]:
    vertices: list[list[float]] = []
    rings: dict[int, list[int]] = {}
    for node in np.unique(facets):
        radius, z = nodes[node]
        count = 1 if radius == 0 else sectors
        rings[int(node)] = list(range(len(vertices), len(vertices) + count))
        vertices.extend(
            [
                [
                    float(radius * np.cos(2 * np.pi * k / count)),
                    float(radius * np.sin(2 * np.pi * k / count)),
                    float(z),
                ]
                for k in range(count)
            ]
        )
    return vertices, rings


def _oriented_triangle(
    vertices: list[list[float]], indices: list[int], normal: np.ndarray
) -> list[int]:
    points = np.asarray([vertices[index] for index in indices])
    cross = np.cross(points[1] - points[0], points[2] - points[0])
    orientation = float(cross @ normal)
    if not np.isfinite(orientation) or orientation == 0:
        raise ValueError("revolved surface contains a degenerate display triangle")
    return indices if orientation > 0 else [indices[0], indices[2], indices[1]]
