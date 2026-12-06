"""Prepare immutable geometry and validate bounded particle-domain queries."""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from ..case_format import CoordinateSystem, GeometryData
from ..coordinates import xyz_to_rz_into
from .aabb_index import (
    _aabb_candidate_counts_batch_kernel,
    _aabb_candidate_fill_batch_kernel,
    _build_bvh,
    _build_volume_bvh,
    _query_aabb_candidates_kernel,
)
from .connectivity import (
    _audit_boundary_geometry,
    _audit_boundary_inventory,
    _audit_volume_edges,
    _volume_edge_incidence,
)
from .domain import (
    FloatArray,
    GeometryPreparationError,
    Int64Array,
    PreparedGeometry,
    _finite_difference,
    _read_only,
    _read_only_copy,
)
from .planar import (
    _contact_clearance_query_kernel,
    _contact_normals_kernel,
    _inside_volume_batch_kernel,
    _inside_volume_point_kernel,
    _point_segment_distance,
)
from .revolved import revolved_candidate_normals_into

type PointClassification = Literal["inside", "boundary", "outside"]


GEOMETRY_ALGORITHM_REVISION = "line_revolved_point_capsule_contact_bvh_v9"


_EMPTY_TRI3 = np.empty((0, 3), dtype="<i8")


_EMPTY_QUAD4 = np.empty((0, 4), dtype="<i8")


_EMPTY_TRI3.setflags(write=False)
_EMPTY_QUAD4.setflags(write=False)


def prepare_geometry(
    geometry: GeometryData, coordinate_system: CoordinateSystem
) -> PreparedGeometry:
    """Audit global topology and build a deterministic boundary AABB tree.

    A geometry with no boundary rows is an explicit collision-free geometry and
    remains preparable. Once one physical boundary is supplied, every exterior
    volume edge must be represented exactly once, apart from an omitted RZ axis
    seam.
    """

    edge_incidence = _volume_edge_incidence(geometry)
    _audit_volume_edges(edge_incidence)
    _audit_boundary_inventory(geometry, coordinate_system, edge_incidence)
    del edge_incidence

    nodes = geometry.nodes_m
    facet_node_ids = geometry.boundary.line2
    start = nodes[facet_node_ids[:, 0]].copy()
    end = nodes[facet_node_ids[:, 1]].copy()
    edge = _finite_difference(end, start, "boundary facet")
    length = np.hypot(edge[:, 0], edge[:, 1])
    if not bool(np.isfinite(length).all()) or bool((length <= 0.0).any()):
        raise GeometryPreparationError("boundary contains an unresolved facet length")
    orientation = geometry.boundary.orientation.astype(np.float64, copy=False)
    normal = np.column_stack((edge[:, 1], -edge[:, 0]))
    normal *= orientation[:, None] / length[:, None]
    if not bool(np.isfinite(normal).all()):
        raise GeometryPreparationError("boundary normal is not finite")

    bbox_diagonal = _geometry_bbox_diagonal(nodes)
    bvh = _build_bvh(start, end)
    volume_bvh = _build_volume_bvh(geometry)
    _audit_boundary_geometry(geometry, coordinate_system, start, end, bvh)
    return PreparedGeometry(
        coordinate_system=coordinate_system,
        nodes_m=nodes,
        tri3=geometry.tri3,
        quad4=geometry.quad4,
        facet_node_ids=_read_only_copy(facet_node_ids),
        boundary_id=_read_only_copy(geometry.boundary.boundary_id),
        group_id=_read_only_copy(geometry.boundary.group_id),
        material_id=_read_only_copy(geometry.boundary.material_id),
        facet_start_m=_read_only(start),
        facet_end_m=_read_only(end),
        facet_normal=_read_only(normal),
        facet_length_m=_read_only(length.astype(np.float64, copy=False)),
        facet_contact_enabled=_read_only(np.ones(length.size, dtype=np.bool_)),
        bbox_diagonal_m=bbox_diagonal,
        bvh_facet_id=_read_only(np.asarray(bvh.facet_id, dtype=np.int64)),
        bvh_lower_m=_read_only(np.asarray(bvh.lower_m, dtype=np.float64).reshape(-1, 2)),
        bvh_upper_m=_read_only(np.asarray(bvh.upper_m, dtype=np.float64).reshape(-1, 2)),
        bvh_left=_read_only(np.asarray(bvh.left, dtype=np.int64)),
        bvh_right=_read_only(np.asarray(bvh.right, dtype=np.int64)),
        bvh_begin=_read_only(np.asarray(bvh.begin, dtype=np.int64)),
        bvh_end=_read_only(np.asarray(bvh.end, dtype=np.int64)),
        bvh_skip=_read_only(np.asarray(bvh.skip, dtype=np.int64)),
        volume_bvh_cell_id=volume_bvh.cell_id,
        volume_bvh_lower_m=volume_bvh.lower_m,
        volume_bvh_upper_m=volume_bvh.upper_m,
        volume_bvh_begin=volume_bvh.begin,
        volume_bvh_end=volume_bvh.end,
        volume_bvh_skip=volume_bvh.skip,
        tri3_edge_length_m=volume_bvh.tri3_edge_length_m,
        quad4_edge_length_m=volume_bvh.quad4_edge_length_m,
        volume_bvh_build_transient_nbytes=volume_bvh.build_transient_nbytes,
    )


def query_segment_candidates(
    geometry: PreparedGeometry,
    start_m: FloatArray,
    end_m: FloatArray,
    *,
    padding_m: float,
) -> Int64Array:
    """Return canonical facet IDs whose AABBs overlap a padded segment AABB."""

    start = _finite_point(start_m, "start_m")
    end = _finite_point(end_m, "end_m")
    if not math.isfinite(padding_m) or padding_m < 0.0:
        raise ValueError("padding_m must be finite and nonnegative")
    lower = np.minimum(start, end) - padding_m
    upper = np.maximum(start, end) + padding_m
    if not bool(np.isfinite(lower).all() and np.isfinite(upper).all()):
        raise GeometryPreparationError("padded path AABB exceeds the finite float64 range")
    return query_aabb_candidates(geometry, lower, upper)


def query_aabb_candidates(
    geometry: PreparedGeometry,
    lower_m: FloatArray,
    upper_m: FloatArray,
) -> Int64Array:
    """Return canonical facet IDs whose AABBs overlap a finite query box."""

    lower = _finite_point(lower_m, "lower_m")
    upper = _finite_point(upper_m, "upper_m")
    if bool((lower > upper).any()):
        raise ValueError("query AABB lower bounds exceed upper bounds")
    return _query_aabb_candidates_kernel(
        lower,
        upper,
        geometry.bvh_facet_id,
        geometry.bvh_lower_m,
        geometry.bvh_upper_m,
        geometry.bvh_left,
        geometry.bvh_right,
        geometry.bvh_begin,
        geometry.bvh_end,
        geometry.bvh_skip,
        geometry.facet_start_m,
        geometry.facet_end_m,
    )


def count_aabb_candidates(
    geometry: PreparedGeometry,
    lower_m: FloatArray,
    upper_m: FloatArray,
) -> Int64Array:
    """Count AABB candidates per row without allocating candidate storage.

    The caller can prefix these counts against its memory-plan capacity before
    allocating or filling a CSR candidate buffer.
    """

    lower, upper = _validated_aabb_batch(lower_m, upper_m)
    return _aabb_candidate_counts_batch_kernel(
        lower,
        upper,
        geometry.bvh_facet_id,
        geometry.bvh_lower_m,
        geometry.bvh_upper_m,
        geometry.bvh_begin,
        geometry.bvh_end,
        geometry.bvh_skip,
        geometry.facet_start_m,
        geometry.facet_end_m,
    )


def fill_aabb_candidates_csr(
    geometry: PreparedGeometry,
    lower_m: FloatArray,
    upper_m: FloatArray,
    offsets: Int64Array,
    candidates: Int64Array,
) -> None:
    """Fill caller-owned CSR storage using the same predicate as count-only.

    ``offsets`` must describe exact row counts previously returned by
    :func:`count_aabb_candidates`.  The compiled fill is bounded by each row's
    segment, so stale counts fail closed instead of writing into another row.
    Every completed segment is sorted by canonical facet ID.
    """

    lower, upper = _validated_aabb_batch(lower_m, upper_m)
    csr_offsets = _validated_candidate_offsets(offsets, lower.shape[0], candidates)
    candidate_buffer = np.asarray(candidates)
    fill_valid = np.empty(lower.shape[0], dtype=np.bool_)
    _aabb_candidate_fill_batch_kernel(
        lower,
        upper,
        csr_offsets,
        geometry.bvh_facet_id,
        geometry.bvh_lower_m,
        geometry.bvh_upper_m,
        geometry.bvh_begin,
        geometry.bvh_end,
        geometry.bvh_skip,
        geometry.facet_start_m,
        geometry.facet_end_m,
        candidate_buffer,
        fill_valid,
    )
    if not bool(fill_valid.all()):
        raise GeometryPreparationError(
            "candidate counts changed between AABB count and bounded CSR fill"
        )


def _contact_motion_shape(positions: FloatArray, radii: FloatArray) -> tuple[int, int]:
    if positions.ndim != 2 or positions.shape[1] not in (2, 3):
        raise ValueError("contact positions must have shape [N, D], D=2 or 3")
    row_count, dimension = positions.shape
    if radii.shape != (row_count,):
        raise ValueError("contact radii must align with position rows")
    return row_count, dimension


def _revolved_contact_normals(
    geometry: PreparedGeometry,
    positions: FloatArray,
    radii: FloatArray,
    offsets: Int64Array,
    candidates: Int64Array,
    normals: FloatArray,
) -> FloatArray:
    if geometry.coordinate_system != "axisymmetric_rz" or bool((radii != 0.0).any()):
        raise ValueError("XYZ contact normals require revolved RZ point contact")
    if not revolved_candidate_normals_into(
        positions, offsets, candidates, geometry.facet_normal, normals
    ):
        raise GeometryPreparationError("revolved surface normal is indeterminate at the axis")
    return normals


def contact_normals_for_candidates(
    geometry: PreparedGeometry,
    position_m: FloatArray,
    contact_radius_m: FloatArray,
    candidate_offsets: Int64Array,
    candidate_facet_ids: Int64Array,
) -> FloatArray:
    """Return material-pointing normals aligned with ragged contact candidates.

    A zero-radius row retains the oriented facet normal.  A finite-radius row
    uses the direction from the particle centre to the closest point on the
    candidate segment, which is also valid on capsule end caps.
    """

    positions = np.asarray(position_m, dtype=np.float64)
    radii = np.asarray(contact_radius_m, dtype=np.float64)
    offsets = np.asarray(candidate_offsets)
    candidates = np.asarray(candidate_facet_ids)
    row_count, dimension = _contact_motion_shape(positions, radii)
    if offsets.dtype != np.dtype(np.int64) or offsets.shape != (row_count + 1,):
        raise ValueError("contact candidate offsets must be int64 CSR row offsets")
    if candidates.dtype != np.dtype(np.int64) or candidates.ndim != 1:
        raise ValueError("contact candidate facet IDs must be a one-dimensional int64 array")
    if (
        int(offsets[0]) != 0
        or int(offsets[-1]) != candidates.size
        or bool((offsets[1:] < offsets[:-1]).any())
    ):
        raise ValueError("contact candidate offsets are inconsistent")
    if not bool(np.isfinite(positions).all() and np.isfinite(radii).all()) or bool(
        (radii < 0.0).any()
    ):
        raise ValueError("contact positions and radii must be finite and radii nonnegative")
    if bool(((candidates < 0) | (candidates >= geometry.facet_count)).any()):
        raise ValueError("contact candidate facet ID is outside the prepared geometry")
    normals = np.empty((candidates.size, dimension), dtype="<f8")
    if dimension == 3:
        return _revolved_contact_normals(geometry, positions, radii, offsets, candidates, normals)
    _contact_normals_kernel(
        positions,
        radii,
        offsets,
        candidates,
        geometry.facet_start_m,
        geometry.facet_end_m,
        geometry.facet_normal,
        geometry.facet_contact_enabled,
        normals,
    )
    if not bool(np.isfinite(normals).all()):
        raise GeometryPreparationError("finite-radius contact normal is indeterminate")
    return normals


def canonical_point_contact_position(
    geometry: PreparedGeometry,
    position_m: FloatArray,
    candidate_facet_ids: tuple[int, ...],
    primary_facet_id: int,
    *,
    position_budget_m: float,
) -> tuple[FloatArray, float]:
    """Project a certified point hit to its canonical facet/shared vertex.

    The projection stays within the locator's budget and preserves the XYZ
    azimuth. It is not an inward displacement or a contact-radius correction.
    """
    position = np.asarray(position_m, dtype=np.float64)
    if primary_facet_id not in candidate_facet_ids or not candidate_facet_ids:
        raise GeometryPreparationError("primary contact facet is missing from incident facets")
    query = _geometry_query_positions(geometry, position[None, :])[0]
    projected = _canonical_facet_point(geometry, query, candidate_facet_ids, primary_facet_id)
    if position.size == 3:
        radius = math.hypot(position[0], position[1])
        if radius == 0.0:
            if projected[0] != 0.0:
                raise GeometryPreparationError(
                    "an axis contact cannot acquire an arbitrary azimuth"
                )
            output = np.asarray([0.0, 0.0, projected[1]])
        else:
            output = np.asarray(
                [
                    projected[0] * (position[0] / radius),
                    projected[0] * (position[1] / radius),
                    projected[1],
                ]
            )
    else:
        output = projected
    separation = output - position
    residual = math.hypot(*(float(component) for component in separation))
    if (
        not math.isfinite(residual)
        or not math.isfinite(position_budget_m)
        or residual > position_budget_m
    ):
        raise GeometryPreparationError(
            "canonical contact projection exceeds its localization budget"
        )
    output.setflags(write=False)
    return output, residual


def _canonical_facet_point(
    geometry: PreparedGeometry,
    point: FloatArray,
    candidates: tuple[int, ...],
    primary: int,
) -> FloatArray:
    common_nodes: set[int] = set()
    if len(candidates) > 1:
        common_nodes.update(int(value) for value in geometry.facet_node_ids[candidates[0]])
        for facet in candidates[1:]:
            common_nodes.intersection_update(int(value) for value in geometry.facet_node_ids[facet])
        if not common_nodes:
            raise GeometryPreparationError("incident contact facets have no shared canonical node")
    if common_nodes:
        return geometry.nodes_m[min(common_nodes)].copy()
    start = geometry.facet_start_m[primary]
    edge = geometry.facet_end_m[primary] - start
    offset = point - start
    length2 = math.fsum((float(edge[0]) ** 2, float(edge[1]) ** 2))
    parameter = (
        math.fsum((float(offset[0]) * float(edge[0]), float(offset[1]) * float(edge[1]))) / length2
    )
    return start + min(max(parameter, 0.0), 1.0) * edge


def centers_respect_contact_radius(
    geometry: PreparedGeometry,
    position_m: FloatArray,
    contact_radius_m: FloatArray,
    *,
    tolerance_m: float,
    allow_contact: bool = True,
) -> NDArray[np.bool_]:
    """Check centre clearance from every enabled material-segment capsule."""

    positions = _geometry_query_positions(geometry, position_m)
    radii = np.asarray(contact_radius_m, dtype=np.float64)
    if positions.ndim != 2 or positions.shape[1] != 2 or radii.shape != (positions.shape[0],):
        raise ValueError("contact positions and radii must have shapes [N, 2] and [N]")
    if not bool(np.isfinite(positions).all() and np.isfinite(radii).all()):
        raise ValueError("contact positions and radii must be finite")
    if bool((radii < 0.0).any()) or not math.isfinite(tolerance_m) or tolerance_m < 0.0:
        raise ValueError("contact radii and tolerance must be nonnegative")
    if not isinstance(allow_contact, (bool, np.bool_)):
        raise ValueError("allow_contact must be boolean")
    valid = np.ones(positions.shape[0], dtype=np.bool_)
    invalid_query, invalid_fill = _contact_clearance_query_kernel(
        positions,
        radii,
        tolerance_m,
        geometry.bvh_facet_id,
        geometry.bvh_lower_m,
        geometry.bvh_upper_m,
        geometry.bvh_begin,
        geometry.bvh_end,
        geometry.bvh_skip,
        geometry.facet_start_m,
        geometry.facet_end_m,
        geometry.facet_contact_enabled,
        bool(allow_contact),
        valid,
    )
    if invalid_query:
        raise GeometryPreparationError("contact-radius query exceeds finite float64 range")
    if invalid_fill:
        raise GeometryPreparationError(
            "candidate counts changed between AABB count and bounded CSR fill"
        )
    return valid


def _validated_aabb_batch(
    lower_m: FloatArray,
    upper_m: FloatArray,
) -> tuple[FloatArray, FloatArray]:
    lower = np.asarray(lower_m, dtype=np.float64)
    upper = np.asarray(upper_m, dtype=np.float64)
    if lower.ndim != 2 or lower.shape[1] != 2 or upper.shape != lower.shape:
        raise ValueError("lower_m and upper_m must have matching shape (N, 2)")
    if not bool(np.isfinite(lower).all() and np.isfinite(upper).all()):
        raise ValueError("query AABBs must contain only finite values")
    if bool((lower > upper).any()):
        raise ValueError("query AABB lower bounds exceed upper bounds")
    return lower, upper


def _validated_candidate_offsets(
    offsets: Int64Array,
    row_count: int,
    candidates: Int64Array,
) -> Int64Array:
    csr_offsets = np.asarray(offsets)
    candidate_buffer = np.asarray(candidates)
    valid_arrays = (
        csr_offsets.dtype == np.dtype(np.int64)
        and candidate_buffer.dtype == np.dtype(np.int64)
        and csr_offsets.ndim == 1
        and candidate_buffer.ndim == 1
        and candidate_buffer.flags.c_contiguous
        and candidate_buffer.flags.writeable
    )
    if not valid_arrays or csr_offsets.shape != (row_count + 1,):
        raise ValueError("candidate offsets and writable int64 buffer must form row CSR")
    if csr_offsets[0] != 0 or bool((csr_offsets[1:] < csr_offsets[:-1]).any()):
        raise ValueError("candidate offsets must be nonnegative and nondecreasing from zero")
    if int(csr_offsets[-1]) > candidate_buffer.size:
        raise ValueError("candidate offsets exceed the caller-owned buffer capacity")
    return csr_offsets


def classify_point(
    geometry: PreparedGeometry,
    position_m: FloatArray,
    *,
    candidate_padding_m: float,
    facet_position_budget_m: Callable[[int], float],
    volume_containment: bool | None = None,
) -> PointClassification:
    """Classify a point using a separate physical budget for each nearby facet."""

    position = np.asarray(position_m, dtype=np.float64)
    point = _finite_point(_geometry_query_positions(geometry, position[None, :])[0], "position_m")
    if not math.isfinite(candidate_padding_m) or candidate_padding_m < 0.0:
        raise ValueError("candidate_padding_m must be finite and nonnegative")
    candidates = query_segment_candidates(geometry, point, point, padding_m=candidate_padding_m)
    for facet_id in candidates:
        facet_id_value = int(facet_id)
        position_budget_m = facet_position_budget_m(facet_id_value)
        if not math.isfinite(position_budget_m) or position_budget_m < 0.0:
            raise ValueError("facet position budget must be finite and nonnegative")
        distance = _point_segment_distance(
            point,
            geometry.facet_start_m[facet_id_value],
            geometry.facet_end_m[facet_id_value],
        )
        if distance <= position_budget_m:
            return "boundary"
    if volume_containment is None:
        volume_containment = _inside_any_cell(geometry, point)
    if volume_containment:
        return "inside"
    return "outside"


def _geometry_bbox_diagonal(nodes_m: FloatArray) -> float:
    lower = np.min(nodes_m, axis=0)
    upper = np.max(nodes_m, axis=0)
    extent = _finite_difference(upper, lower, "geometry bounding box")
    diagonal = math.hypot(float(extent[0]), float(extent[1]))
    if not math.isfinite(diagonal) or diagonal <= 0.0:
        raise GeometryPreparationError("geometry has no finite positive bounding-box scale")
    return diagonal


def _inside_any_cell(geometry: PreparedGeometry, point_m: FloatArray) -> bool:
    status = _inside_volume_point_kernel(
        geometry.nodes_m,
        _EMPTY_TRI3 if geometry.tri3 is None else geometry.tri3,
        _EMPTY_QUAD4 if geometry.quad4 is None else geometry.quad4,
        geometry.tri3_edge_length_m,
        geometry.quad4_edge_length_m,
        geometry.volume_bvh_cell_id,
        geometry.volume_bvh_lower_m,
        geometry.volume_bvh_upper_m,
        geometry.volume_bvh_begin,
        geometry.volume_bvh_end,
        geometry.volume_bvh_skip,
        float(point_m[0]),
        float(point_m[1]),
    )
    if status < 0:
        raise GeometryPreparationError("volume cell contains an unresolved edge")
    return status == 1


def points_inside_volume(geometry: PreparedGeometry, positions_m: FloatArray) -> NDArray[np.bool_]:
    """Classify finite points against the prepared volume-cell union."""

    positions = _geometry_query_positions(geometry, positions_m)
    contained, invalid_geometry = _inside_volume_batch_kernel(
        geometry.nodes_m,
        _EMPTY_TRI3 if geometry.tri3 is None else geometry.tri3,
        _EMPTY_QUAD4 if geometry.quad4 is None else geometry.quad4,
        geometry.tri3_edge_length_m,
        geometry.quad4_edge_length_m,
        geometry.volume_bvh_cell_id,
        geometry.volume_bvh_lower_m,
        geometry.volume_bvh_upper_m,
        geometry.volume_bvh_begin,
        geometry.volume_bvh_end,
        geometry.volume_bvh_skip,
        positions,
    )
    if invalid_geometry:
        raise GeometryPreparationError("volume cell contains an unresolved edge")
    return contained


def _geometry_query_positions(geometry: PreparedGeometry, positions_m: FloatArray) -> FloatArray:
    positions = np.asarray(positions_m, dtype=np.float64)
    if positions.ndim != 2 or positions.shape[1] not in (2, 3):
        raise ValueError("positions_m must have shape (N, 2) or (N, 3)")
    if not bool(np.isfinite(positions).all()):
        raise ValueError("positions_m must contain only finite values")
    if positions.shape[1] == 2:
        return positions
    if geometry.coordinate_system != "axisymmetric_rz":
        raise ValueError("XYZ positions require revolved RZ geometry")
    query = np.empty((positions.shape[0], 2), dtype=np.float64)
    xyz_to_rz_into(positions, query)
    if not bool(np.isfinite(query).all()):
        raise GeometryPreparationError("XYZ position radius exceeds finite RZ query range")
    return query


def _finite_point(value: FloatArray, label: str) -> FloatArray:
    point = np.asarray(value, dtype=np.float64)
    if point.shape != (2,):
        raise ValueError(f"{label} must have shape (2,)")
    if not bool(np.isfinite(point).all()):
        raise ValueError(f"{label} must contain only finite values")
    return point
