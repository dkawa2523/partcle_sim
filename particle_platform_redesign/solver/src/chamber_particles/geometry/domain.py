"""Prepared geometry facts and finite-coordinate ownership."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from ..case_format import CoordinateSystem

type FloatArray = NDArray[np.float64]


type Int64Array = NDArray[np.int64]


type Int32Array = NDArray[np.int32]


class GeometryPreparationError(RuntimeError):
    """The canonical mesh cannot define an unambiguous particle boundary."""


@dataclass(frozen=True, slots=True)
class PreparedGeometry:
    """Read-only geometry facts derived once before particle integration."""

    coordinate_system: CoordinateSystem
    nodes_m: FloatArray
    tri3: Int64Array | None
    quad4: Int64Array | None
    facet_node_ids: Int64Array
    boundary_id: Int32Array
    group_id: Int32Array
    material_id: Int32Array
    facet_start_m: FloatArray
    facet_end_m: FloatArray
    facet_normal: FloatArray
    facet_length_m: FloatArray
    facet_contact_enabled: NDArray[np.bool_]
    bbox_diagonal_m: float
    bvh_facet_id: Int64Array
    bvh_lower_m: FloatArray
    bvh_upper_m: FloatArray
    bvh_left: Int64Array
    bvh_right: Int64Array
    bvh_begin: Int64Array
    bvh_end: Int64Array
    bvh_skip: Int64Array
    volume_bvh_cell_id: Int64Array
    volume_bvh_lower_m: FloatArray
    volume_bvh_upper_m: FloatArray
    volume_bvh_begin: Int64Array
    volume_bvh_end: Int64Array
    volume_bvh_skip: Int64Array
    tri3_edge_length_m: FloatArray
    quad4_edge_length_m: FloatArray
    volume_bvh_build_transient_nbytes: int

    @property
    def facet_count(self) -> int:
        """Return the number of physical material-boundary facets."""

        return int(self.facet_node_ids.shape[0])


def _finite_difference(first: FloatArray, second: FloatArray, label: str) -> FloatArray:
    with np.errstate(over="ignore", invalid="ignore"):
        difference = first - second
    if not bool(np.isfinite(difference).all()):
        raise GeometryPreparationError(f"{label} exceeds the finite float64 range")
    return difference


def _read_only[DType: np.generic](array: NDArray[DType]) -> NDArray[DType]:
    array.setflags(write=False)
    return array


def _read_only_copy[DType: np.generic](array: NDArray[DType]) -> NDArray[DType]:
    return _read_only(array.copy())
