"""P1 triangle interpolation and gradients with conditioned barycentric coordinates."""

from __future__ import annotations

import numpy as np
from numba import njit

from .conditioning import (
    FIELD_KERNEL_INVERSE_MAPPING,
    FIELD_KERNEL_NONFINITE_GEOMETRY,
    FIELD_KERNEL_NONFINITE_SAMPLE,
    FIELD_KERNEL_OK,
    _field_certify_reference,
    _field_validate_jacobian,
)


@njit(cache=True, fastmath=False, parallel=False)
def _field_p1_weights(
    nodes_m: np.ndarray,
    connectivity: np.ndarray,
    cell_metrics: np.ndarray,
    cell_id: int,
    point0: float,
    point1: float,
) -> tuple[int, float, float, float, float]:
    node0 = connectivity[cell_id, 0]
    jacobian00 = cell_metrics[cell_id, 0]
    jacobian01 = cell_metrics[cell_id, 1]
    jacobian10 = cell_metrics[cell_id, 2]
    jacobian11 = cell_metrics[cell_id, 3]
    local0 = point0 - nodes_m[node0, 0]
    local1 = point1 - nodes_m[node0, 1]
    if not np.isfinite(local0) or not np.isfinite(local1):
        return FIELD_KERNEL_NONFINITE_GEOMETRY, 0.0, 0.0, 0.0, 0.0
    determinant = cell_metrics[cell_id, 4]
    reference0 = (jacobian11 * local0 - jacobian01 * local1) / determinant
    reference1 = (-jacobian10 * local0 + jacobian00 * local1) / determinant
    weight0 = 1.0 - reference0 - reference1
    residual0 = jacobian00 * reference0 + jacobian01 * reference1 - local0
    residual1 = jacobian10 * reference0 + jacobian11 * reference1 - local1
    status, tolerance = _field_certify_reference(
        cell_metrics,
        cell_id,
        point0,
        point1,
        reference0,
        reference1,
        residual0,
        residual1,
        cell_metrics[cell_id, 5],
        cell_metrics[cell_id, 6],
    )
    if status != FIELD_KERNEL_OK:
        return status, 0.0, 0.0, 0.0, 0.0
    if (
        min(weight0, reference0, reference1) < -2.0 * tolerance
        or max(weight0, reference0, reference1) > 1.0 + 2.0 * tolerance
    ):
        return FIELD_KERNEL_INVERSE_MAPPING, 0.0, 0.0, 0.0, 0.0
    bounded0 = min(max(weight0, 0.0), 1.0)
    bounded1 = min(max(reference0, 0.0), 1.0)
    bounded2 = min(max(reference1, 0.0), 1.0)
    total = bounded0 + bounded1 + bounded2
    if not np.isfinite(total) or total <= 0.0:
        return FIELD_KERNEL_INVERSE_MAPPING, 0.0, 0.0, 0.0, 0.0
    return FIELD_KERNEL_OK, bounded0 / total, bounded1 / total, bounded2 / total, 0.0


@njit(cache=True, fastmath=False, parallel=False)
def _field_validate_p1_cell(nodes_m: np.ndarray, connectivity: np.ndarray, cell_id: int) -> int:
    node0 = connectivity[cell_id, 0]
    node1 = connectivity[cell_id, 1]
    node2 = connectivity[cell_id, 2]
    return _field_validate_jacobian(
        nodes_m,
        connectivity,
        cell_id,
        3,
        nodes_m[node1, 0] - nodes_m[node0, 0],
        nodes_m[node2, 0] - nodes_m[node0, 0],
        nodes_m[node1, 1] - nodes_m[node0, 1],
        nodes_m[node2, 1] - nodes_m[node0, 1],
    )


@njit(cache=True, fastmath=False, parallel=False, nogil=True)
def sample_p1_nodal_gradient(
    cell_metrics: np.ndarray,
    connectivity: np.ndarray,
    cell_id: np.ndarray,
    canonical_values: np.ndarray,
    sampled_gradient: np.ndarray,
    row_status: np.ndarray,
) -> None:
    """Differentiate P1 basis using the previously located cell."""

    for row in range(cell_id.size):
        if row_status[row] != FIELD_KERNEL_OK:
            sampled_gradient[row, :, :] = 0.0
            continue
        node0, node1, node2 = connectivity[cell_id[row]]
        dx1 = cell_metrics[cell_id[row], 0]
        dx2 = cell_metrics[cell_id[row], 1]
        dy1 = cell_metrics[cell_id[row], 2]
        dy2 = cell_metrics[cell_id[row], 3]
        determinant = cell_metrics[cell_id[row], 4]
        for component in range(canonical_values.shape[1]):
            difference1 = canonical_values[node1, component] - canonical_values[node0, component]
            difference2 = canonical_values[node2, component] - canonical_values[node0, component]
            gradient0 = (dy2 * difference1 - dy1 * difference2) / determinant
            gradient1 = (dx1 * difference2 - dx2 * difference1) / determinant
            sampled_gradient[row, component, 0] = gradient0
            sampled_gradient[row, component, 1] = gradient1
            if not np.isfinite(gradient0) or not np.isfinite(gradient1):
                row_status[row] = FIELD_KERNEL_NONFINITE_SAMPLE
