"""Q1 quadrilateral inverse mapping, basis certification and gradients."""

from __future__ import annotations

import numpy as np
from numba import njit

from .binding import FloatArray
from .conditioning import (
    FIELD_KERNEL_INVERSE_MAPPING,
    FIELD_KERNEL_NONFINITE_GEOMETRY,
    FIELD_KERNEL_NONFINITE_SAMPLE,
    FIELD_KERNEL_OK,
    _field_certify_reference,
    _field_jacobian_metrics,
    _field_physical_tolerance,
    _field_validate_jacobian,
    validate_field_cell_jacobian,
)

FIELD_Q1_MAX_ITERATIONS = 20


@njit(cache=True, fastmath=False, parallel=False)
def _field_q1_jacobian(
    nodes_m: np.ndarray,
    connectivity: np.ndarray,
    cell_id: int,
    xi: float,
    eta: float,
) -> tuple[int, float, float, float, float]:
    derivative_xi1 = 0.25 * (1.0 - eta)
    derivative_xi2 = 0.25 * (1.0 + eta)
    derivative_xi3 = -0.25 * (1.0 + eta)
    derivative_eta1 = -0.25 * (1.0 + xi)
    derivative_eta2 = 0.25 * (1.0 + xi)
    derivative_eta3 = 0.25 * (1.0 - xi)
    node0 = connectivity[cell_id, 0]
    local_x1 = nodes_m[connectivity[cell_id, 1], 0] - nodes_m[node0, 0]
    local_x2 = nodes_m[connectivity[cell_id, 2], 0] - nodes_m[node0, 0]
    local_x3 = nodes_m[connectivity[cell_id, 3], 0] - nodes_m[node0, 0]
    local_y1 = nodes_m[connectivity[cell_id, 1], 1] - nodes_m[node0, 1]
    local_y2 = nodes_m[connectivity[cell_id, 2], 1] - nodes_m[node0, 1]
    local_y3 = nodes_m[connectivity[cell_id, 3], 1] - nodes_m[node0, 1]
    if not (
        np.isfinite(local_x1)
        and np.isfinite(local_x2)
        and np.isfinite(local_x3)
        and np.isfinite(local_y1)
        and np.isfinite(local_y2)
        and np.isfinite(local_y3)
    ):
        return FIELD_KERNEL_NONFINITE_GEOMETRY, 0.0, 0.0, 0.0, 0.0
    jacobian00 = derivative_xi1 * local_x1 + derivative_xi2 * local_x2 + derivative_xi3 * local_x3
    jacobian01 = (
        derivative_eta1 * local_x1 + derivative_eta2 * local_x2 + derivative_eta3 * local_x3
    )
    jacobian10 = derivative_xi1 * local_y1 + derivative_xi2 * local_y2 + derivative_xi3 * local_y3
    jacobian11 = (
        derivative_eta1 * local_y1 + derivative_eta2 * local_y2 + derivative_eta3 * local_y3
    )
    return FIELD_KERNEL_OK, jacobian00, jacobian01, jacobian10, jacobian11


@njit(cache=True, fastmath=False, parallel=False)
def _field_validate_q1_cell(nodes_m: np.ndarray, connectivity: np.ndarray, cell_id: int) -> int:
    references = ((-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0), (0.0, 0.0))
    for xi, eta in references:
        status, jacobian00, jacobian01, jacobian10, jacobian11 = _field_q1_jacobian(
            nodes_m, connectivity, cell_id, xi, eta
        )
        if status != FIELD_KERNEL_OK:
            return status
        status = _field_validate_jacobian(
            nodes_m,
            connectivity,
            cell_id,
            4,
            jacobian00,
            jacobian01,
            jacobian10,
            jacobian11,
        )
        if status != FIELD_KERNEL_OK:
            return status
    return FIELD_KERNEL_OK


@njit(cache=True, fastmath=False, parallel=False)
def _field_q1_map_local(
    nodes_m: np.ndarray,
    connectivity: np.ndarray,
    cell_id: int,
    xi: float,
    eta: float,
) -> tuple[float, float]:
    weight1 = 0.25 * (1.0 + xi) * (1.0 - eta)
    weight2 = 0.25 * (1.0 + xi) * (1.0 + eta)
    weight3 = 0.25 * (1.0 - xi) * (1.0 + eta)
    node0 = connectivity[cell_id, 0]
    local_x1 = nodes_m[connectivity[cell_id, 1], 0] - nodes_m[node0, 0]
    local_x2 = nodes_m[connectivity[cell_id, 2], 0] - nodes_m[node0, 0]
    local_x3 = nodes_m[connectivity[cell_id, 3], 0] - nodes_m[node0, 0]
    local_y1 = nodes_m[connectivity[cell_id, 1], 1] - nodes_m[node0, 1]
    local_y2 = nodes_m[connectivity[cell_id, 2], 1] - nodes_m[node0, 1]
    local_y3 = nodes_m[connectivity[cell_id, 3], 1] - nodes_m[node0, 1]
    mapped0 = weight1 * local_x1 + weight2 * local_x2 + weight3 * local_x3
    mapped1 = weight1 * local_y1 + weight2 * local_y2 + weight3 * local_y3
    return mapped0, mapped1


@njit(cache=True, fastmath=False, parallel=False)
def _field_invert_q1(
    nodes_m: np.ndarray,
    connectivity: np.ndarray,
    cell_metrics: np.ndarray,
    cell_id: int,
    point0: float,
    point1: float,
) -> tuple[int, float, float, float, float]:
    node0 = connectivity[cell_id, 0]
    local0 = point0 - nodes_m[node0, 0]
    local1 = point1 - nodes_m[node0, 1]
    if not np.isfinite(local0) or not np.isfinite(local1):
        return FIELD_KERNEL_NONFINITE_GEOMETRY, 0.0, 0.0, 0.0, 0.0
    status, residual_tolerance = _field_physical_tolerance(cell_metrics, cell_id, point0, point1)
    if status != FIELD_KERNEL_OK:
        return status, 0.0, 0.0, 0.0, 0.0
    xi = 0.0
    eta = 0.0
    converged = False
    for _ in range(FIELD_Q1_MAX_ITERATIONS):
        mapped0, mapped1 = _field_q1_map_local(nodes_m, connectivity, cell_id, xi, eta)
        residual0 = mapped0 - local0
        residual1 = mapped1 - local1
        if not np.isfinite(residual0) or not np.isfinite(residual1):
            break
        if max(abs(residual0), abs(residual1)) <= residual_tolerance:
            converged = True
            break
        status, jacobian00, jacobian01, jacobian10, jacobian11 = _field_q1_jacobian(
            nodes_m, connectivity, cell_id, xi, eta
        )
        if status != FIELD_KERNEL_OK:
            return status, 0.0, 0.0, 0.0, 0.0
        status, _, _ = _field_jacobian_metrics(jacobian00, jacobian01, jacobian10, jacobian11)
        if status != FIELD_KERNEL_OK:
            return status, 0.0, 0.0, 0.0, 0.0
        determinant = jacobian00 * jacobian11 - jacobian01 * jacobian10
        delta0 = (jacobian11 * residual0 - jacobian01 * residual1) / determinant
        delta1 = (-jacobian10 * residual0 + jacobian00 * residual1) / determinant
        xi -= delta0
        eta -= delta1
        if not np.isfinite(xi) or not np.isfinite(eta):
            break
    if not converged:
        return FIELD_KERNEL_INVERSE_MAPPING, 0.0, 0.0, 0.0, 0.0
    return FIELD_KERNEL_OK, xi, eta, local0, local1


@njit(cache=True, fastmath=False, parallel=False)
def _field_q1_weights(
    nodes_m: np.ndarray,
    connectivity: np.ndarray,
    cell_metrics: np.ndarray,
    cell_id: int,
    point0: float,
    point1: float,
) -> tuple[int, float, float, float, float]:
    status, xi, eta, local0, local1 = _field_invert_q1(
        nodes_m, connectivity, cell_metrics, cell_id, point0, point1
    )
    if status != FIELD_KERNEL_OK:
        return status, 0.0, 0.0, 0.0, 0.0
    mapped0, mapped1 = _field_q1_map_local(nodes_m, connectivity, cell_id, xi, eta)
    residual0 = mapped0 - local0
    residual1 = mapped1 - local1
    status, jacobian00, jacobian01, jacobian10, jacobian11 = _field_q1_jacobian(
        nodes_m, connectivity, cell_id, xi, eta
    )
    if status != FIELD_KERNEL_OK:
        return status, 0.0, 0.0, 0.0, 0.0
    status, inverse_norm, condition = _field_jacobian_metrics(
        jacobian00, jacobian01, jacobian10, jacobian11
    )
    if status != FIELD_KERNEL_OK:
        return status, 0.0, 0.0, 0.0, 0.0
    status, tolerance = _field_certify_reference(
        cell_metrics,
        cell_id,
        point0,
        point1,
        xi,
        eta,
        residual0,
        residual1,
        inverse_norm,
        condition,
    )
    if status != FIELD_KERNEL_OK:
        return status, 0.0, 0.0, 0.0, 0.0
    if abs(xi) > 1.0 + tolerance or abs(eta) > 1.0 + tolerance:
        return FIELD_KERNEL_INVERSE_MAPPING, 0.0, 0.0, 0.0, 0.0
    bounded_xi = min(max(xi, -1.0), 1.0)
    bounded_eta = min(max(eta, -1.0), 1.0)
    return (
        FIELD_KERNEL_OK,
        0.25 * (1.0 - bounded_xi) * (1.0 - bounded_eta),
        0.25 * (1.0 + bounded_xi) * (1.0 - bounded_eta),
        0.25 * (1.0 + bounded_xi) * (1.0 + bounded_eta),
        0.25 * (1.0 - bounded_xi) * (1.0 + bounded_eta),
    )


@njit(cache=True, fastmath=False, parallel=False, nogil=True)
def sample_q1_nodal_gradient(
    nodes_m: np.ndarray,
    connectivity: np.ndarray,
    cell_id: np.ndarray,
    weights: np.ndarray,
    canonical_values: np.ndarray,
    sampled_gradient: np.ndarray,
    row_status: np.ndarray,
) -> None:
    """Use sampled Q1 coordinates and the locator's Jacobian, without locating."""

    for row in range(cell_id.size):
        if row_status[row] != FIELD_KERNEL_OK:
            sampled_gradient[row, :, :] = 0.0
            continue
        xi = 2.0 * (weights[row, 1] + weights[row, 2]) - 1.0
        eta = 2.0 * (weights[row, 2] + weights[row, 3]) - 1.0
        status, j00, j01, j10, j11 = _field_q1_jacobian(
            nodes_m, connectivity, cell_id[row], xi, eta
        )
        if status == FIELD_KERNEL_OK:
            status, _, _ = _field_jacobian_metrics(j00, j01, j10, j11)
        if status != FIELD_KERNEL_OK:
            row_status[row] = status
            sampled_gradient[row, :, :] = 0.0
            continue
        determinant = j00 * j11 - j01 * j10
        node0, node1, node2, node3 = connectivity[cell_id[row]]
        for component in range(canonical_values.shape[1]):
            difference1 = canonical_values[node1, component] - canonical_values[node0, component]
            difference2 = canonical_values[node2, component] - canonical_values[node0, component]
            difference3 = canonical_values[node3, component] - canonical_values[node0, component]
            du_xi = 0.25 * ((1.0 - eta) * difference1 + (1.0 + eta) * (difference2 - difference3))
            du_eta = 0.25 * ((1.0 - xi) * difference3 + (1.0 + xi) * (difference2 - difference1))
            gradient0 = (j11 * du_xi - j10 * du_eta) / determinant
            gradient1 = (j00 * du_eta - j01 * du_xi) / determinant
            sampled_gradient[row, component, 0] = gradient0
            sampled_gradient[row, component, 1] = gradient1
            if not np.isfinite(gradient0) or not np.isfinite(gradient1):
                row_status[row] = FIELD_KERNEL_NONFINITE_SAMPLE


def validate_q1_cell(nodes: FloatArray, cell_id: int) -> None:
    references = ((-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0), (0.0, 0.0))
    for xi, eta in references:
        jacobian = _q1_jacobian(nodes, xi, eta)
        validate_field_cell_jacobian(
            nodes, jacobian, f"Q1 inverse mapping failed for cell {cell_id}"
        )


def _q1_jacobian(nodes: FloatArray, xi: float, eta: float) -> FloatArray:
    _, derivative_xi, derivative_eta = _q1_basis(xi, eta)
    local_nodes = nodes - nodes[0]
    return np.column_stack((derivative_xi @ local_nodes, derivative_eta @ local_nodes))


def _q1_basis(xi: float, eta: float) -> tuple[FloatArray, FloatArray, FloatArray]:
    weights = 0.25 * np.asarray(
        [
            (1.0 - xi) * (1.0 - eta),
            (1.0 + xi) * (1.0 - eta),
            (1.0 + xi) * (1.0 + eta),
            (1.0 - xi) * (1.0 + eta),
        ],
        dtype=np.float64,
    )
    derivative_xi = 0.25 * np.asarray(
        [-(1.0 - eta), 1.0 - eta, 1.0 + eta, -(1.0 + eta)], dtype=np.float64
    )
    derivative_eta = 0.25 * np.asarray(
        [-(1.0 - xi), -(1.0 + xi), 1.0 + xi, 1.0 - xi], dtype=np.float64
    )
    return weights, derivative_xi, derivative_eta
