"""Point contact with exact surfaces of revolution of RZ line facets.

The RZ mesh and BVH stay authoritative. XYZ path boxes are mapped to radial
boxes; cubic path localization uses outward-rounded Bernstein hulls. This
module owns geometric primitives, not particle clocks or wall laws.
"""

from __future__ import annotations

import math

import numpy as np
from numba import njit
from numpy.typing import NDArray

from ..coordinates import radial_interval_from_xy_box, xyz_enclosure_to_rz_into
from ..cpu import next_float64

type FloatArray = NDArray[np.float64]

REVOLVED_STACK_CAPACITY = 64
REVOLVED_WORK_SHAPE = (REVOLVED_STACK_CAPACITY + 2, 2, 5, 3)
REVOLVED_EVENT_FIXED_BYTES = math.prod(REVOLVED_WORK_SHAPE) * 8


@njit(cache=True, fastmath=False, nogil=True)
def _product_bounds(a: float, b: float, c: float, d: float) -> tuple[float, float]:
    return (
        next_float64(min(a * c, a * d, b * c, b * d), False),
        next_float64(max(a * c, a * d, b * c, b * d), True),
    )


@njit(cache=True, fastmath=False, nogil=True)
def _linear_bounds(a: float, lo: float, hi: float) -> tuple[float, float]:
    return (
        next_float64(min(a * lo, a * hi), False),
        next_float64(max(a * lo, a * hi), True),
    )


@njit(cache=True, fastmath=False, nogil=True)
def _positive_quotient_bounds(
    numerator_lower: float,
    numerator_upper: float,
    denominator_lower: float,
    denominator_upper: float,
) -> tuple[float, float]:
    if denominator_lower <= 0.0:
        return -math.inf, math.inf
    return (
        next_float64(
            min(numerator_lower / denominator_lower, numerator_lower / denominator_upper), False
        ),
        next_float64(
            max(numerator_upper / denominator_lower, numerator_upper / denominator_upper), True
        ),
    )


@njit(cache=True, fastmath=False, nogil=True)
def revolved_normal_into(
    radial_normal: float,
    axial_normal: float,
    position: FloatArray,
    output: FloatArray,
) -> bool:
    radius = math.hypot(position[0], position[1])
    if radius == 0.0:
        if radial_normal != 0.0:
            return False
        output[0], output[1], output[2] = 0.0, 0.0, axial_normal
    else:
        output[0] = radial_normal * (position[0] / radius)
        output[1] = radial_normal * (position[1] / radius)
        output[2] = axial_normal
    return True


@njit(cache=True, fastmath=False, nogil=True)
def revolved_facet_interval_bounds(
    rlo: float,
    rhi: float,
    zlo: float,
    zhi: float,
    r0: float,
    z0: float,
    r1: float,
    z1: float,
    nr: float,
    nz: float,
) -> tuple[float, float, float, float]:
    offset_rlo, offset_rhi = next_float64(rlo - r0, False), next_float64(rhi - r0, True)
    offset_zlo, offset_zhi = next_float64(zlo - z0, False), next_float64(zhi - z0, True)
    frlo, frhi = _linear_bounds(nr, offset_rlo, offset_rhi)
    fzlo, fzhi = _linear_bounds(nz, offset_zlo, offset_zhi)
    dr, dz = r1 - r0, z1 - z0
    length = math.hypot(dr, dz)
    length_lo, length_hi = next_float64(length, False), next_float64(length, True)
    trlo, trhi = _positive_quotient_bounds(
        next_float64(dr, False), next_float64(dr, True), length_lo, length_hi
    )
    tzlo, tzhi = _positive_quotient_bounds(
        next_float64(dz, False), next_float64(dz, True), length_lo, length_hi
    )
    qrlo, qrhi = _positive_quotient_bounds(offset_rlo, offset_rhi, length_lo, length_hi)
    qzlo, qzhi = _positive_quotient_bounds(offset_zlo, offset_zhi, length_lo, length_hi)
    lrlo, lrhi = _product_bounds(trlo, trhi, qrlo, qrhi)
    lzlo, lzhi = _product_bounds(tzlo, tzhi, qzlo, qzhi)
    return (
        next_float64(frlo + fzlo, False),
        next_float64(frhi + fzhi, True),
        next_float64(lrlo + lzlo, False),
        next_float64(lrhi + lzhi, True),
    )


@njit(cache=True, fastmath=False, nogil=True)
def revolved_facet_interval_misses_surface(
    signed_lower: float,
    signed_upper: float,
    parameter_lower: float,
    parameter_upper: float,
    parameter_budget: float,
) -> bool:
    """Exclude contact only by separated supporting-surface/finite-facet ranges."""
    return (
        signed_lower > 0.0
        or signed_upper < 0.0
        or parameter_upper < -parameter_budget
        or parameter_lower > 1.0 + parameter_budget
    )


@njit(cache=True, fastmath=False, nogil=True)
def _control_ranges(work: FloatArray, slot: int) -> tuple[float, float, float, float, float, float]:
    xl = xu = work[slot, 0, 0, 0]
    yl = yu = work[slot, 0, 0, 1]
    zl = zu = work[slot, 0, 0, 2]
    for j in range(4):
        xl = min(xl, work[slot, 0, j, 0])
        xu = max(xu, work[slot, 1, j, 0])
        yl = min(yl, work[slot, 0, j, 1])
        yu = max(yu, work[slot, 1, j, 1])
        zl = min(zl, work[slot, 0, j, 2])
        zu = max(zu, work[slot, 1, j, 2])
    return xl, xu, yl, yu, zl, zu


@njit(cache=True, fastmath=False, nogil=True)
def _split_control_node(work: FloatArray, slot: int) -> bool:
    """Replace one stack node by right then left, with outward de Casteljau."""
    scratch = REVOLVED_STACK_CAPACITY
    lower_t, upper_t = work[slot, 0, 4, 0], work[slot, 1, 4, 0]
    middle_t = lower_t + (upper_t - lower_t) * 0.5
    if slot >= REVOLVED_STACK_CAPACITY - 2 or middle_t <= lower_t or middle_t >= upper_t:
        return False
    for side in range(2):
        for j in range(4):
            for axis in range(3):
                work[scratch, side, j, axis] = work[slot, side, j, axis]
        for axis in range(3):
            work[slot, side, 3, axis] = work[scratch, side, 3, axis]
            work[slot + 1, side, 0, axis] = work[scratch, side, 0, axis]
        for level in range(1, 4):
            for j in range(4 - level):
                for axis in range(3):
                    average = (
                        work[scratch, side, j, axis] * 0.5 + work[scratch, side, j + 1, axis] * 0.5
                    )
                    work[scratch, side, j, axis] = next_float64(average, side == 1)
            for axis in range(3):
                work[slot + 1, side, level, axis] = work[scratch, side, 0, axis]
                work[slot, side, 3 - level, axis] = work[scratch, side, 3 - level, axis]
    work[slot, 0, 4, 0], work[slot, 1, 4, 0] = middle_t, upper_t
    work[slot + 1, 0, 4, 0], work[slot + 1, 1, 4, 0] = lower_t, middle_t
    return True


@njit(cache=True, fastmath=False, nogil=True)
def _localized_control_contact(
    work: FloatArray,
    slot: int,
    start_f: float,
    rate_lo: float,
    r0: float,
    z0: float,
    r1: float,
    z1: float,
    nr: float,
    nz: float,
    position_budget: float,
    lambda_budget: float,
) -> bool:
    """Certify an outward finite-facet contact after interval localization."""
    end_x = (work[slot, 0, 3, 0] + work[slot, 1, 3, 0]) * 0.5
    end_y = (work[slot, 0, 3, 1] + work[slot, 1, 3, 1]) * 0.5
    end_z = (work[slot, 0, 3, 2] + work[slot, 1, 3, 2]) * 0.5
    end_r = math.hypot(end_x, end_y)
    if end_r == 0.0 and nr != 0.0:
        return False
    end_f = nr * (end_r - r0) + nz * (end_z - z0)
    length = math.hypot(r1 - r0, z1 - z0)
    lam = ((end_r - r0) / length) * ((r1 - r0) / length) + ((end_z - z0) / length) * (
        (z1 - z0) / length
    )
    return (
        rate_lo > 0.0
        and start_f <= position_budget
        and end_f >= -position_budget
        and -lambda_budget <= lam <= 1.0 + lambda_budget
    )


@njit(cache=True, fastmath=False, nogil=True)
def _lerp_bounds(
    alo: float, ahi: float, blo: float, bhi: float, parameter: float
) -> tuple[float, float]:
    if parameter == 0.0:
        return alo, ahi
    if parameter == 1.0:
        return blo, bhi
    remaining = 1.0 - parameter
    left_lo, left_hi = _product_bounds(
        next_float64(remaining, False), next_float64(remaining, True), alo, ahi
    )
    right_lo, right_hi = _linear_bounds(parameter, blo, bhi)
    return next_float64(left_lo + right_lo, False), next_float64(left_hi + right_hi, True)


@njit(cache=True, fastmath=False, nogil=True)
def _restricted_derivative_component(work: FloatArray, slot: int, axis: int) -> tuple[float, float]:
    """Differentiate root controls before restricting the quadratic derivative.

    Differencing deeply subdivided absolute positions destroys a valid sign
    proof as their interval widths approach coordinate roundoff. The root
    derivative has the same physical parameter throughout localization.
    """
    root = work.shape[0] - 1
    d0lo = next_float64(
        3.0 * next_float64(work[root, 0, 1, axis] - work[root, 1, 0, axis], False), False
    )
    d0hi = next_float64(
        3.0 * next_float64(work[root, 1, 1, axis] - work[root, 0, 0, axis], True), True
    )
    d1lo = next_float64(
        3.0 * next_float64(work[root, 0, 2, axis] - work[root, 1, 1, axis], False), False
    )
    d1hi = next_float64(
        3.0 * next_float64(work[root, 1, 2, axis] - work[root, 0, 1, axis], True), True
    )
    d2lo = next_float64(
        3.0 * next_float64(work[root, 0, 3, axis] - work[root, 1, 2, axis], False), False
    )
    d2hi = next_float64(
        3.0 * next_float64(work[root, 1, 3, axis] - work[root, 0, 2, axis], True), True
    )
    lo_t, hi_t = work[slot, 0, 4, 0], work[slot, 1, 4, 0]
    a0lo, a0hi = _lerp_bounds(d0lo, d0hi, d1lo, d1hi, lo_t)
    a1lo, a1hi = _lerp_bounds(d1lo, d1hi, d2lo, d2hi, lo_t)
    q0lo, q0hi = _lerp_bounds(a0lo, a0hi, a1lo, a1hi, lo_t)
    q1lo, q1hi = _lerp_bounds(a0lo, a0hi, a1lo, a1hi, hi_t)
    a0lo, a0hi = _lerp_bounds(d0lo, d0hi, d1lo, d1hi, hi_t)
    a1lo, a1hi = _lerp_bounds(d1lo, d1hi, d2lo, d2hi, hi_t)
    q2lo, q2hi = _lerp_bounds(a0lo, a0hi, a1lo, a1hi, hi_t)
    return min(q0lo, q1lo, q2lo), max(q0hi, q1hi, q2hi)


@njit(cache=True, fastmath=False, nogil=True)
def _control_derivative_bounds(
    work: FloatArray, slot: int
) -> tuple[float, float, float, float, float, float]:
    vxlo, vxhi = _restricted_derivative_component(work, slot, 0)
    vylo, vyhi = _restricted_derivative_component(work, slot, 1)
    vzlo, vzhi = _restricted_derivative_component(work, slot, 2)
    return vxlo, vxhi, vylo, vyhi, vzlo, vzhi


@njit(cache=True, fastmath=False, nogil=True)
def normal_rate_bounds(
    xl: float,
    xu: float,
    yl: float,
    yu: float,
    vxl: float,
    vxu: float,
    vyl: float,
    vyu: float,
    vzl: float,
    vzu: float,
    nr: float,
    nz: float,
) -> tuple[float, float]:
    rlo, rhi = radial_interval_from_xy_box(xl, xu, yl, yu)
    if nr == 0.0:
        return _linear_bounds(nz, vzl, vzu)
    if rlo == 0.0:
        transverse = next_float64(
            math.hypot(max(abs(vxl), abs(vxu)), max(abs(vyl), abs(vyu))), True
        )
        radial_lo, radial_hi = -transverse, transverse
    else:
        xlo, xhi = _product_bounds(xl, xu, vxl, vxu)
        ylo, yhi = _product_bounds(yl, yu, vyl, vyu)
        dotlo = next_float64(xlo + ylo, False)
        dothi = next_float64(xhi + yhi, True)
        radial_lo, radial_hi = _positive_quotient_bounds(dotlo, dothi, rlo, rhi)
    lo1, hi1 = _linear_bounds(nr, radial_lo, radial_hi)
    lo2, hi2 = _linear_bounds(nz, vzl, vzu)
    return next_float64(lo1 + lo2, False), next_float64(hi1 + hi2, True)


@njit(cache=True, fastmath=False, nogil=True)
def first_cubic_facet_parameter(
    lower: FloatArray,
    upper: FloatArray,
    r0: float,
    z0: float,
    r1: float,
    z1: float,
    nr: float,
    nz: float,
    position_budget: float,
    parameter_budget: float,
    departing: bool,
    work: FloatArray,
) -> tuple[int, float, float]:
    """Return clear=0, localized=1, unresolved=2; never infer clear from samples.

    Bounds enclose the four absolute XYZ Bernstein controls of the actual
    numerical position path. Grazing or nonunique apex contacts fail closed.
    """
    for side in range(2):
        source = lower if side == 0 else upper
        for j in range(4):
            for axis in range(3):
                work[0, side, j, axis] = source[j, axis]
                work[work.shape[0] - 1, side, j, axis] = source[j, axis]
    work[0, 0, 4, 0], work[0, 1, 4, 0] = 0.0, 1.0
    top = 0
    length = math.hypot(r1 - r0, z1 - z0)
    lambda_budget = position_budget / length
    while top >= 0:
        lo_t, hi_t = work[top, 0, 4, 0], work[top, 1, 4, 0]
        xl, xu, yl, yu, zl, zu = _control_ranges(work, top)
        rlo, rhi = radial_interval_from_xy_box(xl, xu, yl, yu)
        flo, fhi, llo, lhi = revolved_facet_interval_bounds(
            rlo, rhi, zl, zu, r0, z0, r1, z1, nr, nz
        )
        if revolved_facet_interval_misses_surface(flo, fhi, llo, lhi, lambda_budget):
            top -= 1
            continue
        vxl, vxu, vyl, vyu, vzl, vzu = _control_derivative_bounds(work, top)
        rate_lo, rate_hi = normal_rate_bounds(xl, xu, yl, yu, vxl, vxu, vyl, vyu, vzl, vzu, nr, nz)
        start_r = math.hypot(
            (work[top, 0, 0, 0] + work[top, 1, 0, 0]) * 0.5,
            (work[top, 0, 0, 1] + work[top, 1, 0, 1]) * 0.5,
        )
        start_z = (work[top, 0, 0, 2] + work[top, 1, 0, 2]) * 0.5
        start_f = nr * (start_r - r0) + nz * (start_z - z0)
        if lo_t == 0.0 and departing and abs(start_f) <= position_budget and rate_hi < 0.0:
            top -= 1
            continue
        diameter = math.hypot(math.hypot(xu - xl, yu - yl), zu - zl)
        if hi_t - lo_t <= parameter_budget and diameter <= position_budget:
            if _localized_control_contact(
                work,
                top,
                start_f,
                rate_lo,
                r0,
                z0,
                r1,
                z1,
                nr,
                nz,
                position_budget,
                lambda_budget,
            ):
                return 1, lo_t, hi_t
            return 2, lo_t, hi_t
        if not _split_control_node(work, top):
            return 2, lo_t, hi_t
        top += 1
    return 0, math.nan, math.nan


@njit(cache=True, fastmath=False, nogil=True)
def _exact_component_enclosure(
    origin: float,
    linear: float,
    quadratic: float,
    bbox_diagonal: float,
    geometry_rtol: float,
    roundoff_ulps: int,
) -> tuple[float, float, float]:
    end = origin + linear + quadratic
    lo, hi = min(origin, end), max(origin, end)
    if quadratic != 0.0:
        turn = -linear / (2.0 * quadratic)
        if 0.0 < turn < 1.0:
            value = origin + turn * (linear + turn * quadratic)
            lo, hi = min(lo, value), max(hi, value)
    magnitude = max(abs(lo), abs(hi))
    padding = geometry_rtol * bbox_diagonal + roundoff_ulps * np.finfo(np.float64).eps * max(
        magnitude, bbox_diagonal
    )
    return next_float64(lo - padding, False), next_float64(hi + padding, True), magnitude


@njit(cache=True, fastmath=False, nogil=True)
def prepare_exact_revolved_paths_into(
    kinds,
    position,
    velocity,
    acceleration,
    start_time,
    target_time,
    bbox_diagonal,
    geometry_rtol,
    roundoff_ulps,
    query_lower,
    query_upper,
    linear,
    quadratic,
    position_bound,
    speed,
    parameter_speed,
    ready,
    failure_reason,
) -> None:
    for row in range(start_time.size):
        h = target_time[row] - start_time[row]
        speed_norm = displacement_norm = 0.0
        xl = xu = yl = yu = zl = zu = 0.0
        ready[row] = True
        for axis in range(3):
            linear[row, axis] = velocity[row, axis] * h
            quadratic[row, axis] = 0.5 * acceleration[row, axis] * h * h if kinds[row] == 2 else 0.0
            lo, hi, magnitude = _exact_component_enclosure(
                position[row, axis],
                linear[row, axis],
                quadratic[row, axis],
                bbox_diagonal,
                geometry_rtol,
                roundoff_ulps,
            )
            position_bound[row, axis] = magnitude
            if axis == 0:
                xl, xu = lo, hi
            elif axis == 1:
                yl, yu = lo, hi
            else:
                zl, zu = lo, hi
            component = next_float64(
                abs(velocity[row, axis]) + 2.0 * abs(quadratic[row, axis]) / h, True
            )
            speed_norm = math.hypot(speed_norm, component)
            displacement_norm = math.hypot(
                displacement_norm, abs(linear[row, axis]) + 2.0 * abs(quadratic[row, axis])
            )
            if not math.isfinite(lo) or not math.isfinite(hi):
                ready[row], failure_reason[row] = False, np.uint8(1)
        speed[row], parameter_speed[row] = (
            next_float64(speed_norm, True),
            next_float64(displacement_norm, True),
        )
        query_lower[row, 0], query_upper[row, 0] = radial_interval_from_xy_box(xl, xu, yl, yu)
        query_lower[row, 1], query_upper[row, 1] = zl, zu
        if not math.isfinite(query_upper[row, 0]):
            ready[row], failure_reason[row] = False, np.uint8(1)


@njit(cache=True, fastmath=False, nogil=True)
def prepare_curved_revolved_paths_into(
    position_lower,
    position_upper,
    velocity_lower,
    velocity_upper,
    supplied_chord,
    use_supplied_chord,
    chord,
    chord_valid,
    query_lower,
    query_upper,
    speed_upper,
    ready,
    failure_reason,
) -> None:
    xyz_enclosure_to_rz_into(position_lower, position_upper, query_lower, query_upper)
    for row in range(speed_upper.size):
        speed2 = 0.0
        ready[row] = True
        chord_valid[row] = use_supplied_chord
        for axis in range(3):
            chord[row, axis] = supplied_chord[row, axis] if use_supplied_chord else 0.0
            component = max(abs(velocity_lower[row, axis]), abs(velocity_upper[row, axis]))
            speed2 += component * component
        speed_upper[row] = next_float64(math.sqrt(speed2), True)
        if not math.isfinite(speed_upper[row]):
            ready[row], failure_reason[row] = False, np.uint8(1)


@njit(cache=True, fastmath=False, nogil=True)
def revolved_candidate_normals_into(
    positions,
    offsets,
    candidates,
    facet_normals,
    output,
) -> bool:
    for row in range(positions.shape[0]):
        for offset in range(offsets[row], offsets[row + 1]):
            facet = candidates[offset]
            if not revolved_normal_into(
                facet_normals[facet, 0],
                facet_normals[facet, 1],
                positions[row],
                output[offset],
            ):
                return False
    return True
