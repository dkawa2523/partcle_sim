from __future__ import annotations

import math

import numpy as np
import pytest

from chamber_particles.boundaries import (
    BOUNDARY_OUTCOME_REFLECTED,
    BOUNDARY_OUTCOME_STUCK,
    BOUNDARY_STATUS_OK,
    BoundaryLawError,
    prepare_boundary_rule,
    prepare_boundary_rules,
    resolve_boundary_responses_batch,
)
from chamber_particles.case_format import BoundaryData, GeometryData
from chamber_particles.events import (
    CURVED_STATUS_SPLIT,
    CURVED_STATUS_WALL,
    EXACT_DEPARTURE_CONTACT_SET,
    EXACT_PATH_LINEAR,
    EXACT_PATH_QUADRATIC,
    EXACT_STATUS_CLEAR,
    EXACT_STATUS_FAILURE,
    EXACT_STATUS_WALL,
    SURFACE_ACTION_EXACT_DEPARTURE,
    SURFACE_ACTION_RESPONSE_ACCELERATION,
    SURFACE_STATE_PENDING,
    SURFACE_STATUS_OK,
    certify_event_point_interiors,
    classify_surface_release_batch,
    locate_curved_first_event_batch,
    locate_exact_first_event_batch,
    prepare_curved_event_batch,
    prepare_exact_event_batch,
)
from chamber_particles.geometry.runtime import (
    canonical_point_contact_position,
    contact_normals_for_candidates,
    points_inside_volume,
    prepare_geometry,
)


def cylinder_geometry(radius: float = 1.0, top_radius: float | None = None, *, height: float = 2.0):
    top = radius if top_radius is None else top_radius
    nodes = np.asarray(
        [[0.0, -height / 2], [radius, -height / 2], [top, height / 2], [0.0, height / 2]]
    )
    boundary = BoundaryData(
        np.asarray([[0, 1], [1, 2], [2, 3]], dtype=np.int64),
        np.asarray([1, 2, 3], dtype=np.int32),
        np.zeros(3, dtype=np.int32),
        np.zeros(3, dtype=np.int32),
        np.full(3, 4, dtype=np.uint8),
        np.zeros(3, dtype=np.int64),
        np.ones(3, dtype=np.int8),
    )
    return prepare_geometry(
        GeometryData(nodes, boundary, ("wall",), quad4=np.asarray([[0, 1, 2, 3]], dtype=np.int64)),
        "axisymmetric_rz",
    )


def exact_event(geometry, position, velocity, end=1.0, acceleration=None, departing=None):
    position = np.asarray(position, dtype=float).reshape(-1, 3)
    velocity = np.asarray(velocity, dtype=float).reshape(-1, 3)
    n = position.shape[0]
    kinds = np.full(
        n, EXACT_PATH_LINEAR if acceleration is None else EXACT_PATH_QUADRATIC, dtype=np.uint8
    )
    batch = prepare_exact_event_batch(
        geometry,
        kinds,
        position,
        velocity,
        np.zeros_like(position)
        if acceleration is None
        else np.asarray(acceleration, dtype=float).reshape(-1, 3),
        start_time_s=np.zeros(n),
        target_time_s=np.full(n, end),
        contact_radius_m=np.zeros(n),
        geometry_rtol=1e-11,
        roundoff_ulps=64,
        certified_departing_facet_id=None
        if departing is None
        else np.asarray(departing, dtype=np.int64),
    )
    return locate_exact_first_event_batch(geometry, batch, candidate_capacity=100)


def test_nonzero_azimuthal_ballistic_cylinder_hit_matches_analytic_geometry():
    geometry = cylinder_geometry()
    result = exact_event(geometry, [[0.3, 0.0, 0.0]], [[0.0, 2.0, 0.0]])
    assert result.status[0] == EXACT_STATUS_WALL
    expected = math.sqrt(1.0 - 0.3**2) / 2.0
    assert abs(result.time_s[0] - expected) <= result.time_budget_s[0]
    np.testing.assert_allclose(result.position_m[0], [0.3, 2 * expected, 0], atol=2e-11)
    np.testing.assert_allclose(result.normal[0], [0.3, 2 * expected, 0], atol=2e-11)
    assert result.candidate_facet_ids.tolist() == [1]


@pytest.mark.parametrize("curved", [False, True])
def test_small_scale_localized_cylinder_hit_preserves_path_derivative(curved):
    geometry = cylinder_geometry(0.02, height=0.01)
    position = np.asarray([[0.015, 0.013, 0.00004]])
    velocity = np.asarray([[0.0, 1.0, 0.006]])
    acceleration = np.asarray([[0.0, 0.0, 0.48]])
    duration = 0.001
    if curved:
        linear = duration * velocity
        quadratic = 0.5 * duration**2 * acceleration
        controls = position[:, None, :] + np.stack(
            [np.zeros_like(linear), linear / 3, (2 * linear + quadratic) / 3, linear + quadratic],
            axis=1,
        )
        batch = prepare_curved_event_batch(
            geometry,
            position,
            velocity,
            controls[:, 3],
            velocity + duration * acceleration,
            position,
            controls[:, 3],
            velocity,
            velocity + duration * acceleration,
            start_time_s=np.zeros(1),
            target_time_s=np.full(1, duration),
            root_interval_s=np.full(1, duration),
            contact_radius_m=np.zeros(1),
            geometry_rtol=1e-12,
            roundoff_ulps=64,
            position_control_origin_m=np.zeros((1, 3)),
            relative_position_control_lower_m=np.nextafter(controls, -np.inf),
            relative_position_control_upper_m=np.nextafter(controls, np.inf),
        )
        result = locate_curved_first_event_batch(geometry, batch, candidate_capacity=100)
        assert result.status[0] == CURVED_STATUS_WALL
    else:
        batch = prepare_exact_event_batch(
            geometry,
            np.asarray([EXACT_PATH_QUADRATIC], dtype=np.uint8),
            position,
            velocity,
            acceleration,
            start_time_s=np.zeros(1),
            target_time_s=np.full(1, duration),
            contact_radius_m=np.zeros(1),
            geometry_rtol=1e-12,
            roundoff_ulps=64,
        )
        result = locate_exact_first_event_batch(geometry, batch, candidate_capacity=100)
        assert result.status[0] == EXACT_STATUS_WALL
    expected_time = math.sqrt(0.02**2 - 0.015**2) - 0.013
    assert abs(result.time_s[0] - expected_time) <= result.time_budget_s[0]
    expected_z = position[0, 2] + velocity[0, 2] * expected_time + 0.24 * expected_time**2
    np.testing.assert_allclose(
        result.position_m[0],
        [0.015, 0.013 + expected_time, expected_z],
        atol=result.position_budget_m[0],
        rtol=0,
    )


def test_xyz_axis_passage_is_clear_and_disk_axis_hit_has_unique_normal():
    geometry = cylinder_geometry()
    result = exact_event(geometry, [[0.4, 0.0, 0.0], [0.0, 0.0, 0.0]], [[-0.8, 0, 0], [0, 0, 2]])
    assert result.status.tolist() == [EXACT_STATUS_CLEAR, EXACT_STATUS_WALL]
    assert result.time_s[1] == pytest.approx(0.5, abs=2e-11)
    np.testing.assert_array_equal(result.normal[1], [0.0, 0.0, 1.0])
    np.testing.assert_array_equal(
        points_inside_volume(geometry, np.asarray([[0.0, 0.0, 0], [-0.4, 0.0, 0]])), [True, True]
    )


def test_quadratic_cylinder_return_checks_path_interior_not_endpoint_chord():
    geometry = cylinder_geometry()
    result = exact_event(
        geometry, [[0.2, 0.0, 0.0]], [[4.0, 0.0, 0.0]], acceleration=[[-8.0, 0, 0]]
    )
    expected = (4.0 - math.sqrt(16.0 - 12.8)) / 8.0
    assert result.status[0] == EXACT_STATUS_WALL
    assert result.time_s[0] == pytest.approx(expected, abs=2e-11)
    assert result.time_s[0] < 0.5


def test_surface_departure_excludes_same_hit_and_finds_opposite_wall():
    geometry = cylinder_geometry()
    result = exact_event(geometry, [[1.0, 0.0, 0.0]], [[-4.0, 0, 0]], departing=[1])
    assert result.status[0] == EXACT_STATUS_WALL
    assert result.time_s[0] == pytest.approx(0.5, abs=2e-11)
    np.testing.assert_allclose(result.normal[0], [-1, 0, 0], atol=2e-11)


def test_tangent_contact_is_not_silently_reported_clear():
    geometry = cylinder_geometry()
    result = exact_event(geometry, [[0.0, 1.0, 0.0]], [[1.0, 0, 0]], end=0.5)
    assert result.status[0] in (EXACT_STATUS_FAILURE, EXACT_STATUS_WALL)


def test_cubic_xyz_path_uses_interior_controls_and_true_earliest_hit():
    geometry = cylinder_geometry()
    # x(t) = 0.2 + 4t - 4t^2, y(t)=0. Endpoint chord never reaches x=1.
    controls = np.asarray([[[0.2, 0, 0], [0.2 + 4 / 3, 0, 0], [0.2 + 4 / 3, 0, 0], [0.2, 0, 0]]])
    batch = prepare_curved_event_batch(
        geometry,
        controls[:, 0],
        np.asarray([[4.0, 0, 0]]),
        controls[:, 3],
        np.asarray([[-4.0, 0, 0]]),
        np.asarray([[0.2, 0, 0]]),
        np.asarray([[1.2, 0, 0]]),
        np.asarray([[-4.0, 0, 0]]),
        np.asarray([[4.0, 0, 0]]),
        start_time_s=np.zeros(1),
        target_time_s=np.ones(1),
        root_interval_s=np.ones(1),
        contact_radius_m=np.zeros(1),
        geometry_rtol=1e-11,
        roundoff_ulps=64,
        position_control_origin_m=np.zeros((1, 3)),
        relative_position_control_lower_m=np.nextafter(controls, -np.inf),
        relative_position_control_upper_m=np.nextafter(controls, np.inf),
    )
    result = locate_curved_first_event_batch(geometry, batch, candidate_capacity=100)
    expected = (4.0 - math.sqrt(16.0 - 12.8)) / 8.0
    assert result.status[0] == CURVED_STATUS_WALL
    assert result.time_s[0] == pytest.approx(expected, abs=2e-11)
    assert result.time_s[0] < 0.5


def test_curved_xyz_enclosure_without_path_derivative_proof_requests_refinement():
    geometry = cylinder_geometry()
    batch = prepare_curved_event_batch(
        geometry,
        np.asarray([[0.3, 0, 0]]),
        np.asarray([[0, 2, 0]]),
        np.asarray([[0.3, 1.2, 0]]),
        np.asarray([[0, 2, 0]]),
        np.asarray([[0.3, 0, 0]]),
        np.asarray([[0.3, 1.2, 0]]),
        np.asarray([[0, 2, 0]]),
        np.asarray([[0, 2, 0]]),
        start_time_s=np.zeros(1),
        target_time_s=np.full(1, 0.6),
        root_interval_s=np.full(1, 0.6),
        contact_radius_m=np.zeros(1),
        geometry_rtol=1e-11,
        roundoff_ulps=64,
    )
    result = locate_curved_first_event_batch(geometry, batch, candidate_capacity=100)
    assert result.status[0] == CURVED_STATUS_SPLIT


def wall_response(law, velocity, *, parameters=None, mu=None, phi=None):
    velocity = np.asarray(velocity, dtype=float).reshape(-1, 3)
    count = velocity.shape[0]
    rule = prepare_boundary_rule(0, 0, law, {} if parameters is None else parameters)
    prepared = prepare_boundary_rules([rule], state_dimension=3)
    return resolve_boundary_responses_batch(
        prepared,
        np.arange(count + 1, dtype=np.int64),
        np.zeros(count, dtype=np.int64),
        np.asarray([7], dtype=np.int32),
        np.asarray([0], dtype=np.int32),
        np.tile([1.0, 0.0, 0.0], (count, 1)),
        velocity,
        np.ones(count),
        np.full(count, 0.6),
        np.full(count, 0.3) if phi is None else phi,
        np.full(count, 0.4) if mu is None else mu,
        np.zeros(count),
        roundoff_ulps=64,
    )


def test_xyz_specular_restitution_and_terminal_wall_meanings():
    velocity = [[4.0, 3.0, 2.0]]
    reflected = wall_response("specular", velocity)
    assert reflected.status[0] == BOUNDARY_STATUS_OK
    assert reflected.outcome[0] == BOUNDARY_OUTCOME_REFLECTED
    np.testing.assert_array_equal(reflected.velocity_post_m_s, [[-4.0, 3.0, 2.0]])
    restitution = wall_response(
        "restitution",
        velocity,
        parameters={"normal_restitution": 0.5, "tangential_restitution": 0.25},
    )
    np.testing.assert_array_equal(restitution.velocity_post_m_s, [[-2.0, 0.75, 0.5]])
    stuck = wall_response("stick", velocity)
    assert stuck.outcome[0] == BOUNDARY_OUTCOME_STUCK
    assert not stuck.remains_active[0]
    np.testing.assert_array_equal(stuck.velocity_post_m_s, [[0.0, 0.0, 0.0]])


def test_xyz_uniform_solid_angle_wall_moments_and_speed_are_independent_oracles():
    n = 20_000
    mu = (np.arange(n) + 0.5) / n
    phi = np.mod(np.arange(n) * (math.sqrt(5) - 1) / 2, 1)
    response = wall_response("isotropic_hemisphere", np.tile([5.0, 0, 0], (n, 1)), mu=mu, phi=phi)
    assert np.all(response.status == BOUNDARY_STATUS_OK)
    np.testing.assert_allclose(np.linalg.norm(response.velocity_post_m_s, axis=1), 5.0, atol=2e-14)
    np.testing.assert_allclose(response.velocity_post_m_s.mean(axis=0), [-2.5, 0, 0], atol=0.001)
    np.testing.assert_allclose(
        np.square(response.velocity_post_m_s).mean(axis=0), [25 / 3] * 3, atol=0.002
    )
    assert np.all(response.velocity_post_m_s[:, 0] < 0.0)


def test_planar_and_solid_angle_scattering_laws_reject_wrong_motion_dimension():
    with pytest.raises(BoundaryLawError, match="requires XYZ"):
        prepare_boundary_rules([prepare_boundary_rule(0, 0, "isotropic_hemisphere", {})])
    with pytest.raises(BoundaryLawError, match="supported 3D"):
        prepare_boundary_rules([prepare_boundary_rule(0, 0, "isotropic", {})], state_dimension=3)


def test_conical_facet_hit_has_xyz_normal_and_correct_finite_meridian():
    geometry = cylinder_geometry(1.0, 2.0)
    result = exact_event(geometry, [[0.4, 0, 0]], [[0, 2.0, 0]])
    expected = math.sqrt(1.5**2 - 0.4**2) / 2.0
    assert result.status[0] == EXACT_STATUS_WALL
    assert result.time_s[0] == pytest.approx(expected, abs=3e-11)
    radius = math.hypot(result.position_m[0, 0], result.position_m[0, 1])
    expected_normal = np.asarray(
        [
            2 / math.sqrt(5) * result.position_m[0, 0] / radius,
            2 / math.sqrt(5) * result.position_m[0, 1] / radius,
            -1 / math.sqrt(5),
        ]
    )
    np.testing.assert_allclose(result.normal[0], expected_normal, atol=2e-15)


def test_revolved_corner_projection_and_incident_normals_preserve_azimuth():
    geometry = cylinder_geometry()
    angle = 0.7
    radial_direction = np.asarray([math.cos(angle), math.sin(angle), 0.0])
    position = radial_direction * 0.3
    velocity = radial_direction * 0.7 + [0.0, 0.0, 1.0]
    result = exact_event(geometry, position, velocity, end=1.1)
    assert result.status[0] == EXACT_STATUS_WALL
    assert set(result.candidate_facet_ids.tolist()) == {1, 2}
    projected, residual = canonical_point_contact_position(
        geometry,
        result.position_m[0],
        tuple(result.candidate_facet_ids.tolist()),
        int(result.primary_facet_id[0]),
        position_budget_m=float(result.position_budget_m[0]),
    )
    assert residual <= result.position_budget_m[0]
    assert not projected.flags.writeable
    np.testing.assert_allclose(
        projected, radial_direction + np.asarray([0.0, 0.0, 1.0]), atol=2e-15
    )
    normals = contact_normals_for_candidates(
        geometry,
        projected[None, :],
        np.zeros(1),
        result.candidate_offsets,
        result.candidate_facet_ids,
    )
    np.testing.assert_allclose(normals, [radial_direction, [0, 0, 1]], atol=2e-15)


def test_xyz_surface_release_uses_radial_curvature_and_certifies_inward_departure():
    geometry = cylinder_geometry()
    result = classify_surface_release_batch(
        geometry,
        np.full(2, SURFACE_STATE_PENDING, dtype=np.uint8),
        np.ones(2, dtype=np.int64),
        np.asarray([[1.0, 0, 0], [1.0, 0, 0]]),
        np.asarray([[0.0, 2.0, 0], [-1.0, 0, 0]]),
        np.zeros(2),
        None,
        np.zeros(2),
        interval_s=0.1,
        curved_event_path=False,
        geometry_rtol=1e-11,
        roundoff_ulps=64,
    )
    assert result.status.tolist() == [SURFACE_STATUS_OK, SURFACE_STATUS_OK]
    assert result.action.tolist() == [
        SURFACE_ACTION_RESPONSE_ACCELERATION,
        SURFACE_ACTION_EXACT_DEPARTURE,
    ]
    assert result.departure_facet_id[1] == EXACT_DEPARTURE_CONTACT_SET


def test_xyz_initial_interior_certificate_uses_radius_and_axial_coordinate():
    geometry = cylinder_geometry()
    position = np.asarray([[-0.3, 0.4, 0.0], [0.0, 0.0, 1.0]])
    result = certify_event_point_interiors(
        geometry,
        position,
        np.asarray([[1.0, 2.0, 3.0], [0, 0, 0]]),
        np.zeros(2),
        np.ones(2, dtype=bool),
        np.ones(2, dtype=bool),
        interval_s=0.1,
        geometry_rtol=1e-11,
        roundoff_ulps=64,
    )
    np.testing.assert_array_equal(result, [True, False])


def test_rotated_cylinder_reflection_continues_actual_remainder_without_second_hit():
    geometry = cylinder_geometry()
    angle = 0.8
    rotation = np.asarray(
        [
            [math.cos(angle), -math.sin(angle), 0.0],
            [math.sin(angle), math.cos(angle), 0.0],
            [0, 0, 1],
        ]
    )
    start = rotation @ np.asarray([0.3, 0, 0.1])
    velocity = rotation @ np.asarray([0.0, 2.0, 0.3])
    first = exact_event(geometry, start, velocity, end=0.6)
    assert first.status[0] == EXACT_STATUS_WALL
    canonical, _residual = canonical_point_contact_position(
        geometry,
        first.position_m[0],
        tuple(first.candidate_facet_ids.tolist()),
        int(first.primary_facet_id[0]),
        position_budget_m=float(first.position_budget_m[0]),
    )
    normal = np.asarray([canonical[0], canonical[1], 0.0])
    post_velocity = velocity - 2.0 * np.dot(velocity, normal) * normal
    remainder = 0.6 - float(first.time_s[0])
    continued = exact_event(geometry, canonical, post_velocity, end=remainder, departing=[1])
    assert continued.status[0] == EXACT_STATUS_CLEAR
    unknown_departure = exact_event(geometry, canonical, post_velocity, end=remainder)
    assert unknown_departure.status[0] == EXACT_STATUS_FAILURE


def test_corner_departure_certifies_all_incident_facets_from_shared_canonical_node():
    geometry = cylinder_geometry()
    position = np.asarray([1.0, 0.0, 1.0])
    velocity = np.asarray([-1.0, 0.0, -0.7])
    for primary in (1, 2, EXACT_DEPARTURE_CONTACT_SET):
        continued = exact_event(geometry, position, velocity, end=0.1, departing=[primary])
        assert continued.status[0] == EXACT_STATUS_CLEAR


def test_xyz_durable_departure_marker_keeps_contact_set_without_source_facet():
    from chamber_particles.events import SURFACE_STATE_DEPARTURE

    result = classify_surface_release_batch(
        cylinder_geometry(),
        np.asarray([SURFACE_STATE_DEPARTURE], dtype=np.uint8),
        np.asarray([-1], dtype=np.int64),
        np.asarray([[1.0, 0, 0]]),
        np.asarray([[-1.0, 0, 0]]),
        np.zeros(1),
        None,
        np.asarray([0.25]),
        interval_s=0.1,
        curved_event_path=False,
        geometry_rtol=1e-11,
        roundoff_ulps=64,
    )
    assert result.action[0] == SURFACE_ACTION_EXACT_DEPARTURE
    assert result.departure_facet_id[0] == EXACT_DEPARTURE_CONTACT_SET
