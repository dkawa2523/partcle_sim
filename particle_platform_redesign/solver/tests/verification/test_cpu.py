"""Verification of the bounded resident CPU execution plan."""

import numpy as np
import pytest

from chamber_particles.cpu import (
    ParticleState,
    early_memory_requirement_bytes,
    plan_cpu_memory,
)


@pytest.mark.parametrize("dimension", [2, 3])
def test_resident_and_checkpoint_layout_follow_the_motion_width(dimension: int) -> None:
    state = ParticleState.allocate(7, dimension)
    for array in state.columns().values():
        array.fill(0)
    assert state.position_m.shape == (7, dimension)
    assert state.exact_origin_velocity_m_s.shape == (7, dimension)
    assert sum(array.nbytes for array in state.columns().values()) == ParticleState.bytes_for(
        7, dimension
    )
    snapshot = state.persistent()
    snapshot.validate(7, dimension)
    with pytest.raises(ValueError, match="invalid layout"):
        snapshot.validate(7, 5 - dimension)
    state.position_m[0, -1] = np.inf
    with pytest.raises(ValueError, match="finite"):
        snapshot.validate(7, dimension)


def test_early_memory_gate_keeps_prepare_and_run_phase_peaks_separate() -> None:
    """An early lower bound must not reject a feasible final microtile plan."""

    particle_count = 100_000
    limit_bytes = 50 * 1024 * 1024
    canonical_data_bytes = 10_000_104
    schedule_bytes = particle_count * 128
    physics_runtime_bytes = particle_count * 16

    early_bytes = early_memory_requirement_bytes(
        canonical_data_bytes=canonical_data_bytes,
        particle_count=particle_count,
        requires_stage_evaluation=False,
        writer_reserve_bytes=3 * 1024 * 1024,
    )
    plan = plan_cpu_memory(
        limit_bytes=limit_bytes,
        particle_count=particle_count,
        canonical_data_bytes=canonical_data_bytes,
        prepared_geometry_bytes=0,
        particle_schedule_bytes=schedule_bytes,
        physics_runtime_bytes=physics_runtime_bytes,
        probe_index_bytes=0,
        output_buffer_bytes=0,
        writer_reserve_bytes=3 * 1024 * 1024,
        requires_stage_evaluation=False,
    )

    assert early_bytes <= plan.planned_bytes <= limit_bytes
    assert 0 < plan.slab_particles < particle_count


def test_stage_evaluated_early_gate_remains_a_lower_bound() -> None:
    """Model-specific runtime bytes belong to the authoritative final plan."""

    particle_count = 1_000_000
    limit_bytes = 384 * 1024 * 1024
    canonical_data_bytes = 1_000_000

    early_bytes = early_memory_requirement_bytes(
        canonical_data_bytes=canonical_data_bytes,
        particle_count=particle_count,
        requires_stage_evaluation=True,
        writer_reserve_bytes=3 * 1024 * 1024,
    )
    plan = plan_cpu_memory(
        limit_bytes=limit_bytes,
        particle_count=particle_count,
        canonical_data_bytes=canonical_data_bytes,
        prepared_geometry_bytes=1_000,
        particle_schedule_bytes=particle_count * 128,
        physics_runtime_bytes=particle_count * 32,
        probe_index_bytes=0,
        output_buffer_bytes=0,
        writer_reserve_bytes=3 * 1024 * 1024,
        requires_stage_evaluation=True,
    )

    assert early_bytes <= plan.planned_bytes <= limit_bytes
    assert 0 < plan.slab_particles < particle_count


def test_memory_plan_owns_one_bounded_slab() -> None:
    plan = plan_cpu_memory(
        limit_bytes=128 * 1024 * 1024,
        particle_count=100,
        canonical_data_bytes=1_000,
        prepared_geometry_bytes=2_000,
        particle_schedule_bytes=12_000,
        physics_runtime_bytes=3_200,
        probe_index_bytes=0,
        output_buffer_bytes=0,
        writer_reserve_bytes=3 * 1024 * 1024,
        requires_stage_evaluation=True,
        geometry_query_scratch_bytes=4 * 256 * 8,
        replay_work_bytes=2_048,
        dense_path_bytes_per_particle=176,
        event_work_bytes_per_particle=64,
        certificate_work_bytes_per_particle=1_320,
        release_work_bytes_per_particle=96,
        event_candidate_capacity=256,
        event_staging_capacity=128,
        event_staging_bytes_per_row=490,
        event_staging_fixed_bytes=2 * 256 * 8 + 16,
        failure_staging_bytes_per_particle=52,
        stage_composition_work_bytes_per_particle=196,
    )

    manifest = plan.as_manifest()
    components = manifest["components"]
    assert isinstance(components, dict)
    assert plan.slab_particles == manifest["slab_particles"] == 100
    assert components["slab_stage_composition_work"] == 100 * 196
    assert components["active_index"] == 100 * 8
    assert components["slab_proposal_scratch"] == (
        plan.slab_particles * plan.scratch_bytes_per_particle
    )
    assert components["slab_event_work"] == (
        plan.slab_particles * plan.event_work_bytes_per_particle
    )
    assert components["slab_dense_path"] == (
        plan.slab_particles * plan.dense_path_bytes_per_particle
    )
    assert plan.dense_path_bytes_per_particle == 176
    assert plan.event_work_bytes_per_particle == 64
    assert components["slab_certificate_work"] == (
        plan.slab_particles * plan.certificate_work_bytes_per_particle
    )
    assert plan.certificate_work_bytes_per_particle == 1_320
    assert components["slab_release_work"] == (
        plan.slab_particles * plan.release_work_bytes_per_particle
    )
    assert plan.release_work_bytes_per_particle == 96
    assert plan.event_candidate_capacity == manifest["event_candidate_capacity"] == 256
    assert plan.event_staging_capacity == manifest["event_staging_capacity"] == 128
    assert plan.event_staging_bytes_per_row == 490
    assert plan.event_staging_fixed_bytes == 2 * plan.event_candidate_capacity * 8 + 16
    assert plan.failure_staging_bytes_per_particle == 52
    assert components["slab_event_staging"] == (
        plan.event_staging_fixed_bytes + plan.slab_particles * plan.event_staging_bytes_per_row
    )
    assert components["slab_failure_staging"] == (
        plan.slab_particles * plan.failure_staging_bytes_per_particle
    )
    assert components["geometry_query_scratch"] == 4 * plan.event_candidate_capacity * 8
    assert plan.replay_work_bytes == components["replay_work"] == 2_048
    assert plan.run_peak_bytes == sum(components.values()) <= plan.limit_bytes


def test_memory_plan_counts_spatial_index_build_work_only_in_prepare_peak() -> None:
    baseline = plan_cpu_memory(
        limit_bytes=128 * 1024 * 1024,
        particle_count=100,
        canonical_data_bytes=1_000,
        prepared_geometry_bytes=2_000,
        particle_schedule_bytes=12_000,
        physics_runtime_bytes=3_200,
        field_runtime_bytes=4_000,
        probe_index_bytes=0,
        output_buffer_bytes=0,
        writer_reserve_bytes=0,
        requires_stage_evaluation=False,
    )
    geometry_transient_bytes = 51_200
    field_transient_bytes = 25_600
    indexed = plan_cpu_memory(
        limit_bytes=128 * 1024 * 1024,
        particle_count=100,
        canonical_data_bytes=1_000,
        prepared_geometry_bytes=2_000,
        particle_schedule_bytes=12_000,
        physics_runtime_bytes=3_200,
        field_runtime_bytes=4_000,
        geometry_preparation_transient_bytes=geometry_transient_bytes,
        field_preparation_transient_bytes=field_transient_bytes,
        probe_index_bytes=0,
        output_buffer_bytes=0,
        writer_reserve_bytes=0,
        requires_stage_evaluation=False,
    )

    assert indexed.prepare_peak_bytes > baseline.prepare_peak_bytes
    assert indexed.run_peak_bytes == baseline.run_peak_bytes
    assert indexed.geometry_preparation_transient_bytes == geometry_transient_bytes
    assert indexed.field_preparation_transient_bytes == field_transient_bytes
    assert indexed.as_manifest()["geometry_preparation_transient_bytes"] == (
        geometry_transient_bytes
    )
    assert indexed.as_manifest()["field_preparation_transient_bytes"] == field_transient_bytes


def test_memory_plan_reports_when_minimum_event_capacity_leaves_no_slab_row() -> None:
    arguments = {
        "limit_bytes": 67_500,
        "particle_count": 10,
        "canonical_data_bytes": 0,
        "prepared_geometry_bytes": 0,
        "particle_schedule_bytes": 0,
        "physics_runtime_bytes": 0,
        "probe_index_bytes": 0,
        "output_buffer_bytes": 0,
        "writer_reserve_bytes": 0,
        "requires_stage_evaluation": False,
    }

    baseline = plan_cpu_memory(**arguments)
    plan = plan_cpu_memory(
        **arguments,
        geometry_query_scratch_bytes=4 * 5 * 8,
        event_candidate_capacity=5,
        event_staging_capacity=2,
        event_staging_bytes_per_row=490,
        event_staging_fixed_bytes=2 * 5 * 8 + 16,
        failure_staging_bytes_per_particle=52,
    )

    assert baseline.slab_particles > 0
    assert plan.slab_particles == 0
    assert plan.planned_bytes <= plan.limit_bytes


@pytest.mark.parametrize("workers", [2, 4, 8, 20])
def test_process_plan_distributes_fewer_active_particles_without_extra_scratch(
    workers: int,
) -> None:
    particle_count = 64_000
    plan = plan_cpu_memory(
        limit_bytes=512 * 1024 * 1024,
        particle_count=particle_count,
        canonical_data_bytes=1_000,
        prepared_geometry_bytes=2_000,
        particle_schedule_bytes=particle_count * 128,
        physics_runtime_bytes=particle_count * 32,
        probe_index_bytes=0,
        output_buffer_bytes=0,
        writer_reserve_bytes=3 * 1024 * 1024,
        requires_stage_evaluation=True,
        geometry_query_scratch_bytes=4 * 256 * 8,
        event_staging_fixed_bytes=2 * 256 * 8 + 16,
        event_staging_bytes_per_row=490,
        failure_staging_bytes_per_particle=52,
        worker_count=workers,
    )

    for active_count in (particle_count, 3_200, 20):
        width = plan.active_slab_particles(active_count)
        assert 0 < width <= plan.slab_particles
        tasks = (active_count + width - 1) // width
        assert tasks >= min(active_count, workers)
        if active_count >= 16 * workers:
            assert tasks >= 3 * workers
    assert plan.active_slab_particles(0) == 0
    assert plan.run_peak_bytes == sum(plan.components.values()) <= plan.limit_bytes
    assert plan.components["process_private_query"] == (workers + 1) * 4 * 256 * 8
    assert plan.components["process_private_scratch_and_handoff"] == (workers + 1) * sum(
        value for name, value in plan.components.items() if name.startswith("slab_")
    )
    assert plan.components["process_handoff_serialization"] == workers * (
        2 * 256 * 8 + 16 + plan.slab_particles * (490 + 52 + 8)
    )
