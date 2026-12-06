"""Coordinate parent clocks, releases, checkpoints and the single result writer."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, replace
from os import PathLike

import numpy as np

from .boundaries import (
    BoundaryRule,
)
from .case import CASE_FORMAT_VERSION, SimulationCase
from .cpu import (
    CPU_RUNTIME_LAYOUT_REVISION,
    MEMORY_PLAN_REVISION,
    ActiveIndex,
    ParticleState,
)
from .errors import EngineError
from .events import (
    SURFACE_STATE_PENDING,
    SURFACE_STATE_RESOLVED,
)
from .execution import (
    ProcessTeam,
)
from .lifecycle import ACTIVE, ESCAPED, FAILED, HELD, PENDING, STUCK
from .output import (
    CHECKPOINT_SCHEMA_VERSION,
    RESULT_ALGORITHM_REVISION,
    RESULT_SCHEMA_VERSION,
    CheckpointState,
    FinalParticles,
    LifecycleSeries,
    ProbeFrame,
    ReleaseEvents,
    ResultBoundaryCondition,
    ResultContext,
    ResultPeriodicPair,
    ResultSource,
    ResultTopology,
    ResultWriter,
    RunSummary,
    TrajectoryFrame,
    make_result_context,
)
from .preparation import PreparedRun, prepare_run
from .rng import (
    WALL_MAXWELL_DIFFUSE_STREAM,
    WALL_MAXWELL_NORMAL_STREAM,
    WALL_MAXWELL_TANGENTIAL_STREAM,
    WALL_PROBABILISTIC_STICK_STREAM,
)
from .sources import (
    RELEASE_SCAN_BATCH_SIZE,
    ParticleSchedule,
    release_stop,
)
from .time_grid import MacroGrid
from .transport import (
    _FAILURE_REASON_NAMES,
    PreparedTransport,
    _EventStatistics,
    _ReplayBuffer,
)

type _PathInput = str | PathLike[str]


DURABLE_COMMIT_CADENCE_REVISION = "cumulative_solver_work_v1"


_DURABLE_COMMIT_MINIMUM_WORK = 1 << 20


_DURABLE_COMMIT_WORK_PER_PARTICLE = 128


@dataclass(slots=True)
class _RunState(ParticleState):
    """Accepted physical state with parent-owned clocks and cursors."""

    active_index: ActiveIndex
    release_cursor: int
    frame_cursor: int
    probe_cursor: int
    macro_step_count: int
    macro_start_s: float
    event_statistics: _EventStatistics


def run_simulation(case: SimulationCase, output: _PathInput, *, workers: int = 1) -> RunSummary:
    """Run or resume the selected production profile and publish one complete result."""

    run = prepare_run(case, workers=workers)
    prepared = run.transport
    schedule = prepared.schedule
    count = schedule.particle_count
    commit_work_threshold = _durable_commit_work_threshold(count)
    with ResultWriter(output, count, _resume_identity(run)) as writer:
        if writer.completed_summary is not None:
            return writer.completed_summary
        if not writer.context_initialized:
            writer.initialize_context(_result_context(case))
        state = _restore_or_initialize_run_state(run, writer.resume_state)
        epoch_start_work = _durable_commit_work(state)
        epoch_open = False
        try:
            with ProcessTeam(
                prepared,
                state,
                state.active_index,
                state.event_statistics,
                memory_plan=run.memory_plan,
                probe_particle_index=run.probe_particle_index,
            ) as team:
                prepared = team.prepared
                run = replace(run, transport=prepared, memory_plan=team.memory_plan)
                macro_grid = MacroGrid(
                    case.spec.time.start_s,
                    case.spec.time.end_s,
                    case.spec.time.dt_s,
                    run.field_time_split_s,
                )
                while state.macro_start_s < case.spec.time.end_s:
                    if not epoch_open:
                        writer.begin_epoch()
                        epoch_open = True
                    macro_start = state.macro_start_s
                    macro_end = macro_grid.next_end(state.macro_step_count, macro_start)
                    if macro_end <= macro_start:
                        raise EngineError("macro-step time no longer advances at float64 precision")

                    released, state.release_cursor = _activate_releases(
                        writer,
                        schedule,
                        state.release_cursor,
                        macro_end,
                        run.memory_plan.slab_particles,
                        state.active,
                        state.lifecycle,
                        state.event_ordinal,
                    )
                    state.active_index.add(released)

                    frame_stop = _frame_stop(
                        run.frame_times_s,
                        state.frame_cursor,
                        macro_end,
                    )
                    probe_stop = _frame_stop(
                        run.probe_times_s,
                        state.probe_cursor,
                        macro_end,
                    )
                    frame_batch_times_s = run.frame_times_s[state.frame_cursor : frame_stop]
                    probe_batch_times_s = run.probe_times_s[state.probe_cursor : probe_stop]
                    replay_times_s = tuple(
                        sorted(set(frame_batch_times_s) | set(probe_batch_times_s))
                    )
                    replay = team.allocate_replay(
                        replay_times_s,
                        include_all_particles=bool(frame_batch_times_s),
                    )
                    team.advance(state.macro_step_count, macro_start, macro_end, replay, writer)
                    state.active_index.compact(state.active)
                    _finalize_replay_buffer(
                        replay,
                        schedule,
                        state.position_m,
                        state.velocity_m_s,
                        state.charge_number,
                        state.lifecycle,
                        state.terminal_time_s,
                    )

                    while state.frame_cursor < frame_stop:
                        writer.write_frame(
                            _frame_from_replay(
                                run.frame_times_s[state.frame_cursor],
                                schedule,
                                replay,
                            )
                        )
                        state.frame_cursor += 1

                    while state.probe_cursor < probe_stop:
                        writer.write_probe(
                            _probe_from_replay(
                                run.probe_times_s[state.probe_cursor],
                                run.probe_particle_index,
                                schedule,
                                replay,
                            )
                        )
                        state.probe_cursor += 1

                    del replay
                    team.release_replay()
                    writer.write_lifecycle_series(_lifecycle_series_at(macro_end, state.lifecycle))
                    state.macro_start_s = macro_end
                    state.macro_step_count += 1
                    completed_work = _durable_commit_work(state)
                    if (
                        completed_work - epoch_start_work >= commit_work_threshold
                        or macro_end >= case.spec.time.end_s
                    ):
                        writer.commit_epoch(_checkpoint_state(prepared, state))
                        epoch_open = False
                        epoch_start_work = completed_work

                team.finish()
                _validate_completed_run_state(run, state)
                final = _final_particles(
                    schedule,
                    state.position_m,
                    state.velocity_m_s,
                    state.charge_number,
                    state.lifecycle,
                    state.failure_reason_code,
                    case.spec.time.end_s,
                )
                return writer.finalize(
                    final,
                    _manifest(
                        run,
                        state.lifecycle,
                        state.failure_reason_code,
                        state.event_statistics,
                    ),
                    macro_step_count=state.macro_step_count,
                )
        except ValueError as error:
            raise EngineError(str(error)) from error


def _result_context(case: SimulationCase) -> ResultContext:
    """Bind immutable result interpretation without copying fields or sources."""
    tables = {table.name: table for table in case.data.sources}
    specification = case.spec.topology
    topology = (
        None
        if specification is None
        else ResultTopology(
            specification.model,
            specification.field_match_rtol,
            tuple(
                ResultPeriodicPair(
                    pair.first_boundary_group,
                    pair.second_boundary_group,
                    pair.first_to_second_m,
                )
                for pair in specification.pairs
            ),
        )
    )
    return make_result_context(
        case.data,
        case_file_hash=case.case_file_hash,
        data_content_hash=case.content_hash,
        motion_mode=case.spec.motion.mode,
        sources=tuple(
            ResultSource(
                index,
                source.name,
                str(source.parameters["table"]),
                source.kind,
                int(tables[str(source.parameters["table"])].particle_id.size),
                tables[str(source.parameters["table"])].weight_meaning,
            )
            for index, source in enumerate(case.spec.sources)
        ),
        boundaries=tuple(
            ResultBoundaryCondition(
                rule.boundary_group,
                rule.priority,
                rule.law,
                rule.contact_geometry,
                json.dumps(rule.parameters, default=dict, sort_keys=True, allow_nan=False),
            )
            for rule in case.spec.boundaries
        ),
        topology=topology,
    )


def _durable_commit_work_threshold(particle_count: int) -> int:
    """Resolve the deterministic amount of solver work retained per epoch."""

    return max(
        _DURABLE_COMMIT_MINIMUM_WORK,
        _DURABLE_COMMIT_WORK_PER_PARTICLE * particle_count,
    )


def _durable_commit_work(state: _RunState) -> int:
    """Return cumulative solver work from counters already owned by checkpoints."""

    statistics = state.event_statistics
    return (
        state.macro_step_count
        + statistics.accepted_particle_pieces
        + statistics.candidate_queries
        + statistics.refinements
    )


def _durable_commit_cadence(particle_count: int) -> dict[str, object]:
    """Describe the resolved cadence shared by the manifest and resume identity."""

    return {
        "revision": DURABLE_COMMIT_CADENCE_REVISION,
        "work_threshold": _durable_commit_work_threshold(particle_count),
        "work_components": [
            "macro_step_count",
            "accepted_particle_pieces",
            "candidate_queries",
            "refinements",
        ],
        "barrier": "accepted_macro_step",
    }


def _resume_identity(run: PreparedRun) -> dict[str, object]:
    """Project prepared facts with source identity and persistence/layout owners."""

    case, prepared, facts = run.case, run.transport, run.facts
    particle_bytes = memoryview(prepared.schedule.particle_id).cast("B")
    return {
        **facts.revision_document(),
        "case_file_hash": case.case_file_hash,
        "data_content_hash": case.content_hash,
        "case_schema_version": CASE_FORMAT_VERSION,
        "result_schema_version": RESULT_SCHEMA_VERSION,
        "checkpoint_schema_version": CHECKPOINT_SCHEMA_VERSION,
        "result_algorithm_revision": RESULT_ALGORITHM_REVISION,
        "durable_commit_cadence": _durable_commit_cadence(prepared.schedule.particle_count),
        "cpu_runtime_layout_revision": CPU_RUNTIME_LAYOUT_REVISION,
        "memory_plan_revision": MEMORY_PLAN_REVISION,
        "field_time_split_s": list(run.field_time_split_s),
        "brownian_coefficient_policy": facts.brownian["coefficient_policy"],
        "brownian_interval_tree_depth": facts.brownian["interval_tree_depth"],
        "brownian_adaptive_max_depth": facts.brownian["adaptive_max_depth"],
        "coordinate_system": facts.coordinate_system,
        "motion_mode": facts.motion_mode,
        "resolved_integrator": facts.integrator,
        "resolved_backend": facts.backend,
        "resolved_physics_models": facts.model_document(),
        "particle_count": prepared.schedule.particle_count,
        "particle_id_sha256": hashlib.sha256(particle_bytes).hexdigest(),
    }


def _restore_or_initialize_run_state(
    run: PreparedRun,
    checkpoint: CheckpointState | None,
) -> _RunState:
    prepared = run.transport
    if checkpoint is None:
        return _initial_run_state(prepared)
    count = prepared.schedule.particle_count
    _validate_checkpoint_layout(checkpoint, count)
    active, active_index = _restore_active_index(checkpoint, count)
    _restore_field_cell_hint(prepared, checkpoint, count)
    _validate_checkpoint_cursors(run, checkpoint)
    return _RunState(
        **checkpoint.particles.columns(),
        active=active,
        active_index=active_index,
        release_cursor=checkpoint.release_cursor,
        frame_cursor=checkpoint.frame_cursor,
        probe_cursor=checkpoint.probe_cursor,
        macro_step_count=checkpoint.macro_step_count,
        macro_start_s=checkpoint.macro_time_s,
        event_statistics=_EventStatistics(
            accepted_particle_pieces=checkpoint.accepted_particle_pieces,
            candidate_queries=checkpoint.candidate_queries,
            refinements=checkpoint.refinements,
            maximum_refinement_depth=checkpoint.maximum_refinement_depth,
            wall_interactions=checkpoint.wall_interactions,
            residual_splits=checkpoint.residual_splits,
            axis_crossings=checkpoint.axis_crossings,
        ),
    )


def _initial_run_state(prepared: PreparedTransport) -> _RunState:
    schedule = prepared.schedule
    count = schedule.particle_count
    particles = ParticleState.initialize(
        schedule.position_m,
        schedule.velocity_m_s,
        schedule.charge_number,
        schedule.release_time_s,
        schedule.source_facet_id,
        pending_lifecycle=PENDING,
        pending_surface=int(SURFACE_STATE_PENDING),
        resolved_surface=int(SURFACE_STATE_RESOLVED),
    )
    return _RunState(
        **particles.columns(),
        active_index=ActiveIndex.allocate(count),
        release_cursor=0,
        frame_cursor=0,
        probe_cursor=0,
        macro_step_count=0,
        macro_start_s=prepared.time.start_s,
        event_statistics=_EventStatistics(),
    )


def _validate_checkpoint_layout(checkpoint: CheckpointState, count: int) -> None:
    try:
        checkpoint.particles.validate(count)
    except ValueError as error:
        raise EngineError(str(error)) from error
    if not math.isfinite(checkpoint.macro_time_s) or checkpoint.macro_step_count < 0:
        raise EngineError("checkpoint macro boundary is invalid")


def _restore_active_index(
    checkpoint: CheckpointState,
    count: int,
) -> tuple[np.ndarray, ActiveIndex]:
    rows = checkpoint.active_particle_index
    try:
        ActiveIndex.validate_rows(rows, count)
    except ValueError as error:
        raise EngineError(str(error)) from error
    active = np.zeros(count, dtype=np.bool_)
    active[rows] = True
    if not np.array_equal(active, checkpoint.particles.lifecycle == ACTIVE):
        raise EngineError("checkpoint active index does not match particle lifecycle")
    active_index = ActiveIndex.allocate(count)
    active_index.add(rows)
    return active, active_index


def _restore_field_cell_hint(
    prepared: PreparedTransport,
    checkpoint: CheckpointState,
    count: int,
) -> None:
    resident = prepared.dynamics.last_field_cell
    saved = checkpoint.last_field_cell
    if resident is None:
        if saved is not None:
            raise EngineError("checkpoint unexpectedly contains field-cell hints")
        return
    if saved is None or saved.shape != (count,) or saved.dtype != np.dtype("<i8"):
        raise EngineError("checkpoint field-cell hints have an invalid layout")
    resident[:] = saved


def _validate_checkpoint_cursors(
    run: PreparedRun,
    checkpoint: CheckpointState,
) -> None:
    prepared = run.transport
    time = prepared.time
    if not time.start_s <= checkpoint.macro_time_s <= time.end_s:
        raise EngineError("checkpoint macro time lies outside the run interval")
    expected_release = release_stop(
        prepared.schedule,
        0,
        checkpoint.macro_time_s,
        RELEASE_SCAN_BATCH_SIZE,
    )
    expected_frame = _frame_stop(run.frame_times_s, 0, checkpoint.macro_time_s)
    expected_probe = _frame_stop(run.probe_times_s, 0, checkpoint.macro_time_s)
    if checkpoint.release_cursor != expected_release:
        raise EngineError("checkpoint release cursor does not match its macro time")
    if checkpoint.frame_cursor != expected_frame or checkpoint.probe_cursor != expected_probe:
        raise EngineError("checkpoint output cursor does not match its macro time")


def _checkpoint_state(prepared: PreparedTransport, state: _RunState) -> CheckpointState:
    statistics = state.event_statistics
    return CheckpointState(
        macro_time_s=state.macro_start_s,
        macro_step_count=state.macro_step_count,
        release_cursor=state.release_cursor,
        frame_cursor=state.frame_cursor,
        probe_cursor=state.probe_cursor,
        particles=state.persistent(),
        active_particle_index=state.active_index.rows,
        last_field_cell=prepared.dynamics.last_field_cell,
        accepted_particle_pieces=statistics.accepted_particle_pieces,
        candidate_queries=statistics.candidate_queries,
        refinements=statistics.refinements,
        maximum_refinement_depth=statistics.maximum_refinement_depth,
        wall_interactions=statistics.wall_interactions,
        residual_splits=statistics.residual_splits,
        axis_crossings=statistics.axis_crossings,
    )


def _validate_completed_run_state(run: PreparedRun, state: _RunState) -> None:
    prepared = run.transport
    if state.frame_cursor != len(run.frame_times_s):
        raise EngineError("not every requested trajectory frame was emitted")
    if state.probe_cursor != len(run.probe_times_s):
        raise EngineError("not every requested particle probe was emitted")
    if state.release_cursor != prepared.schedule.particle_count or bool(
        (state.lifecycle == PENDING).any()
    ):
        raise EngineError("not every validated particle was released by the run end")


def _frame_stop(frame_times_s: tuple[float, ...], cursor: int, macro_end_s: float) -> int:
    """Return the first requested frame strictly after this macro step."""

    stop = cursor
    while stop < len(frame_times_s) and frame_times_s[stop] <= macro_end_s:
        stop += 1
    return stop


def _activate_releases(
    writer: ResultWriter,
    schedule: ParticleSchedule,
    cursor: int,
    macro_end: float,
    batch_size: int,
    active: np.ndarray,
    lifecycle: np.ndarray,
    event_ordinal: np.ndarray,
) -> tuple[np.ndarray, int]:
    """Publish and activate the release cohort belonging to one macro step."""

    stop = release_stop(schedule, cursor, macro_end, batch_size)
    released = schedule.release_order[cursor:stop]
    if released.size:
        for begin in range(0, released.size, batch_size):
            cohort = released[begin : begin + batch_size]
            writer.write_release_events(
                ReleaseEvents(
                    time_s=schedule.release_time_s[cohort],
                    particle_id=schedule.particle_id[cohort],
                    event_ordinal=event_ordinal[cohort],
                    source_id=schedule.source_id[cohort],
                )
            )
        active[released] = True
        lifecycle[released] = ACTIVE
    return released, stop


def _finalize_replay_buffer(
    replay: _ReplayBuffer,
    schedule: ParticleSchedule,
    position_m: np.ndarray,
    velocity_m_s: np.ndarray,
    charge_number: np.ndarray,
    lifecycle: np.ndarray,
    terminal_time_s: np.ndarray,
) -> None:
    """Apply terminal states and verify every eligible requested slot."""

    rows = replay.particle_index
    for time_row, requested_time_s in enumerate(replay.time_s):
        unavailable = ((lifecycle[rows] == ESCAPED) | (lifecycle[rows] == FAILED)) & (
            terminal_time_s[rows] <= requested_time_s
        )
        eligible = (schedule.release_time_s[rows] <= requested_time_s) & ~unavailable
        retained = ((lifecycle[rows] == STUCK) | (lifecycle[rows] == HELD)) & (
            terminal_time_s[rows] <= requested_time_s
        )
        retained_rows = np.flatnonzero(retained).astype("<i8", copy=False)
        particles = rows[retained_rows]
        replay.position_m[time_row, retained_rows] = position_m[particles]
        replay.velocity_m_s[time_row, retained_rows] = velocity_m_s[particles]
        replay.charge_number[time_row, retained_rows] = charge_number[particles]
        replay.presence[time_row, retained_rows] = True
        replay.lifecycle[time_row, retained_rows] = lifecycle[particles]
        replay.presence[time_row, unavailable] = False
        if not np.array_equal(replay.presence[time_row], eligible):
            raise EngineError("trajectory replay did not fill every eligible particle state")
        if not bool(
            np.isfinite(replay.position_m[time_row, eligible]).all()
            and np.isfinite(replay.velocity_m_s[time_row, eligible]).all()
            and np.isfinite(replay.charge_number[time_row, eligible]).all()
        ):
            raise EngineError("trajectory frame contains non-finite particle state")


def _frame_from_replay(
    time_s: float,
    schedule: ParticleSchedule,
    replay: _ReplayBuffer,
    selected_particle_index: np.ndarray | None = None,
) -> TrajectoryFrame:
    """Materialize one requested result row from the completed macro buffer."""

    time_row = int(np.searchsorted(replay.time_s, time_s))
    if time_row >= replay.time_s.size or replay.time_s[time_row] != time_s:
        raise EngineError("requested output time is absent from the replay buffer")
    selected = replay.particle_index if selected_particle_index is None else selected_particle_index
    slots = np.searchsorted(replay.particle_index, selected)
    if bool((slots >= replay.particle_index.size).any()) or not np.array_equal(
        replay.particle_index[slots], selected
    ):
        raise EngineError("requested output particles are absent from the replay buffer")
    present = replay.presence[time_row, slots]
    rows = selected[present]
    slots = slots[present]
    return TrajectoryFrame(
        time_s=time_s,
        particle_id=schedule.particle_id[rows],
        position_m=replay.position_m[time_row, slots],
        velocity_m_s=replay.velocity_m_s[time_row, slots],
        charge_number=replay.charge_number[time_row, slots],
        lifecycle=replay.lifecycle[time_row, slots],
    )


def _probe_from_replay(
    time_s: float,
    particle_index: np.ndarray,
    schedule: ParticleSchedule,
    replay: _ReplayBuffer,
) -> ProbeFrame:
    frame = _frame_from_replay(time_s, schedule, replay, particle_index)
    return ProbeFrame(
        time_s=frame.time_s,
        particle_id=frame.particle_id,
        position_m=frame.position_m,
        velocity_m_s=frame.velocity_m_s,
        charge_number=frame.charge_number,
        lifecycle=frame.lifecycle,
    )


def _lifecycle_series_at(time_s: float, lifecycle: np.ndarray) -> LifecycleSeries:
    return LifecycleSeries(
        time_s=np.asarray([time_s], dtype="<f8"),
        pending=np.asarray([np.count_nonzero(lifecycle == PENDING)], dtype="<u8"),
        active=np.asarray([np.count_nonzero(lifecycle == ACTIVE)], dtype="<u8"),
        stuck=np.asarray([np.count_nonzero(lifecycle == STUCK)], dtype="<u8"),
        held=np.asarray([np.count_nonzero(lifecycle == HELD)], dtype="<u8"),
        escaped=np.asarray([np.count_nonzero(lifecycle == ESCAPED)], dtype="<u8"),
        failed=np.asarray([np.count_nonzero(lifecycle == FAILED)], dtype="<u8"),
    )


def _final_particles(
    schedule: ParticleSchedule,
    position_m: np.ndarray,
    velocity_m_s: np.ndarray,
    charge_number: np.ndarray,
    lifecycle: np.ndarray,
    failure_reason_code: np.ndarray,
    end_s: float,
) -> FinalParticles:
    count = schedule.particle_count
    valid = np.asarray(
        (lifecycle != ESCAPED) & (lifecycle != FAILED),
        dtype="<u1",
    )
    return FinalParticles(
        particle_id=schedule.particle_id,
        source_id=schedule.source_id,
        time_s=np.full(count, end_s, dtype="<f8"),
        position_m=position_m,
        velocity_m_s=velocity_m_s,
        charge_number=charge_number,
        lifecycle=lifecycle,
        kinematics_valid=valid,
        failure_reason_code=failure_reason_code,
        mass_kg=schedule.mass_kg,
        drag_diameter_m=schedule.drag_diameter_m,
        electrostatic_radius_m=schedule.electrostatic_radius_m,
        contact_radius_m=schedule.contact_radius_m,
        displaced_volume_m3=schedule.displaced_volume_m3,
        model_weight=schedule.model_weight,
        material_id=schedule.material_id,
    )


def _resolved_boundary_laws(
    case: SimulationCase, rules: tuple[BoundaryRule, ...]
) -> list[dict[str, object]]:
    """Describe the resolved response and geometric meaning of each boundary."""

    contact_by_group = {rule.boundary_group: rule.contact_geometry for rule in case.spec.boundaries}
    return [
        {
            "group": case.data.geometry.group_names[rule.group_id],
            "contact_geometry": contact_by_group[case.data.geometry.group_names[rule.group_id]],
            "priority": rule.priority,
            "law": rule.law_id,
            "normal_restitution": rule.normal_restitution,
            "tangential_restitution": rule.tangential_restitution,
            "stick_probability": rule.stick_probability,
            "otherwise_law": rule.otherwise_law_id,
            "wall_temperature_K": rule.wall_temperature_K,
            "diffuse_reflection_fraction": rule.diffuse_reflection_fraction,
            "wall_velocity_m_s": rule.wall_velocity_m_s,
        }
        for rule in rules
    ]


def _manifest(
    run: PreparedRun,
    lifecycle: np.ndarray,
    failure_reason_code: np.ndarray,
    event_statistics: _EventStatistics,
) -> dict[str, object]:
    case, prepared, facts = run.case, run.transport, run.facts
    spec = case.spec
    brownian = facts.brownian
    lifecycle_counts = {
        "pending": int(np.count_nonzero(lifecycle == PENDING)),
        "active": int(np.count_nonzero(lifecycle == ACTIVE)),
        "stuck": int(np.count_nonzero(lifecycle == STUCK)),
        "held": int(np.count_nonzero(lifecycle == HELD)),
        "escaped": int(np.count_nonzero(lifecycle == ESCAPED)),
        "failed": int(np.count_nonzero(lifecycle == FAILED)),
    }
    failure_counts = {
        name: int(np.count_nonzero(failure_reason_code == code))
        for code, name in _FAILURE_REASON_NAMES.items()
    }
    return {
        "case_name": spec.name,
        "case_file_hash": case.case_file_hash,
        "data_content_hash": case.content_hash,
        "case_schema_version": CASE_FORMAT_VERSION,
        "data_coordinate_system": facts.coordinate_system,
        "motion_mode": facts.motion_mode,
        **facts.revision_document(),
        "durable_commit_cadence": _durable_commit_cadence(prepared.schedule.particle_count),
        "brownian_interval_tree_depth": brownian["interval_tree_depth"],
        "brownian_adaptive_max_depth": brownian["adaptive_max_depth"],
        "random_draw_kinds": {
            "wall_probabilistic_stick": WALL_PROBABILISTIC_STICK_STREAM,
            "wall_maxwell_diffuse": WALL_MAXWELL_DIFFUSE_STREAM,
            "wall_maxwell_normal": WALL_MAXWELL_NORMAL_STREAM,
            "wall_maxwell_tangential": WALL_MAXWELL_TANGENTIAL_STREAM,
            "brownian_root_normal": brownian["root_normal_stream"],
            "brownian_split_normal": brownian["split_normal_stream"],
        },
        "requested": {
            "integrator": spec.solver.integrator,
            "backend": spec.solver.backend,
            "seed": spec.solver.seed,
            "workers": run.memory_plan.worker_count,
        },
        "execution": {
            "worker_count": run.memory_plan.worker_count,
            "policy": "spawn_particle_slabs" if run.memory_plan.worker_count > 1 else "serial",
            "barrier": "accepted_macro_step",
            "writer_owner": "parent",
            "callback_cache_policy": "process_local_overloads",
        },
        "resolved": {
            "coordinates": {
                "geometry": prepared.motion.geometry_coordinate_system,
                "field_query": prepared.motion.field_query_coordinate_system,
                "state_components": prepared.motion.state_components,
                "state_basis": prepared.motion.state_basis,
                "axis_policy": prepared.motion.axis_policy,
            },
            "integrator": facts.integrator,
            "backend": facts.backend,
            "path_kind": facts.path_kind,
            "physics_models": facts.model_document(),
            "brownian_coefficient_policy": brownian["coefficient_policy"],
            "sources": [
                {"source_id": index, "name": source.name, "type": source.kind}
                for index, source in enumerate(spec.sources)
            ],
            "boundary_laws": _resolved_boundary_laws(case, run.boundary_rules),
            "required_fields": [
                {
                    "name": name,
                    "layout": field.layout,
                    "unit": field.unit,
                    "components": list(field.components),
                    "stored_basis": field.stored_basis,
                    "time_interpolation": "static" if field.time_s is None else "linear",
                    "snapshot_count": 1 if field.time_s is None else int(field.time_s.size),
                    "snapshot_range_s": (
                        None
                        if field.time_s is None
                        else [float(field.time_s[0]), float(field.time_s[-1])]
                    ),
                }
                for name, field in prepared.fields.fields.items()
            ],
        },
        "time": {
            "start_s": spec.time.start_s,
            "end_s": spec.time.end_s,
            "dt_s": spec.time.dt_s,
            "field_snapshot_splits_s": list(run.field_time_split_s),
        },
        "event": {
            "geometry_rtol": spec.solver.event.geometry_rtol,
            "roundoff_ulps": spec.solver.event.roundoff_ulps,
            "max_refinements": spec.solver.event.max_refinements,
            "max_interactions_per_step": spec.solver.event.max_interactions_per_step,
            "corner_policy": spec.solver.event.corner_policy,
        },
        "numerical_work_policy": prepared.work_policy.as_manifest(),
        "event_refinement": (
            {
                "accepted_particle_pieces": event_statistics.accepted_particle_pieces,
                "candidate_queries": event_statistics.candidate_queries,
                "refinements": event_statistics.refinements,
                "maximum_refinement_depth": event_statistics.maximum_refinement_depth,
            }
            if prepared.capabilities.curved_events
            else None
        ),
        "boundary_interactions": {
            "wall_events": event_statistics.wall_interactions,
            "residual_splits": event_statistics.residual_splits,
            "axis_crossings": event_statistics.axis_crossings,
        },
        "source_id_to_name": list(prepared.schedule.source_names),
        "lifecycle_counts": lifecycle_counts,
        "failure_reason_codes": {name: code for code, name in _FAILURE_REASON_NAMES.items()},
        "failure_reason_counts": failure_counts,
        "prepared_stability_upper_bounds": {
            "requested_base_dt_s": prepared.time.dt_s,
            "dt_times_drag_velocity_lipschitz": run.maximum_dt_over_tau,
            "dt_times_charge_lipschitz": run.maximum_dt_charge_lipschitz,
            "meaning": "Requested base step times prepared full-domain bounds; not observed accepted-step maxima or accuracy estimates.",
        },
        "memory_plan": run.memory_plan.as_manifest(),
    }
