"""Resolve checked inputs, active numerical facts and bounded execution resources."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from types import MappingProxyType

import numpy as np

from .boundaries import (
    BOUNDARY_ALGORITHM_REVISION,
    BoundaryLawError,
    BoundaryRule,
    allocate_boundary_response_buffer,
    prepare_boundary_rule,
    prepare_boundary_rules,
    validate_boundary_rule_frames,
)
from .case import SimulationCase
from .case_format import resident_array_bytes
from .coordinates import MotionMap, resolve_motion_map
from .cpu import (
    CpuMemoryPlan,
    early_memory_requirement_bytes,
    plan_cpu_memory,
)
from .dynamics import StageDynamics
from .errors import EngineError
from .events import (
    EVENT_ALGORITHM_REVISION,
    EventLocationError,
    allocate_event_arena,
    certify_event_point_interiors,
    classify_event_point,
    prepare_event_geometry,
)
from .execution import (
    validate_worker_count,
)
from .fields.binding import RequiredFieldMetadata
from .fields.conditioning import FieldLocationError
from .fields.runtime import (
    REQUIRED_FIELD_REVISION,
    PreparedFieldSet,
    prepare_required_fields,
    validate_periodic_field_seams,
)
from .fields.spatial import FIELD_LOCATION_REVISION
from .fields.temporal import FIELD_TIME_REVISION
from .geometry.domain import GeometryPreparationError, PreparedGeometry
from .geometry.revolved import REVOLVED_EVENT_FIXED_BYTES
from .geometry.runtime import (
    GEOMETRY_ALGORITHM_REVISION,
    centers_respect_contact_radius,
    contact_normals_for_candidates,
    points_inside_volume,
    prepare_geometry,
)
from .integrators import (
    EXPONENTIAL_MIDPOINT_ENCLOSURE_REVISION,
    EXPONENTIAL_MIDPOINT_REVISION,
    RK4_DENSE_PATH_REVISION,
    RK4_ENCLOSURE_REVISION,
    STEP_PROPOSAL_REVISION,
)
from .output import (
    RESULT_WRITER_RESERVE_BYTES,
    result_context_array_bytes,
)
from .physics.catalog import (
    PHYSICS_CATALOG_REVISION,
    SUPPORTED_INTEGRATORS,
    PhysicsConfigurationError,
    PhysicsPlan,
    compatible_integrators,
    resolve_physics_plan,
)
from .physics.forces import (
    PhysicsEvaluationError,
)
from .physics.runtime import (
    PHYSICS_RUNTIME_REVISION,
    PhysicsRuntime,
    PhysicsRuntimeWorkspace,
    PrimitiveRange,
    prepare_physics_runtime,
)
from .rng import (
    BROWNIAN_RNG_REVISION,
    BROWNIAN_ROOT_NORMAL_STREAM,
    BROWNIAN_SPLIT_NORMAL_STREAM,
    RNG_ALGORITHM_REVISION,
)
from .sources import (
    RELEASE_SCAN_BATCH_SIZE,
    SOURCE_ALGORITHM_REVISION,
    ParticleSchedule,
    realize_sources,
    release_stop,
    source_particle_count,
)
from .stochastic import (
    JOINT_OU_REVISION,
    JOINT_OU_SPLIT_REVISION,
    MAXIMUM_JOINT_OU_RELAXATION_ARGUMENT,
)
from .time_grid import MACRO_GRID_REVISION, MacroGrid
from .topology import (
    TOPOLOGY_ALGORITHM_REVISION,
    PreparedPeriodicTopology,
    TopologyPreparationError,
    TranslationPairRequest,
    prepare_periodic_topology,
)
from .transport import (
    NumericalWorkPolicy,
    PreparedTransport,
    TransportCapabilities,
    TransportWorkspaceBudget,
    _ApplicabilityCertificateWorkspace,
    _CurvedWavefront,
    _ExactWavefront,
    _ProposalReplayWorkspace,
    resolve_transport_capabilities,
)

ENGINE_ALGORITHM_REVISION = "particle_engine_v64"


COMPILED_CPU_TILE_REVISION = "compiled_cpu_tile_v31"


BROWNIAN_TREE_POLICY_REVISION = "conditional_boundary_refinement_absolute_target_v2"


# Numeric event staging plus the canonical payload simultaneously handed to
# the synchronous writer, including topology kind/destination/post-position.
# The pack-only int64 row gather is intentionally owned by the memory plan's
# 12.5% safety margin instead of being retained as another named component.
_EVENT_STAGING_BYTES_PER_ROW = 624


# Raw and canonical candidate columns coexist while the writer consumes one
# wave; each has int64 entries and each ragged offset table has one sentinel.
_EVENT_STAGING_BYTES_PER_CANDIDATE = 16


_EVENT_STAGING_FIXED_BYTES = 16


# A committed failure deactivates its particle and removes its residual stack,
# so one slab retains at most one failure record per resident particle.  The
# raw columns (22 B), stable order (8 B), and writer payload (22 B) total 52 B.
# Its pack-only int64 particle-ID gather is likewise safety-margin-owned.
_FAILURE_STAGING_BYTES_PER_PARTICLE = 52


@dataclass(frozen=True, slots=True)
class RunFacts:
    """Prepared scientific/numerical identity, separate from resources and statistics."""

    algorithm_revisions: tuple[tuple[str, object], ...]
    coordinate_system: str
    motion_mode: str
    integrator: str
    backend: str
    path_kind: str
    models: tuple[tuple[str, tuple[tuple[str, str | float], ...]], ...]
    brownian: Mapping[str, object]

    def revision_document(self) -> dict[str, object]:
        return dict(self.algorithm_revisions)

    def model_document(self) -> dict[str, dict[str, str | float]]:
        return {category: dict(parameters) for category, parameters in self.models}


@dataclass(frozen=True, slots=True)
class PreparedRun:
    """Parent-owned input provenance and facts beside the worker transport."""

    case: SimulationCase
    transport: PreparedTransport
    facts: RunFacts
    frame_times_s: tuple[float, ...]
    probe_times_s: tuple[float, ...]
    probe_particle_index: np.ndarray
    field_time_split_s: tuple[float, ...]
    boundary_rules: tuple[BoundaryRule, ...]
    maximum_dt_over_tau: float
    maximum_dt_charge_lipschitz: float
    memory_plan: CpuMemoryPlan


def _brownian_provenance(physics: PhysicsPlan) -> dict[str, object]:
    """Return the single manifest/checkpoint description of stochastic motion."""

    if physics.noise is None:
        return {
            "rng_revision": None,
            "ou_revision": None,
            "split_revision": None,
            "coefficient_policy": None,
            "composition_revision": None,
            "charge_dense_revision": None,
            "tree_policy_revision": None,
            "interval_tree_depth": None,
            "adaptive_max_depth": None,
            "root_normal_stream": None,
            "split_normal_stream": None,
        }
    return {
        "rng_revision": BROWNIAN_RNG_REVISION,
        "ou_revision": JOINT_OU_REVISION,
        "split_revision": JOINT_OU_SPLIT_REVISION,
        "coefficient_policy": "macro_root_frozen_midpoint_v1",
        "composition_revision": "stochastic_exponential_midpoint_v1",
        "charge_dense_revision": "macro_root_affine_exponential_v2",
        "tree_policy_revision": BROWNIAN_TREE_POLICY_REVISION,
        "interval_tree_depth": physics.noise.interval_tree_depth,
        "adaptive_max_depth": physics.noise.adaptive_max_depth,
        "root_normal_stream": BROWNIAN_ROOT_NORMAL_STREAM,
        "split_normal_stream": BROWNIAN_SPLIT_NORMAL_STREAM,
    }


def _resolve_run_facts(
    case: SimulationCase, prepared: PreparedTransport, physics: PhysicsPlan
) -> RunFacts:
    """Resolve active algorithm/model facts once, at the end of preparation."""

    integrator = prepared.solver.integrator
    brownian = _brownian_provenance(physics)
    uses_rk4_dense = prepared.capabilities.dense_rk4
    revisions = {
        "engine_algorithm_revision": ENGINE_ALGORITHM_REVISION,
        "compiled_cpu_tile_revision": COMPILED_CPU_TILE_REVISION,
        "step_proposal_revision": STEP_PROPOSAL_REVISION,
        "rk4_enclosure_revision": RK4_ENCLOSURE_REVISION if uses_rk4_dense else None,
        "rk4_dense_path_revision": RK4_DENSE_PATH_REVISION if uses_rk4_dense else None,
        "exponential_midpoint_revision": (
            EXPONENTIAL_MIDPOINT_REVISION if integrator == "exponential_midpoint" else None
        ),
        "exponential_midpoint_enclosure_revision": (
            EXPONENTIAL_MIDPOINT_ENCLOSURE_REVISION
            if integrator == "exponential_midpoint"
            else None
        ),
        "physics_catalog_revision": PHYSICS_CATALOG_REVISION,
        "physics_runtime_revision": PHYSICS_RUNTIME_REVISION,
        "field_location_revision": FIELD_LOCATION_REVISION,
        "field_time_revision": FIELD_TIME_REVISION,
        "macro_grid_revision": MACRO_GRID_REVISION,
        "required_field_revision": REQUIRED_FIELD_REVISION,
        "geometry_algorithm_revision": GEOMETRY_ALGORITHM_REVISION,
        "event_algorithm_revision": EVENT_ALGORITHM_REVISION,
        "topology_algorithm_revision": (
            TOPOLOGY_ALGORITHM_REVISION if prepared.topology is not None else None
        ),
        "boundary_algorithm_revision": (
            BOUNDARY_ALGORITHM_REVISION if prepared.capabilities.material_walls else None
        ),
        "source_algorithm_revision": SOURCE_ALGORITHM_REVISION,
        "rng_algorithm_revision": RNG_ALGORITHM_REVISION,
        "brownian_rng_revision": brownian["rng_revision"],
        "joint_ou_revision": brownian["ou_revision"],
        "joint_ou_split_revision": brownian["split_revision"],
        "brownian_composition_revision": brownian["composition_revision"],
        "brownian_charge_dense_revision": brownian["charge_dense_revision"],
        "brownian_tree_policy_revision": brownian["tree_policy_revision"],
    }
    return RunFacts(
        tuple(revisions.items()),
        case.data.coordinate_system,
        case.spec.motion.mode,
        integrator,
        prepared.solver.backend,
        prepared.capabilities.path_kind,
        tuple(
            (category, tuple(model.items()))
            for category, model in physics.resolved_models().items()
        ),
        MappingProxyType(brownian),
    )


def prepare_run(case: SimulationCase, *, workers: int = 1) -> PreparedRun:
    validate_worker_count(workers)
    spec = case.spec
    work_policy = NumericalWorkPolicy.resolve(spec.solver.event)
    motion = _validate_configuration(case)
    memory_limit_bytes = spec.resources.memory_limit_mb * 1024 * 1024
    try:
        physics = resolve_physics_plan(
            spec.physics.models, case.data.coordinate_system, motion_mode=motion.motion_mode
        )
        _validate_motion_fields(case, motion, physics)
        _validate_langevin_configuration(case, physics)
        expected_particle_count = source_particle_count(case)
        early_required_bytes = early_memory_requirement_bytes(
            canonical_data_bytes=case.data_footprint.numeric_array_bytes,
            particle_count=expected_particle_count,
            requires_stage_evaluation=physics.requires_stage_evaluation,
            writer_reserve_bytes=RESULT_WRITER_RESERVE_BYTES,
            result_context_bytes=result_context_array_bytes(case.data),
            state_dimension=motion.state_dimension,
        )
        if early_required_bytes > memory_limit_bytes:
            raise EngineError(
                "predicted minimum solver footprint exceeds resources.memory_limit_mb"
            )
        base_geometry = prepare_geometry(case.data.geometry, case.data.coordinate_system)
        topology = _prepare_periodic_topology(case, base_geometry)
        geometry, event_geometry = _prepare_contact_views(case, base_geometry, topology)
        schedule = realize_sources(case, geometry)
        if schedule.particle_count != expected_particle_count:
            raise EngineError("source realization changed the preflight particle count")
        _validate_source_facets(schedule, geometry)
        _validate_brownian_surface_departures(schedule, geometry, physics)
        requirements = {
            item.name: RequiredFieldMetadata(
                item.unit,
                item.components,
                item.stored_basis,
                item.value_constraint,
                item.zero_on_rz_axis,
            )
            for item in physics.required_fields
        }
        fields = prepare_required_fields(
            case.data,
            requirements,
            time_interval_s=(spec.time.start_s, spec.time.end_s),
        )
        validate_periodic_field_seams(fields, topology, base_geometry)
        field_time_split_s = MacroGrid.resolve(
            spec.time.start_s, spec.time.end_s, spec.time.dt_s, fields.time_knots_s()
        ).snapshot_splits_s
        primitive_ranges = {
            item.name: PrimitiveRange(
                *fields.component_bounds(item.name),
                fields.constant_value(item.name),
            )
            for item in physics.required_fields
        }
        runtime = prepare_physics_runtime(
            plan=physics,
            coordinate_system=case.data.coordinate_system,
            mass_kg=schedule.mass_kg,
            drag_diameter_m=schedule.drag_diameter_m,
            electrostatic_radius_m=schedule.electrostatic_radius_m,
            displaced_volume_m3=schedule.displaced_volume_m3,
            charge_number=schedule.charge_number,
            primitive_ranges=primitive_ranges,
        )
        constant_acceleration = runtime.constant_acceleration_m_s2
        capabilities = resolve_transport_capabilities(
            physics,
            spec.solver.integrator,
            constant_acceleration,
            motion.meridional_axis,
            geometry.facet_count,
        )
        maximum_dt_over_tau = runtime.maximum_dt_over_tau(spec.time.dt_s)
        maximum_dt_charge_lipschitz = runtime.maximum_dt_charge_lipschitz(spec.time.dt_s)
        _validate_integrator_stability(
            spec.solver.integrator,
            maximum_dt_over_tau,
            maximum_dt_charge_lipschitz,
        )
        _validate_curved_path_capability(
            spec.solver.integrator,
            physics,
            constant_acceleration,
            geometry,
            fields,
        )
        if geometry.facet_count:
            rules = _prepare_boundary_rules(case)
            _validate_table_starts(case, schedule, geometry)
        else:
            rules = ()
    except (
        BoundaryLawError,
        FieldLocationError,
        GeometryPreparationError,
        EventLocationError,
        PhysicsConfigurationError,
        PhysicsEvaluationError,
        TopologyPreparationError,
        ValueError,
    ) as error:
        raise EngineError(str(error)) from error
    frame_times = (
        () if spec.output.trajectories is None else spec.output.trajectories.explicit_times_s
    )
    probe_times = () if spec.output.probes is None else spec.output.probes.explicit_times_s
    probe_particle_index = _resolve_probe_particle_index(case, schedule)
    memory_plan, field_cell_hint_bytes, event_candidate_capacity = _prepare_memory_plan(
        case,
        motion,
        schedule,
        geometry,
        event_geometry,
        topology,
        fields,
        runtime,
        physics,
        capabilities,
        work_policy,
        frame_times,
        probe_times,
        probe_particle_index,
        memory_limit_bytes,
        workers,
    )
    stage_capacity = memory_plan.slab_particles * int(capabilities.stage_evaluation)
    dynamics = StageDynamics(
        runtime,
        fields,
        motion,
        (np.full(schedule.particle_count, -1, dtype="<i8") if field_cell_hint_bytes else None),
        fields.allocate_workspace(stage_capacity),
        PhysicsRuntimeWorkspace.allocate(stage_capacity, motion.state_dimension),
        field_range_workspace=fields.allocate_range_workspace(
            memory_plan.slab_particles * int(capabilities.local_ranges)
        ),
    )
    dense_certificate = capabilities.dense_rk4
    exact_enabled = capabilities.exact_motion
    event_paths = capabilities.event_paths
    curved_workspace = _CurvedWavefront.allocate(
        memory_plan.slab_particles,
        work_policy.residual_stack_capacity,
        capabilities.stochastic,
        exact_enabled=exact_enabled,
        event_paths=event_paths,
        state_dimension=motion.state_dimension,
    )
    dynamics.prepare_advance_workspaces(
        dense_enabled=dense_certificate,
        exact_enabled=exact_enabled,
    )
    certificate_workspace = _ApplicabilityCertificateWorkspace.allocate(
        memory_plan.slab_particles if dense_certificate else 0,
        work_policy.certificate_max_subdivisions,
    )
    compiled_rules = prepare_boundary_rules(
        rules,
        group_count=(len(case.data.geometry.group_names) if topology is not None else None),
        state_dimension=motion.state_dimension,
    )
    validate_boundary_rule_frames(
        compiled_rules,
        geometry.group_id,
        geometry.facet_normal,
        roundoff_ulps=spec.solver.event.roundoff_ulps,
        state_dimension=motion.state_dimension,
    )
    event_row_capacity = memory_plan.slab_particles * int(event_paths)
    boundary_row_capacity = memory_plan.slab_particles * int(capabilities.material_walls)
    prepared = PreparedTransport(
        spec.time,
        spec.solver,
        motion,
        work_policy,
        capabilities,
        schedule,
        geometry,
        event_geometry,
        topology,
        compiled_rules,
        fields,
        dynamics,
        constant_acceleration,
        memory_plan.slab_particles,
        memory_plan.event_staging_capacity,
        0 if physics.noise is None else physics.noise.interval_tree_depth,
        0 if physics.noise is None else physics.noise.adaptive_max_depth,
        event_candidate_capacity,
        certificate_workspace,
        curved_workspace,
        _ExactWavefront.allocate(
            memory_plan.slab_particles,
            work_policy.residual_stack_capacity,
            exact_enabled=exact_enabled,
            event_paths=event_paths,
            state_dimension=motion.state_dimension,
        ),
        allocate_boundary_response_buffer(
            boundary_row_capacity, state_dimension=motion.state_dimension
        ),
        prepare_event_geometry(event_geometry),
        allocate_event_arena(
            event_row_capacity,
            event_candidate_capacity * int(event_paths),
            exact_enabled=exact_enabled,
            separate_finite_mask=event_geometry is not geometry,
            state_dimension=motion.state_dimension,
        ),
        _ProposalReplayWorkspace.allocate(
            memory_plan.slab_particles, bool(frame_times or probe_times), motion.state_dimension
        ),
    )
    return PreparedRun(
        case,
        prepared,
        _resolve_run_facts(case, prepared, physics),
        frame_times,
        probe_times,
        probe_particle_index,
        field_time_split_s,
        rules,
        maximum_dt_over_tau,
        maximum_dt_charge_lipschitz,
        memory_plan,
    )


def _prepare_memory_plan(
    case: SimulationCase,
    motion: MotionMap,
    schedule: ParticleSchedule,
    geometry: PreparedGeometry,
    event_geometry: PreparedGeometry,
    topology: PreparedPeriodicTopology | None,
    fields: PreparedFieldSet,
    runtime: PhysicsRuntime,
    physics: PhysicsPlan,
    capabilities: TransportCapabilities,
    work_policy: NumericalWorkPolicy,
    frame_times_s: tuple[float, ...],
    probe_times_s: tuple[float, ...],
    probe_particle_index: np.ndarray,
    memory_limit_bytes: int,
    workers: int = 1,
) -> tuple[CpuMemoryPlan, int, int]:
    """Resolve the single solver-owned slab plan from prepared array owners."""

    field_cell_hint_bytes = (
        schedule.particle_count * np.dtype("<i8").itemsize if fields.uses_cell_hint else 0
    )
    canonical_data_bytes = max(
        case.data_footprint.numeric_array_bytes,
        resident_array_bytes(case.data),
    )
    event_paths = capabilities.event_paths
    exact_specialization = capabilities.exact_motion
    prepared_geometry_bytes = _geometry_memory_bytes(geometry) + _topology_memory_bytes(topology)
    if topology is None and event_geometry is not geometry:
        prepared_geometry_bytes += event_geometry.facet_contact_enabled.nbytes
    particle_schedule_bytes = _schedule_memory_bytes(schedule)
    geometry_preparation_transient_bytes = geometry.volume_bvh_build_transient_nbytes + (
        min(schedule.particle_count, RELEASE_SCAN_BATCH_SIZE) * np.dtype(np.bool_).itemsize
        if geometry.facet_count
        else 0
    )
    output_buffer_bytes = _output_buffer_bytes(
        schedule,
        frame_times_s,
        probe_times_s,
        probe_particle_index,
    )
    replay_work_bytes = _replay_work_bytes(
        case,
        schedule,
        frame_times_s,
        probe_times_s,
        probe_particle_index,
    )
    workspace_budget = TransportWorkspaceBudget.resolve(
        motion,
        work_policy,
        schedule,
        fields,
        physics,
        capabilities,
        observations=bool(frame_times_s or probe_times_s),
        has_point_event_view=case.spec.topology is not None
        or any(rule.contact_geometry == "particle_center" for rule in case.spec.boundaries),
        stage_components=runtime.native_context.bindings.primitive_rules.size,
    )
    candidate_columns = (
        3
        + int(exact_specialization)
        + int(not exact_specialization) * int(event_geometry is not geometry)
    )
    arena_offset_bytes = 16 + 8 * int(exact_specialization) * int(event_paths) * int(
        schedule.particle_count > 0
    )

    def plan_for_capacity(event_candidate_capacity: int) -> CpuMemoryPlan:
        event_staging_capacity = event_candidate_capacity // 2
        return plan_cpu_memory(
            limit_bytes=memory_limit_bytes,
            particle_count=schedule.particle_count,
            canonical_data_bytes=canonical_data_bytes,
            prepared_geometry_bytes=prepared_geometry_bytes,
            particle_schedule_bytes=particle_schedule_bytes,
            physics_runtime_bytes=runtime.bound_array_nbytes,
            field_runtime_bytes=fields.prepared_nbytes + field_cell_hint_bytes,
            geometry_preparation_transient_bytes=geometry_preparation_transient_bytes,
            field_preparation_transient_bytes=fields.preparation_transient_nbytes,
            probe_index_bytes=probe_particle_index.nbytes,
            output_buffer_bytes=output_buffer_bytes,
            replay_work_bytes=replay_work_bytes,
            writer_reserve_bytes=RESULT_WRITER_RESERVE_BYTES,
            result_context_bytes=result_context_array_bytes(case.data),
            state_dimension=motion.state_dimension,
            requires_stage_evaluation=capabilities.stage_evaluation,
            # One exclusive fixed arena serves exact or curved queries. Exact
            # reuses its point CSR bank for mixed contact, with four C columns.
            geometry_query_scratch_bytes=(
                candidate_columns * event_candidate_capacity * np.dtype("<i8").itemsize
                + arena_offset_bytes
                + REVOLVED_EVENT_FIXED_BYTES
                * int(motion.revolved and event_paths and schedule.particle_count > 0)
            ),
            # One reusable native stage bank: int64 accepted hints and
            # uint8 pre-physics status; RZ additionally owns x/v and basis sign.
            stage_composition_work_bytes_per_particle=workspace_budget.stage,
            proposal_replay_work_bytes_per_particle=workspace_budget.replay,
            dense_path_bytes_per_particle=workspace_budget.dense_path,
            stochastic_tree_work_bytes_per_particle=workspace_budget.stochastic_tree,
            event_work_bytes_per_particle=workspace_budget.events,
            certificate_work_bytes_per_particle=workspace_budget.certificates,
            release_work_bytes_per_particle=workspace_budget.release,
            event_candidate_capacity=event_candidate_capacity,
            event_staging_capacity=event_staging_capacity,
            event_staging_bytes_per_row=(
                _EVENT_STAGING_BYTES_PER_ROW + (motion.state_dimension - 2) * 15 * 8
                if event_staging_capacity
                else 0
            ),
            event_staging_fixed_bytes=(
                event_candidate_capacity * _EVENT_STAGING_BYTES_PER_CANDIDATE
                + _EVENT_STAGING_FIXED_BYTES
                if event_staging_capacity
                else 0
            ),
            failure_staging_bytes_per_particle=_FAILURE_STAGING_BYTES_PER_PARTICLE,
            worker_count=workers,
        )

    event_candidate_capacity, memory_plan = _event_candidate_capacity(
        geometry,
        memory_limit_bytes,
        enabled=event_paths,
        plan_for_capacity=plan_for_capacity,
    )
    return memory_plan, field_cell_hint_bytes, event_candidate_capacity


def _resolve_probe_particle_index(
    case: SimulationCase,
    schedule: ParticleSchedule,
) -> np.ndarray:
    probes = case.spec.output.probes
    if probes is None:
        return np.empty(0, dtype="<i8")
    requested = np.asarray(probes.particle_ids, dtype="<i8")
    indices = np.searchsorted(schedule.particle_id, requested)
    present = indices < schedule.particle_count
    if bool(present.any()):
        valid_rows = np.flatnonzero(present)
        present[valid_rows] = schedule.particle_id[indices[valid_rows]] == requested[valid_rows]
    missing = requested[~present].tolist()
    if missing:
        raise EngineError(f"output.probes references unknown particle IDs: {missing}")
    return np.sort(np.asarray(indices, dtype="<i8"))


def _validate_configuration(case: SimulationCase) -> MotionMap:
    spec = case.spec
    if spec.solver.backend != "cpu" or spec.solver.integrator not in SUPPORTED_INTEGRATORS:
        raise EngineError(
            "the engine supports integrator=rk4_fixed, exponential_midpoint, or "
            "ou_langevin with backend=cpu only"
        )
    if spec.solver.event.corner_policy != "priority_then_combined_normal_v1":
        raise EngineError("corner_policy must be priority_then_combined_normal_v1")
    try:
        motion = resolve_motion_map(case.data.coordinate_system, spec.motion.mode)
        if motion.revolved:
            if spec.topology is not None:
                raise EngineError("axisymmetric_rz_xyz does not support periodic topology")
            if any(rule.contact_geometry != "particle_center" for rule in spec.boundaries):
                raise EngineError("axisymmetric_rz_xyz currently supports point contact only")
            if any(np.any(source.contact_radius_m != 0.0) for source in case.data.sources):
                raise EngineError("axisymmetric_rz_xyz requires source contact_radius_m=0")
        return motion
    except ValueError as error:
        raise EngineError(str(error)) from error


def _validate_motion_fields(case: SimulationCase, motion: MotionMap, physics: PhysicsPlan) -> None:
    """Keep the selected static XYZ profile distinct from future temporal qualification."""
    if not motion.revolved:
        return
    required_names = {item.name for item in physics.required_fields}
    if any(field.time_s is not None for field in case.data.fields if field.name in required_names):
        raise EngineError(
            "axisymmetric_rz_xyz currently requires static selected background fields"
        )


def _validate_langevin_configuration(case: SimulationCase, physics: PhysicsPlan) -> None:
    """Validate the coupled Langevin integrator and noise-model selection."""

    if case.spec.solver.integrator not in compatible_integrators(physics):
        raise EngineError(
            "integrator=ou_langevin and a supported physics.noise model must be selected together"
        )


def _validate_brownian_surface_departures(
    schedule: ParticleSchedule,
    geometry: PreparedGeometry,
    physics: PhysicsPlan,
) -> None:
    """Reject Brownian wall starts whose incoming half-space is undefined."""

    if physics.noise is None:
        return
    rows = np.flatnonzero(schedule.source_facet_id >= 0)
    if not rows.size:
        return
    normals = contact_normals_for_candidates(
        geometry,
        schedule.position_m[rows],
        schedule.contact_radius_m[rows],
        np.arange(rows.size + 1, dtype=np.int64),
        schedule.source_facet_id[rows],
    )
    normal_velocity = np.sum(schedule.velocity_m_s[rows] * normals, axis=1)
    speed = np.linalg.norm(schedule.velocity_m_s[rows], axis=1)
    margin = (
        128.0
        * np.finfo(np.float64).eps
        * np.maximum(
            speed,
            np.finfo(np.float64).tiny,
        )
    )
    if bool((np.abs(normal_velocity) <= margin).any()):
        raise EngineError(
            "Brownian surface release cannot start with zero or tangential normal speed; "
            "provide a realized velocity with an unambiguous finite normal component"
        )


def _validate_integrator_stability(
    integrator: str,
    maximum_dt_over_tau: float,
    maximum_dt_charge_lipschitz: float,
) -> None:
    """Apply only the stability restriction owned by the selected method."""

    if integrator == "rk4_fixed" and maximum_dt_over_tau >= 2.5:
        raise EngineError("rk4_fixed requires dt * drag_velocity_lipschitz < 2.5")
    if integrator == "ou_langevin" and maximum_dt_over_tau > MAXIMUM_JOINT_OU_RELAXATION_ARGUMENT:
        raise EngineError(
            f"ou_langevin requires gamma * dt <= {MAXIMUM_JOINT_OU_RELAXATION_ARGUMENT:.0e}"
        )
    if integrator == "rk4_fixed" and maximum_dt_charge_lipschitz > 0.5:
        raise EngineError(
            "continuous charge requires dt * charge_lipschitz <= 0.5 for explicit integration"
        )


def _validate_curved_path_capability(
    integrator: str,
    physics: PhysicsPlan,
    constant_acceleration_m_s2: np.ndarray | None,
    geometry: PreparedGeometry,
    fields: PreparedFieldSet,
) -> None:
    """Require a continuous support certificate for a reintegrated curved path."""

    if not physics.requires_stage_evaluation or constant_acceleration_m_s2 is not None:
        return
    if geometry.facet_count:
        return
    if fields.regular_support_box() is None:
        method = "general RK4" if integrator == "rk4_fixed" else "exponential midpoint"
        raise EngineError(f"boundaryless {method} requires a fully supported regular field box")


def _prepare_periodic_topology(
    case: SimulationCase,
    geometry: PreparedGeometry,
) -> PreparedPeriodicTopology | None:
    """Resolve YAML group names into one geometry-owned topology map."""

    spec = case.spec.topology
    if spec is None:
        return None
    group_id = {name: index for index, name in enumerate(case.data.geometry.group_names)}
    requests = tuple(
        TranslationPairRequest(
            group_id[pair.first_boundary_group],
            group_id[pair.second_boundary_group],
            pair.first_to_second_m,
        )
        for pair in spec.pairs
    )
    event = case.spec.solver.event
    return prepare_periodic_topology(
        geometry,
        requests,
        field_match_rtol=spec.field_match_rtol,
        geometry_rtol=event.geometry_rtol,
        roundoff_ulps=event.roundoff_ulps,
    )


def _prepare_contact_views(
    case: SimulationCase,
    geometry: PreparedGeometry,
    topology: PreparedPeriodicTopology | None,
) -> tuple[PreparedGeometry, PreparedGeometry]:
    """Resolve group surface modes once and reuse the same mesh/BVH for centres."""

    group_surface = np.ones(len(case.data.geometry.group_names), dtype=np.bool_)
    group_id = {name: index for index, name in enumerate(case.data.geometry.group_names)}
    for rule in case.spec.boundaries:
        group_surface[group_id[rule.boundary_group]] = rule.contact_geometry == "particle_surface"
    surface_contact = group_surface[geometry.group_id]
    if topology is not None:
        surface_contact &= ~topology.facet_is_periodic
    if bool(surface_contact.all()):
        return geometry, geometry
    surface_contact.setflags(write=False)
    return replace(geometry, facet_contact_enabled=surface_contact), geometry


def _prepare_boundary_rules(case: SimulationCase) -> tuple[BoundaryRule, ...]:
    configured = {rule.boundary_group: rule for rule in case.spec.boundaries}
    result = []
    for group_id, name in enumerate(case.data.geometry.group_names):
        rule = configured.get(name)
        if rule is None:
            continue
        result.append(prepare_boundary_rule(group_id, rule.priority, rule.law, rule.parameters))
    return tuple(result)


def _validate_table_starts(
    case: SimulationCase,
    schedule: ParticleSchedule,
    geometry: PreparedGeometry,
) -> None:
    event = case.spec.solver.event
    geometry_scale = geometry.bbox_diagonal_m
    clearance_tolerance = math.fsum(
        (
            event.geometry_rtol * geometry_scale,
            float(event.roundoff_ulps) * np.finfo(np.float64).eps * geometry_scale,
        )
    )
    for begin in range(0, schedule.particle_count, RELEASE_SCAN_BATCH_SIZE):
        end = min(begin + RELEASE_SCAN_BATCH_SIZE, schedule.particle_count)
        positions = schedule.position_m[begin:end]
        radii = schedule.contact_radius_m[begin:end]
        source_facets = schedule.source_facet_id[begin:end]
        finite_rows = np.flatnonzero(radii > 0.0)
        if finite_rows.size:
            nonpenetrating = centers_respect_contact_radius(
                geometry,
                positions[finite_rows],
                radii[finite_rows],
                tolerance_m=clearance_tolerance,
            )
            if not bool(nonpenetrating.all()):
                local = int(finite_rows[int(np.flatnonzero(~nonpenetrating)[0])])
                particle_id = int(schedule.particle_id[begin + local])
                raise EngineError(
                    f"particle {particle_id} contact radius overlaps a material boundary at release"
                )
        if case.spec.motion.mode == "axisymmetric_rz_meridional":
            invalid_radial = positions[:, 0] < -clearance_tolerance
            if bool(invalid_radial.any()):
                local = int(np.flatnonzero(invalid_radial)[0])
                particle_id = int(schedule.particle_id[begin + local])
                raise EngineError(
                    f"particle {particle_id} centre has negative R in axisymmetric_rz"
                )
        table_rows = np.flatnonzero((source_facets < 0) & (radii > 0.0))
        if table_rows.size:
            strict = centers_respect_contact_radius(
                geometry,
                positions[table_rows],
                radii[table_rows],
                tolerance_m=clearance_tolerance,
                allow_contact=False,
            )
            if not bool(strict.all()):
                local = int(table_rows[int(np.flatnonzero(~strict)[0])])
                particle_id = int(schedule.particle_id[begin + local])
                raise EngineError(
                    f"table particle {particle_id} contact body must start strictly inside the domain"
                )
        volume_containment = points_inside_volume(geometry, positions)
        table_mask = source_facets < 0
        certified_inside = certify_event_point_interiors(
            geometry,
            positions,
            schedule.velocity_m_s[begin:end],
            schedule.release_time_s[begin:end],
            table_mask,
            volume_containment,
            interval_s=case.spec.time.dt_s,
            geometry_rtol=event.geometry_rtol,
            roundoff_ulps=event.roundoff_ulps,
        )
        for local in np.flatnonzero(table_mask & ~certified_inside):
            index = begin + int(local)
            position = schedule.position_m[index]
            speed = math.hypot(*(float(value) for value in schedule.velocity_m_s[index]))
            classification = classify_event_point(
                geometry,
                position_m=position,
                speed_m_s=speed,
                interval_s=case.spec.time.dt_s,
                time_s=float(schedule.release_time_s[index]),
                geometry_rtol=event.geometry_rtol,
                roundoff_ulps=event.roundoff_ulps,
                volume_containment=bool(volume_containment[index - begin]),
            )
            if classification != "inside":
                particle_id = int(schedule.particle_id[index])
                raise EngineError(
                    f"table particle {particle_id} must start strictly inside the particle domain"
                )


def _validate_source_facets(
    schedule: ParticleSchedule,
    geometry: PreparedGeometry,
) -> None:
    invalid = (schedule.source_facet_id < -1) | (schedule.source_facet_id >= geometry.facet_count)
    if bool(invalid.any()):
        particle = int(np.flatnonzero(invalid)[0])
        particle_id = int(schedule.particle_id[particle])
        raise ValueError(f"particle {particle_id} has an invalid source facet ID")


def _schedule_memory_bytes(schedule: ParticleSchedule) -> int:
    """Count arrays owned by the realized, resident particle schedule."""

    arrays = (
        schedule.particle_id,
        schedule.source_id,
        schedule.release_time_s,
        schedule.position_m,
        schedule.velocity_m_s,
        schedule.charge_number,
        schedule.mass_kg,
        schedule.drag_diameter_m,
        schedule.electrostatic_radius_m,
        schedule.contact_radius_m,
        schedule.displaced_volume_m3,
        schedule.model_weight,
        schedule.material_id,
        schedule.source_facet_id,
        schedule.release_order,
    )
    return sum(array.nbytes for array in arrays)


def _output_buffer_bytes(
    schedule: ParticleSchedule,
    frame_times_s: tuple[float, ...],
    probe_times_s: tuple[float, ...],
    probe_particle_index: np.ndarray,
) -> int:
    """Bound the largest materialized result frame and its row selection.

    Event/failure payloads have a separate per-slab hard bound in the CPU plan;
    the engine flushes them synchronously before reusing the slab.
    """

    frame_rows = 0
    if frame_times_s:
        frame_rows = release_stop(
            schedule,
            0,
            frame_times_s[-1],
            RELEASE_SCAN_BATCH_SIZE,
        )
    probe_rows = 0
    if probe_times_s:
        probe_rows = int(
            np.count_nonzero(schedule.release_time_s[probe_particle_index] <= probe_times_s[-1])
        )
    output_rows = max(frame_rows, probe_rows)
    largest_frame_bytes = 0
    if frame_times_s or probe_times_s:
        largest_frame_bytes = output_rows * (64 + (schedule.position_m.shape[1] - 2) * 16)
    return largest_frame_bytes


def _replay_work_bytes(
    case: SimulationCase,
    schedule: ParticleSchedule,
    frame_times_s: tuple[float, ...],
    probe_times_s: tuple[float, ...],
    probe_particle_index: np.ndarray,
) -> int:
    """Count the maximum concrete columnar replay arrays in one macro."""

    time_count = _maximum_replay_times_per_macro(
        frame_times_s,
        probe_times_s,
        start_s=case.spec.time.start_s,
        end_s=case.spec.time.end_s,
        dt_s=case.spec.time.dt_s,
    )
    if time_count == 0:
        return 0
    row_count = schedule.particle_count if frame_times_s else probe_particle_index.size
    state_bytes = (
        time_count
        * row_count
        * (
            (2 * schedule.position_m.shape[1] + 1) * np.dtype("<f8").itemsize
            + np.dtype(np.bool_).itemsize
            + np.dtype("<u1").itemsize
        )
    )
    return (
        time_count * np.dtype("<f8").itemsize + row_count * np.dtype("<i8").itemsize + state_bytes
    )


def _event_candidate_capacity(
    geometry: PreparedGeometry,
    memory_limit_bytes: int,
    *,
    enabled: bool,
    plan_for_capacity: Callable[[int], CpuMemoryPlan],
) -> tuple[int, CpuMemoryPlan]:
    """Choose a bounded CSR facet budget that leaves one slab row runnable."""

    minimum_capacity = geometry.facet_count + 1 if enabled and geometry.facet_count else 0
    minimum_bytes = 64 * 1024
    maximum_bytes = 8 * 1024 * 1024
    target_bytes = min(maximum_bytes, max(minimum_bytes, memory_limit_bytes // 64))
    target_capacity = target_bytes // np.dtype("<i8").itemsize
    capacity = max(minimum_capacity, target_capacity) if minimum_capacity else 0
    while True:
        memory_plan = plan_for_capacity(capacity)
        fits = memory_plan.planned_bytes <= memory_limit_bytes and (
            memory_plan.particle_count == 0 or memory_plan.slab_particles >= 1
        )
        if fits:
            return capacity, memory_plan
        if capacity == minimum_capacity:
            raise EngineError("predicted solver memory exceeds resources.memory_limit_mb")
        capacity = max(minimum_capacity, capacity // 2)


def _maximum_replay_times_per_macro(
    frame_times_s: tuple[float, ...],
    probe_times_s: tuple[float, ...],
    *,
    start_s: float,
    end_s: float,
    dt_s: float,
) -> int:
    """Conservatively bound distinct replay times in one macro interval."""

    times = sorted(set(frame_times_s) | set(probe_times_s))
    if not times:
        return 0
    roundoff_s = 4.0 * max(math.ulp(start_s), math.ulp(end_s), math.ulp(dt_s))
    window_s = dt_s + roundoff_s
    begin = 0
    maximum = 0
    for end, time_s in enumerate(times):
        while time_s - times[begin] > window_s:
            begin += 1
        maximum = max(maximum, end - begin + 1)
    return maximum


def _geometry_memory_bytes(geometry: PreparedGeometry) -> int:
    arrays = (
        geometry.facet_node_ids,
        geometry.boundary_id,
        geometry.group_id,
        geometry.material_id,
        geometry.facet_start_m,
        geometry.facet_end_m,
        geometry.facet_normal,
        geometry.facet_length_m,
        geometry.bvh_facet_id,
        geometry.bvh_lower_m,
        geometry.bvh_upper_m,
        geometry.bvh_left,
        geometry.bvh_right,
        geometry.bvh_begin,
        geometry.bvh_end,
        geometry.bvh_skip,
        geometry.volume_bvh_cell_id,
        geometry.volume_bvh_lower_m,
        geometry.volume_bvh_upper_m,
        geometry.volume_bvh_begin,
        geometry.volume_bvh_end,
        geometry.volume_bvh_skip,
        geometry.tri3_edge_length_m,
        geometry.quad4_edge_length_m,
    )
    return sum(array.nbytes for array in arrays)


def _topology_memory_bytes(topology: PreparedPeriodicTopology | None) -> int:
    """Account the topology map plus its material/event contact masks."""

    if topology is None:
        return 0
    arrays = (
        topology.peer_facet_id,
        topology.peer_node_ids,
        topology.translation_m,
        topology.pair_id,
        topology.facet_is_periodic,
        topology.periodic_facet_id,
    )
    mask_bytes = 2 * topology.facet_is_periodic.nbytes
    return sum(array.nbytes for array in arrays) + mask_bytes
