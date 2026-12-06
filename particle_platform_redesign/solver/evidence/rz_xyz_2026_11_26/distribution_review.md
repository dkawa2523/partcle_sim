# Static RZ → XYZ: independent distribution and implementation review

Review date: 2026-11-26. This review exercises the frozen implementation through
the installed distribution, then inspects the coordinate/physics handoff and
extension boundaries independently of the implementation author. It is evidence
for the static `axisymmetric_rz_xyz` profile, not a direct-3D or time-dependent XYZ
qualification. Native A/P comparisons and the multi-seed sensitivity campaign
have separate owners and receipts; their results are not inferred here.

## Distribution and public use

The current wheel was built using `uv build --wheel` after `uv lock --check`.
Locked runtime dependencies were synchronized with
`uv sync --locked --no-dev --no-install-project` into a new environment, and the
wheel was installed there with `uv pip install --python ... --no-deps ...`.
No production source, project metadata, or dependency lock was changed by this
review. The byte identity asserted by the existing release smoke is the basis
for relating the installed runs to the frozen implementation.

| Item | Identity / observation |
|---|---|
| Distribution | `chamber-particles` 0.5.0, `chamber_particles-0.5.0-py3-none-any.whl` |
| Wheel SHA-256 | `8ff90e5e109a5fc043f772b939cbe24059be50864919c82915fb142c0753aefe` |
| Embedded/current README SHA-256 | `1475c525fb300dcddb995118fd459225a4351118bc975fbdbd7191ed7fb3fe61` |
| Lock SHA-256 | `98e11cd5d326044f3a85d85e254ba92ffc558b9a67eaf0d57bff175394cc63b5` |
| Python | 3.12.13, Windows AMD64 |
| Runtime dependencies | h5py 3.16.0, llvmlite 0.49.0, numba 0.67.0, numpy 2.5.3, PyYAML 6.0.3 |

The environment inventory is
[`runtime_environment.json`](../../.artifacts/rz_xyz_goal_2026_11_26/distribution/runtime_environment.json).
The wheel, runtime, logs and receipts are newly created under
`.artifacts/rz_xyz_goal_2026_11_26/distribution/`; these local outputs are not
claimed to be available from a fresh Git clone.

The existing `tests.release_smoke` completed with the clean interpreter. It
asserted source/wheel/installed Python byte identity, installed package paths,
METADATA identity and README inclusion. It also ran analytic static and temporal
inputs, contact semantics, serial/process identity, cleanup, console/module
entrypoints and structured public errors. See
[`release_smoke.json`](../../.artifacts/rz_xyz_goal_2026_11_26/distribution/release_smoke.json)
and `release_smoke_short_cache.log`.

The existing `tests/release_workflow.py` was copied to a new temporary directory
and run with the same clean interpreter from that otherwise empty directory.
`PYTHONPATH` was removed. Package paths point inside the runtime environment;
the receipt records `cwd_uses_checkout=false` and no fixture imports. It passed
console and module commands, the user's own CSV geometry/field and first source,
cache and surface-source routes, all seven shipped examples, editable field CSV
reconstruction, an off-grid temporal field knot, and result-only consumers. The
seven names were `xy-ballistic`, `rz-charged`, `rz-xyz-charged`,
`rz-xyz-brownian`, `xy-time-field`, `brownian-wall`, and
`reduced-electrostatic`. See
[`installed_workflow.json`](../../.artifacts/rz_xyz_goal_2026_11_26/distribution/installed_workflow.json).
This uses the current release workflow and does not introduce another packaging
or compatibility path.

An additional case-bound installed workflow was needed to cover the new
source-generation/expansion route beyond the seven small examples.
[`installed_xyz_workflow.py`](installed_xyz_workflow.py) specifies an independent
annulus, creates its canonical background through the installed writer, and uses
module CLI `inputs source-generate` to generate 32 XYZ rows from a cylindrical
volume density. The angular population is an explicit quarter-circle sector,
and the transverse velocity includes a nonzero azimuthal component. Recipe
creation, check and serial/process-2 simulations are followed by
`inputs source-expand` into 64 rotated XYZ rows and another created/run case.

The independent outer-cylinder quadratic hit time and Cartesian hit position
were checked against the actual event budgets. Every generated/expanded row
captured at boundary 20, with no failure; numerical `stick` is not experimental
adhesion. The generated physical weight was `1.5*pi`, and expansion preserved
that total rather than silently multiplying it by the number of copies. The
maximum hit-time error was approximately `6.89e-12 s`; maximum position error
was approximately `1.01e-12 m`. Serial/process runs had identical complete public
final, release, boundary, failure, lifecycle and frame records. Both original
case directories were made unavailable while analysis, surface export, viewer
generation and `inspect --verify` consumed only the saved result/context.
See
[`installed_xyz_final/verification.json`](../../.artifacts/rz_xyz_goal_2026_11_26/distribution/installed_xyz_final/verification.json).
This execution also
retains the generated inputs, recipes, outputs, source-parent mapping and derived
products for inspection.

### Observed Windows cache-path limitation

The first release-smoke attempt failed when Numba tried to create a cache file
under this deliberately deep task-local installed environment. Its generated
filename exceeded the effective Windows path limit. The failure log is retained
as `release_smoke.log`; it is not a numerical failure or a successful run.
The same wheel and inputs passed after explicitly setting `NUMBA_CACHE_DIR` to
a short newly created temporary directory. The exact cache and isolated cwd are
recorded in `cache_directory.txt`, `isolated_directory.txt` and the XYZ receipt.
This is an explicit environment condition, not a hidden runtime fallback or a
modified acceptance threshold. A user can choose a shorter runtime path or a
short explicit Numba cache directory. These owned temporary directories were
retained; no native input, archive or earlier receipt was removed.

## Local performance and memory execution

The measurement scope is deliberately small. Shared-host compilation, other
simulations and other applications were active. Timings are observations of
these commands, not portable limits or evidence of a causal speedup.

The following existing commands completed with exit 0 from the locked solver
project. No release/one-million matrix was executed by this review.

| Command (output beneath the distribution directory) | Executed scope / receipt |
|---|---|
| `python -m tests.performance.p14_matrix --suite smoke --repeats 1 --warmups 1 --memory-limit-mb 1024 --json .../p14_smoke.json` | All 8 preset rows: regular cold/time/warm-all, P1 initial/cross, Q1 initial/cross, event20; 64 particles. [Receipt](../../.artifacts/rz_xyz_goal_2026_11_26/distribution/p14_smoke.json) |
| `python -m tests.performance.b03_characterization --particles 32 --repeats 1 --warmups 1 --tree-depth 2 --adaptive-max-depth 4 --json .../b03_smoke.json` | Four XY/RZ fixed/continuous-charge/axis-restart rows, 32 particles. [Receipt](../../.artifacts/rz_xyz_goal_2026_11_26/distribution/b03_smoke.json) |
| `python -m tests.performance.p14u_representative --suite smoke --particles 32 --memory-limit-mb 512 --json .../p14u_smoke.json` | None/sample payload identity and profile; independent XY time/P1/Q1 mesh references and RZ axis/time convergence. [Receipt](../../.artifacts/rz_xyz_goal_2026_11_26/distribution/p14u_smoke.json) |

Each command above was prefixed `uv run --locked`. P14-U explicitly records
`release_gate_complete=false`; its small successful execution is not promoted
to complete release qualification. Its RZ finer-reference position errors
decreased from `7.05e-7` to `8.50e-8` to `1.76e-8 m` over the three tested steps,
with one chart-axis crossing and zero failures per case. These are the existing
manufactured RZ checks, not a new XYZ or native application accuracy budget.

One stale performance caller was corrected:
`tests/performance/p14u_representative.py::_materialize_rz_case` now explicitly
sets `state_basis="cylindrical_rz"` when converting its manufactured XY source
into RZ input. Its physical rows, coefficients and clocks were preserved. The
new canonical format correctly rejects an XY source basis paired with the RZ
motion, so retaining the implicit old basis would test an invalid input. Ruff
format/check passed for this change. The correction is outside frozen production
source and adds no compatibility reader.

[`xyz_measurement.py`](xyz_measurement.py) is a case-bound evidence script using
the existing process-memory and public-result digest helpers. It measures
512- and 4096-particle workloads in fresh subprocesses, with a separately empty
and populated Numba cache and a serial/process-2 same-case comparison. The
cylinder input has analytically known outer-surface capture; the constant
prescribed three-dimensional OU input has independently calculated six-state
mean and full 6x6 endpoint covariance. The Gaussian mean/covariance checks use
seven sampling standard errors selected before seeing the samples. They do not
assert equality of random paths, exact interior OU paths or first-passage laws.

The script separates load/check/simulate/open timing from verification and
record hashing. The outer subprocess wall interval includes interpreter startup.
It records the completed public owned-memory plan and parent-process OS peak
RSS; the latter explicitly excludes child-worker RSS and is not an aggregate
parallel memory cap. Full public records, including emitted probes, are hashed
by the existing `public_result_record_stream_v1` helper. It guards the actual
production Python source map across the measurement.

The final command completed with exit 0 and eight passed runs:

```console
uv run --locked python -m evidence.rz_xyz_2026_11_26.xyz_measurement --output .artifacts/rz_xyz_goal_2026_11_26/distribution/xyz_measurement_final
```

The full machine/source/input/case/record identities and raw values are in
[`xyz_measurement_final/measurement.json`](../../.artifacts/rz_xyz_goal_2026_11_26/distribution/xyz_measurement_final/measurement.json).
Each pair has identical full public scientific payload: empty/populated cache
for 512 particles, and workers 1/2 for 4096 particles.

| Workload | Particles | Workers | Cache before run | Public load/check/run/open (s) | Subprocess wall (s) | Owned plan (MB) | Parent peak RSS (MB) |
|---|---:|---:|---|---:|---:|---:|---:|
| Cylinder | 512 | 1 | Empty | 56.684 | 60.036 | 62.45 | 615.06 |
| Cylinder | 512 | 1 | Populated | 1.259 | 3.341 | 62.45 | 153.67 |
| Cylinder | 4096 | 1 | Populated | 1.059 | 2.790 | 78.27 | 165.78 |
| Cylinder | 4096 | 2 | Populated | 3.663 | 5.539 | 319.35 | 197.79 |
| Joint OU | 512 | 1 | Empty | 132.670 | 136.254 | 64.49 | 968.46 |
| Joint OU | 512 | 1 | Populated | 7.393 | 9.278 | 64.49 | 230.59 |
| Joint OU | 4096 | 1 | Populated | 7.224 | 9.273 | 94.65 | 244.86 |
| Joint OU | 4096 | 2 | Populated | 11.088 | 12.640 | 327.54 | 198.91 |

MB denotes `10^6 bytes`. Owned plans include the declared parent/worker arrays;
OS measurements are parent-process high-water only. The 512 MB input setting is
an owned-array planning budget, not a total RSS limit including interpreter,
JIT and native libraries. Empty-cache RSS includes compilation. The small
workload is slower with process-2 startup; it is not a parallel speedup result.
The 512/4096 time comparison is likewise not a scaling law under this host load.

All 512/4096 cylinder particles captured at the expected outer cylinder with
zero failures; maximum hit-time and position errors were `8.75e-12 s` and
`1.30e-12 m`. The OU inputs use `m=2 kg`, `beta=6 kg/s`, `D=0.2 N^2*s`, zero gas
velocity, duration `0.3 s`, macro step `0.02 s`, base tree depth 2 and adaptive
maximum depth 4. These are manufactured verification constants, not chamber
defaults. No boundary or failure event occurred. The maximum normalized
six-state mean/full-covariance errors were respectively `1.481/1.981` sampling
SE for 512 particles and `2.058/2.242` SE for 4096, below the declared seven-SE
criterion in all cache/worker pairs. This is a sampling and implementation
check of the endpoint distribution, not application validation.

Unsuccessful measurement-input setup attempts were retained: the first mistakenly used a
nonexistent particle-ID selector on trajectory frames; the corrected script uses
the existing probes interface. The next input paired P1 fields with a quad
particle domain, which the existing support contract correctly rejected; the
completed input uses a regular constant field layout covering the domain. A
third attempt supplied unflattened regular field values; canonical static
fields correctly require `(node_count, component_count)` values and rejected it.
Neither rejected input is counted as a completed simulation, and no production
rule was relaxed to accommodate them.

## Independent review of responsibility and extension boundaries

The review read the project AGENTS, quality workflow, architecture, release CI,
performance documentation and the actual coordinate, preparation, dynamics,
physics, source, revolved geometry, context and consumer owners. It did not
author the XYZ physical stage implementation it reviewed.

| Boundary | Independent finding |
|---|---|
| Geometry/query versus particle state | `MotionMap` explicitly preserves RZ geometry/query while XYZ position/velocity remain three-component Cartesian state. Ordinary axis passage does not invoke the meridional fold. |
| Input versus stage primitives | The sampler retains declared RZ fields; preparation binds a separate XYZ stage pack with different offsets. `dynamics` rotates vectors at the actual stage position once before the existing compiled physics evaluation. |
| Force/rate feedback | Charge, drag and relative-speed validity include the third component. Electric, thermal, DEP and gravity add every Cartesian component. The explicit XYZ rotational-lift revision implements `(c e_theta) cross (u-v)/m`; polynomial ion force uses the same stage charge. |
| Certificates and specializations | Global/local XYZ envelopes account for all components. A nonzero constant radial field is not accepted as Cartesian-constant acceleration. Missing certificate/model coverage is rejected rather than replaced with zero force. |
| Calculation versus display mesh | `geometry/revolved` localizes the analytic surface represented by RZ facets. Client `revolved_surface` generates bounded display/exchange triangles with seam, orientation and source-facet identity; changing angular display resolution does not change calculation hits. |
| Source versus release | `source_builder/generation` owns measure sampling, angular placement/rotation, weight and parent mapping. Core `sources` consumes realized rows with stable identity and explicit release time. Expansion is an explicit new population, not a concealed resume. |
| Saved result versus consumers | Result/context owns state basis, geometry and source/boundary meanings. Analysis/export/view consume that immutable context without the original case; spatial bins use the actual clipped revolved measure and explicit weight meaning. |
| Supported versus future profiles | Shared preparation rejects time-dependent selected fields, nonpoint XYZ contact and periodic topology. Catalog revisions distinguish three-dimensional noise/lift and reject unsupported planar revisions and kinetic ion-drag families. These restrictions are not silently approximated. |

No concrete production must-fix was found in this bounded independent review.
That conclusion is limited by the actual files, analytic inputs and executions
above, rather than inferred from another agent's completion report.

Adding another model in an existing category should change its catalog identity,
equation/bounds, input-to-stage binding and compiled composition, then exercise
independent local and public tests. It need not add an engine loop. A new
category needs positive coverage of force composition and every global/local/
constant proof plus memory and result explanation. A new motion/field profile
must explicitly change coordinate resolution, sampling and interval bounds,
event geometry, supported model semantics and persistence; simply accepting a
three-column CSV cannot establish arbitrary 3D support. Removing a capability
must remove its selector, preparation/binding path, caller, examples and affected
checks together. Generic registries, duplicated validators and a second source
or trajectory engine are not needed for the present profile.

The reviewed tests independently exercise vector rotation, axis behavior,
constant-specialization refusal, scalar force formulas, signed lift and charge
feedback, fourth-order endpoint convergence, dense-path error, and full joint OU
covariance. They are not a replay of the existing output. This review's analytic
installed and performance executions add separate end-to-end evidence; the
parent's whole-suite receipt remains the authority for that separate execution.

## Limits

This review does not execute Linux or remote CI, publishing, a complete scale
matrix, a new native COMSOL solve, or experimental validation. It does not certify
arbitrary 3D mesh/field reading, swirl background fields, XYZ time-varying fields,
finite-radius 3D contact, RF/self-consistent plasma or device adhesion. These are
distinct capabilities or external conditions. Local wheel and analytic success
must not be relabeled as their completion.
