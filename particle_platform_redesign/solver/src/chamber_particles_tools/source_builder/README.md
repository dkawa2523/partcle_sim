# Prepare realized particle sources

This installed client prepares canonical internal or surface sources through three
explicit routes: read correlated numeric CSV rows, sample a declared axisymmetric
population/rate, or expand existing rows over angle. Only the latter two routes
generate new particles. No route infers a native frame, evaluates expressions or
reconstructs mass and other properties from a particle size. Each can supply the
first source in a geometry/field bundle without an existing particle table.

## Installed entry points

```console
uv run --locked python -m chamber_particles create recipe.yaml -o input
uv run --locked python -m chamber_particles check input/case.yaml
```

The same dispatcher is available as `chamber-particles` after wheel installation. No source checkout is needed.
A format-2 case recipe contains `input_bundle`, the complete `sources` table set, and normal case `settings`.
Each table is `{csv, configuration}` or `{existing_table: name}`. Unlisted input tables are removed;
`settings.sources` separately selects actual releases. There is no implicit overlay.
Paths are relative to the recipe. The shared [publisher](../inputs.py) fills data path/hash, writes through
`case_format`, publicly loads the result and uses the same `check_case` prepare as execution before publication.
A rejected case is not published. This readiness check does not execute particles or qualify accuracy.

Python services:

- `chamber_particles_tools.source_builder.convert_velocity(...)` converts supplied row-wise velocity data.
- `read_csv_source(path, bundle, configuration)` returns `RealizedTableSource` or `RealizedSurfaceSource` without writes.
- `source_from_csv_bytes(raw, bundle, configuration)` resolves an already-read snapshot. A caller recording input identity hashes those same bytes; the recipe publisher uses this route and does not reopen the CSV.
- `generate_from_configuration(configuration, output_directory)` publishes source rows sampled from an explicit static RZ population/rate.
- `expand_from_configuration(configuration, output_directory)` publishes angular children of existing canonical rows with a parent/child correspondence.
- `chamber_particles_tools.inputs.create_case(bundle, settings, output_directory, *, supporting_files=None)` publishes the bundle and optional editable input files together. The bundle owns its source tables.
- `create_from_configuration(recipe_path, output_directory)` is CLI `create`.

## Source configuration format 2

`table` names the destination canonical source, independently of the YAML release name. `kind` is required.
For an internal source, the complete numeric mapping can be:

```yaml
format_version: 2
kind: table
table: particles
columns:
  particle_id: id
  release_time_s: t
  position_m: [x, y]
  charge_number: Z
  mass_kg: mass
  drag_diameter_m: d_drag
  contact_radius_m: a_contact
  electrostatic_radius_m: a_electric
  displaced_volume_m3: volume
  model_weight: weight
  material_id: material
units:
  particle_id: '1'
  release_time_s: s
  position_m: m
  charge_number: '1'
  mass_kg: kg
  drag_diameter_m: m
  contact_radius_m: m
  electrostatic_radius_m: m
  displaced_volume_m3: m3
  model_weight: '1'
  material_id: '1'
velocity_mode: vector
velocity_columns: [vx, vy]
velocity_unit: m/s
components: [x, y]
basis_to_case: [[1, 0], [0, 1]]
frame: inertial
metadata:
  scope: supplied correlated numeric initial rows
  unresolved: []
```

The CSV has a unique header and one selected row per particle ID:

```csv
id,t,x,y,vx,vy,Z,mass,d_drag,a_contact,a_electric,volume,weight,material
1,0,0.0025,0.005,0.5,0,0,1e-15,1e-7,0,5e-8,5.235987755982989e-22,1,0
```

All physical properties are explicit by default, including independent mass, drag/contact/electric dimensions,
displaced volume, weight, material and charge. No property is inferred from particle size or another source.
Only an explicit `inherit_from: {table: existing_particles, join: particle_id}` permits missing property columns
from that exact existing table. New unmatched IDs still require every property. Equal ID integers do not establish
physical identity: verify the same cohort and property authorities before requesting inheritance.

A CSV containing several times per ID must explicitly select its initial rows with `filter_equals`, such as
`{time_s: 0}`. No time filter is implied. IDs and material IDs must be exact integers; selected IDs must be unique.
The reader resolves configuration mappings, column lists, units and filter declarations before consuming rows.
Every mapped or filter column must exist, and every nonblank data row must have exactly the header's cell count,
including rows excluded by the filter. Extra header-declared columns are allowed. Scientific values and exact
integer IDs are converted only for selected rows; an excluded row need not contain valid particle values.
String filters compare literal CSV text. Numeric filters compare exact decimal values (floating configuration
values use their decimal string representation), so large integer IDs or nearby decimal tokens do not alias
through float64 rounding. Nonfinite row tokens never match a finite numeric filter.
Malformed configuration, missing columns, row-width errors and invalid selected IDs raise `ValueError` in Python;
CLI `create --json` reports a structured error with exit 2 and leaves the output directory unpublished.
Values and their declared unit/basis conversions must be representable as finite float64 data. Rejected
conversions report input errors without mixing numerical warning text into the CLI's JSON error document.
Metadata records assumptions, rather than authenticating a native source law.
Optional `weight_meaning` declares `model`, `physical_particle_count` or
`probability`; its default for supplied CSV rows is `model`. It is stored with
the source and in result context. Only explicitly physical particle-count weights
can support physical number density or flux; the reader never infers that meaning
from a numerical value of 1 or from units elsewhere in the input.

## Surface rows

Use `kind: surface`, replace `position_m` with `facet_id` and `facet_parameter` mappings, and remove the position unit.
Facet IDs are zero-based **canonical boundary row indices**, not native boundary IDs. The parameter lies strictly
inside the facet, excluding both endpoints. All velocity and property columns retain the same meaning.
YAML selects it with `type: surface` and its destination table name. Core prepare resolves contact geometry,
containment and supported inward departure; no epsilon position nudge is added.

## XYZ sources on an RZ geometry

Select `state_basis: cartesian_xyz` explicitly in the source configuration and
`motion.mode: axisymmetric_rz_xyz` in case settings. Geometry and background-field
coordinates stay RZ. Internal source mappings use `position_m: [x, y, z]`,
`velocity_columns: [vx, vy, vz]`, `components: [x, y, z]`, and a 3×3
`basis_to_case`. The supplied XYZ position is already in the global inertial frame.
All three velocity components are retained, including azimuthal motion in a
background flow without swirl.

An XYZ surface source instead maps `facet_id`, `facet_parameter` and
`azimuth_rad`; its units must explicitly give `azimuth_rad: rad` or `deg`.
The canonical source retains the realized angle in radians. Core reconstructs
the XYZ position from the RZ facet and angle once, without sampling or retaining
a second position authority. An axis facet is not a material surface. Point
contact is currently required for this XYZ source route. In the case settings,
set `contact_geometry: particle_center` explicitly on every material boundary;
the general finite-radius default is a different contact model and is rejected
for this motion mode. A supplied contact-radius property does not override this
boundary choice.

Canonical schema 4 stores every source's `state_basis` explicitly. Existing
two-component Python producers and source configurations may omit it only when
the XY/RZ geometry already determines that two-component basis. Three-component
XYZ sources never acquire missing components or angles from defaults. A case
selecting source tables with a basis different from its motion is rejected.

## Velocity, units and frames

`vector` uses velocity components; `momentum` uses nonrelativistic `v=p/m` with the same row's actual mass.
`speed_direction` normalizes an explicit nonzero direction. `energy_direction` uses `sqrt(2E/m)` and that direction.
Scalar speed/energy needs one `velocity_columns` item and matching `direction_columns`.
Supported velocity units are m/s, cm/s, km/s; momentum kg*m/s or g*cm/s; energy J, eV, keV.
Lengths accept m/cm/mm/um/nm, release times s/ms/us/ns, and masses kg/g/mg/ug/ng.
Volume conversion is declared independently; dimensionless quantities use `1`.

For two-component motion, components are `[x,y]` or `[x,y,z]` for XY;
`[r,z]` or `[r,phi,z]` for RZ. The omitted third component must be exactly zero.
For explicit `cartesian_xyz` sources all three `[x,y,z]` components are required.
No 3D or azimuthal motion is silently projected.
`basis_to_case` is an oriented orthonormal basis matching the state width, fixed or row-wise through Python.
It rotates vectors, not positions; the supplied positions already use the canonical origin/basis.
`frame: inertial` is a caller declaration. Moving/rotating/unknown frames require external physical resolution.

## Generate a population or surface emission

```console
chamber-particles inputs source-generate generation.yaml -o generated-source
```

The new directory contains `bundle.h5`, `report.json` and `correspondence.csv`.
Geometry and fields are retained; the output source set is exactly the generated
table. Use this bundle in a normal case recipe with
`sources: [{existing_table: generated}]`, and select its release in settings with
`motion.mode: axisymmetric_rz_xyz`. The normal publisher still owns check/run
readiness. Source generation itself does not execute transport.

This example generates a volume population with explicit constant properties and
a fixed cylindrical velocity. Its values illustrate a source law; they are not
defaults or inferred settings for another chamber.

```yaml
format_version: 1
input_bundle: input.h5
table: generated
particle_count: 1000
particle_id_start: 0
seed: 123
measure: volume_population
density: {kind: uniform, value: 1000000.0, unit: '1/m^3'}
angular:
  kind: uniform
  start_rad: 0.0
  end_rad: 6.283185307179586
  population: sector
velocity: {basis: cylindrical_r_theta_z, value_m_s: [0.0, 1.0, 0.0]}
properties:
  charge_number: 0.0
  mass_kg: 1.0e-18
  drag_diameter_m: 1.0e-7
  contact_radius_m: 0.0
  electrostatic_radius_m: 5.0e-8
  displaced_volume_m3: 1.0e-22
  material_id: 0
release: {time_s: 0.0}
weight_meaning: physical_particle_count
```

`angular.population: sector` integrates the actual selected angular width.
`redistribute_full_circle` keeps the full-circle population while redistributing
it into the sampled angular range, changing the local density there. These two
choices do not preserve the same population when the angular width is less than
2π. The width must be positive and at most 2π. No full-circle factor is applied
again by the core or result consumers.

`density: {kind: p1_field, field: NAME}` samples a static scalar nodal P1 density
on the same complete triangle mesh as the geometry. Its units must match the
selected measure. Sampling uses the nonnegative product of density and radius,
with a barycentric-product/Dirichlet mixture; it does not sample uniformly in
the RZ section. Uniform density also supports quadrilateral geometry by explicit
triangle subdivision. Nonuniform Q1 density, moving meshes and arbitrary joint
velocity/property distributions are outside this producer profile and are rejected.

For `surface_population`, add explicit `surface_boundary_ids`, use density units
`1/m^2` and a single `release.time_s`. For `surface_emission_rate`, density units
are `1/(m^2*s)` and release is `{start_s: ..., end_s: ...}`. The density/rate is
integrated with the actual revolved surface area; the rate also integrates the
positive release duration. The source retains facet/parameter/realized angle,
and its facet parameter is sampled with the radial area factor. Axis facets
have zero material-surface measure and do not create walls.

The user chooses computational N. If the integrated physical population is M,
`physical_particle_count` weights are M/N. `probability` gives 1/N; `model`
requires an explicit positive `total_model_weight` and gives that total divided
by N. Negative/nonfinite density, zero total, missing properties, unrepresentable
positive weights and unknown settings fail without a published directory.
The report binds configuration bytes, input logical content, NumPy/PCG64 identity,
sampling revision and output content. It does not certify a stationary particle
population, a native emission law or particle-transport accuracy.

## Expand existing rows over angle

```console
chamber-particles inputs source-expand expansion.yaml -o expanded-source
```

```yaml
format_version: 1
input_bundle: input.h5
source_table: particles
table: expanded
copies: 8
particle_id_start: 10000
seed: 123
angular: {kind: uniform, start_rad: 0.0, end_rad: 6.283185307179586}
angular_operation: place_rz_rows
azimuthal_velocity_m_s: 0.0
release: {mode: preserve}
```

`place_rz_rows` requires RZ parents and an explicit azimuthal velocity: a missing
component is not an observed zero. `rotate_xyz_rows` rotates existing XYZ
positions and velocities about global z, preserves all velocity components, and
does not accept an azimuthal override. Surface parents retain the same facet and
parameter with the new realized angle. Axis XYZ parents rotate continuously in
Cartesian coordinates without inventing a radial basis.

Children receive new IDs in sorted parent-ID order. Each parent weight is split
over its copies; charge, mass, dimensions, material and declared weight meaning
are retained. A restricted angular range redistributes that parent weight and
does not silently multiply it by a sector fraction. The CSV correspondence owns
parent IDs and child ordinals; correlated children are not new independent
parent observations. `release: {mode: preserve}` keeps the schedule;
`{mode: new_epoch, time_s: ...}` declares a new release epoch. Neither operation
is checkpoint recovery or replay of a saved trajectory. Saved-path rotation is
a separate visualization operation.

## Identity and verification

The recipe publisher records CSV/configuration identities, the full source configuration (including declared
frame assumptions and unresolved metadata), and upstream provenance. Its recipe settings and canonical identity
bind the runnable case. Parsing and hashing use the same single CSV snapshot. Canonical validation remains with the writer; model/support/event readiness remains
with `check_case`. Conversion alone establishes neither native-frame equivalence nor trajectory agreement.

```console
uv run --locked pytest tests/verification/test_source_builder.py tests/scenarios/test_input_clients.py tests/scenarios/test_source_input_errors.py -q
```
