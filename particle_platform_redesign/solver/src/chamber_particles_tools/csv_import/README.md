# Selected nodal CSV and snapshot-series import

`chamber_particles_tools.csv_import` is the installed, producer-neutral numeric mesh/field client.
It writes a canonical HDF5 bundle; it does not read MPH, solve fields, select particle physics or compare trajectories.
The explicit provider is `csv` for caller-owned data or `comsol` for identified native exports.

```console
uv run --locked python -m chamber_particles inputs import-csv mapping.yaml background
uv run --locked python -m chamber_particles create recipe.yaml -o input
```

After wheel installation the same dispatcher works without a checkout. Python uses
`adapt_from_configuration(configuration_path, output_directory)` from this package.
The fresh directory publishes `bundle.h5` and `report.json` together. Use `background/bundle.h5` in a format-2 input recipe; the single
publisher fills its canonical hash and calls public load/check. Import success alone is not model readiness or accuracy.

## Format 5 and CSV files

One static Cartesian XY or RZ volume domain is selected. Each selected field is either static or a series of
continuous nodal scalar/vector snapshots on the same P1 triangulation. Fields can have different time grids.
Mesh IDs and explicit domain/side meaning determine the selected rows in every snapshot.
Required input files are:

| File role | Exact CSV header |
|---|---|
| XY vertices | `vertex_id,x_m,y_m` |
| RZ vertices | `vertex_id,r_m,z_m` |
| triangles | `triangle_id,node1_id,node2_id,node3_id,domain_id` |
| quadrilaterals | `quadrilateral_id,node1_id,node2_id,node3_id,node4_id,domain_id` |
| provider csv boundaries | `boundary_edge_id,node1_id,node2_id,boundary_id` |
| provider comsol boundaries | `boundary_edge_id,node1_id,node2_id,mphtxt_boundary_index,comsol_boundary_id` |
| provider csv field dictionary | `column,expression,unit` |
| provider comsol field dictionary | `column,COMSOL_expression,unit` |

Empty triangle/quad files still need their headers. Q1 reference order is `(−1,−1),(+1,−1),(−1,+1),(+1,+1)`,
not cyclic perimeter order. Quads are explicitly triangulated using the supported quality rule; this changes
the field representation from Q1 to P1. Each snapshot values file contains numeric rows without a header, with the shared dictionary
column order; `%` comments are permitted. Expression strings are provenance, never an evaluated DSL.

A complete generic mapping shape is:

```yaml
format_version: 5
provider: csv
source:
  vertices_path: vertices.csv
  triangles_path: triangles.csv
  quadrilaterals_path: quads.csv
  boundary_edges_path: boundaries.csv
  field_columns_path: columns.csv
domain:
  coordinate_system: cartesian_xy
  external_id: 1
  layout_name: background
  quadrilateral_order: q1_reference
  excluded_boundary_ids: []
boundary_groups:
  - {name: wall, external_ids: [1, 2, 3, 4], material_id: 0}
fields:
  coordinate_columns: [x_m, y_m]
  inside_column: inside
  node_id_column: vertex_id
  domain_scope: null
  coordinate_match_tolerance_m: 1.0e-14
  mappings:
    - name: electric_field
      columns: [Ex, Ey]
      components: [x, y]
      stored_basis: cartesian_xy
      association: node
      unit: V/m
      input_unit: V/m
      scale: 1.0
      offset: 0.0
      producer_record:
        producer: analytic input
        time: {representation: static, selection: steady}
        domain_ids: [1]
        side: domain
        recovery: none
        continuity: continuous
        authority: supplied analytic primitive
        topology: fixed
        support: full_selected_domain
        evidence: analytic formula and input-file identities
      snapshots:
        - {time_s: null, values_path: values.csv}
      axis_transform: null
```

These IDs, tolerance and fields are illustrative, not new-case defaults. `scale` must be positive and finite;
`offset` is finite. Stored components/basis/unit must match the selected model's canonical SI requirements.
No coordinate origin/basis transformation or implicit unit inference is performed.

## Static fields and independent snapshot clocks

Each mapping has one `snapshots` list. A static field uses exactly one entry with `time_s: null` and
`producer_record.time.representation: static`. A temporal field uses at least two entries with finite,
strictly increasing times in seconds, and `representation: linear_snapshots`. For example, replace the
static list and time record above with:

```yaml
snapshots:
  - {time_s: 0.0, values_path: electric-0.csv}
  - {time_s: 0.0073, values_path: electric-1.csv}
  - {time_s: 0.02, values_path: electric-2.csv}
producer_record:
  # Retain the other required producer facts shown above.
  time: {representation: linear_snapshots, selection: identified discrete times}
```

This is a mapping fragment, not a complete configuration. Times are explicit, never inferred from file names,
file order or a producer label. Paths are relative to the mapping file. Multiple fields can refer to the same
snapshot files, or use different lists and clocks under the shared column dictionary. Unused numeric columns
may be present; required units, selected values, inside marker, IDs and coordinates are checked for every field
and snapshot. A temporal field must keep the same domain, side, basis, association, layout and support.
There is no silent remeshing, interpolation across missing snapshots, extrapolation, endpoint hold or floor.

The importer writes the existing canonical `time_s[T]` and `values[T,N,C]`; it adds no second runtime interpolator.
Public `create`/`check` rejects required time fields that do not cover the entire run. The existing engine merges
required field knots into its macro grid and evaluates fields at actual integrator-stage/hit/remainder times.
Particle dt, input snapshot spacing, release times and output clocks remain different facts. A successful import
certifies the declared discrete representation, not the unrecorded continuous producer dynamics or trajectory accuracy.

All referenced source files are read once and the same bytes are parsed and hashed. The bundle provenance and
`report.json` record per-field clocks, snapshot hashes, selected/provider row counts, maximum coordinate mismatch,
and any explicit axis projection at its actual snapshot time. Aggregate row counts count each unique values file
once; they are not particle counts. Field lineage preserves the model and provenance of any prescribed coefficients.
Interpolating nonlinear derived coefficients is not equivalent to deriving them from interpolated primitives.

`init --example xy-time-field` writes editable geometry, snapshot CSVs, `field-mapping.yaml` and `field-recipe.yaml`.
It uses this same importer/publisher route; `rz-charged` provides the corresponding static RZ example.

## Scope, identity and native meaning

Prefer a genuine scoped mesh node ID and verify its coordinates. Without it, set `node_id_column: null` and
prove the selected coordinate bijection within the declared export tolerance. Row/probe indices are not mesh IDs.
Field node IDs are decoded from their original numeric tokens as exact signed int64 integers, including
integer-valued decimal/exponent notation. They never pass through float64 for identity matching. IDs outside
int64, nonintegers, missing selected IDs, duplicate IDs and mismatches are rejected before publication.
Canonical domain, physical boundary and material IDs use signed int32 storage; their configured ranges are
checked before mesh-array construction. External node/cell/facet identities use signed int64 storage.
Physical field values remain float64. Mesh and field row order may differ; the same ID permutation orders
coordinates and all mapped values. The same exact identity interpretation applies independently to every snapshot. All rows may be reordered
between files; selected IDs and coordinates must still match the fixed mesh. Format 5 requires the explicit
`snapshots` list even for static fields; earlier mapping formats are rejected. Existing valid canonical bundles
retain their schema meaning, while a bundle built from rounded identities requires re-import of original tokens.
`domain_scope` is null or `{column, mode, evidence}` with `equals_domain_id` or `finite`.
`equals_domain_id` decodes finite scope IDs exactly as int64; NaN scope rows are excluded. Scope and finite
coordinates are selected before decoding node IDs, so missing node IDs/primitives outside that selection
remain permitted. No missing selected primitive is filled or rounded into an identity.
The latter needs independent evidence that the anchor column identifies the selected producer domain;
finite values alone do not establish physical support. Surviving duplicate or missing selected rows are rejected.

For `provider: comsol`, every producer record additionally requires dataset, solution and a nonempty member
mapping with the actual selection/indexing. Preserve actual native time, side, recovery, reader/version and
export evidence. Unrecorded historical facts remain unrecorded; a successful import does not authenticate them.
Generic `provider: csv` requires no fabricated native dataset/solution/member.

RZ axis exclusions must be exact axis facets; all remaining perimeter boundary IDs map exactly once to groups.
The symmetry axis is not a particle wall. `axis_transform` defaults to null; an explicit correction declares
component, maximum absolute correction and physical reason. Raw values and changed-node/cell effects are recorded.
No missing field is filled with zero or nearest neighbors. Selected-node finite coverage and off-node transfer
accuracy are separate checks; particle dt refinement cannot remove field-representation error.

Moving/remeshed geometry, discontinuities, cell fields, multi-domain union, native 3D and general CAD
repair are outside this client. Other representations require a justified producer and independent checks.

```console
uv run --locked pytest tests/verification/test_csv_adapter.py -q
```

The implementation has one owner per stage: `configuration.py` parses the strict mapping, `geometry.py` builds
the selected mesh and boundary ownership, `field_series.py` joins and converts fields on that fixed mesh,
`normalization.py` decodes numeric CSV tokens, and `workflow.py` binds snapshots and publishes the complete bundle.
