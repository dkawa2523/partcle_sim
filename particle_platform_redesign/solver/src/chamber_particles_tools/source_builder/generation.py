"""Explicit axisymmetric density sampling and realized-row angular expansion."""

from __future__ import annotations

import csv
import hashlib
import json
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

from chamber_particles.case_format import (
    SOURCE_WEIGHT_MEANINGS,
    DataBundle,
    P1TriLayout,
    RealizedSource,
    RealizedSurfaceSource,
    RealizedTableSource,
    read_with_info,
    write,
)
from chamber_particles.yaml_input import parse_document

from ..bundle_publication import bundle_publication
from .producer import _PROPERTIES

GENERATION_REVISION = "axisymmetric_density_and_row_expansion_v1"
_DRAW_BATCH = 65_536


def _mapping(value: object, label: str) -> dict[str, Any]:
    if not isinstance(value, Mapping) or any(not isinstance(key, str) for key in value):
        raise ValueError(f"{label} must be a mapping with text keys")
    return dict(value)


def _keys(value: Mapping[str, Any], required: set[str], optional: set[str], label: str) -> None:
    if set(value) - required - optional or required - set(value):
        raise ValueError(f"{label} has missing or unknown keys")


def _number(value: object, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value):
        raise ValueError(f"{label} must be a finite number")
    return float(value)


def _integer(value: object, label: str, minimum: int = 0) -> int:
    if type(value) is not int or value < minimum or value > np.iinfo(np.int64).max:
        raise ValueError(f"{label} must be an integer >= {minimum} within int64")
    return value


def _load(configuration: str | Path) -> tuple[dict[str, Any], DataBundle, dict[str, object]]:
    path = Path(configuration).expanduser().resolve()
    raw = path.read_bytes()
    config = _mapping(parse_document(raw), "source configuration")
    if (
        type(config.get("format_version")) is not int
        or config["format_version"] != 1
        or not isinstance(config.get("input_bundle"), str)
    ):
        raise ValueError("source generation/expansion requires format_version 1 and input_bundle")
    bundle_path = (path.parent / config["input_bundle"]).resolve()
    data, info = read_with_info(bundle_path)
    if data.coordinate_system != "axisymmetric_rz":
        raise ValueError("axisymmetric source production requires an RZ geometry")
    identity: dict[str, object] = {
        "configuration_sha256": "sha256:" + hashlib.sha256(raw).hexdigest(),
        "input_bundle": str(bundle_path),
        "input_content_hash": info.content_hash,
        "revision": GENERATION_REVISION,
        "numpy_version": np.__version__,
    }
    return config, data, identity


def _angular(value: object, *, generation: bool) -> tuple[float, float, float]:
    spec = _mapping(value, "angular")
    _keys(
        spec,
        {"kind", "start_rad", "end_rad"} | ({"population"} if generation else set()),
        set(),
        "angular",
    )
    if spec["kind"] != "uniform":
        raise ValueError("the supported angular law is explicit uniform angle")
    first, last = _number(spec["start_rad"], "start_rad"), _number(spec["end_rad"], "end_rad")
    width = last - first
    if not 0 < width <= 2 * np.pi:
        raise ValueError("angular width must be positive and no greater than 2*pi")
    population = spec.get("population", "sector")
    if population not in ("sector", "redistribute_full_circle"):
        raise ValueError("angular.population must be sector or redistribute_full_circle")
    return first, last, 2 * np.pi if population == "redistribute_full_circle" else width


def _random(config: Mapping[str, Any]) -> np.random.Generator:
    seed = config.get("seed")
    if type(seed) is not int or not 0 <= seed < 2**64:
        raise ValueError("seed must be an unsigned 64-bit integer")
    return np.random.Generator(np.random.PCG64(seed))


def _ids(start: object, count: int) -> np.ndarray:
    first = _integer(start, "particle_id_start")
    if first + count - 1 > np.iinfo(np.int64).max:
        raise ValueError("generated particle IDs exceed int64")
    return np.arange(count, dtype="<i8") + first


def _density(data: DataBundle, raw: object, measure: str) -> np.ndarray:
    spec = _mapping(raw, "density")
    expected = {
        "volume_population": "1/m^3",
        "surface_population": "1/m^2",
        "surface_emission_rate": "1/(m^2*s)",
    }[measure]
    if spec.get("kind") == "uniform":
        _keys(spec, {"kind", "value", "unit"}, set(), "density")
        values = np.full(data.geometry.nodes_m.shape[0], _number(spec["value"], "density.value"))
        unit = spec["unit"]
    elif spec.get("kind") == "p1_field":
        _keys(spec, {"kind", "field"}, set(), "density")
        values, unit = _p1_density(data, spec["field"])
    else:
        raise ValueError("density.kind must be uniform or p1_field")
    if (
        unit != expected
        or not np.isfinite(values).all()
        or np.any(values < 0)
        or not np.any(values > 0)
    ):
        raise ValueError(
            f"density requires finite nonnegative {expected} values and positive total"
        )
    return values


def _p1_density(data: DataBundle, name: str) -> tuple[np.ndarray, str]:
    field = next((field for field in data.fields if field.name == name), None)
    if field is None:
        raise ValueError("density.field does not identify an input field")
    layout = next(layout for layout in data.layouts if layout.name == field.layout)
    if (
        not isinstance(layout, P1TriLayout)
        or data.geometry.quad4 is not None
        or data.geometry.tri3 is None
    ):
        raise ValueError("nonuniform density currently requires a P1 triangle field/geometry")
    if (
        field.time_s is not None
        or field.association != "node"
        or len(field.components) != 1
        or not np.array_equal(layout.nodes_m, data.geometry.nodes_m)
        or not np.array_equal(layout.connectivity, data.geometry.tri3)
        or not np.all(layout.cell_support == 1)
    ):
        raise ValueError("density requires static scalar nodal P1 values on the full geometry mesh")
    return field.values[:, 0], field.unit


def _categories(weights: np.ndarray, rng: np.random.Generator, count: int) -> np.ndarray:
    maximum = float(weights.max(initial=0))
    if maximum <= 0 or not np.isfinite(weights).all() or np.any(weights < 0):
        raise ValueError("source measure must be finite, nonnegative and nonzero")
    # Small-to-large accumulation keeps a small positive cell from disappearing
    # after a much larger prefix; no density/category floor is introduced.
    order = np.argsort(weights, kind="stable")
    ordered = weights[order]
    cumulative = np.cumsum(ordered / maximum)
    cumulative /= cumulative[-1]
    if np.any((ordered > 0) & (np.diff(np.concatenate(([0.0], cumulative))) == 0)):
        raise ValueError(
            "source probability range cannot be represented without losing a positive category"
        )
    return order[np.searchsorted(cumulative, rng.random(count), side="right")]


def _conditional_barycentric(
    density: np.ndarray, radius: np.ndarray, rng: np.random.Generator
) -> np.ndarray:
    """Sample n*r as a positive barycentric-product/Dirichlet mixture."""
    count, width = density.shape
    output = np.empty((count, width))
    for start in range(0, count, _DRAW_BATCH):
        stop = min(start + _DRAW_BATCH, count)
        weights = density[start:stop, :, None] * radius[start:stop, None, :]
        weights *= 1 + np.eye(width)[None, :, :]
        cumulative = np.cumsum(weights.reshape((-1, width * width)), axis=1)
        cumulative /= cumulative[:, -1, None]
        category = np.sum(rng.random(stop - start)[:, None] >= cumulative[:, :-1], axis=1)
        for i in range(width):
            for j in range(width):
                rows = np.flatnonzero(category == width * i + j)
                alpha = np.ones(width)
                alpha[i] += 1
                alpha[j] += 1
                output[start + rows] = rng.dirichlet(alpha, rows.size)
    return output


def _triangles(data: DataBundle) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    geometry = data.geometry
    blocks, types, parents = [], [], []
    if geometry.tri3 is not None:
        blocks.append(geometry.tri3)
        types.append(np.ones(len(geometry.tri3), dtype="<i4"))
        parents.append(np.arange(len(geometry.tri3), dtype="<i8"))
    if geometry.quad4 is not None:
        cells = geometry.quad4
        blocks.append(np.stack((cells[:, [0, 1, 2]], cells[:, [0, 2, 3]]), axis=1).reshape((-1, 3)))
        types.append(np.full(2 * len(cells), 2, dtype="<i4"))
        parents.append(np.repeat(np.arange(len(cells), dtype="<i8"), 2))
    return np.concatenate(blocks), np.concatenate(types), np.concatenate(parents)


def _volume(data: DataBundle, density: np.ndarray, count: int, rng: np.random.Generator):
    cells, types, parents = _triangles(data)
    nodes = data.geometry.nodes_m[cells]
    left, right = nodes[:, 1] - nodes[:, 0], nodes[:, 2] - nodes[:, 0]
    area = (left[:, 0] * right[:, 1] - left[:, 1] * right[:, 0]) / 2
    if not np.all(area > 0):
        raise ValueError("volume sampling requires positive oriented triangle measures")
    scale = float(density.max())
    n, r = density[cells] / scale, nodes[:, :, 0]
    mass = area * (n.sum(axis=1) * r.sum(axis=1) + (n * r).sum(axis=1)) / 12
    chosen = _categories(mass, rng, count)
    bary = _conditional_barycentric(n[chosen], r[chosen], rng)
    rz = np.einsum("ni,nij->nj", bary, nodes[chosen])
    return (
        rz,
        float(mass.sum() * scale),
        {
            "geometry_cell_type": types[chosen],
            "cell_local_index": parents[chosen],
            "sampling_triangle_index": chosen,
        },
    )


def _surface(
    data: DataBundle,
    density: np.ndarray,
    boundary_ids: object,
    count: int,
    rng: np.random.Generator,
):
    if (
        not isinstance(boundary_ids, list)
        or not boundary_ids
        or any(type(value) is not int for value in boundary_ids)
    ):
        raise ValueError("surface_boundary_ids must explicitly list boundary IDs")
    known = set(map(int, data.geometry.boundary.boundary_id))
    if len(set(boundary_ids)) != len(boundary_ids) or set(boundary_ids) - known:
        raise ValueError("surface_boundary_ids must be unique and known")
    facets = np.flatnonzero(np.isin(data.geometry.boundary.boundary_id, boundary_ids))
    nodes = data.geometry.nodes_m[data.geometry.boundary.line2[facets]]
    scale = float(density.max())
    n = density[data.geometry.boundary.line2[facets]] / scale
    r = nodes[:, :, 0]
    length = np.linalg.norm(nodes[:, 1] - nodes[:, 0], axis=1)
    mass = length * (n.sum(axis=1) * r.sum(axis=1) + (n * r).sum(axis=1)) / 6
    chosen = _categories(mass, rng, count)
    bary = _conditional_barycentric(n[chosen], r[chosen], rng)
    parameter = bary[:, 1].copy()
    if np.any((parameter <= 0) | (parameter >= 1)):
        raise ValueError("surface sampling rounded to a facet endpoint")
    return facets[chosen], parameter, float(mass.sum() * scale)


def _properties(raw: object, count: int) -> dict[str, np.ndarray]:
    spec = _mapping(raw, "properties")
    required = set(_PROPERTIES) - {"model_weight"}
    _keys(spec, required, set(), "properties")
    result = {
        name: np.full(count, _number(spec[name], name), dtype="<f8")
        for name in required - {"material_id"}
    }
    material = _integer(spec["material_id"], "material_id")
    if material > np.iinfo(np.int32).max:
        raise ValueError("material_id must fit int32")
    result["material_id"] = np.full(count, material, dtype="<i4")
    return result


def _velocity(raw: object, theta: np.ndarray) -> np.ndarray:
    spec = _mapping(raw, "velocity")
    _keys(spec, {"basis", "value_m_s"}, set(), "velocity")
    values = np.asarray(spec["value_m_s"], dtype=np.float64)
    if values.shape != (3,) or not np.isfinite(values).all():
        raise ValueError("velocity.value_m_s requires three finite components")
    if spec["basis"] == "cartesian_xyz":
        return np.tile(values, (theta.size, 1))
    if spec["basis"] != "cylindrical_r_theta_z":
        raise ValueError("velocity basis must be cartesian_xyz or cylindrical_r_theta_z")
    return np.column_stack(
        (
            values[0] * np.cos(theta) - values[1] * np.sin(theta),
            values[0] * np.sin(theta) + values[1] * np.cos(theta),
            np.full(theta.size, values[2]),
        )
    )


def _releases(
    raw: object, count: int, measure: str, rng: np.random.Generator
) -> tuple[np.ndarray, float]:
    spec = _mapping(raw, "release")
    if measure != "surface_emission_rate":
        _keys(spec, {"time_s"}, set(), "release")
        return np.full(count, _number(spec["time_s"], "release.time_s")), 1.0
    _keys(spec, {"start_s", "end_s"}, set(), "release")
    first, last = (
        _number(spec["start_s"], "release.start_s"),
        _number(spec["end_s"], "release.end_s"),
    )
    if not first < last or not np.isfinite(last - first) or np.nextafter(first, last) >= last:
        raise ValueError("surface emission requires a representable positive time interval")
    times = first + (last - first) * rng.random(count)
    if np.any(times >= last):
        raise ValueError("release time realization rounded outside its half-open interval")
    return times, last - first


def _weights(config: Mapping[str, Any], population: float, count: int) -> np.ndarray:
    meaning = config["weight_meaning"]
    if not isinstance(meaning, str) or meaning not in SOURCE_WEIGHT_MEANINGS:
        raise ValueError("weight_meaning is unsupported")
    if not np.isfinite(population) or population <= 0:
        raise ValueError("integrated source population must be finite and positive")
    total = population if meaning == "physical_particle_count" else 1.0
    if meaning == "model":
        total = _number(config.get("total_model_weight"), "total_model_weight")
    elif "total_model_weight" in config:
        raise ValueError("total_model_weight is only used with model weights")
    if not np.isfinite(total / count) or total / count <= 0:
        raise ValueError("the requested positive model weight is not representable")
    return np.full(count, total / count)


def generate_from_configuration(
    configuration: str | Path, output_directory: str | Path
) -> dict[str, object]:
    """Publish XYZ source rows sampled from a declared static RZ population/rate."""
    config, data, identity = _load(configuration)
    required = {
        "format_version",
        "input_bundle",
        "table",
        "particle_count",
        "particle_id_start",
        "seed",
        "measure",
        "density",
        "angular",
        "velocity",
        "properties",
        "release",
        "weight_meaning",
    }
    _keys(
        config, required, {"surface_boundary_ids", "total_model_weight"}, "generation configuration"
    )
    count = _integer(config["particle_count"], "particle_count", 1)
    ids = _ids(config["particle_id_start"], count)
    measure = config["measure"]
    if measure not in ("volume_population", "surface_population", "surface_emission_rate"):
        raise ValueError("measure must select a population or a surface emission rate")
    first, last, angular_measure = _angular(config["angular"], generation=True)
    rng = _random(config)
    theta = np.mod(rng.uniform(first, last, count), 2 * np.pi)
    density = _density(data, config["density"], measure)
    release, duration = _releases(config["release"], count, measure, rng)
    locations, origin, integrated = _generated_locations(data, config, density, theta, rng)
    population = integrated * angular_measure * duration
    common: dict[str, Any] = dict(
        name=config["table"],
        particle_id=ids,
        release_time_s=release,
        velocity_m_s=_velocity(config["velocity"], theta),
        state_basis="cartesian_xyz",
        model_weight=_weights(config, population, count),
        weight_meaning=config["weight_meaning"],
        **_properties(config["properties"], count),
    )
    source = (
        RealizedTableSource(**common, **locations)
        if measure == "volume_population"
        else RealizedSurfaceSource(**common, **locations)
    )
    details: dict[str, object] = {
        "operation": "source-generate",
        "configuration": config,
        "integrated_population": population,
        "angular_measure_rad": angular_measure,
        "sampled_angular_width_rad": last - first,
        "sampling": "positive barycentric-product Dirichlet mixture for density*r; fixed declared properties/velocity law",
        "weight_meaning": source.weight_meaning,
        "particle_count": count,
        "assumption": "configured source law; not inferred native emission or a stationary particle population",
    }
    return _publish(data, source, identity, details, origin, Path(output_directory))


def _generated_locations(
    data: DataBundle,
    config: Mapping[str, Any],
    density: np.ndarray,
    theta: np.ndarray,
    rng: np.random.Generator,
):
    count = theta.size
    if config["measure"] == "volume_population":
        if "surface_boundary_ids" in config:
            raise ValueError("volume_population does not use surface_boundary_ids")
        rz, integrated, origin = _volume(data, density, count, rng)
        position = np.column_stack((rz[:, 0] * np.cos(theta), rz[:, 0] * np.sin(theta), rz[:, 1]))
        return {"position_m": position}, origin, integrated
    facets, parameter, integrated = _surface(
        data, density, config.get("surface_boundary_ids"), count, rng
    )
    return (
        {"facet_id": facets, "facet_parameter": parameter, "azimuth_rad": theta},
        {"facet_id": facets},
        integrated,
    )


def _publish(
    data: DataBundle,
    source: RealizedSource,
    identity: dict[str, object],
    details: dict[str, object],
    correspondence: dict[str, np.ndarray],
    destination: Path,
) -> dict[str, object]:
    destination = destination.expanduser().resolve()
    previous = json.loads(data.provenance_json)
    metadata = dict(previous["producer_metadata"])
    metadata["source_production"] = {**identity, **details}
    provenance = {
        **previous,
        "producer": "chamber_particles_tools.source_builder",
        "producer_version": GENERATION_REVISION,
        "source_sha256": identity["configuration_sha256"],
        "producer_metadata": metadata,
    }
    bundle = replace(
        data, provenance_json=json.dumps(provenance, allow_nan=False), sources=(source,)
    )
    with bundle_publication(destination) as staging:
        info = write(staging / "bundle.h5", bundle)
        with (staging / "correspondence.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(("particle_id", *correspondence))
            writer.writerows(zip(source.particle_id, *correspondence.values(), strict=True))
        report: dict[str, object] = {
            **identity,
            **details,
            "output_bundle": str(destination / "bundle.h5"),
            "content_hash": info.content_hash,
            "correspondence_csv": str(destination / "correspondence.csv"),
            "source_tables": [source.name],
            "state_basis": source.state_basis,
            "next_step": "create a case recipe selecting this bundle and existing_table; check/run uses the normal publisher",
        }
        (staging / "report.json").write_text(
            json.dumps(report, allow_nan=False, indent=2) + "\n", encoding="utf-8"
        )
    return report


def expand_from_configuration(
    configuration: str | Path, output_directory: str | Path
) -> dict[str, object]:
    """Redistribute existing parent rows over angle while preserving parent weight."""
    config, data, identity = _load(configuration)
    required = {
        "format_version",
        "input_bundle",
        "source_table",
        "table",
        "copies",
        "particle_id_start",
        "seed",
        "angular",
        "angular_operation",
        "release",
    }
    _keys(config, required, {"azimuthal_velocity_m_s"}, "expansion configuration")
    source = next(
        (source for source in data.sources if source.name == config["source_table"]), None
    )
    if source is None:
        raise ValueError("source_table does not identify a canonical source")
    copies = _integer(config["copies"], "copies", 1)
    order = np.repeat(np.argsort(source.particle_id, kind="stable"), copies)
    ids = _ids(config["particle_id_start"], order.size)
    first, last, _measure = _angular(config["angular"], generation=False)
    theta = _random(config).uniform(first, last, order.size)
    location, velocity = _expanded_state(source, config, order, theta)
    common: dict[str, Any] = dict(
        name=config["table"],
        particle_id=ids,
        release_time_s=_expanded_release(source, config["release"], order),
        velocity_m_s=velocity,
        state_basis="cartesian_xyz",
        weight_meaning=source.weight_meaning,
        **{name: getattr(source, name)[order].copy() for name in _PROPERTIES},
    )
    common["model_weight"] /= copies
    result = (
        RealizedTableSource(**common, **location)
        if isinstance(source, RealizedTableSource)
        else RealizedSurfaceSource(**common, **location)
    )
    correspondence = {
        "parent_particle_id": source.particle_id[order],
        "child_ordinal": np.tile(np.arange(copies), source.particle_id.size),
    }
    details: dict[str, object] = {
        "operation": "source-expand",
        "configuration": config,
        "parent_particles": int(source.particle_id.size),
        "particle_count": int(ids.size),
        "weight_meaning": source.weight_meaning,
        "parent_weight_sum": float(source.model_weight.sum()),
        "child_weight_sum": float(result.model_weight.sum()),
        "meaning": "parent weight redistributed over the selected angle range; no automatic sector restriction factor",
        "independence": "children share their parent initial row; child count is not the number of independent parent samples",
    }
    return _publish(data, result, identity, details, correspondence, Path(output_directory))


def _expanded_release(source: RealizedSource, raw: object, order: np.ndarray) -> np.ndarray:
    spec = _mapping(raw, "release")
    if spec.get("mode") == "preserve":
        _keys(spec, {"mode"}, set(), "release")
        return source.release_time_s[order].copy()
    if spec.get("mode") != "new_epoch":
        raise ValueError("release.mode must explicitly select preserve or new_epoch")
    _keys(spec, {"mode", "time_s"}, set(), "release")
    return np.full(order.size, _number(spec["time_s"], "release.time_s"))


def _expanded_state(
    source: RealizedSource, config: Mapping[str, Any], order: np.ndarray, theta: np.ndarray
):
    if source.state_basis == "cylindrical_rz":
        if config["angular_operation"] != "place_rz_rows":
            raise ValueError("RZ parent rows require angular_operation: place_rz_rows")
        azimuthal = _number(config.get("azimuthal_velocity_m_s"), "azimuthal_velocity_m_s")
        radial, axial = source.velocity_m_s[order, 0], source.velocity_m_s[order, 1]
        velocity = np.column_stack(
            (
                radial * np.cos(theta) - azimuthal * np.sin(theta),
                radial * np.sin(theta) + azimuthal * np.cos(theta),
                axial,
            )
        )
        if isinstance(source, RealizedTableSource):
            rz = source.position_m[order]
            location = {
                "position_m": np.column_stack(
                    (rz[:, 0] * np.cos(theta), rz[:, 0] * np.sin(theta), rz[:, 1])
                )
            }
        else:
            location = {
                "facet_id": source.facet_id[order],
                "facet_parameter": source.facet_parameter[order],
                "azimuth_rad": np.mod(theta, 2 * np.pi),
            }
        return location, velocity
    if source.state_basis != "cartesian_xyz" or config["angular_operation"] != "rotate_xyz_rows":
        raise ValueError("XYZ parents require angular_operation: rotate_xyz_rows")
    if "azimuthal_velocity_m_s" in config:
        raise ValueError("XYZ parent velocities are preserved; azimuthal_velocity_m_s is not used")
    velocity = _rotate_xyz(source.velocity_m_s[order], theta)
    if isinstance(source, RealizedTableSource):
        return {"position_m": _rotate_xyz(source.position_m[order], theta)}, velocity
    if source.azimuth_rad is None:
        raise ValueError("XYZ surface parent is missing its azimuth authority")
    return {
        "facet_id": source.facet_id[order],
        "facet_parameter": source.facet_parameter[order],
        "azimuth_rad": np.mod(source.azimuth_rad[order] + theta, 2 * np.pi),
    }, velocity


def _rotate_xyz(vector: np.ndarray, angle: np.ndarray) -> np.ndarray:
    return np.column_stack(
        (
            np.cos(angle) * vector[:, 0] - np.sin(angle) * vector[:, 1],
            np.sin(angle) * vector[:, 0] + np.cos(angle) * vector[:, 1],
            vector[:, 2],
        )
    )
