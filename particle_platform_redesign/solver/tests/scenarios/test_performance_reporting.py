"""P14-U process-boundary observations survive a later operational failure."""

from __future__ import annotations

import argparse
import json
import subprocess
import weakref
from collections.abc import Callable, Iterator
from dataclasses import fields, replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import yaml

from chamber_particles import load_case, open_result, simulate
from tests.performance import p14u_representative as representative
from tests.performance.result_payload import (
    core_payload_digest,
    probe_payload_digest,
    scientific_payload_digest,
    semantic_result_digest,
)
from tests.verification.microcases import materialize_microcase


@pytest.mark.parametrize("fault", ["profile", "observation_fsync"])
def test_completed_worker_observations_survive_a_later_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fault: str
) -> None:
    # Keep the real driver, specification writer, process decoder and filesystem
    # publisher. Replace only scientific input creation and the process boundary;
    # these sentinel records are observations of this fault test, not timings.
    monkeypatch.setattr(representative, "_convergence_gate", lambda *args: {})
    monkeypatch.setattr(representative, "_rz_gate", lambda *args: {})

    def materialize(directory: Path, **settings: object) -> Path:
        directory.mkdir(parents=True)
        path = directory / "case.yaml"
        path.write_text("synthetic fault-test input", encoding="utf-8")
        return path

    monkeypatch.setattr(representative, "_materialize_xy_case", materialize)
    timed_caches: dict[tuple[int, str, int], Path] = {}
    returned: dict[str, str] = {}
    temporary_roots: set[Path] = set()
    profile_caches: list[Path] = []
    particle_counts = [32, 64]
    expected_observations = len(particle_counts) * 2 * 3

    def run_worker(command: list[str], **options: object) -> subprocess.CompletedProcess[str]:
        specification_path = Path(command[-1])
        specification = json.loads(specification_path.read_text(encoding="utf-8"))
        temporary_roots.add(specification_path.parents[2])
        environment = options["env"]
        assert isinstance(environment, dict)
        cache = Path(environment["NUMBA_CACHE_DIR"])
        if specification["operation"] == "profile":
            profile_caches.append(cache)
            assert cache == timed_caches[(max(particle_counts), "none", 0)]
            assert (cache / "compiled.marker").read_text(encoding="utf-8") == "64:none:0"
            return subprocess.CompletedProcess(command, 1, "", "injected profile failure")

        key = (
            specification["particle_count"],
            specification["output_mode"],
            specification["repeat_index"],
        )
        assert cache not in timed_caches.values()
        assert not cache.exists(), "each timed process requires an initially fresh cache"
        cache.mkdir(parents=True)
        (cache / "compiled.marker").write_text(":".join(map(str, key)), encoding="utf-8")
        timed_caches[key] = cache
        encoded = json.dumps({"fault_test_observation": specification}, sort_keys=True) + "\n"
        returned[specification_path.name] = encoded
        return subprocess.CompletedProcess(command, 0, encoded, "")

    monkeypatch.setattr(representative.subprocess, "run", run_worker)
    real_fsync = representative.os.fsync
    sync_count = 0

    def observe_sync(descriptor: int) -> None:
        nonlocal sync_count
        sync_count += 1
        # The final name must remain absent even while its complete temporary
        # file is being flushed. A direct exclusive write would expose it here.
        current_name = list(returned)[-1]
        assert not (observed_directory / current_name).exists()
        if fault == "observation_fsync" and sync_count == 3:
            raise OSError("injected observation fsync failure")
        real_fsync(descriptor)

    monkeypatch.setattr(representative.os, "fsync", observe_sync)

    report_path = tmp_path / "release.json"
    observed_directory = report_path.with_name(report_path.name + ".observations")
    arguments = argparse.Namespace(
        suite="release", particles=particle_counts, memory_limit_mb=8192, json_path=report_path
    )
    error_type = RuntimeError if fault == "profile" else OSError
    with pytest.raises(error_type, match="injected"):
        representative._driver(arguments)

    assert not report_path.exists(), "an incomplete attempt cannot publish a release report"
    assert temporary_roots and all(not root.exists() for root in temporary_roots)
    retained = {
        path.name: path.read_text(encoding="utf-8") for path in observed_directory.iterdir()
    }
    expected_count = expected_observations if fault == "profile" else 2
    assert len(retained) == expected_count
    assert retained == dict(list(returned.items())[:expected_count])
    for encoded in retained.values():
        assert set(json.loads(encoded)) == {"fault_test_observation"}
    if fault == "profile":
        assert sync_count == expected_observations
        assert len(timed_caches) == expected_observations
        assert profile_caches == [timed_caches[(max(particle_counts), "none", 0)]]
    else:
        assert sync_count == 3
        assert len(timed_caches) == 3
        assert not profile_caches


@pytest.fixture(scope="module")
def identity_result(tmp_path_factory: pytest.TempPathFactory) -> Any:
    root = tmp_path_factory.mktemp("performance-identity")
    paths = materialize_microcase("C09", root / "input")
    document = yaml.safe_load(paths.case_path.read_text(encoding="utf-8"))
    document["solver"]["event"]["max_interactions_per_step"] = 1
    document["solver"]["event"]["max_refinements"] = 1
    schedule = {"explicit_times_s": [0.0, 0.0005, 0.001]}
    document["output"] = {
        "trajectories": {"selection": "all", "schedule": schedule},
        "probes": {"particle_ids": [901], "schedule": schedule},
    }
    paths.case_path.write_text(yaml.safe_dump(document, sort_keys=False), encoding="utf-8")
    simulate(load_case(paths.case_path), root / "result")
    result = open_result(root / "result")
    assert result.read_failure_events().particle_id.size > 0
    assert result.read_boundary_events().particle_id.size > 0
    return result


def _changed_record(value: Any) -> Any:
    # Change actual public data, rather than a digest fixture or production encoder.
    for field in fields(value):
        array = getattr(value, field.name)
        if isinstance(array, np.ndarray) and array.size and array.dtype.kind in "fiu":
            changed = array.copy()
            if array.dtype.kind in "iu":
                changed.flat[0] += 1
            else:
                changed.flat[0] = np.nextafter(changed.flat[0], np.inf)
            return replace(value, **{field.name: changed})
    raise AssertionError("the public record must contain numerical payload")


def _result_proxy(result: Any) -> SimpleNamespace:
    return SimpleNamespace(
        read_final=result.read_final,
        read_release_events=result.read_release_events,
        read_boundary_events=result.read_boundary_events,
        read_failure_events=result.read_failure_events,
        read_lifecycle_series=result.read_lifecycle_series,
        iter_frames=result.iter_frames,
        iter_probes=result.iter_probes,
        manifest_document=result.manifest_document,
    )


@pytest.mark.parametrize(
    "section",
    [
        "read_final",
        "read_release_events",
        "read_boundary_events",
        "read_failure_events",
        "read_lifecycle_series",
        "iter_frames",
        "iter_probes",
    ],
)
def test_full_performance_identity_detects_each_public_payload_section(
    identity_result: Any, section: str
) -> None:
    changed = _result_proxy(identity_result)
    if section.startswith("read_"):
        value = _changed_record(getattr(identity_result, section)())
        setattr(changed, section, lambda: value)
        assert core_payload_digest(changed) != core_payload_digest(identity_result)
    else:
        records = list(getattr(identity_result, section)())
        assert len(records) > 1
        records[-1] = _changed_record(records[-1])
        setattr(changed, section, lambda: iter(records))
        assert core_payload_digest(changed) == core_payload_digest(identity_result)
    assert scientific_payload_digest(changed) != scientific_payload_digest(identity_result)
    assert semantic_result_digest(changed) != semantic_result_digest(identity_result)
    if section == "iter_probes":
        assert probe_payload_digest(changed) != probe_payload_digest(identity_result)
    else:
        assert probe_payload_digest(changed) == probe_payload_digest(identity_result)


def test_performance_identity_includes_manifest_only_in_semantic_scope(
    identity_result: Any,
) -> None:
    changed = _result_proxy(identity_result)
    manifest = identity_result.manifest_document()
    manifest["case_name"] = "another input"
    changed.manifest_document = lambda: manifest
    assert scientific_payload_digest(changed) == scientific_payload_digest(identity_result)
    assert semantic_result_digest(changed) != semantic_result_digest(identity_result)


def test_performance_identity_releases_each_record_before_the_next_read(
    identity_result: Any,
) -> None:
    owned: list[weakref.ReferenceType[np.ndarray]] = []

    def read_one(reader: Callable[[], Any]) -> Any:
        assert all(reference() is None for reference in owned), "previous record was not released"
        value = reader()
        field = next(
            field for field in fields(value) if isinstance(getattr(value, field.name), np.ndarray)
        )
        array = getattr(value, field.name).copy()
        owned.append(weakref.ref(array))
        return replace(value, **{field.name: array})

    class GuardedIterator:
        def __init__(self, values: Iterator[Any]) -> None:
            self.values = values

        def __iter__(self) -> GuardedIterator:
            return self

        def __next__(self) -> Any:
            return read_one(lambda: next(self.values))

    # A negative control shows that this oracle detects retained payload arrays.
    control = GuardedIterator(identity_result.iter_frames())
    retained = next(control)
    with pytest.raises(AssertionError, match="previous record"):
        next(control)
    del retained

    for digest in (
        core_payload_digest,
        scientific_payload_digest,
        probe_payload_digest,
        semantic_result_digest,
    ):
        result = _result_proxy(identity_result)
        for name in (
            "read_final",
            "read_release_events",
            "read_boundary_events",
            "read_failure_events",
            "read_lifecycle_series",
        ):
            reader = getattr(identity_result, name)
            setattr(result, name, lambda reader=reader: read_one(reader))
        result.iter_frames = lambda: GuardedIterator(identity_result.iter_frames())
        result.iter_probes = lambda: GuardedIterator(identity_result.iter_probes())
        digest(result)
        assert all(reference() is None for reference in owned)


@pytest.mark.parametrize("existing", ["report", "observations"])
def test_existing_attempt_rejected_before_measurement(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, existing: str
) -> None:
    report_path = tmp_path / "release.json"
    observation_directory = report_path.with_name(report_path.name + ".observations")
    if existing == "report":
        report_path.write_text("previous complete report", encoding="utf-8")
    else:
        observation_directory.mkdir()
        (observation_directory / "previous.json").write_text(
            "previous observation", encoding="utf-8"
        )

    def unexpected_measurement(*args: object) -> None:
        pytest.fail("a preexisting attempt must be rejected before measurement")

    monkeypatch.setattr(representative, "_convergence_gate", unexpected_measurement)
    arguments = argparse.Namespace(
        suite="release", particles=None, memory_limit_mb=8192, json_path=report_path
    )
    with pytest.raises(FileExistsError):
        representative._driver(arguments)
    if existing == "report":
        assert report_path.read_text(encoding="utf-8") == "previous complete report"
        assert not observation_directory.exists()
    else:
        assert not report_path.exists()
        assert (observation_directory / "previous.json").read_text(
            encoding="utf-8"
        ) == "previous observation"
