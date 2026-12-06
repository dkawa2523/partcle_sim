"""Identity of public result records, separate from timing and physical accuracy."""

from __future__ import annotations

import hashlib
import json
import struct
from collections.abc import Iterable, Iterator
from dataclasses import fields
from typing import Any

import numpy as np

RESULT_PAYLOAD_DIGEST_REVISION = "public_result_record_stream_v1"

_STABLE_MANIFEST_KEYS = (
    "status",
    "result_schema_version",
    "result_algorithm_revision",
    "case_name",
    "case_file_hash",
    "data_content_hash",
    "case_schema_version",
    "data_coordinate_system",
    "motion_mode",
    "random_draw_kinds",
    "requested",
    "resolved",
    "time",
    "event",
    "event_refinement",
    "boundary_interactions",
    "source_id_to_name",
    "lifecycle_counts",
    "failure_reason_codes",
    "failure_reason_counts",
    "prepared_stability_upper_bounds",
    "counts",
)


def digest_record(digest: Any, name: str, value: Any) -> None:
    _digest_bytes(digest, name.encode("utf-8"))
    for field in fields(value):
        field_value = getattr(value, field.name)
        label = f"{name}.{field.name}"
        if isinstance(field_value, np.ndarray):
            _digest_array(digest, label, field_value)
        else:
            _digest_json(digest, label, field_value)


def _digest_array(digest: Any, name: str, array: np.ndarray) -> None:
    _digest_json(
        digest,
        f"{name}.metadata",
        {"dtype": array.dtype.str, "shape": list(array.shape)},
    )
    if not array.size:
        _digest_bytes(digest, b"")
        return
    if array.dtype.hasobject or array.dtype.kind in "US":
        _digest_json(digest, name, array.tolist())
        return
    contiguous = array if array.flags.c_contiguous else np.ascontiguousarray(array)
    _digest_bytes(digest, memoryview(contiguous).cast("B"))


def _digest_json(digest: Any, name: str, value: object) -> None:
    _digest_bytes(digest, name.encode("utf-8"))
    encoded = json.dumps(value, allow_nan=False, sort_keys=True, separators=(",", ":")).encode()
    _digest_bytes(digest, encoded)


def _digest_bytes(digest: Any, value: bytes | memoryview) -> None:
    digest.update(struct.pack("<Q", len(value)))
    digest.update(value)


def core_records(result: Any) -> Iterator[tuple[str, Any]]:
    """Yield final, release, boundary, failure, and lifecycle records once."""
    for name, reader in (
        ("final", result.read_final),
        ("release_events", result.read_release_events),
        ("boundary_events", result.read_boundary_events),
        ("failure_events", result.read_failure_events),
        ("lifecycle_series", result.read_lifecycle_series),
    ):
        yield name, reader()


def _observation_records(values: Iterable[Any], label: str) -> Iterator[tuple[str, Any]]:
    # Do not retain the last large record while requesting the next one.
    # enumerate can keep its cached result tuple alive across that next read.
    index = 0
    for value in values:
        yield f"{label}/{index}", value
        del value
        index += 1


def _full_records(result: Any) -> Iterator[tuple[str, Any]]:
    yield from core_records(result)
    yield from _observation_records(result.iter_frames(), "frame")
    yield from _observation_records(result.iter_probes(), "probe")


def record_payload_digest(records: Iterable[tuple[str, Any]]) -> str:
    """Hash a declared record selection with names, dtype, shape, and values."""
    digest = hashlib.sha256()
    for name, value in records:
        digest_record(digest, name, value)
        del value
    return f"sha256:{digest.hexdigest()}"


def core_payload_digest(result: Any) -> str:
    """Identity without observations or manifest: compare output modes safely."""
    return record_payload_digest(core_records(result))


def scientific_payload_digest(result: Any) -> str:
    """Identity of core records and every emitted frame and probe."""
    return record_payload_digest(_full_records(result))


def probe_payload_digest(result: Any) -> str:
    """Identity of every emitted probe; does not stand for a full result."""
    return record_payload_digest(_observation_records(result.iter_probes(), "probe"))


def semantic_result_digest(result: Any) -> str:
    """Same-case identity including stable manifest facts and all public records."""
    manifest = result.manifest_document()
    stable_manifest = {key: manifest[key] for key in _STABLE_MANIFEST_KEYS if key in manifest}
    stable_manifest.update(
        {key: value for key, value in manifest.items() if key.endswith("_revision")}
    )
    digest = hashlib.sha256()
    _digest_json(digest, "manifest", stable_manifest)
    for name, value in _full_records(result):
        digest_record(digest, name, value)
        del value
    return f"sha256:{digest.hexdigest()}"
