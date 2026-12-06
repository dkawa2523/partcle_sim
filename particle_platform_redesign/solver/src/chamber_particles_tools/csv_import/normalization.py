"""Strict numeric CSV decoding and canonical scalar conversion inputs."""

from __future__ import annotations

import csv
import io
import math
import re
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Final, cast

import numpy as np

_FINITE_NUMBER_TOKEN: Final = re.compile(r"[+-]?(?:(?:\d+(?:\.\d*)?)|(?:\.\d+))(?:[eE][+-]?\d+)?")


def _field_csv_rows(text: str, *, expected_columns: int, label: str) -> list[tuple[int, list[str]]]:
    rows: list[tuple[int, list[str]]] = []
    reader = csv.reader(io.StringIO(text, newline=""), strict=True)
    try:
        numbered_rows = [(reader.line_num, row) for row in reader]
    except csv.Error as error:
        raise ValueError(f"{label}: malformed CSV near line {reader.line_num}") from error
    for line_number, row in numbered_rows:
        if not row or all(not cell.strip() for cell in row):
            continue
        if row[0].lstrip().startswith("%"):
            continue
        if len(row) != expected_columns:
            raise ValueError(
                f"{label}: row {line_number} has {len(row)} columns; expected {expected_columns}"
            )
        parsed: list[str] = []
        for column, token in enumerate(row, start=1):
            value = token.strip()
            if not value:
                raise ValueError(f"{label}: row {line_number} column {column} is empty")
            if value.casefold() in {"nan", "+nan", "-nan"}:
                parsed.append(value)
                continue
            if _FINITE_NUMBER_TOKEN.fullmatch(value) is None:
                raise ValueError(f"{label}: row {line_number} column {column} is not numeric")
            parsed.append(value)
        rows.append((line_number, parsed))
    if not rows:
        raise ValueError(f"{label}: numeric table has no data rows")
    return rows


def _field_identifier(token: str, label: str) -> int | None:
    try:
        value = Decimal(token)
    except InvalidOperation as error:
        raise ValueError(f"{label} must be an exact int64 integer") from error
    if value.is_nan():
        return None
    if (
        not value.is_finite()
        or value != value.to_integral_value()
        or not -(2**63) <= value <= 2**63 - 1
    ):
        raise ValueError(f"{label} must be an exact int64 integer")
    return int(value)


def _field_float(token: str, label: str) -> float:
    value = float(token)
    if not math.isfinite(value) and not math.isnan(value):
        raise ValueError(f"{label} is not finite")
    return value


def _csv_rows(
    path: Path, content: bytes, required: tuple[str, ...]
) -> list[tuple[int, dict[str, str]]]:
    try:
        text = content.decode("utf-8-sig")
    except UnicodeDecodeError as error:
        raise ValueError(f"{path}: CSV is not valid UTF-8") from error
    reader = csv.DictReader(io.StringIO(text, newline=""), strict=True)
    if reader.fieldnames is None or tuple(reader.fieldnames) != required:
        raise ValueError(f"{path}: columns must be exactly {list(required)}")
    result: list[tuple[int, dict[str, str]]] = []
    try:
        rows = list(reader)
    except csv.Error as error:
        raise ValueError(f"{path}: malformed CSV near line {reader.line_num}") from error
    for index, row in enumerate(rows, start=2):
        if None in row or any(value is None for value in row.values()):
            raise ValueError(f"{path}:{index}: CSV row width does not match the header")
        result.append((index, cast(dict[str, str], dict(row))))
    return result


def _csv_int(value: str, path: Path, row: int, column: str, *, dtype: str = "<i8") -> int:
    try:
        result = int(value)
    except ValueError as error:
        raise ValueError(f"{path}:{row}: {column} must be an integer") from error
    return _integer(result, f"{path}:{row}: {column}", dtype=dtype)


def _csv_float(value: str, path: Path, row: int, column: str) -> float:
    try:
        result = float(value)
    except ValueError as error:
        raise ValueError(f"{path}:{row}: {column} must be numeric") from error
    if not math.isfinite(result):
        raise ValueError(f"{path}:{row}: {column} must be finite")
    return result


def _integer(value: object, label: str, *, dtype: str = "<i8") -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{label} must be an integer")
    bounds = np.iinfo(np.dtype(dtype))
    if not bounds.min <= value <= bounds.max:
        raise ValueError(f"{label} must fit {bounds.bits}-bit signed integer storage")
    return value


def _number(value: object, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValueError(f"{label} must be numeric")
    try:
        result = float(value)
    except OverflowError as error:
        raise ValueError(f"{label} must be finite") from error
    if not math.isfinite(result):
        raise ValueError(f"{label} must be finite")
    return result


def _positive_number(value: object, label: str) -> float:
    result = _number(value, label)
    if result <= 0.0:
        raise ValueError(f"{label} must be positive")
    return result


def _nonnegative_number(value: object, label: str) -> float:
    result = _number(value, label)
    if result < 0.0:
        raise ValueError(f"{label} must be nonnegative")
    return result
