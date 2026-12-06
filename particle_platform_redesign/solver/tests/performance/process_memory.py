"""OS process memory and execution-environment observations for performance clients."""

from __future__ import annotations

import ctypes
import hashlib
import os
import platform
import sys
from importlib import metadata
from pathlib import Path
from typing import Any

import h5py
import numpy as np


class _WindowsProcessMemoryCounters(ctypes.Structure):
    _fields_ = [
        ("cb", ctypes.c_ulong),
        ("page_fault_count", ctypes.c_ulong),
        ("peak_working_set_size", ctypes.c_size_t),
        ("working_set_size", ctypes.c_size_t),
        ("quota_peak_paged_pool_usage", ctypes.c_size_t),
        ("quota_paged_pool_usage", ctypes.c_size_t),
        ("quota_peak_non_paged_pool_usage", ctypes.c_size_t),
        ("quota_non_paged_pool_usage", ctypes.c_size_t),
        ("pagefile_usage", ctypes.c_size_t),
        ("peak_pagefile_usage", ctypes.c_size_t),
    ]


def process_memory_bytes() -> tuple[int, int | None, str]:
    if sys.platform == "win32":
        counters = windows_process_memory()
        return (
            int(counters.peak_working_set_size),
            int(counters.working_set_size),
            "Windows GetProcessMemoryInfo",
        )

    import resource

    platform_resource: Any = resource
    maximum = int(platform_resource.getrusage(platform_resource.RUSAGE_SELF).ru_maxrss)
    peak_bytes = maximum if sys.platform == "darwin" else maximum * 1024
    if sys.platform.startswith("linux"):
        fields_value = Path("/proc/self/statm").read_text(encoding="ascii").split()
        resident_pages = int(fields_value[1])
        return peak_bytes, resident_pages * int(os.sysconf("SC_PAGE_SIZE")), "getrusage + /proc"
    return peak_bytes, None, "getrusage"


def windows_process_memory() -> _WindowsProcessMemoryCounters:
    if sys.platform != "win32":
        raise OSError("Windows process memory requires win32")
    else:
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        psapi = ctypes.WinDLL("psapi", use_last_error=True)
        get_current_process = kernel32.GetCurrentProcess
        get_current_process.restype = ctypes.c_void_p
        get_process_memory_info = psapi.GetProcessMemoryInfo
        get_process_memory_info.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(_WindowsProcessMemoryCounters),
            ctypes.c_ulong,
        ]
        get_process_memory_info.restype = ctypes.c_int
        counters = _WindowsProcessMemoryCounters()
        counters.cb = ctypes.sizeof(counters)
        succeeded = get_process_memory_info(
            get_current_process(),
            ctypes.byref(counters),
            counters.cb,
        )
        if not succeeded:
            raise OSError(ctypes.get_last_error(), "GetProcessMemoryInfo failed")
        return counters


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return f"sha256:{digest.hexdigest()}"


def directory_bytes(path: Path) -> int:
    return sum(item.stat().st_size for item in path.rglob("*") if item.is_file())


def machine_metadata(*, driver_path: Path | None = None) -> dict[str, Any]:
    """Describe the host; a driver hash identifies an explicitly supplied workload."""
    lock_path = Path(__file__).resolve().parents[2] / "uv.lock"
    result = {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor() or "unreported",
        "logical_cpu_count": os.cpu_count(),
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "h5py": h5py.__version__,
        "chamber_particles": metadata.version("chamber-particles"),
        "uv_lock_sha256": file_sha256(lock_path),
        "peak_rss_source": process_memory_bytes()[2],
    }
    if driver_path is not None:
        result["driver_sha256"] = file_sha256(driver_path)
    return result
