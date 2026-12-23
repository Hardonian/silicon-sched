"""Safe, read-only hardware probe and structured topology/workload loaders.

Everything here is side-effect free: ``nvidia-smi`` and ``lscpu`` are invoked
by argument list (never through a shell) with strict timeouts, and missing
tooling raises a clean :class:`ProbeError`.
"""

from __future__ import annotations

import json
import os
import platform
import subprocess
from collections.abc import Mapping, Sequence
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .capabilities import reference_gpu_spec
from .mini_yaml import MiniYamlError, parse_yaml
from .models import GPUDevice, HostCPU, Topology, Workload, normalize_compute_cap

NVIDIA_SMI_FIELDS: tuple[str, ...] = (
    "uuid",
    "pci.bus_id",
    "name",
    "compute_cap",
    "memory.total",
    "memory.used",
    "memory.free",
    "temperature.gpu",
    "power.draw",
    "power.limit",
    "clocks_throttle_reasons.active",
)
PROBE_TIMEOUT_S = 5.0


class ProbeError(RuntimeError):
    """Raised when live probing or structured loading fails (safe to show a user)."""


def _to_float(token: str, default: float = 0.0) -> float:
    cleaned = token.strip()
    if not cleaned or cleaned.startswith("["):  # [N/A], [Not Supported], [Unknown Error]
        return default
    try:
        return float(cleaned)
    except ValueError:
        return default


def _to_int(token: str, default: int) -> int:
    cleaned = token.strip()
    if not cleaned or cleaned.startswith("["):
        return default
    try:
        return int(cleaned)
    except ValueError:
        return default


def parse_nvidia_smi(output: str) -> list[GPUDevice]:
    """Parse ``nvidia-smi --format=csv,noheader,nounits`` output into GPU devices."""
    gpus: list[GPUDevice] = []
    for lineno, raw in enumerate(output.splitlines(), start=1):
        line = raw.strip()
        if not line:
            continue
        cols = [col.strip() for col in line.split(",")]
        if len(cols) != len(NVIDIA_SMI_FIELDS):
            raise ProbeError(
                f"nvidia-smi line {lineno}: expected {len(NVIDIA_SMI_FIELDS)} columns, got {len(cols)}"
            )
        (
            uuid,
            pci_bus_id,
            name,
            compute_cap_raw,
            mem_total_raw,
            _mem_used_raw,
            mem_free_raw,
            temp_raw,
            power_raw,
            power_limit_raw,
            throttle_raw,
        ) = cols
        if not uuid or not name:
            raise ProbeError(f"nvidia-smi line {lineno}: missing uuid or name")
        try:
            compute_cap = normalize_compute_cap(compute_cap_raw)
        except ValueError as exc:
            raise ProbeError(
                f"nvidia-smi line {lineno}: invalid compute capability {compute_cap_raw!r}"
            ) from exc
        total_mib = round(_to_float(mem_total_raw))
        if total_mib <= 0:
            raise ProbeError(
                f"nvidia-smi line {lineno}: non-positive memory total {mem_total_raw!r}"
            )
        free_mib = min(round(_to_float(mem_free_raw)), total_mib)
        ref = reference_gpu_spec(name)
        gpus.append(
            GPUDevice(
                uuid=uuid,
                pci_bus_id=pci_bus_id,
                name=name,
                compute_cap=compute_cap,
                vram_total_mib=total_mib,
                vram_free_mib=free_mib,
                temp_c=_to_float(temp_raw),
                temp_limit_c=ref.temp_limit_c,
                power_w=_to_float(power_raw),
                power_limit_w=_to_float(power_limit_raw),
                bandwidth_gbs=ref.bandwidth_gbs,
                mem_type=ref.mem_type,
                throttle_reasons=throttle_raw or "0x0",
            )
        )
    if not gpus:
        raise ProbeError("nvidia-smi returned no GPU rows (no NVIDIA GPU visible to this user?)")
    return gpus


def run_nvidia_smi() -> str:
    """Run the read-only ``nvidia-smi`` CSV query with a hard timeout."""
    args = [
        "nvidia-smi",
        f"--query-gpu={','.join(NVIDIA_SMI_FIELDS)}",
        "--format=csv,noheader,nounits",
    ]
    try:
        result = subprocess.run(
            args,
            capture_output=True,
            text=True,
            timeout=PROBE_TIMEOUT_S,
            check=False,
            shell=False,
        )
    except FileNotFoundError as exc:
        raise ProbeError(
            "nvidia-smi not found on PATH; no NVIDIA tooling available "
            "(use --topology FILE or --mock FILE for dry runs)"
        ) from exc
    except subprocess.TimeoutExpired as exc:
        raise ProbeError(f"nvidia-smi timed out after {PROBE_TIMEOUT_S:.0f}s") from exc
    if result.returncode != 0:
        detail = (result.stderr or result.stdout or "").strip().splitlines()
        message = detail[0][:200] if detail else "no output"
        raise ProbeError(f"nvidia-smi failed (exit {result.returncode}): {message}")
    return result.stdout


def parse_meminfo(text: str) -> tuple[float, float]:
    """Return ``(ram_total_gb, ram_free_gb)`` from ``/proc/meminfo`` text."""
    values: dict[str, int] = {}
    for line in text.splitlines():
        if ":" not in line:
            continue
        key, _, rest = line.partition(":")
        parts = rest.strip().split()
        if parts and parts[0].isdigit():
            values[key.strip()] = int(parts[0])
    total_kb = values.get("MemTotal")
    free_kb = values.get("MemAvailable", values.get("MemFree"))
    if total_kb is None or free_kb is None:
        raise ProbeError("could not parse MemTotal/MemAvailable from /proc/meminfo")
    gib = 1024.0 * 1024.0
    total = round(total_kb / gib, 2)
    free = min(round(free_kb / gib, 2), total)
    return total, free


def parse_lscpu(text: str) -> HostCPU:
    """Parse ``lscpu`` text into a :class:`HostCPU`."""
    fields: dict[str, str] = {}
    for line in text.splitlines():
        if ":" not in line:
            continue
        key, _, value = line.partition(":")
        fields[key.strip()] = value.strip()
    arch = fields.get("Architecture") or platform.machine() or "unknown"
    logical = max(_to_int(fields.get("CPU(s)", ""), os.cpu_count() or 1), 1)
    sockets = max(_to_int(fields.get("Socket(s)", ""), 1), 1)
    per_socket_raw = _to_int(fields.get("Core(s) per socket", ""), 0)
    per_socket = per_socket_raw if per_socket_raw > 0 else max(logical // sockets, 1)
    physical = max(min(per_socket * sockets, logical), 1)
    numa = max(_to_int(fields.get("NUMA node(s)", ""), 1), 1)
    flags = fields.get("Flags", "").split()
    return HostCPU(
        arch=arch,
        physical_cores=physical,
        logical_cores=logical,
        numa_nodes=numa,
        has_avx512="avx512f" in flags,
    )


def probe_host() -> HostCPU:
    """Read-only host probe: ``/proc/meminfo`` + ``lscpu`` with safe fallbacks."""
    mem_total, mem_free = 0.0, 0.0
    meminfo = Path("/proc/meminfo")
    if meminfo.is_file():
        try:
            mem_total, mem_free = parse_meminfo(
                meminfo.read_text(encoding="utf-8", errors="replace")
            )
        except (OSError, ProbeError):
            mem_total, mem_free = 0.0, 0.0
    lscpu_result: subprocess.CompletedProcess[str] | None = None
    try:
        lscpu_result = subprocess.run(
            ["lscpu"],
            capture_output=True,
            text=True,
            timeout=PROBE_TIMEOUT_S,
            check=False,
            shell=False,
        )
    except (FileNotFoundError, subprocess.TimeoutExpired):
        lscpu_result = None
    if lscpu_result is not None and lscpu_result.returncode == 0 and lscpu_result.stdout.strip():
        host = parse_lscpu(lscpu_result.stdout)
    else:
        logical = os.cpu_count() or 1
        host = HostCPU(
            arch=platform.machine() or "unknown",
            physical_cores=max(logical // 2, 1),
            logical_cores=logical,
        )
    if mem_total or mem_free:
        host = replace(host, ram_total_gb=mem_total, ram_free_gb=mem_free)
    return host


def detect_p2p_matrix(uuids: Sequence[str]) -> dict[str, str]:
    """Conservative P2P detection: every pair defaults to ``no_p2p``.

    P2P capability is never assumed from PCIe topology alone; declare ``nvlink``
    or ``pcie`` explicitly in a topology file when it has been verified.
    """
    matrix: dict[str, str] = {}
    ordered = list(uuids)
    for index, first in enumerate(ordered):
        for second in ordered[index + 1 :]:
            key = f"{first}|{second}" if first <= second else f"{second}|{first}"
            matrix[key] = "no_p2p"
    return matrix


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def probe_live() -> Topology:
    """Probe real hardware (read-only). Raises :class:`ProbeError` on failure."""
    gpus = tuple(parse_nvidia_smi(run_nvidia_smi()))
    host = probe_host()
    return Topology(
        gpus=gpus,
        host=host,
        p2p_matrix=detect_p2p_matrix([gpu.uuid for gpu in gpus]),
        timestamp=_utc_now(),
    )


def load_structured(path: str | Path) -> Any:
    """Load a JSON or YAML-subset document from disk."""
    file_path = Path(path)
    try:
        text = file_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ProbeError(f"cannot read {file_path}: {exc.strerror or exc}") from exc
    suffix = file_path.suffix.lower()
    stripped = text.lstrip()
    if suffix == ".json" or stripped.startswith(("{", "[")):
        try:
            return json.loads(text)
        except json.JSONDecodeError as exc:
            if suffix == ".json":
                raise ProbeError(f"invalid JSON in {file_path}: {exc}") from exc
    try:
        return parse_yaml(text)
    except MiniYamlError as exc:
        raise ProbeError(f"invalid YAML in {file_path}: {exc}") from exc


def load_topology(path: str | Path) -> Topology:
    """Load a topology from a JSON or YAML-subset file."""
    raw = load_structured(path)
    if not isinstance(raw, Mapping):
        raise ProbeError(f"topology file {path} must contain an object")
    try:
        return Topology.from_dict(raw)
    except ValueError as exc:
        raise ProbeError(f"invalid topology in {path}: {exc}") from exc


def load_workload(path: str | Path) -> Workload:
    """Load a workload from a JSON or YAML-subset file."""
    raw = load_structured(path)
    if not isinstance(raw, Mapping):
        raise ProbeError(f"workload file {path} must contain an object")
    try:
        return Workload.from_dict(raw)
    except ValueError as exc:
        raise ProbeError(f"invalid workload in {path}: {exc}") from exc
