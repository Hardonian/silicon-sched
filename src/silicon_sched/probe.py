"""Safe, read-only hardware probe and structured topology/workload loaders.

Everything here is side-effect free: ``nvidia-smi`` and ``lscpu`` are invoked
by argument list (never through a shell) with strict timeouts, and missing
tooling raises a clean :class:`ProbeError`.
"""

from __future__ import annotations

import json
import os
import platform
import re
import shutil
import subprocess
import sys
import threading
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .capabilities import (
    capability_for,
    infer_arch_from_name,
    reference_gpu_spec,
    tier_bandwidth_gbs,
)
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


@dataclass(frozen=True, slots=True)
class ProbeOutcome:
    """Structured live-probe result: distinguishes "no GPU" from "probe failed"."""

    topology: Topology | None
    errors: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()

    @property
    def ok(self) -> bool:
        return self.topology is not None

    @property
    def degraded(self) -> bool:
        return bool(self.errors) and self.topology is not None


def _run_with_hard_timeout(
    args: list[str], timeout_s: float | None = None
) -> subprocess.CompletedProcess[str]:
    """Run a subprocess in a daemon thread and join with a hard deadline.

    ``subprocess.run(timeout=...)`` cannot protect against a child stuck in
    uninterruptible D-state (``SIGKILL`` is pending and ``wait()`` blocks). The
    watcher thread is abandoned on timeout so callers (notably the supervised
    runner poll loop) can never be wedged by a hung ``nvidia-smi``.
    """
    effective_timeout = PROBE_TIMEOUT_S if timeout_s is None else timeout_s
    outcome: dict[str, Any] = {}

    def _target() -> None:
        try:
            outcome["result"] = subprocess.run(
                args,
                capture_output=True,
                text=True,
                timeout=effective_timeout,
                check=False,
                shell=False,
            )
        except BaseException as exc:  # re-raised on the caller thread
            outcome["error"] = exc

    worker = threading.Thread(target=_target, name=f"probe-{args[0]}", daemon=True)
    worker.start()
    worker.join(effective_timeout + 0.5)
    if worker.is_alive():
        raise ProbeError(f"{args[0]} timed out after {effective_timeout:.0f}s (hard timeout)")
    error = outcome.get("error")
    if error is not None:
        if isinstance(error, FileNotFoundError):
            raise ProbeError(f"{args[0]} not found on PATH")
        if isinstance(error, subprocess.TimeoutExpired):
            raise ProbeError(f"{args[0]} timed out after {effective_timeout:.0f}s")
        raise ProbeError(f"{args[0]} failed to run: {error}")
    result = outcome.get("result")
    if not isinstance(result, subprocess.CompletedProcess):
        raise ProbeError(f"{args[0]} produced no result")
    return result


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
        result = _run_with_hard_timeout(args)
    except ProbeError as exc:
        if "not found on PATH" in str(exc):
            raise ProbeError(
                "nvidia-smi not found on PATH; no NVIDIA tooling available "
                "(use --topology FILE or --mock FILE for dry runs)"
            ) from exc
        raise
    if result.returncode != 0:
        detail = (result.stderr or result.stdout or "").strip().splitlines()
        message = detail[0][:200] if detail else "no output"
        raise ProbeError(f"nvidia-smi failed (exit {result.returncode}): {message}")
    return result.stdout


def _run_optional_tool(args: list[str]) -> str:
    """Run a read-only vendor tool; raises ProbeError if missing/failed/timed out."""
    result = _run_with_hard_timeout(args)
    if result.returncode != 0:
        detail = (result.stderr or result.stdout or "").strip().splitlines()
        message = detail[0][:200] if detail else "no output"
        raise ProbeError(f"{args[0]} failed (exit {result.returncode}): {message}")
    return result.stdout


def _leading_float(token: str, default: float = 0.0) -> float:
    match = re.search(r"-?\d+(?:\.\d+)?", token)
    if match is None:
        return default
    try:
        return float(match.group(0))
    except ValueError:
        return default


def _bytes_to_mib(token: str) -> int:
    value = _leading_float(token, 0.0)
    if value <= 0:
        return 0
    return round(value / (1024 * 1024))


# --------------------------------------------------------------------------
# NVIDIA
# --------------------------------------------------------------------------


def probe_nvidia_detailed() -> tuple[list[GPUDevice], list[str]]:
    """NVIDIA probe returning ``(gpus, errors)`` instead of swallowing failures."""
    try:
        return parse_nvidia_smi(run_nvidia_smi()), []
    except (ProbeError, ValueError, OSError) as exc:
        return [], [f"nvidia probe failed: {exc}"]


def probe_nvidia() -> list[GPUDevice]:
    """Graceful NVIDIA probe: returns [] when nvidia-smi is absent or fails."""
    return probe_nvidia_detailed()[0]


# --------------------------------------------------------------------------
# AMD (ROCm)
# --------------------------------------------------------------------------

ROCM_SMI_ARGS: tuple[str, ...] = (
    "rocm-smi",
    "--showuniqueid",
    "--showproductname",
    "--showmeminfo",
    "vram",
    "--showtemp",
    "--showpower",
    "--showbus",
    "--json",
)


def run_rocm_smi() -> str:
    """Read-only ``rocm-smi --json`` query (5s timeout, no shell)."""
    return _run_optional_tool(list(ROCM_SMI_ARGS))


def _pick_flat(flat: Mapping[str, str], *needles: str) -> str:
    for needle in needles:
        for key, value in flat.items():
            if needle in key:
                return value
    return ""


def parse_rocm_smi(output: str) -> list[GPUDevice]:
    """Parse ``rocm-smi --json`` output into AMD GPU devices."""
    try:
        data = json.loads(output)
    except json.JSONDecodeError as exc:
        raise ProbeError(f"invalid rocm-smi JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise ProbeError("rocm-smi JSON must be an object")
    gpus: list[GPUDevice] = []
    for card_key in sorted(data):
        if re.fullmatch(r"card\d+", card_key) is None:
            continue
        info = data[card_key]
        if not isinstance(info, dict):
            continue
        flat: dict[str, str] = {}
        for key, value in info.items():
            if isinstance(value, dict):
                for sub_key, sub_value in value.items():
                    flat[f"{key} {sub_key}".lower()] = str(sub_value)
            else:
                flat[str(key).lower()] = str(value)

        name = (
            _pick_flat(flat, "card series", "card model", "card sku", "product name") or "AMD GPU"
        )
        arch = infer_arch_from_name("amd", name)
        capability = capability_for(arch, "amd")
        total_mib = _bytes_to_mib(
            _pick_flat(flat, "vram total memory", "vram total", "total memory")
        )
        if total_mib <= 0:
            raise ProbeError(f"rocm-smi {card_key}: could not parse VRAM total")
        used_mib = _bytes_to_mib(_pick_flat(flat, "vram used memory", "vram used", "used memory"))
        free_mib = max(min(total_mib - used_mib, total_mib), 0)
        temp_c = _leading_float(
            _pick_flat(flat, "temperature (sensor edge)", "temperature", "edge"), 45.0
        )
        power_w = _leading_float(_pick_flat(flat, "average graphics package power", "power"), 0.0)
        unique_id = _pick_flat(flat, "unique id", "serial") or f"rocm-{card_key}"
        pci_bus_id = _pick_flat(flat, "pci bus", "bus") or "unknown"
        tier = capability.bandwidth_tier if capability is not None else "unknown"
        mem_type = "hbm" if tier == "very_high" else "gddr"
        gpus.append(
            GPUDevice(
                uuid=unique_id,
                pci_bus_id=pci_bus_id,
                name=name,
                vendor="amd",
                compute_cap=arch,
                vram_total_mib=total_mib,
                vram_free_mib=free_mib,
                temp_c=temp_c,
                temp_limit_c=95.0,
                power_w=power_w,
                bandwidth_gbs=tier_bandwidth_gbs(tier),
                mem_type=mem_type,
                throttle_reasons="0x0",
            )
        )
    if not gpus:
        raise ProbeError("rocm-smi returned no card entries")
    return gpus


def probe_amd_detailed() -> tuple[list[GPUDevice], list[str]]:
    try:
        return parse_rocm_smi(run_rocm_smi()), []
    except (ProbeError, ValueError, OSError) as exc:
        return [], [f"amd probe failed: {exc}"]


def probe_amd() -> list[GPUDevice]:
    """Graceful AMD probe: returns [] when rocm-smi is absent or fails."""
    return probe_amd_detailed()[0]


# --------------------------------------------------------------------------
# Intel (XPU / SYCL)
# --------------------------------------------------------------------------


def run_xpu_smi() -> str:
    """Read-only ``xpu-smi discovery -j`` query (5s timeout, no shell)."""
    return _run_optional_tool(["xpu-smi", "discovery", "-j"])


def _entry_number(entry: Mapping[str, Any], key: str, default: float = 0.0) -> float:
    value = entry.get(key, default)
    if isinstance(value, bool) or not isinstance(value, int | float):
        return default
    return float(value)


def parse_xpu_smi(output: str) -> list[GPUDevice]:
    """Parse ``xpu-smi discovery -j`` JSON into Intel GPU devices."""
    try:
        data = json.loads(output)
    except json.JSONDecodeError as exc:
        raise ProbeError(f"invalid xpu-smi JSON: {exc}") from exc
    raw_devices: Any
    if isinstance(data, dict):
        if "devices" in data:
            raw_devices = data["devices"]
        elif "device_name" in data or "device_id" in data:
            raw_devices = [data]
        else:
            raw_devices = []
    elif isinstance(data, list):
        raw_devices = data
    else:
        raise ProbeError("xpu-smi JSON must be a list or object")
    if not isinstance(raw_devices, list):
        raise ProbeError("xpu-smi 'devices' must be a list")
    gpus: list[GPUDevice] = []
    for index, entry in enumerate(raw_devices):
        if not isinstance(entry, dict):
            continue

        name = str(entry.get("device_name") or entry.get("name") or "Intel GPU")
        arch = infer_arch_from_name("intel", name)
        capability = capability_for(arch, "intel")
        total_mib = round(_entry_number(entry, "memory_total_mib"))
        if total_mib <= 0:
            total_mib = round(_entry_number(entry, "memory_physical_size_byte") / (1024 * 1024))
        if total_mib <= 0:
            continue
        free_mib = round(_entry_number(entry, "memory_free_mib"))
        if free_mib <= 0:
            free_mib = total_mib
        device_id = str(entry.get("device_id", entry.get("id", index)))
        pci_bus_id = str(entry.get("pci_bdf") or entry.get("pci_bus_id") or "unknown")
        tier = capability.bandwidth_tier if capability is not None else "unknown"
        gpus.append(
            GPUDevice(
                uuid=f"intel-xpu-{device_id}",
                pci_bus_id=pci_bus_id,
                name=name,
                vendor="intel",
                compute_cap=arch,
                vram_total_mib=total_mib,
                vram_free_mib=min(free_mib, total_mib),
                temp_c=_entry_number(entry, "temperature_c", 45.0),
                temp_limit_c=90.0,
                power_w=_entry_number(entry, "power_w"),
                bandwidth_gbs=tier_bandwidth_gbs(tier),
                mem_type="gddr6",
                throttle_reasons="0x0",
            )
        )
    if not gpus:
        raise ProbeError("xpu-smi returned no parseable devices")
    return gpus


def probe_intel_detailed() -> tuple[list[GPUDevice], list[str]]:
    try:
        return parse_xpu_smi(run_xpu_smi()), []
    except (ProbeError, ValueError, OSError) as exc:
        return [], [f"intel probe failed: {exc}"]


def probe_intel() -> list[GPUDevice]:
    """Graceful Intel probe: returns [] when xpu-smi is absent or fails."""
    return probe_intel_detailed()[0]


# --------------------------------------------------------------------------
# Apple Silicon (sysctl / system_profiler)
# --------------------------------------------------------------------------

_APPLE_CHIP_RE = re.compile(r"\bm([1-4])\b")


def parse_apple_chip(name: str) -> str:
    """Map an Apple brand/model string to ``m1``..``m4`` (or ``unknown``)."""
    match = _APPLE_CHIP_RE.search(name.strip().lower())
    if match is None:
        return "unknown"
    return f"m{match.group(1)}"


#: Conservative fraction of unified memory treated as usable for a model: the
#: OS, window server and wired GPU allocations need real headroom and the
#: "free" number is not observable the way dedicated VRAM is.
APPLE_USABLE_FRACTION = 0.75


def build_apple_gpu(brand: str, memsize_bytes: int) -> GPUDevice:
    """Build one unified-memory Apple GPU from brand + ``hw.memsize``.

    Reports a conservative *estimate* (75% of physical memory) and flags
    ``memory_model="unified_estimated"``; a single-shot probe cannot observe
    current unified-memory pressure.
    """
    chip = parse_apple_chip(brand)
    capability = capability_for(chip, "apple")
    total_mib = round(memsize_bytes / (1024 * 1024))
    if total_mib <= 0:
        raise ProbeError("Apple unified memory size must be > 0")
    tier = capability.bandwidth_tier if capability is not None else "unknown"
    reserve_mib = min(4096, max(total_mib // 8, 256))
    usable_mib = max(round(total_mib * APPLE_USABLE_FRACTION), reserve_mib + 1)
    return GPUDevice(
        uuid=f"apple-{chip}-unified",
        pci_bus_id="unified",
        name=brand.strip() or "Apple Silicon GPU",
        vendor="apple",
        compute_cap=chip,
        vram_total_mib=total_mib,
        vram_free_mib=min(usable_mib, total_mib),
        reserve_mib=reserve_mib,
        temp_c=50.0,
        temp_limit_c=100.0,
        bandwidth_gbs=tier_bandwidth_gbs(tier),
        mem_type="unified",
        throttle_reasons="0x0",
        memory_model="unified_estimated",
    )


def parse_apple_system_profiler(output: str) -> list[str]:
    """Extract GPU model names from ``system_profiler SPDisplaysDataType -json``."""
    try:
        data = json.loads(output)
    except json.JSONDecodeError as exc:
        raise ProbeError(f"invalid system_profiler JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise ProbeError("system_profiler JSON must be an object")
    entries = data.get("SPDisplaysDataType", [])
    if not isinstance(entries, list):
        raise ProbeError("system_profiler SPDisplaysDataType must be a list")
    names: list[str] = []
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        model = entry.get("sppci_model") or entry.get("_name") or entry.get("model")
        if isinstance(model, str) and model.strip():
            names.append(model.strip())
    return names


def run_sysctl(name: str) -> str:
    """Read-only ``sysctl -n <name>`` query."""
    return _run_optional_tool(["sysctl", "-n", name]).strip()


def probe_apple_detailed() -> tuple[list[GPUDevice], list[str]]:
    try:
        memsize = int(run_sysctl("hw.memsize"))
    except (ProbeError, ValueError, OSError) as exc:
        return [], [f"apple probe failed: {exc}"]
    brand = ""
    try:
        brand = run_sysctl("machdep.cpu.brand_string")
    except (ProbeError, ValueError, OSError):
        brand = ""
    if not brand or parse_apple_chip(brand) == "unknown":
        try:
            names = parse_apple_system_profiler(
                _run_optional_tool(["system_profiler", "SPDisplaysDataType", "-json"])
            )
        except (ProbeError, ValueError, OSError):
            names = []
        if names:
            brand = names[0]
    if not brand:
        brand = "Apple Silicon GPU"
    try:
        return [build_apple_gpu(brand, memsize)], []
    except ProbeError as exc:
        return [], [f"apple probe failed: {exc}"]


def probe_apple() -> list[GPUDevice]:
    """Graceful Apple Silicon probe: returns [] on non-Apple hosts or failure."""
    return probe_apple_detailed()[0]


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
    if mem_total == 0.0 and sys.platform == "darwin":
        try:
            total_bytes = float(run_sysctl("hw.memsize"))
        except (ProbeError, ValueError, OSError):
            total_bytes = 0.0
        if total_bytes > 0:
            mem_total = round(total_bytes / (1024**3), 2)
    lscpu_result: subprocess.CompletedProcess[str] | None = None
    try:
        lscpu_result = _run_with_hard_timeout(["lscpu"])
    except ProbeError:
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
    return datetime.now(UTC).isoformat(timespec="seconds")


def probe_live() -> Topology:
    """Probe real hardware read-only across vendors.

    Each vendor probe is optional and graceful (returns ``[]`` when its tool
    is missing or fails). Raises :class:`ProbeError` only when *no* GPU is
    detected by any vendor tool. Use :func:`probe_live_outcome` when probe
    failures must be distinguished from a machine with no GPUs.
    """
    gpus: list[GPUDevice] = []
    for vendor_probe in (probe_nvidia, probe_amd, probe_intel, probe_apple):
        gpus.extend(vendor_probe())
    if not gpus:
        raise ProbeError("no GPU detected via nvidia-smi, rocm-smi, xpu-smi, or Apple sysctl")
    host = probe_host()
    return Topology(
        gpus=tuple(gpus),
        host=host,
        p2p_matrix=detect_p2p_matrix([gpu.uuid for gpu in gpus]),
        timestamp=_utc_now(),
    )


def probe_live_outcome() -> ProbeOutcome:
    """Structured live probe: failures/timeouts are reported, never swallowed.

    Vendor tools that are not installed are skipped (not an error). A tool
    that is present but fails, times out, or returns unparseable output adds
    an entry to ``errors``. A machine with no detectable GPU yields
    ``topology=None`` plus an explanatory error.
    """
    gpus: list[GPUDevice] = []
    errors: list[str] = []
    warnings: list[str] = []
    tool_probes: tuple[tuple[str, Callable[[], tuple[list[GPUDevice], list[str]]]], ...] = (
        ("nvidia-smi", probe_nvidia_detailed),
        ("rocm-smi", probe_amd_detailed),
        ("xpu-smi", probe_intel_detailed),
    )
    for tool, probe in tool_probes:
        if shutil.which(tool) is None:
            continue
        found, probe_errors = probe()
        gpus.extend(found)
        errors.extend(probe_errors)
    if sys.platform == "darwin":
        found, probe_errors = probe_apple_detailed()
        gpus.extend(found)
        errors.extend(probe_errors)
    if not gpus:
        message = "no GPU detected via nvidia-smi, rocm-smi, xpu-smi, or Apple sysctl"
        if errors:
            message = f"{message}; probe errors: {' | '.join(errors)}"
        return ProbeOutcome(topology=None, errors=tuple([*errors, message]), warnings=())
    for gpu in gpus:
        if gpu.vendor == "nvidia" and not reference_gpu_spec(gpu.name).known:
            warnings.append(
                f"unknown_capability: no reference spec for {gpu.name!r}; "
                "bandwidth and temperature-limit scoring use conservative defaults"
            )
        if gpu.memory_model == "unified_estimated":
            warnings.append(
                f"{gpu.name}: unified memory reported as a conservative "
                f"{int(APPLE_USABLE_FRACTION * 100)}% headroom estimate "
                "(memory_model=unified_estimated), not observed free memory"
            )
    host = probe_host()
    topology = Topology(
        gpus=tuple(gpus),
        host=host,
        p2p_matrix=detect_p2p_matrix([gpu.uuid for gpu in gpus]),
        timestamp=_utc_now(),
    )
    return ProbeOutcome(topology=topology, errors=tuple(errors), warnings=tuple(warnings))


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
