"""Observed-peak calibration state for model budgets (v0.7).

Telemetry records carry the workload id and observed peak VRAM. ``calibrate
--commit`` merges those peaks into a local JSON state file; ``plan --from-gguf``
raises a derived requirement to the larger of the GGUF-derived budget and the
observed peak × headroom. Checked-in presets/configs are never rewritten.
"""

from __future__ import annotations

import contextlib
import json
import math
import os
import secrets
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from .telemetry import RunTelemetryRecord

CALIBRATION_VERSION = 1
DEFAULT_HEADROOM = 1.10
DEFAULT_STATE_DIR = Path(
    os.environ.get("SILICON_SCHED_STATE_DIR") or Path.home() / ".local" / "state" / "silicon-sched"
)
DEFAULT_CALIBRATION_PATH = DEFAULT_STATE_DIR / "calibration.json"


class CalibrationError(ValueError):
    """Invalid calibration state file or input."""


def load_calibration(path: str | Path) -> dict[str, dict[str, int]]:
    """Return ``{workload_id: {"observed_peak_vram_mib", "samples"}}``."""
    file_path = Path(path)
    if not file_path.exists():
        return {}
    try:
        data = json.loads(file_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise CalibrationError(f"cannot read calibration state {file_path}: {exc}") from exc
    if not isinstance(data, dict) or data.get("version") != CALIBRATION_VERSION:
        raise CalibrationError(
            f"unsupported calibration state version in {file_path}: "
            f"{data.get('version') if isinstance(data, dict) else type(data).__name__!r}"
        )
    workloads = data.get("workloads")
    if not isinstance(workloads, Mapping):
        raise CalibrationError(f"calibration state {file_path} missing 'workloads' object")
    result: dict[str, dict[str, int]] = {}
    for name, entry in workloads.items():
        if not isinstance(name, str) or not isinstance(entry, Mapping):
            raise CalibrationError(f"calibration state {file_path} has an invalid entry")
        peak = entry.get("observed_peak_vram_mib")
        samples = entry.get("samples")
        if (
            isinstance(peak, bool)
            or not isinstance(peak, int)
            or peak <= 0
            or isinstance(samples, bool)
            or not isinstance(samples, int)
            or samples <= 0
        ):
            raise CalibrationError(
                f"calibration entry {name!r} needs positive integer "
                "'observed_peak_vram_mib' and 'samples'"
            )
        result[name] = {"observed_peak_vram_mib": peak, "samples": samples}
    return result


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_name = f".{path.name}.{os.getpid()}.{secrets.token_hex(4)}.tmp"
    tmp_path = path.with_name(tmp_name)
    fd = os.open(tmp_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_CLOEXEC, 0o600)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        with contextlib.suppress(OSError):
            tmp_path.unlink(missing_ok=True)
        raise
    with contextlib.suppress(OSError):
        dir_fd = os.open(path.parent, os.O_RDONLY | os.O_CLOEXEC)
        try:
            os.fsync(dir_fd)
        finally:
            os.close(dir_fd)


def observed_peaks(records: Sequence[RunTelemetryRecord]) -> dict[str, dict[str, int]]:
    """Group telemetry records by workload id, keeping the max observed peak."""
    peaks: dict[str, dict[str, int]] = {}
    for record in records:
        entry = peaks.setdefault(record.workload, {"observed_peak_vram_mib": 0, "samples": 0})
        entry["observed_peak_vram_mib"] = max(
            entry["observed_peak_vram_mib"], int(record.peak_vram_mib)
        )
        entry["samples"] += 1
    return {
        workload: entry for workload, entry in peaks.items() if entry["observed_peak_vram_mib"] > 0
    }


def commit_calibration(
    path: str | Path,
    peaks: Mapping[str, Mapping[str, int]],
    *,
    now: float | None = None,
) -> dict[str, dict[str, int]]:
    """Merge observed peaks into the calibration state file (max peak, sum samples)."""
    file_path = Path(path)
    merged = load_calibration(file_path)
    for workload, entry in peaks.items():
        peak = entry.get("observed_peak_vram_mib", 0)
        samples = entry.get("samples", 0)
        if peak <= 0 or samples <= 0:
            continue
        existing = merged.get(workload)
        if existing is None:
            merged[workload] = {"observed_peak_vram_mib": int(peak), "samples": int(samples)}
        else:
            existing["observed_peak_vram_mib"] = max(existing["observed_peak_vram_mib"], int(peak))
            existing["samples"] += int(samples)
    payload = {
        "version": CALIBRATION_VERSION,
        "updated_at": int(time.time() if now is None else now),
        "workloads": dict(sorted(merged.items())),
    }
    _atomic_write_json(file_path, payload)
    return merged


def apply_calibration(
    required_mib: int,
    entry: Mapping[str, Any] | None,
    *,
    headroom: float = DEFAULT_HEADROOM,
) -> tuple[int, dict[str, Any]]:
    """Raise a derived VRAM requirement to observed peak × headroom when larger."""
    if entry is None:
        return required_mib, {
            "applied": False,
            "from_mib": required_mib,
            "to_mib": required_mib,
        }
    peak = entry.get("observed_peak_vram_mib")
    samples = entry.get("samples")
    if (
        isinstance(peak, bool)
        or not isinstance(peak, int)
        or peak <= 0
        or isinstance(samples, bool)
        or not isinstance(samples, int)
        or samples <= 0
    ):
        raise CalibrationError("calibration entry needs positive observed peak and samples")
    calibrated = math.ceil(peak * headroom)
    adjusted = max(required_mib, calibrated)
    return adjusted, {
        "applied": adjusted > required_mib,
        "from_mib": required_mib,
        "to_mib": adjusted,
        "observed_peak_vram_mib": peak,
        "samples": samples,
        "headroom": headroom,
    }
