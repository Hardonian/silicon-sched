"""Opt-in, privacy-preserving run telemetry and calibration summaries.

Only synthetic device aliases (hashes) and device classes are recorded — never
raw UUIDs, hostnames, prompts, model paths, or secrets. Recording is opt-in
(explicit ``--telemetry PATH``); calibration is read-only and never edits user
configs or touches cooldown files.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .capabilities import capability_for


def device_alias(uuid: str) -> str:
    """Stable synthetic alias for a device id (never exposes the raw id)."""
    digest = hashlib.sha256(uuid.encode("utf-8")).hexdigest()[:8]
    return f"dev-{digest}"


def device_class(vendor: str, arch: str) -> str:
    """Coarse device class such as ``nvidia:8.6`` or ``amd:cdna3``."""
    cap = capability_for(arch, vendor)
    key = cap.compute_cap if cap is not None else arch
    return f"{vendor}:{key}"


@dataclass(frozen=True, slots=True)
class RunTelemetryRecord:
    ts: str
    workload: str
    device_class: str
    device_alias: str
    peak_vram_mib: int
    peak_temp_c: float
    thermal_slope_c_per_s: float
    pp_tok_s: float | None = None
    tg_tok_s: float | None = None
    vram_total_mib: int | None = None
    temp_limit_c: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "ts": self.ts,
            "workload": self.workload,
            "device_class": self.device_class,
            "device_alias": self.device_alias,
            "peak_vram_mib": self.peak_vram_mib,
            "peak_temp_c": self.peak_temp_c,
            "thermal_slope_c_per_s": self.thermal_slope_c_per_s,
            "pp_tok_s": self.pp_tok_s,
            "tg_tok_s": self.tg_tok_s,
            "vram_total_mib": self.vram_total_mib,
            "temp_limit_c": self.temp_limit_c,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RunTelemetryRecord:
        def _f(key: str, default: float) -> float:
            value = data.get(key, default)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"telemetry field {key!r} must be a number")
            return float(value)

        def _opt_f(key: str) -> float | None:
            value = data.get(key)
            if value is None:
                return None
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"telemetry field {key!r} must be a number or null")
            return float(value)

        def _opt_i(key: str) -> int | None:
            value = data.get(key)
            if value is None:
                return None
            if isinstance(value, bool) or not isinstance(value, int | float):
                raise ValueError(f"telemetry field {key!r} must be an integer or null")
            return int(value)

        return cls(
            ts=str(data.get("ts", "")),
            workload=str(data.get("workload", "")),
            device_class=str(data.get("device_class", "")),
            device_alias=str(data.get("device_alias", "")),
            peak_vram_mib=int(_f("peak_vram_mib", 0)),
            peak_temp_c=_f("peak_temp_c", 0.0),
            thermal_slope_c_per_s=_f("thermal_slope_c_per_s", 0.0),
            pp_tok_s=_opt_f("pp_tok_s"),
            tg_tok_s=_opt_f("tg_tok_s"),
            vram_total_mib=_opt_i("vram_total_mib"),
            temp_limit_c=_opt_f("temp_limit_c"),
        )


class TelemetryRecorder:
    """Append-only JSONL recorder (opt-in; never logs raw identifiers)."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    def append(self, record: RunTelemetryRecord) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = (json.dumps(record.to_dict(), sort_keys=True) + "\n").encode("utf-8")
        fd = os.open(self.path, os.O_APPEND | os.O_CREAT | os.O_WRONLY, 0o600)
        try:
            os.write(fd, payload)
        finally:
            os.close(fd)


def read_records(path: str | Path) -> list[RunTelemetryRecord]:
    """Read JSONL telemetry records (missing file raises OSError)."""
    text = Path(path).read_text(encoding="utf-8")
    records: list[RunTelemetryRecord] = []
    for lineno, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            raw = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid telemetry JSON on line {lineno}: {exc}") from exc
        if not isinstance(raw, dict):
            raise ValueError(f"invalid telemetry record on line {lineno}: expected an object")
        try:
            records.append(RunTelemetryRecord.from_dict(raw))
        except ValueError as exc:
            raise ValueError(f"invalid telemetry record on line {lineno}: {exc}") from exc
    return records


def _percentile(values: Sequence[float], q: float) -> float:
    ordered = sorted(values)
    if not ordered:
        raise ValueError("percentile of empty sequence")
    index = max(0, min(len(ordered) - 1, math.ceil(q / 100.0 * len(ordered)) - 1))
    return round(ordered[index], 3)


def _stats(values: Sequence[float]) -> dict[str, float]:
    return {
        "p50": _percentile(values, 50),
        "p95": _percentile(values, 95),
        "max": round(max(values), 3),
    }


def summarize_telemetry(
    records: Sequence[RunTelemetryRecord], *, window: int = 50
) -> dict[str, Any]:
    """Summarize recent telemetry and suggest reserve/thermal adjustments.

    Read-only: returns a report; never edits configs or cooldown files.
    """
    if window <= 0:
        raise ValueError("window must be > 0")
    recent = list(records[-window:])
    base: dict[str, Any] = {
        "ok": True,
        "records": len(records),
        "window": len(recent),
        "temp_c": None,
        "peak_vram_mib": None,
        "thermal_slope_c_per_s": None,
        "pp_tok_s": None,
        "tg_tok_s": None,
        "headroom_drift_c": 0.0,
        "suggested_reserve_mib": None,
        "suggestions": [],
        "config_edited": False,
        "cooldown_touched": False,
    }
    if not recent:
        base["suggestions"] = [
            "No telemetry records yet; run a workload with --telemetry PATH to collect samples."
        ]
        return base

    temps = [record.peak_temp_c for record in recent]
    vram = [float(record.peak_vram_mib) for record in recent]
    slopes = [record.thermal_slope_c_per_s for record in recent]
    pp = [record.pp_tok_s for record in recent if record.pp_tok_s is not None]
    tg = [record.tg_tok_s for record in recent if record.tg_tok_s is not None]

    if len(recent) >= 2:
        half = len(recent) // 2
        first_half = temps[:half]
        second_half = temps[len(recent) - half :]
        drift = round(_percentile(second_half, 50) - _percentile(first_half, 50), 2)
    else:
        drift = 0.0

    suggestions: list[str] = []
    p95_temp = _percentile(temps, 95)
    if p95_temp >= 80.0:
        suggestions.append(
            f"p95 peak temperature {p95_temp:.1f} C is high; improve cooling or lower "
            "max_temp_c / run this workload at background priority."
        )
    if drift > 3.0:
        suggestions.append(
            f"Peak temperatures trend up {drift:.1f} C across the window; check airflow "
            "and fan curves before increasing load."
        )
    p95_slope = _percentile(slopes, 95)
    if p95_slope > 0.1:
        suggestions.append(
            f"p95 thermal slope {p95_slope:.3f} C/s: cards heat quickly; keep thermal headroom."
        )

    limits = [record.temp_limit_c for record in recent if record.temp_limit_c is not None]
    if limits:
        min_headroom = min(limit - temp for limit, temp in zip(limits, temps, strict=False))
        if min_headroom < 5.0:
            suggestions.append(
                f"Thermal headroom is only {min_headroom:.1f} C below the configured limit; "
                "lower max_temp_c or add cooling."
            )

    suggested_reserve: int | None = None
    totals = [
        (record.vram_total_mib, record.peak_vram_mib)
        for record in recent
        if record.vram_total_mib is not None
    ]
    if totals:
        max_total = max(total for total, _peak in totals)
        min_headroom_mib = min(total - peak for total, peak in totals)
        target_reserve = max(512, math.ceil(0.08 * max_total))
        if min_headroom_mib < target_reserve:
            suggested_reserve = target_reserve
            suggestions.append(
                f"Peak VRAM leaves only {min_headroom_mib} MiB headroom on a {max_total} MiB "
                f"device; consider reserve_mib={target_reserve} or a smaller context/quant."
            )

    base.update(
        {
            "temp_c": _stats(temps),
            "peak_vram_mib": _stats(vram),
            "thermal_slope_c_per_s": _stats(slopes),
            "pp_tok_s": _stats(pp) if pp else None,
            "tg_tok_s": _stats(tg) if tg else None,
            "headroom_drift_c": drift,
            "suggested_reserve_mib": suggested_reserve,
            "suggestions": suggestions,
        }
    )
    return base
