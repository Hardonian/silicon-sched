"""Strict TOML configuration loader (stdlib ``tomllib``).

Config schema (unknown keys are rejected):

```toml
[defaults]
preset = "agent-64k"          # optional default workload preset
store = "state/leases.json"   # optional default lease store path
horizon_min = 10.0            # optional thermal projection horizon
telemetry = "state/telemetry.jsonl"  # optional opt-in telemetry path

[devices."GPU-synth-v100-16g"]
reserve_mib = 1024            # raises the safety reserve for this device
max_temp_c = 80.0             # lowers the effective thermal limit
excluded = false              # true removes the device from the topology
```
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import tomllib

from .models import Topology
from .profiles import PRESET_NAMES


class ConfigError(ValueError):
    """Invalid configuration or config reference (CLI exit code 4)."""


@dataclass(frozen=True, slots=True)
class ConfigDefaults:
    preset: str | None = None
    store: str | None = None
    horizon_min: float = 10.0
    telemetry: str | None = None


@dataclass(frozen=True, slots=True)
class DeviceOverride:
    reserve_mib: int | None = None
    max_temp_c: float | None = None
    excluded: bool = False


@dataclass(frozen=True, slots=True)
class Config:
    defaults: ConfigDefaults = field(default_factory=ConfigDefaults)
    devices: Mapping[str, DeviceOverride] = field(default_factory=dict)


def _expect_mapping(value: Any, where: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ConfigError(f"{where} must be a table")
    return value


def _reject_unknown(data: Mapping[str, Any], allowed: set[str], where: str) -> None:
    unknown = sorted(set(data) - allowed)
    if unknown:
        raise ConfigError(f"{where}: unknown key(s): {', '.join(unknown)}")


def _opt_str(data: Mapping[str, Any], key: str, where: str) -> str | None:
    if key not in data:
        return None
    value = data[key]
    if not isinstance(value, str) or not value.strip():
        raise ConfigError(f"{where}.{key} must be a non-empty string")
    return value


def _opt_int(data: Mapping[str, Any], key: str, where: str) -> int | None:
    if key not in data:
        return None
    value = data[key]
    if isinstance(value, bool) or not isinstance(value, int):
        raise ConfigError(f"{where}.{key} must be an integer")
    return value


def _opt_float(data: Mapping[str, Any], key: str, where: str) -> float | None:
    if key not in data:
        return None
    value = data[key]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigError(f"{where}.{key} must be a number")
    return float(value)


def _opt_bool(data: Mapping[str, Any], key: str, where: str, default: bool) -> bool:
    if key not in data:
        return default
    value = data[key]
    if not isinstance(value, bool):
        raise ConfigError(f"{where}.{key} must be a boolean")
    return value


def load_config(path: str | Path) -> Config:
    """Load and strictly validate a TOML config file."""
    file_path = Path(path)
    try:
        text = file_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ConfigError(f"cannot read config {file_path}: {exc.strerror or exc}") from exc
    try:
        raw = tomllib.loads(text)
    except tomllib.TOMLDecodeError as exc:
        raise ConfigError(f"invalid TOML in {file_path}: {exc}") from exc
    _reject_unknown(raw, {"defaults", "devices"}, "config")

    defaults_raw = raw.get("defaults", {})
    defaults_table = _expect_mapping(defaults_raw, "defaults")
    _reject_unknown(defaults_table, {"preset", "store", "horizon_min", "telemetry"}, "defaults")
    preset = _opt_str(defaults_table, "preset", "defaults")
    if preset is not None and preset not in PRESET_NAMES:
        raise ConfigError(
            f"defaults.preset {preset!r} is not a built-in preset ({', '.join(PRESET_NAMES)})"
        )
    store = _opt_str(defaults_table, "store", "defaults")
    horizon_min = _opt_float(defaults_table, "horizon_min", "defaults")
    if horizon_min is None:
        horizon_min = 10.0
    if horizon_min <= 0:
        raise ConfigError("defaults.horizon_min must be > 0")
    telemetry = _opt_str(defaults_table, "telemetry", "defaults")
    defaults = ConfigDefaults(
        preset=preset, store=store, horizon_min=horizon_min, telemetry=telemetry
    )

    devices_raw = raw.get("devices", {})
    devices_table = _expect_mapping(devices_raw, "devices")
    devices: dict[str, DeviceOverride] = {}
    for device_key, override_raw in devices_table.items():
        if not isinstance(device_key, str) or not device_key.strip():
            raise ConfigError("devices keys must be non-empty strings")
        where = f'devices."{device_key}"'
        table = _expect_mapping(override_raw, where)
        _reject_unknown(table, {"reserve_mib", "max_temp_c", "excluded"}, where)
        reserve_mib = _opt_int(table, "reserve_mib", where)
        if reserve_mib is not None and reserve_mib < 0:
            raise ConfigError(f"{where}.reserve_mib must be >= 0")
        max_temp_c = _opt_float(table, "max_temp_c", where)
        if max_temp_c is not None and max_temp_c <= 0:
            raise ConfigError(f"{where}.max_temp_c must be > 0")
        excluded = _opt_bool(table, "excluded", where, False)
        devices[device_key] = DeviceOverride(
            reserve_mib=reserve_mib, max_temp_c=max_temp_c, excluded=excluded
        )
    return Config(defaults=defaults, devices=devices)


def apply_config(topology: Topology, config: Config) -> Topology:
    """Apply device overrides/exclusions to a topology (pure, returns a new one)."""
    known = {gpu.uuid for gpu in topology.gpus}
    unknown = sorted(set(config.devices) - known)
    if unknown:
        raise ConfigError("config references unknown device uuid(s): " + ", ".join(unknown))
    new_gpus = []
    kept: set[str] = set()
    for gpu in topology.gpus:
        override = config.devices.get(gpu.uuid)
        if override is None:
            new_gpus.append(gpu)
            kept.add(gpu.uuid)
            continue
        if override.excluded:
            continue
        reserve_mib = gpu.reserve_mib if override.reserve_mib is None else override.reserve_mib
        temp_limit_c = gpu.temp_limit_c
        if override.max_temp_c is not None:
            temp_limit_c = min(gpu.temp_limit_c, override.max_temp_c)
        new_gpus.append(replace(gpu, reserve_mib=reserve_mib, temp_limit_c=temp_limit_c))
        kept.add(gpu.uuid)
    new_pairs: dict[str, str] = {}
    for key, link in topology.p2p_matrix.items():
        first, _, second = key.partition("|")
        if first in kept and second in kept:
            new_pairs[key] = link
    return Topology(
        gpus=tuple(new_gpus),
        host=topology.host,
        p2p_matrix=new_pairs,
        timestamp=topology.timestamp,
    )
