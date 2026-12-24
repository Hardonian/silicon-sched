"""Engine binary capability probing with a SHA-256 keyed cache (v0.7).

Probing runs the engine binary with ``--version`` and ``--help`` under a hard
subprocess timeout, parses the flags it advertises, and caches them keyed by the
binary's SHA-256 so re-probes are free and a changed binary invalidates the
cache. Capabilities are used by ``emit-cmd --probe-engine`` to omit flags the
binary does not support (and refuse when a required flag is missing).
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import re
import secrets
import shutil
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ENGINE_CACHE_VERSION = 1
DEFAULT_STATE_DIR = Path(
    os.environ.get("SILICON_SCHED_STATE_DIR") or Path.home() / ".local" / "state" / "silicon-sched"
)
DEFAULT_ENGINE_CACHE = DEFAULT_STATE_DIR / "engine-capabilities.json"
DEFAULT_PROBE_TIMEOUT_S = 3.0
DEFAULT_ENGINE_NAMES: tuple[str, ...] = ("llama-server", "llama-cli", "sd-cli")
_FLAG_RE = re.compile(r"(?<![\w-])(--[A-Za-z0-9][A-Za-z0-9_-]*|-[A-Za-z0-9])(?=[\s,=<\[]|$)")


class EngineProbeError(RuntimeError):
    """Engine binary is missing, unrunnable, or advertised no usable flags."""


@dataclass(frozen=True, slots=True)
class EngineCapabilities:
    name: str
    path: str
    sha256: str
    version: str
    flags: frozenset[str]
    cached: bool
    probed_at: int

    def supports(self, flag: str) -> bool:
        return flag in self.flags

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "path": self.path,
            "sha256": self.sha256,
            "version": self.version,
            "flags": sorted(self.flags),
            "cached": self.cached,
            "probed_at": self.probed_at,
        }


def parse_help_flags(text: str) -> frozenset[str]:
    """Extract advertised flag tokens (``--long`` and ``-x``) from help text."""
    return frozenset(match.group(1) for match in _FLAG_RE.finditer(text))


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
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


def load_engine_cache(path: str | Path) -> dict[str, dict[str, Any]]:
    """Return the ``sha256 -> entry`` map; missing or corrupt cache reads empty."""
    cache_path = Path(path)
    if not cache_path.exists():
        return {}
    try:
        data = json.loads(cache_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    if not isinstance(data, dict) or data.get("version") != ENGINE_CACHE_VERSION:
        return {}
    engines = data.get("engines")
    if not isinstance(engines, dict):
        return {}
    result: dict[str, dict[str, Any]] = {}
    for sha, entry in engines.items():
        if (
            isinstance(sha, str)
            and isinstance(entry, dict)
            and isinstance(entry.get("flags"), list)
            and all(isinstance(flag, str) for flag in entry["flags"])
        ):
            result[sha] = entry
    return result


def save_engine_cache(path: str | Path, engines: dict[str, dict[str, Any]]) -> None:
    _atomic_write_json(
        Path(path),
        {
            "version": ENGINE_CACHE_VERSION,
            "engines": dict(sorted(engines.items())),
        },
    )


def _resolve_binary(binary: str) -> Path:
    candidate = Path(binary) if "/" in binary else Path(shutil.which(binary) or "")
    if not candidate.is_file():
        raise EngineProbeError(f"engine binary not found: {binary}")
    return candidate


def _run_engine(
    binary: Path, args: list[str], timeout_s: float
) -> subprocess.CompletedProcess[str]:
    try:
        return subprocess.run(
            [str(binary), *args],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
            shell=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise EngineProbeError(
            f"{binary.name} {' '.join(args)} timed out after {timeout_s:.1f}s"
        ) from exc
    except OSError as exc:
        raise EngineProbeError(f"cannot execute {binary.name}: {exc}") from exc


def _combined_output(proc: subprocess.CompletedProcess[str]) -> str:
    return f"{proc.stdout or ''}\n{proc.stderr or ''}"


def _version_string(binary: Path, timeout_s: float) -> str:
    try:
        proc = _run_engine(binary, ["--version"], timeout_s)
    except EngineProbeError:
        return ""
    text = _combined_output(proc).strip()
    return text.splitlines()[0][:200] if text else ""


def probe_engine(
    binary: str,
    *,
    cache_path: str | Path | None = None,
    refresh: bool = False,
    timeout_s: float = DEFAULT_PROBE_TIMEOUT_S,
) -> EngineCapabilities:
    """Probe an engine binary (or reuse its SHA-256 cache entry)."""
    resolved = _resolve_binary(binary)
    sha = _sha256_file(resolved)
    cache_file = Path(cache_path) if cache_path is not None else DEFAULT_ENGINE_CACHE
    engines = load_engine_cache(cache_file)
    cached_entry = engines.get(sha)
    if cached_entry is not None and not refresh:
        return EngineCapabilities(
            name=resolved.name,
            path=str(resolved),
            sha256=sha,
            version=str(cached_entry.get("version", "")),
            flags=frozenset(cached_entry.get("flags", [])),
            cached=True,
            probed_at=int(cached_entry.get("probed_at", 0)),
        )

    version = _version_string(resolved, timeout_s)
    help_proc = _run_engine(resolved, ["--help"], timeout_s)
    help_text = _combined_output(help_proc)
    if help_proc.returncode != 0 and not help_text.strip():
        raise EngineProbeError(
            f"{resolved.name} --help failed with exit code {help_proc.returncode}"
        )
    flags = parse_help_flags(help_text)
    if not flags:
        raise EngineProbeError(f"{resolved.name} --help advertised no flags")
    probed_at = int(time.time())
    capabilities = EngineCapabilities(
        name=resolved.name,
        path=str(resolved),
        sha256=sha,
        version=version,
        flags=flags,
        cached=False,
        probed_at=probed_at,
    )
    engines[sha] = {
        "name": resolved.name,
        "version": version,
        "flags": sorted(flags),
        "probed_at": probed_at,
    }
    save_engine_cache(cache_file, engines)
    return capabilities


def describe_binary(name: str, *, cache_path: str | Path | None = None) -> dict[str, Any]:
    """Describe one engine binary for ``doctor --engines`` (no --help run)."""
    resolved = _resolve_binary(name) if ("/" in name or shutil.which(name)) else None
    if resolved is None:
        return {"name": name, "found": False, "cache": False}
    sha = _sha256_file(resolved)
    cache_file = Path(cache_path) if cache_path is not None else DEFAULT_ENGINE_CACHE
    engines = load_engine_cache(cache_file)
    entry = engines.get(sha)
    return {
        "name": name,
        "found": True,
        "path": str(resolved),
        "sha256": sha,
        "version": _version_string(resolved, 2.0),
        "cache": entry is not None,
        "cached_flags": len(entry["flags"]) if entry is not None else 0,
    }


def doctor_engines(
    *,
    cache_path: str | Path | None = None,
    names: tuple[str, ...] = DEFAULT_ENGINE_NAMES,
) -> dict[str, Any]:
    return {
        "ok": True,
        "engines": [describe_binary(name, cache_path=cache_path) for name in names],
    }
