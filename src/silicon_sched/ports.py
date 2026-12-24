"""Lease-scoped TCP port allocation with stale-owner reclamation (v0.8).

A small flock-protected JSON reservation store. ``allocate`` picks the first
port in the requested range that is neither reserved by a live owner nor
bindable by another process (127.0.0.1 bind probe), records the owner's
pid/boot-id/start-time, and returns it. Stale reservations (dead/reused PIDs or
boot change) are reclaimed lazily on the next allocate/status call.

The bind probe runs immediately before returning, so there is a short TOCTOU
window before the child binds; reservations still guarantee our own jobs never
collide. Intra-host userspace coordination, not a kernel guarantee.
"""

from __future__ import annotations

import contextlib
import fcntl
import json
import os
import secrets
import socket
import time
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from .lease import DEFAULT_STATE_DIR, current_boot_id, pid_starttime_ticks

PORTS_VERSION = 1
DEFAULT_PORTS_PATH = DEFAULT_STATE_DIR / "ports.json"
DEFAULT_RANGE_START = 8080
DEFAULT_RANGE_END = 8189


class PortError(RuntimeError):
    """Port store or range error (safe to show a CLI user)."""


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def port_bindable(port: int, *, host: str = "127.0.0.1") -> bool:
    """True when a TCP listener can bind host:port right now."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            sock.bind((host, port))
        return True
    except OSError:
        return False


class PortManager:
    """File-backed, flock-protected port reservation store."""

    def __init__(
        self,
        store_path: str | Path = DEFAULT_PORTS_PATH,
        *,
        range_start: int = DEFAULT_RANGE_START,
        range_end: int = DEFAULT_RANGE_END,
        now_fn: Callable[[], float] = time.time,
        boot_id_fn: Callable[[], str] = current_boot_id,
        bind_check: Callable[[int], bool] = port_bindable,
    ) -> None:
        self.store_path = Path(store_path)
        self.lock_path = self.store_path.with_name(self.store_path.name + ".lock")
        self.range_start = self._validate_port(range_start, "range_start")
        self.range_end = self._validate_port(range_end, "range_end")
        if self.range_start > self.range_end:
            raise PortError(f"invalid port range: {self.range_start} > {self.range_end}")
        self._now_fn = now_fn
        self._boot_id_fn = boot_id_fn
        self._bind_check = bind_check

    @staticmethod
    def _validate_port(port: int, label: str) -> int:
        if isinstance(port, bool) or not isinstance(port, int) or not (1 <= port <= 65535):
            raise PortError(f"{label} must be an integer in 1..65535, got {port!r}")
        return port

    def _now(self) -> float:
        return float(self._now_fn())

    @contextmanager
    def _locked(self) -> Iterator[None]:
        self.store_path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(self.lock_path, os.O_CREAT | os.O_RDWR | os.O_CLOEXEC, 0o600)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            yield
        finally:
            with contextlib.suppress(OSError):
                fcntl.flock(fd, fcntl.LOCK_UN)
            os.close(fd)

    def _read_unlocked(self) -> dict[str, dict[str, Any]]:
        if not self.store_path.exists():
            return {}
        try:
            data = json.loads(self.store_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise PortError(f"cannot read port store {self.store_path}: {exc}") from exc
        if not isinstance(data, dict) or data.get("version") != PORTS_VERSION:
            raise PortError(
                f"unsupported port store version in {self.store_path}: "
                f"{data.get('version') if isinstance(data, dict) else type(data).__name__!r}"
            )
        raw_ports = data.get("ports")
        if not isinstance(raw_ports, Mapping):
            raise PortError(f"corrupt port store {self.store_path}: missing 'ports' object")
        ports: dict[str, dict[str, Any]] = {}
        for key, entry in raw_ports.items():
            if not isinstance(key, str) or not isinstance(entry, Mapping):
                raise PortError(f"corrupt port store {self.store_path}: invalid entry {key!r}")
            ports[key] = dict(entry)
        return ports

    def _write_unlocked(self, ports: Mapping[str, Mapping[str, Any]]) -> None:
        tmp = self.store_path.with_name(
            f".{self.store_path.name}.{os.getpid()}.{secrets.token_hex(4)}.tmp"
        )
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_CLOEXEC, 0o600)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump(
                    {
                        "version": PORTS_VERSION,
                        "ports": {key: dict(value) for key, value in sorted(ports.items())},
                    },
                    handle,
                    indent=2,
                    sort_keys=True,
                )
                handle.write("\n")
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp, self.store_path)
        except BaseException:
            with contextlib.suppress(OSError):
                tmp.unlink(missing_ok=True)
            raise

    def _entry_live(self, entry: Mapping[str, Any]) -> bool:
        pid = entry.get("pid")
        if isinstance(pid, bool) or not isinstance(pid, int) or pid <= 0:
            return False
        if not _pid_alive(pid):
            return False
        current_boot = self._boot_id_fn()
        entry_boot = str(entry.get("boot_id", "") or "")
        if entry_boot and current_boot and entry_boot != current_boot:
            return False
        entry_start = entry.get("pid_starttime")
        if (
            entry_boot
            and current_boot
            and entry_boot == current_boot
            and isinstance(entry_start, int)
        ):
            actual = pid_starttime_ticks(pid)
            if actual and actual != entry_start:
                return False
        return True

    def _reclaim_unlocked(self, ports: dict[str, dict[str, Any]]) -> int:
        stale = [key for key, entry in ports.items() if not self._entry_live(entry)]
        for key in stale:
            del ports[key]
        return len(stale)

    def allocate(
        self,
        *,
        owner: str,
        lease_id: str = "",
        pid: int | None = None,
        range_start: int | None = None,
        range_end: int | None = None,
    ) -> int:
        """Reserve the first free/bindable port in the range and return it."""
        start = self._validate_port(
            range_start if range_start is not None else self.range_start, "range_start"
        )
        end = self._validate_port(
            range_end if range_end is not None else self.range_end, "range_end"
        )
        if start > end:
            raise PortError(f"invalid port range: {start} > {end}")
        if not owner.strip():
            raise PortError("port allocation requires a non-empty owner")
        owner_pid = int(pid) if pid is not None else os.getpid()
        with self._locked():
            ports = self._read_unlocked()
            changed = self._reclaim_unlocked(ports) > 0
            selected: int | None = None
            for port in range(start, end + 1):
                if str(port) in ports:
                    continue
                if not self._bind_check(port):
                    continue
                selected = port
                break
            if selected is None:
                if changed:
                    self._write_unlocked(ports)
                raise PortError(f"no free port in range {start}-{end}")
            boot = self._boot_id_fn()
            ports[str(selected)] = {
                "owner": owner,
                "lease_id": lease_id,
                "pid": owner_pid,
                "boot_id": boot,
                "pid_starttime": pid_starttime_ticks(owner_pid) if boot else 0,
                "allocated_at": self._now(),
            }
            self._write_unlocked(ports)
            return selected

    def release(
        self,
        *,
        owner: str | None = None,
        port: int | None = None,
        lease_id: str | None = None,
    ) -> int:
        """Release matching reservations; at least one selector is required."""
        if owner is None and port is None and lease_id is None:
            raise PortError("release requires owner, port or lease_id")
        with self._locked():
            ports = self._read_unlocked()
            self._reclaim_unlocked(ports)
            keys = [
                key
                for key, entry in ports.items()
                if (port is None or key == str(port))
                and (owner is None or entry.get("owner") == owner)
                and (lease_id is None or entry.get("lease_id") == lease_id)
            ]
            for key in keys:
                del ports[key]
            self._write_unlocked(ports)
            return len(keys)

    def status(self) -> dict[str, Any]:
        with self._locked():
            ports = self._read_unlocked()
            reclaimed = self._reclaim_unlocked(ports)
            if reclaimed:
                self._write_unlocked(ports)
        entries = [
            {"port": int(key), **dict(entry)}
            for key, entry in sorted(ports.items(), key=lambda kv: int(kv[0]))
        ]
        return {
            "version": PORTS_VERSION,
            "reclaimed": reclaimed,
            "range": [self.range_start, self.range_end],
            "ports": entries,
        }
