"""Crash-proof priority lease manager.

Design invariants (see docs/ARCHITECTURE.md):

* One JSON store, guarded by ``fcntl.flock`` on a sibling ``.lock`` file.
* Writes are atomic: temp file in the same directory, ``fsync``, ``os.replace``.
* Dead PIDs and expired TTLs are reaped automatically on every mutation.
* **Failed-Admission Cooldown Invariant**: a failed ``acquire()`` never
  creates, touches, extends, or truncates the cooldown file. Only an explicit
  ``release()`` writes lifecycle markers to it.
* Leases are exclusive per GPU: acquisition reserves the full usable VRAM of
  each selected GPU, so a concurrent caller cannot double-allocate it.
"""

from __future__ import annotations

import fcntl
import json
import os
import threading
import time
import uuid
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from .models import AdmissionDenied, Lease, Topology, Workload
from .scheduler import plan_placement, reserved_by_uuid

DEFAULT_STATE_DIR = Path(
    os.environ.get("SILICON_SCHED_STATE_DIR") or Path.home() / ".local" / "state" / "silicon-sched"
)
DEFAULT_STORE_PATH = DEFAULT_STATE_DIR / "leases.json"

STORE_VERSION = 1
COOLDOWN_VERSION = 1

_THREAD_LOCKS_GUARD = threading.Lock()
_THREAD_LOCKS: dict[str, threading.Lock] = {}


def _thread_lock_for(path: Path) -> threading.Lock:
    key = str(path.absolute())
    with _THREAD_LOCKS_GUARD:
        lock = _THREAD_LOCKS.get(key)
        if lock is None:
            lock = threading.Lock()
            _THREAD_LOCKS[key] = lock
        return lock


class LeaseError(RuntimeError):
    """Base error for lease operations (safe to show a CLI user)."""


class LeaseStoreError(LeaseError):
    """The lease store (or cooldown file) exists but cannot be read/parsed."""


class LeaseBusyError(LeaseError):
    """The lease store lock could not be acquired within the caller's timeout."""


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


def _new_lease_id() -> str:
    return f"lease-{uuid.uuid4().hex[:12]}"


class LeaseManager:
    """Atomic, flock-protected lease store with crash recovery."""

    def __init__(
        self,
        store_path: str | Path = DEFAULT_STORE_PATH,
        *,
        now_fn: Callable[[], float] = time.time,
        is_pid_alive: Callable[[int], bool] = _pid_alive,
        audit_log: str | Path | None = None,
        cooldown_path: str | Path | None = None,
        lease_id_factory: Callable[[], str] = _new_lease_id,
    ) -> None:
        self.store_path = Path(store_path)
        self.lock_path = self.store_path.with_name(self.store_path.name + ".lock")
        self.cooldown_path = (
            Path(cooldown_path)
            if cooldown_path is not None
            else self.store_path.with_name("cooldown.json")
        )
        self.audit_log = Path(audit_log) if audit_log is not None else None
        self._now_fn = now_fn
        self._is_pid_alive = is_pid_alive
        self._lease_id_factory = lease_id_factory
        self._thread_lock = _thread_lock_for(self.store_path)

    # ------------------------------------------------------------------ utils

    def _now(self) -> float:
        return float(self._now_fn())

    @contextmanager
    def _locked(self, wait_timeout_s: float | None = None) -> Iterator[None]:
        self.store_path.parent.mkdir(parents=True, exist_ok=True)
        with self._thread_lock:
            flags = os.O_CREAT | os.O_RDWR
            fd = os.open(self.lock_path, flags, 0o600)
            try:
                if wait_timeout_s is None:
                    fcntl.flock(fd, fcntl.LOCK_EX)
                else:
                    deadline = self._now() + max(wait_timeout_s, 0.0)
                    while True:
                        try:
                            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                            break
                        except BlockingIOError as exc:
                            if self._now() >= deadline:
                                raise LeaseBusyError(
                                    f"lease store {self.store_path} is busy "
                                    f"(lock not acquired within {wait_timeout_s:.1f}s)"
                                ) from exc
                            time.sleep(0.01)
                try:
                    yield
                finally:
                    fcntl.flock(fd, fcntl.LOCK_UN)
            finally:
                os.close(fd)

    def _audit(self, event: str, **fields: Any) -> None:
        if self.audit_log is None:
            return
        self.audit_log.parent.mkdir(parents=True, exist_ok=True)
        record = {"ts": self._now(), "event": event, **fields}
        with self.audit_log.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, sort_keys=True) + "\n")

    @staticmethod
    def _atomic_write_json(path: Path, payload: Any) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        temp_path = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
        try:
            with temp_path.open("w", encoding="utf-8") as handle:
                json.dump(payload, handle, indent=2, sort_keys=True)
                handle.write("\n")
                handle.flush()
                os.fsync(handle.fileno())
            os.chmod(temp_path, 0o600)
            os.replace(temp_path, path)
        except BaseException:
            temp_path.unlink(missing_ok=True)
            raise
        try:
            dir_fd = os.open(path.parent, os.O_RDONLY)
        except OSError:
            return
        try:
            os.fsync(dir_fd)
        except OSError:
            pass
        finally:
            os.close(dir_fd)

    def _read_store_unlocked(self) -> list[Lease]:
        if not self.store_path.exists():
            return []
        try:
            raw = self.store_path.read_text(encoding="utf-8")
        except OSError as exc:
            raise LeaseStoreError(f"cannot read lease store {self.store_path}: {exc}") from exc
        if not raw.strip():
            return []
        try:
            data = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise LeaseStoreError(f"corrupt lease store {self.store_path}: {exc}") from exc
        if isinstance(data, dict) and isinstance(data.get("leases"), list):
            raw_leases = data["leases"]
        elif isinstance(data, list):
            raw_leases = data
        else:
            raise LeaseStoreError(
                f"corrupt lease store {self.store_path}: expected an object with a 'leases' list"
            )
        leases: list[Lease] = []
        for index, entry in enumerate(raw_leases):
            if not isinstance(entry, dict):
                raise LeaseStoreError(
                    f"corrupt lease store {self.store_path}: lease #{index} is not an object"
                )
            try:
                leases.append(Lease.from_dict(entry))
            except ValueError as exc:
                raise LeaseStoreError(
                    f"corrupt lease store {self.store_path}: lease #{index}: {exc}"
                ) from exc
        return leases

    def _write_store_unlocked(self, leases: list[Lease]) -> None:
        self._atomic_write_json(
            self.store_path,
            {"version": STORE_VERSION, "leases": [lease.to_dict() for lease in leases]},
        )

    def _classify(
        self, leases: list[Lease], now: float
    ) -> tuple[list[Lease], list[tuple[Lease, list[str]]]]:
        active: list[Lease] = []
        stale: list[tuple[Lease, list[str]]] = []
        for lease in leases:
            reasons: list[str] = []
            if not self._is_pid_alive(lease.pid):
                reasons.append("dead_pid")
            if now > lease.expires_at:
                reasons.append("ttl_expired")
            if reasons:
                stale.append((lease, reasons))
            else:
                active.append(lease)
        return active, stale

    def _cooldown_markers(self) -> list[dict[str, Any]]:
        if not self.cooldown_path.exists():
            return []
        try:
            raw = self.cooldown_path.read_text(encoding="utf-8")
            data = json.loads(raw)
        except (OSError, json.JSONDecodeError) as exc:
            raise LeaseStoreError(f"corrupt cooldown file {self.cooldown_path}: {exc}") from exc
        if not isinstance(data, dict) or not isinstance(data.get("markers"), list):
            raise LeaseStoreError(
                f"corrupt cooldown file {self.cooldown_path}: missing 'markers' list"
            )
        markers: list[dict[str, Any]] = []
        for entry in data["markers"]:
            if isinstance(entry, dict):
                markers.append(entry)
        return markers

    def _record_lifecycle_marker(
        self, lease: Lease, *, reason: str, healthy: bool, now: float
    ) -> None:
        """Write a lifecycle marker. Called ONLY from explicit release hooks."""
        try:
            markers = self._cooldown_markers()
        except LeaseStoreError:
            backup = self.cooldown_path.with_name(f"{self.cooldown_path.name}.corrupt.{int(now)}")
            os.replace(self.cooldown_path, backup)
            markers = []
        markers.append(
            {
                "ts": now,
                "lease_id": lease.lease_id,
                "workload_id": lease.workload_id,
                "uuids": list(lease.uuids),
                "reason": reason,
                "healthy": healthy,
            }
        )
        self._atomic_write_json(
            self.cooldown_path, {"version": COOLDOWN_VERSION, "markers": markers}
        )

    # ------------------------------------------------------------- read-only

    def status(self) -> dict[str, Any]:
        """Snapshot of the store with per-lease state (read-only, no mutation)."""
        raw_leases = self._read_store_unlocked()
        now = self._now()
        active, stale = self._classify(raw_leases, now)
        stale_reasons = {lease.lease_id: reasons for lease, reasons in stale}
        leases_payload: list[dict[str, Any]] = []
        for lease in raw_leases:
            entry = lease.to_dict()
            reasons = stale_reasons.get(lease.lease_id)
            entry["state"] = "stale" if reasons else "active"
            entry["stale_reasons"] = reasons or []
            entry["expires_at"] = lease.expires_at
            leases_payload.append(entry)
        return {
            "store": str(self.store_path),
            "cooldown_file": str(self.cooldown_path),
            "total": len(raw_leases),
            "active_count": len(active),
            "stale_count": len(stale),
            "leases": leases_payload,
        }

    def active_leases(self) -> list[Lease]:
        """Currently active (non-stale) leases without mutating the store."""
        leases = self._read_store_unlocked()
        active, _stale = self._classify(leases, self._now())
        return active

    # ------------------------------------------------------------- mutations

    def acquire(
        self,
        workload: Workload,
        topology: Topology,
        *,
        command: str = "",
        wait_timeout_s: float | None = None,
    ) -> Lease | AdmissionDenied:
        """Try to place ``workload`` and record an exclusive lease if it fits.

        Failed admission returns :class:`AdmissionDenied` and NEVER touches the
        cooldown file (Failed-Admission Cooldown Invariant). ``wait_timeout_s``
        bounds how long to wait for the store lock (raises ``LeaseBusyError``
        on timeout); ``None`` blocks indefinitely.
        """
        with self._locked(wait_timeout_s=wait_timeout_s):
            now = self._now()
            leases = self._read_store_unlocked()
            active, stale = self._classify(leases, now)
            if stale:
                self._write_store_unlocked(active)
                for lease, reasons in stale:
                    self._audit("reap", lease_id=lease.lease_id, reasons=reasons)

            receipt = plan_placement(topology, workload, active)
            if not receipt.ok:
                # Failed-Admission Cooldown Invariant: only the audit log may be
                # touched here. cooldown_path is deliberately untouched.
                flattened = [
                    str(reason)
                    for entry in receipt.rejected_candidates
                    for reason in entry.get("reasons", [])
                ]
                self._audit(
                    "admission_denied",
                    workload_id=workload.id,
                    priority=workload.priority,
                    reasons=flattened,
                )
                return AdmissionDenied(
                    workload_id=workload.id,
                    priority=workload.priority,
                    reasons=tuple(flattened),
                    rejected_candidates=receipt.rejected_candidates,
                    advice=receipt.advice,
                    active_lease_ids=tuple(lease.lease_id for lease in active),
                )

            reserved = reserved_by_uuid(active)
            gpus_by_uuid = {gpu.uuid: gpu for gpu in topology.gpus}
            allocations: dict[str, int] = {}
            for uuid_str in receipt.selected_uuids:
                gpu = gpus_by_uuid[uuid_str]
                remaining = gpu.vram_free_mib - reserved.get(uuid_str, 0) - gpu.reserve_mib
                allocations[uuid_str] = max(remaining, 1)
            lease = Lease(
                lease_id=self._lease_id_factory(),
                workload_id=workload.id,
                priority=workload.priority,
                uuid_allocations=allocations,
                pid=os.getpid(),
                started_at=now,
                ttl_s=workload.ttl_s,
                command=command,
            )
            self._write_store_unlocked([*active, lease])
            self._audit(
                "acquire",
                lease_id=lease.lease_id,
                workload_id=workload.id,
                priority=workload.priority,
                uuids=list(lease.uuids),
                allocations=allocations,
            )
            return lease

    def renew(self, lease_id: str) -> bool:
        """Heartbeat: reset the lease's start time so a live job never expires."""
        with self._locked():
            now = self._now()
            leases = self._read_store_unlocked()
            active, stale = self._classify(leases, now)
            if stale:
                self._write_store_unlocked(active)
                for lease, reasons in stale:
                    self._audit("reap", lease_id=lease.lease_id, reasons=reasons)
            renewed: list[Lease] = []
            found = False
            for lease in active:
                if lease.lease_id == lease_id:
                    found = True
                    renewed.append(
                        Lease(
                            lease_id=lease.lease_id,
                            workload_id=lease.workload_id,
                            priority=lease.priority,
                            uuid_allocations=lease.uuid_allocations,
                            pid=lease.pid,
                            started_at=now,
                            ttl_s=lease.ttl_s,
                            command=lease.command,
                        )
                    )
                else:
                    renewed.append(lease)
            if not found:
                return False
            self._write_store_unlocked(renewed)
            self._audit("renew", lease_id=lease_id, started_at=now)
            return True

    def release(self, lease_id: str, *, reason: str = "completed", healthy: bool = True) -> bool:
        """Explicitly release a lease and emit a lifecycle marker (cooldown file)."""
        with self._locked():
            now = self._now()
            leases = self._read_store_unlocked()
            target = next((lease for lease in leases if lease.lease_id == lease_id), None)
            if target is None:
                return False
            remaining = [lease for lease in leases if lease.lease_id != lease_id]
            self._write_store_unlocked(remaining)
            self._record_lifecycle_marker(target, reason=reason, healthy=healthy, now=now)
            self._audit(
                "release",
                lease_id=lease_id,
                workload_id=target.workload_id,
                uuids=list(target.uuids),
                reason=reason,
                healthy=healthy,
            )
            return True

    def reap(self) -> list[dict[str, Any]]:
        """Remove dead-PID and TTL-expired leases; return what was reaped."""
        with self._locked():
            now = self._now()
            leases = self._read_store_unlocked()
            active, stale = self._classify(leases, now)
            if not stale:
                return []
            self._write_store_unlocked(active)
            reaped: list[dict[str, Any]] = []
            for lease, reasons in stale:
                self._audit("reap", lease_id=lease.lease_id, reasons=reasons)
                reaped.append(
                    {
                        "lease_id": lease.lease_id,
                        "workload_id": lease.workload_id,
                        "pid": lease.pid,
                        "reasons": reasons,
                    }
                )
            return reaped

    # --------------------------------------------------------------- health

    def _lock_held(self) -> bool:
        if not self.lock_path.exists():
            return False
        fd = os.open(self.lock_path, os.O_RDWR)
        try:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return True
            fcntl.flock(fd, fcntl.LOCK_UN)
            return False
        finally:
            os.close(fd)

    def _scan(self, now: float) -> dict[str, Any]:
        issues: list[dict[str, str]] = []
        corrupt = False
        leases: list[Lease] = []
        if self.store_path.exists():
            try:
                leases = self._read_store_unlocked()
            except LeaseStoreError as exc:
                corrupt = True
                issues.append({"code": "corrupt_store", "detail": str(exc)})
        active, stale = ([], []) if corrupt else self._classify(leases, now)
        for lease, reasons in stale:
            issues.append(
                {
                    "code": "stale_lease",
                    "detail": (
                        f"{lease.lease_id} ({lease.workload_id}) pid={lease.pid}: "
                        f"{', '.join(reasons)}"
                    ),
                }
            )
        tmp_files = (
            sorted(self.store_path.parent.glob(f".{self.store_path.name}.*.tmp"))
            if self.store_path.parent.exists()
            else []
        )
        for tmp_file in tmp_files:
            issues.append({"code": "orphan_temp_file", "detail": tmp_file.name})
        if self.cooldown_path.exists():
            try:
                self._cooldown_markers()
            except LeaseStoreError as exc:
                issues.append({"code": "corrupt_cooldown", "detail": str(exc)})
        return {
            "issues": issues,
            "leases": leases,
            "active": active,
            "stale": stale,
            "corrupt": corrupt,
            "tmp_files": tmp_files,
        }

    def doctor(self, *, fix: bool = False) -> dict[str, Any]:
        """Report (and optionally fix) store health.

        ``doctor`` never creates the cooldown file and never runs workloads.
        """
        now = self._now()
        fixed: list[str] = []
        scan = self._scan(now)
        if fix:
            if scan["corrupt"]:
                with self._locked():
                    backup = self.store_path.with_name(f"{self.store_path.name}.corrupt.{int(now)}")
                    os.replace(self.store_path, backup)
                    self._write_store_unlocked([])
                fixed.append(f"quarantined corrupt store to {backup.name}")
                scan = self._scan(now)
            if scan["stale"]:
                reaped = self.reap()
                fixed.append(f"reaped {len(reaped)} stale lease(s)")
            if scan["tmp_files"]:
                for tmp_file in scan["tmp_files"]:
                    tmp_file.unlink(missing_ok=True)
                fixed.append(f"removed {len(scan['tmp_files'])} orphan temp file(s)")
            if any(issue["code"] == "corrupt_cooldown" for issue in scan["issues"]):
                with self._locked():
                    backup = self.cooldown_path.with_name(
                        f"{self.cooldown_path.name}.corrupt.{int(now)}"
                    )
                    os.replace(self.cooldown_path, backup)
                fixed.append(f"quarantined corrupt cooldown file to {backup.name}")
            scan = self._scan(now)
        markers: int
        if self.cooldown_path.exists():
            try:
                markers = len(self._cooldown_markers())
            except LeaseStoreError:
                markers = 0
        else:
            markers = 0
        return {
            "ok": not scan["issues"],
            "store": str(self.store_path),
            "cooldown_file": str(self.cooldown_path),
            "cooldown_markers": markers,
            "active_leases": len(scan["active"]),
            "stale_leases": len(scan["stale"]),
            "lock_held": self._lock_held(),
            "fixed": fixed,
            "issues": scan["issues"],
        }
