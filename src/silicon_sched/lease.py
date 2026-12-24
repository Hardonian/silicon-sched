"""File-backed GPU lease manager.

Design invariants (see docs/ARCHITECTURE.md):

* One JSON store, guarded by ``fcntl.flock`` on a sibling ``.lock`` file opened
  with ``O_CLOEXEC`` so forked children never inherit the lock descriptor.
* Writes are atomic: a ``0600`` temp file in the same directory, ``fsync``,
  ``os.replace``, then a best-effort directory ``fsync``.
* Readers (``status``, ``active_leases``, cooldowns) take a shared lock and
  never observe a partially written store.
* A lease is alive only if the PID exists AND (on Linux) the boot id and
  ``/proc/<pid>/stat`` start time match; TTLs use ``CLOCK_MONOTONIC`` on the
  same boot so wall-clock NTP steps cannot expire or extend them.
* **Failed-Admission Cooldown Invariant**: a failed ``acquire()`` never
  creates, touches, extends, or truncates the cooldown file. Cooldowns are
  read from it, and only an explicit ``release()`` writes lifecycle markers.
* Leases are exclusive per GPU: acquisition reserves the full usable VRAM of
  each selected GPU and increments a per-device fencing epoch.
* Priority is recorded for audit only: there is no queue, wait list, or
  preemption in this process.
"""

from __future__ import annotations

import contextlib
import fcntl
import json
import os
import shlex
import threading
import time
import uuid
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import replace
from functools import lru_cache
from pathlib import Path
from typing import Any

from .canonical import sanitize_argv, sanitize_string, sha256_hex
from .containment import kill_ref, ref_active
from .models import AdmissionDenied, Lease, Topology, Workload
from .scheduler import plan_placement, reserved_by_uuid

DEFAULT_STATE_DIR = Path(
    os.environ.get("SILICON_SCHED_STATE_DIR") or Path.home() / ".local" / "state" / "silicon-sched"
)
DEFAULT_STORE_PATH = DEFAULT_STATE_DIR / "leases.json"

STORE_VERSION = 2
COOLDOWN_VERSION = 2

#: How long an unhealthy release cools down the affected devices.
DEFAULT_COOLDOWN_WINDOW_S = 120.0
#: Release reasons that create a cooldown window for the released devices.
COOLDOWN_REASONS = frozenset(
    {"thermal_trip", "reserve_breach", "telemetry_lost", "lease_lost", "process_tree_survived"}
)
#: Bounded retention: only the most recent lifecycle markers are kept.
MAX_COOLDOWN_MARKERS = 200

#: Filesystem types where ``flock`` may be local-only or unreliable.
UNRELIABLE_LOCK_FSTYPES = frozenset(
    {"nfs", "nfs4", "cifs", "smbfs", "sshfs", "fuse.sshfs", "fuseblk", "9p", "ceph", "afs"}
)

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


@lru_cache(maxsize=1)
def current_boot_id() -> str:
    """Kernel boot id (Linux), or ``""`` when unavailable. Cached per process."""
    try:
        return Path("/proc/sys/kernel/random/boot_id").read_text(encoding="ascii").strip()
    except OSError:
        return ""


def pid_starttime_ticks(pid: int) -> int:
    """Return ``/proc/<pid>/stat`` field 22 (starttime in clock ticks), or 0."""
    try:
        raw = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8", errors="replace")
    except OSError:
        return 0
    closing = raw.rfind(")")
    if closing < 0:
        return 0
    fields = raw[closing + 2 :].split()
    if len(fields) < 20:
        return 0
    try:
        return int(fields[19])
    except ValueError:
        return 0


def detect_unreliable_lock_fs(path: Path) -> str | None:
    """Return the filesystem type if ``path`` sits on an unreliable flock fs.

    Uses ``/proc/self/mountinfo`` with longest-prefix matching. Returns
    ``None`` when the filesystem is unknown or not in the denylist.
    """
    mountinfo = Path("/proc/self/mountinfo")
    if not mountinfo.exists():
        return None
    probe = path
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    probe_str = os.path.realpath(os.fspath(probe))
    best_mount = ""
    best_fs: str | None = None
    try:
        lines = mountinfo.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return None
    for line in lines:
        parts = line.split(" - ")
        if len(parts) != 2:
            continue
        left = parts[0].split()
        right = parts[1].split()
        if len(left) < 5 or not right:
            continue
        mount_point = left[4].replace("\\040", " ")
        fs_type = right[0]
        if (
            probe_str == mount_point or probe_str.startswith(mount_point.rstrip("/") + "/")
        ) and len(mount_point) >= len(best_mount):
            best_mount = mount_point
            best_fs = fs_type
    if best_fs is not None and best_fs.lower() in UNRELIABLE_LOCK_FSTYPES:
        return best_fs
    return None


def _command_fingerprint(command: str | Sequence[str]) -> tuple[str, str]:
    """Return ``(sha256, sanitized_preview)`` for an argv or command string."""
    if isinstance(command, str):
        raw = command
        if not raw.strip():
            return "", ""
        try:
            argv = shlex.split(raw)
        except ValueError:
            argv = []
    else:
        argv = [str(token) for token in command]
        raw = " ".join(argv)
        if not raw.strip():
            return "", ""
    preview_argv = sanitize_argv(argv) if argv else []
    preview_source = " ".join(preview_argv) if preview_argv else raw
    return sha256_hex(raw), sanitize_string(preview_source)[:200]


class LeaseManager:
    """Atomic, flock-protected lease store with crash recovery."""

    def __init__(
        self,
        store_path: str | Path = DEFAULT_STORE_PATH,
        *,
        now_fn: Callable[[], float] | None = None,
        mono_fn: Callable[[], float] | None = None,
        is_pid_alive: Callable[[int], bool] = _pid_alive,
        audit_log: str | Path | None = None,
        cooldown_path: str | Path | None = None,
        lease_id_factory: Callable[[], str] = _new_lease_id,
        boot_id_fn: Callable[[], str] = current_boot_id,
        allow_unreliable_fs: bool = False,
        cooldown_window_s: float = DEFAULT_COOLDOWN_WINDOW_S,
        containment_alive: Callable[[Mapping[str, Any]], bool] | None = None,
    ) -> None:
        self.store_path = Path(store_path)
        self.lock_path = self.store_path.with_name(self.store_path.name + ".lock")
        self.cooldown_path = (
            Path(cooldown_path)
            if cooldown_path is not None
            else self.store_path.with_name("cooldown.json")
        )
        self.audit_log = Path(audit_log) if audit_log is not None else None
        self._now_fn: Callable[[], float] = now_fn if now_fn is not None else time.time
        # A caller that injects a wall clock (tests/demos) gets the same clock
        # for TTL unless a separate monotonic source is supplied.
        self._mono_fn: Callable[[], float] = (
            mono_fn if mono_fn is not None else (now_fn if now_fn is not None else time.monotonic)
        )
        self._is_pid_alive = is_pid_alive
        self._lease_id_factory = lease_id_factory
        self._boot_id_fn = boot_id_fn
        self._cooldown_window_s = max(float(cooldown_window_s), 0.0)
        self._containment_alive: Callable[[Mapping[str, Any]], bool] = (
            containment_alive if containment_alive is not None else ref_active
        )
        self._thread_lock = _thread_lock_for(self.store_path)
        self.lock_fs = detect_unreliable_lock_fs(self.store_path.parent)
        if self.lock_fs is not None and not allow_unreliable_fs:
            raise LeaseStoreError(
                f"refusing lease store on {self.lock_fs} filesystem at {self.store_path.parent}: "
                "flock may not provide mutual exclusion across hosts; pass "
                "allow_unreliable_fs=True to override explicitly"
            )

    # ------------------------------------------------------------------ utils

    def _now(self) -> float:
        return float(self._now_fn())

    def _mono(self) -> float:
        return float(self._mono_fn())

    def _identity_for(self, pid: int) -> tuple[str, int]:
        boot = self._boot_id_fn()
        start = pid_starttime_ticks(pid) if boot else 0
        return boot, start

    @contextmanager
    def _locked(
        self, wait_timeout_s: float | None = None, *, shared: bool = False
    ) -> Iterator[None]:
        self.store_path.parent.mkdir(parents=True, exist_ok=True)
        with self._thread_lock:
            flags = os.O_CREAT | os.O_RDWR | os.O_CLOEXEC
            mode = fcntl.LOCK_SH if shared else fcntl.LOCK_EX
            deadline = None if wait_timeout_s is None else self._mono() + max(wait_timeout_s, 0.0)
            fd = self._open_canonical_lock(flags, mode, wait_timeout_s, deadline)
            try:
                yield
            finally:
                fcntl.flock(fd, fcntl.LOCK_UN)
                os.close(fd)

    def _open_canonical_lock(
        self, flags: int, mode: int, wait_timeout_s: float | None, deadline: float | None
    ) -> int:
        """Open and lock the lock file, retrying if its inode is replaced."""
        for _attempt in range(5):
            fd = os.open(self.lock_path, flags, 0o600)
            try:
                self._flock_with_timeout(fd, mode, wait_timeout_s, deadline)
                try:
                    path_stat = os.stat(self.lock_path)
                except FileNotFoundError:
                    # Lock file vanished while we waited: retry so we always
                    # hold the lock on the canonical inode.
                    fcntl.flock(fd, fcntl.LOCK_UN)
                    os.close(fd)
                    continue
                if path_stat.st_ino != os.fstat(fd).st_ino:
                    # Another process removed/replaced the lock file; our lock
                    # is on a dead inode and protects nothing.
                    fcntl.flock(fd, fcntl.LOCK_UN)
                    os.close(fd)
                    continue
                return fd
            except BaseException:
                with contextlib.suppress(OSError):
                    fcntl.flock(fd, fcntl.LOCK_UN)
                with contextlib.suppress(OSError):
                    os.close(fd)
                raise
        raise LeaseBusyError(
            f"lease store {self.store_path} lock file keeps changing inode; "
            "refusing to proceed on an unsafe state directory"
        )

    def _flock_with_timeout(
        self, fd: int, mode: int, wait_timeout_s: float | None, deadline: float | None
    ) -> None:
        if wait_timeout_s is None or deadline is None:
            fcntl.flock(fd, mode)
            return
        while True:
            try:
                fcntl.flock(fd, mode | fcntl.LOCK_NB)
                return
            except BlockingIOError as exc:
                if self._mono() >= deadline:
                    raise LeaseBusyError(
                        f"lease store {self.store_path} is busy "
                        f"(lock not acquired within {wait_timeout_s:.1f}s)"
                    ) from exc
                time.sleep(0.01)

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
        fd = os.open(temp_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_CLOEXEC, 0o600)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump(payload, handle, indent=2, sort_keys=True)
                handle.write("\n")
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temp_path, path)
        except BaseException:
            temp_path.unlink(missing_ok=True)
            raise
        try:
            dir_fd = os.open(path.parent, os.O_RDONLY | os.O_CLOEXEC)
        except OSError:
            return
        try:
            os.fsync(dir_fd)
        except OSError:
            pass
        finally:
            os.close(dir_fd)

    def _read_store_doc_unlocked(self) -> tuple[list[Lease], dict[str, int]]:
        if not self.store_path.exists():
            return [], {}
        try:
            raw = self.store_path.read_text(encoding="utf-8")
        except OSError as exc:
            raise LeaseStoreError(f"cannot read lease store {self.store_path}: {exc}") from exc
        if not raw.strip():
            return [], {}
        try:
            data = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise LeaseStoreError(f"corrupt lease store {self.store_path}: {exc}") from exc
        fences: dict[str, int] = {}
        if isinstance(data, list):
            raw_leases = data
        elif isinstance(data, dict) and isinstance(data.get("leases"), list):
            version = data.get("version", 1)
            if version not in (1, STORE_VERSION):
                raise LeaseStoreError(
                    f"corrupt lease store {self.store_path}: unsupported version {version!r}"
                )
            raw_leases = data["leases"]
            raw_fences = data.get("fencing_epochs", {})
            if not isinstance(raw_fences, Mapping):
                raise LeaseStoreError(
                    f"corrupt lease store {self.store_path}: fencing_epochs must be an object"
                )
            for key, value in raw_fences.items():
                if (
                    not isinstance(key, str)
                    or isinstance(value, bool)
                    or not isinstance(value, int)
                    or value < 0
                ):
                    raise LeaseStoreError(
                        f"corrupt lease store {self.store_path}: invalid fencing epoch {key!r}"
                    )
                fences[key] = value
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
        return leases, fences

    def _write_store_unlocked(self, leases: list[Lease], fences: Mapping[str, int]) -> None:
        self._atomic_write_json(
            self.store_path,
            {
                "version": STORE_VERSION,
                "leases": [lease.to_dict() for lease in leases],
                "fencing_epochs": dict(sorted(fences.items())),
            },
        )

    def _lease_reasons(
        self, lease: Lease, now_wall: float, now_mono: float, boot_id: str
    ) -> list[str]:
        reasons: list[str] = []
        if not self._is_pid_alive(lease.pid):
            reasons.append("dead_pid")
        elif lease.boot_id and boot_id and lease.boot_id == boot_id and lease.pid_starttime:
            actual_start = pid_starttime_ticks(lease.pid)
            if actual_start and actual_start != lease.pid_starttime:
                reasons.append("pid_reused")
        boot_mismatch = bool(lease.boot_id and boot_id and lease.boot_id != boot_id)
        if boot_mismatch:
            reasons.append("boot_mismatch")
        if lease.expires_at_mono is not None and lease.boot_id == boot_id and boot_id:
            if now_mono > lease.expires_at_mono:
                reasons.append("ttl_expired")
        elif boot_mismatch:
            # Monotonic expiry belongs to the old boot; the lease is stale.
            pass
        elif now_wall > lease.expires_at:
            reasons.append("ttl_expired")
        return reasons

    def _classify(
        self, leases: list[Lease], now: float
    ) -> tuple[list[Lease], list[tuple[Lease, list[str]]]]:
        mono = self._mono()
        boot = self._boot_id_fn()
        active: list[Lease] = []
        stale: list[tuple[Lease, list[str]]] = []
        for lease in leases:
            reasons = self._lease_reasons(lease, now, mono, boot)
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

    def _active_cooldown_uuids_unlocked(self, now: float) -> list[str]:
        try:
            markers = self._cooldown_markers()
        except LeaseStoreError:
            return []
        hot: set[str] = set()
        for marker in markers:
            until = marker.get("cooldown_until")
            uuids = marker.get("uuids")
            if not isinstance(until, int | float) or isinstance(until, bool) or until <= now:
                continue
            if isinstance(uuids, list):
                hot.update(str(item) for item in uuids if isinstance(item, str))
        return sorted(hot)

    def _cooldowns_unlocked(self, now: float) -> dict[str, float]:
        try:
            markers = self._cooldown_markers()
        except LeaseStoreError:
            return {}
        until_by_uuid: dict[str, float] = {}
        for marker in markers:
            until = marker.get("cooldown_until")
            uuids = marker.get("uuids")
            if not isinstance(until, int | float) or isinstance(until, bool) or until <= now:
                continue
            if isinstance(uuids, list):
                for item in uuids:
                    if isinstance(item, str):
                        until_by_uuid[item] = max(until_by_uuid.get(item, 0.0), float(until))
        return until_by_uuid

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
        cooldown_until: float | None = None
        if not healthy and reason in COOLDOWN_REASONS and self._cooldown_window_s > 0:
            cooldown_until = now + self._cooldown_window_s
        markers.append(
            {
                "ts": now,
                "lease_id": lease.lease_id,
                "workload_id": lease.workload_id,
                "uuids": list(lease.uuids),
                "reason": reason,
                "healthy": healthy,
                "cooldown_until": cooldown_until,
            }
        )
        markers = markers[-MAX_COOLDOWN_MARKERS:]
        self._atomic_write_json(
            self.cooldown_path, {"version": COOLDOWN_VERSION, "markers": markers}
        )

    # ------------------------------------------------------------- migration

    def migrate(self) -> dict[str, Any]:
        """Upgrade a legacy store document (bare list / v1) to the current schema.

        Writes a `0600` backup next to the store (`<name>.v<from>.bak`) before
        rewriting atomically under the store lock. Idempotent: a current store
        returns ``migrated=False`` without writing anything.
        """
        with self._locked():
            if not self.store_path.exists():
                return {
                    "ok": True,
                    "migrated": False,
                    "from_version": STORE_VERSION,
                    "to_version": STORE_VERSION,
                    "leases": 0,
                    "backup": None,
                }
            try:
                raw_text = self.store_path.read_text(encoding="utf-8")
            except OSError as exc:
                raise LeaseStoreError(f"cannot read lease store {self.store_path}: {exc}") from exc
            if not raw_text.strip():
                return {
                    "ok": True,
                    "migrated": False,
                    "from_version": STORE_VERSION,
                    "to_version": STORE_VERSION,
                    "leases": 0,
                    "backup": None,
                }
            try:
                data = json.loads(raw_text)
            except json.JSONDecodeError as exc:
                raise LeaseStoreError(f"corrupt lease store {self.store_path}: {exc}") from exc
            if isinstance(data, list):
                from_version = 0
            elif isinstance(data, dict):
                raw_version = data.get("version", 1)
                if raw_version not in (1, STORE_VERSION):
                    raise LeaseStoreError(
                        f"corrupt lease store {self.store_path}: "
                        f"unsupported version {raw_version!r}"
                    )
                from_version = int(raw_version)
            else:
                raise LeaseStoreError(
                    f"corrupt lease store {self.store_path}: "
                    "expected an object with a 'leases' list"
                )
            leases, fences = self._read_store_doc_unlocked()
            if from_version == STORE_VERSION:
                return {
                    "ok": True,
                    "migrated": False,
                    "from_version": STORE_VERSION,
                    "to_version": STORE_VERSION,
                    "leases": len(leases),
                    "backup": None,
                }
            backup_path = self.store_path.with_name(f"{self.store_path.name}.v{from_version}.bak")
            if backup_path.exists():
                try:
                    existing_backup = json.loads(backup_path.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError) as exc:
                    raise LeaseStoreError(
                        f"refusing to migrate: existing backup {backup_path.name} is unreadable"
                    ) from exc
                if existing_backup != data:
                    raise LeaseStoreError(
                        f"refusing to migrate: backup {backup_path.name} already exists "
                        "with different content"
                    )
            else:
                self._atomic_write_json(backup_path, data)
            self._write_store_unlocked(leases, fences)
            return {
                "ok": True,
                "migrated": True,
                "from_version": from_version,
                "to_version": STORE_VERSION,
                "leases": len(leases),
                "backup": backup_path.name,
            }

    # ------------------------------------------------------------- read-only

    def status(self) -> dict[str, Any]:
        """Snapshot of the store with per-lease state (shared lock, no mutation)."""
        with self._locked(shared=True):
            raw_leases, fences = self._read_store_doc_unlocked()
        now = self._now()
        active, stale = self._classify(raw_leases, now)
        stale_reasons: dict[str, list[str]] = {}
        for stale_lease, stale_reason_list in stale:
            reason_list = list(stale_reason_list)
            if stale_lease.containment is not None and self._containment_alive(
                stale_lease.containment
            ):
                reason_list.append("fence_holder_alive")
            stale_reasons[stale_lease.lease_id] = reason_list
        leases_payload: list[dict[str, Any]] = []
        for lease in raw_leases:
            entry = lease.to_dict()
            entry_reasons = stale_reasons.get(lease.lease_id)
            entry["state"] = "stale" if entry_reasons else "active"
            entry["stale_reasons"] = entry_reasons or []
            entry["expires_at"] = lease.expires_at
            leases_payload.append(entry)
        return {
            "store": str(self.store_path),
            "cooldown_file": str(self.cooldown_path),
            "total": len(raw_leases),
            "active_count": len(active),
            "stale_count": len(stale),
            "fencing_epochs": dict(sorted(fences.items())),
            "leases": leases_payload,
        }

    def active_leases(self) -> list[Lease]:
        """Currently active (non-stale) leases without mutating the store."""
        with self._locked(shared=True):
            leases, _fences = self._read_store_doc_unlocked()
        active, _stale = self._classify(leases, self._now())
        return active

    def active_cooldown_uuids(self) -> list[str]:
        """UUIDs currently inside a post-failure cooldown window (read-only)."""
        now = self._now()
        if not self.cooldown_path.exists():
            return []
        with self._locked(shared=True):
            return self._active_cooldown_uuids_unlocked(now)

    def cooldown_until(self) -> dict[str, float]:
        """Map of UUID -> wall-clock cooldown expiry for active cooldowns."""
        now = self._now()
        if not self.cooldown_path.exists():
            return {}
        with self._locked(shared=True):
            return self._cooldowns_unlocked(now)

    # ------------------------------------------------------------- mutations

    def acquire(
        self,
        workload: Workload,
        topology: Topology,
        *,
        command: str | Sequence[str] = "",
        wait_timeout_s: float | None = None,
        pid: int | None = None,
    ) -> Lease | AdmissionDenied:
        """Try to place ``workload`` and record an exclusive lease if it fits.

        Failed admission returns :class:`AdmissionDenied` and NEVER touches the
        cooldown file (Failed-Admission Cooldown Invariant). ``wait_timeout_s``
        bounds how long to wait for the store lock (raises ``LeaseBusyError``
        on timeout); ``None`` blocks indefinitely. ``pid`` defaults to the
        current process; external callers must pass the PID that will own the
        work (a short-lived CLI process cannot hold a lease).
        """
        with self._locked(wait_timeout_s=wait_timeout_s):
            now = self._now()
            mono = self._mono()
            leases, fences = self._read_store_doc_unlocked()
            active, stale = self._classify(leases, now)
            stale_fenced: list[tuple[Lease, list[str]]] = []
            stale_reapable: list[tuple[Lease, list[str]]] = []
            for stale_lease, stale_reasons in stale:
                containment = stale_lease.containment
                if containment is not None and self._containment_alive(containment):
                    stale_fenced.append((stale_lease, [*stale_reasons, "fence_holder_alive"]))
                else:
                    stale_reapable.append((stale_lease, stale_reasons))
            if stale_reapable:
                retained = active + [lease for lease, _ in stale_fenced]
                self._write_store_unlocked(retained, fences)
                for lease, reasons in stale_reapable:
                    self._audit("reap", lease_id=lease.lease_id, reasons=reasons)

            held = active + [lease for lease, _ in stale_fenced]
            fenced_uuids = sorted(
                {uuid_str for lease, _ in stale_fenced for uuid_str in lease.uuids}
            )
            cooldown_uuids = self._active_cooldown_uuids_unlocked(now)
            receipt = plan_placement(topology, workload, held, cooldown_uuids=cooldown_uuids)
            if not receipt.ok:
                # Failed-Admission Cooldown Invariant: only the audit log may be
                # touched here. cooldown_path is deliberately untouched.
                flattened = [
                    str(reason)
                    for entry in receipt.rejected_candidates
                    for reason in entry.get("reasons", [])
                ]
                flattened.extend(f"fence_holder_alive:{uuid_str}" for uuid_str in fenced_uuids)
                self._audit(
                    "admission_denied",
                    workload_id=workload.id,
                    priority=workload.priority,
                    reasons=flattened,
                )
                advice = receipt.advice
                if fenced_uuids:
                    advice = (
                        "a stale lease still owns a live containment scope; run "
                        "`silicon-sched doctor --fix` to terminate it before admitting again"
                    )
                return AdmissionDenied(
                    workload_id=workload.id,
                    priority=workload.priority,
                    reasons=tuple(flattened),
                    rejected_candidates=receipt.rejected_candidates,
                    advice=advice,
                    active_lease_ids=tuple(lease.lease_id for lease in held),
                )

            reserved = reserved_by_uuid(active)
            gpus_by_uuid = {gpu.uuid: gpu for gpu in topology.gpus}
            allocations: dict[str, int] = {}
            for uuid_str in receipt.selected_uuids:
                gpu = gpus_by_uuid[uuid_str]
                remaining = gpu.vram_free_mib - reserved.get(uuid_str, 0) - gpu.reserve_mib
                allocations[uuid_str] = max(remaining, 1)

            fence_epochs = dict(fences)
            max_epoch = 0
            for uuid_str in receipt.selected_uuids:
                epoch = fence_epochs.get(uuid_str, 0) + 1
                fence_epochs[uuid_str] = epoch
                max_epoch = max(max_epoch, epoch)

            owner_pid = int(pid) if pid is not None else os.getpid()
            boot_id, starttime = self._identity_for(owner_pid)
            command_hash, command_preview = _command_fingerprint(command)
            lease = Lease(
                lease_id=self._lease_id_factory(),
                workload_id=workload.id,
                priority=workload.priority,
                uuid_allocations=allocations,
                pid=owner_pid,
                started_at=now,
                ttl_s=workload.ttl_s,
                command_hash=command_hash,
                command_preview=command_preview,
                boot_id=boot_id,
                pid_starttime=starttime,
                expires_at_mono=mono + float(workload.ttl_s),
                fencing_epoch=max_epoch,
            )
            self._write_store_unlocked([*held, lease], fence_epochs)
            self._audit(
                "acquire",
                lease_id=lease.lease_id,
                workload_id=workload.id,
                priority=workload.priority,
                uuids=list(lease.uuids),
                allocations=allocations,
                fencing_epoch=lease.fencing_epoch,
            )
            return lease

    def renew(self, lease_id: str) -> bool:
        """Heartbeat: refresh TTL (monotonic) for a lease that is still active."""
        with self._locked():
            now = self._now()
            mono = self._mono()
            leases, fences = self._read_store_doc_unlocked()
            active, stale = self._classify(leases, now)
            if stale:
                self._write_store_unlocked(active, fences)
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
                            command_hash=lease.command_hash,
                            command_preview=lease.command_preview,
                            boot_id=lease.boot_id or self._boot_id_fn(),
                            pid_starttime=lease.pid_starttime or pid_starttime_ticks(lease.pid),
                            expires_at_mono=mono + float(lease.ttl_s),
                            fencing_epoch=lease.fencing_epoch,
                            containment=lease.containment,
                        )
                    )
                else:
                    renewed.append(lease)
            if not found:
                return False
            self._write_store_unlocked(renewed, fences)
            self._audit("renew", lease_id=lease_id, started_at=now)
            return True

    def attach_containment(self, lease_id: str, containment: Mapping[str, Any] | None) -> bool:
        """Record the containment scope that fences this lease's devices."""
        with self._locked():
            leases, fences = self._read_store_doc_unlocked()
            updated: list[Lease] = []
            found = False
            for lease in leases:
                if lease.lease_id == lease_id:
                    found = True
                    updated.append(
                        replace(
                            lease,
                            containment=None if containment is None else dict(containment),
                        )
                    )
                else:
                    updated.append(lease)
            if not found:
                return False
            self._write_store_unlocked(updated, fences)
            self._audit(
                "attach_containment",
                lease_id=lease_id,
                containment=None if containment is None else dict(containment),
            )
            return True

    def release(self, lease_id: str, *, reason: str = "completed", healthy: bool = True) -> bool:
        """Explicitly release a lease and emit a lifecycle marker (cooldown file)."""
        with self._locked():
            now = self._now()
            leases, fences = self._read_store_doc_unlocked()
            target = next((lease for lease in leases if lease.lease_id == lease_id), None)
            if target is None:
                return False
            remaining = [lease for lease in leases if lease.lease_id != lease_id]
            self._write_store_unlocked(remaining, fences)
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
        """Remove dead-PID, reused-PID, boot-mismatched and TTL-expired leases.

        A stale lease whose recorded containment scope still has live processes
        is retained as a fence: its devices stay blocked until the scope is
        killed (``doctor --fix``) so a surviving job can never be double-booked.
        """
        with self._locked():
            now = self._now()
            leases, fences = self._read_store_doc_unlocked()
            active, stale = self._classify(leases, now)
            if not stale:
                return []
            retained: list[Lease] = list(active)
            reaped: list[dict[str, Any]] = []
            for lease, reasons in stale:
                if lease.containment is not None and self._containment_alive(lease.containment):
                    retained.append(lease)
                    continue
                self._audit("reap", lease_id=lease.lease_id, reasons=reasons)
                reaped.append(
                    {
                        "lease_id": lease.lease_id,
                        "workload_id": lease.workload_id,
                        "pid": lease.pid,
                        "reasons": reasons,
                    }
                )
            if reaped or len(retained) != len(leases):
                self._write_store_unlocked(retained, fences)
            return reaped

    # --------------------------------------------------------------- health

    def _lock_held(self) -> bool:
        if not self.lock_path.exists():
            return False
        fd = os.open(self.lock_path, os.O_RDWR | os.O_CLOEXEC)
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
                leases, _fences = self._read_store_doc_unlocked()
            except LeaseStoreError as exc:
                corrupt = True
                issues.append({"code": "corrupt_store", "detail": str(exc)})
        active, stale = ([], []) if corrupt else self._classify(leases, now)
        for lease, reasons in stale:
            detail_reasons = list(reasons)
            if lease.containment is not None and self._containment_alive(lease.containment):
                detail_reasons.append("fence_holder_alive")
            issues.append(
                {
                    "code": "stale_lease",
                    "detail": (
                        f"{lease.lease_id} ({lease.workload_id}) pid={lease.pid}: "
                        f"{', '.join(detail_reasons)}"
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
        if self.lock_fs is not None:
            issues.append(
                {
                    "code": "unreliable_lock_fs",
                    "detail": f"lease store is on {self.lock_fs}; flock may not be cross-host safe",
                }
            )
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
                    self._write_store_unlocked([], {})
                fixed.append(f"quarantined corrupt store to {backup.name}")
                scan = self._scan(now)
            if scan["stale"]:
                killed = 0
                for stale_lease, _reasons in scan["stale"]:
                    if (
                        stale_lease.containment is not None
                        and self._containment_alive(stale_lease.containment)
                        and kill_ref(stale_lease.containment)
                    ):
                        killed += 1
                if killed:
                    fixed.append(f"killed {killed} live containment scope(s) from stale lease(s)")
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
            "lock_fs": self.lock_fs,
            "fixed": fixed,
            "issues": scan["issues"],
        }
