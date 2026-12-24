"""Durable single-host admission queue (v0.8).

SQLite (WAL) queue of admitted workload requests. Ordering is deterministic:
workload priority rank (interactive → image_burst → background → benchmark)
then FIFO submission sequence. Only the head entry may attempt admission, so
lower-priority/later jobs cannot jump ahead; a denied head backs off
exponentially while staying head. No preemption: a running lease is never
broken. Entries whose owner process died/boot changed/timed out are marked
abandoned/expired on the next prune so the queue never wedges.
"""

from __future__ import annotations

import contextlib
import json
import os
import sqlite3
import threading
import time
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .lease import (
    DEFAULT_STATE_DIR,
    LeaseManager,
    current_boot_id,
    pid_starttime_ticks,
)
from .models import PRIORITY_RANK, AdmissionDenied, Lease, Topology, Workload

QUEUE_VERSION = 1
DEFAULT_QUEUE_PATH = DEFAULT_STATE_DIR / "queue.db"
DEFAULT_BACKOFF_BASE_S = 0.2
DEFAULT_BACKOFF_MAX_S = 5.0
WAITING_POLL_S = 0.05
_TERMINAL_STATES = frozenset({"completed", "failed", "cancelled", "expired", "abandoned"})
_PRIORITY_ORDER_SQL = (
    "CASE priority "
    + " ".join(f"WHEN '{name}' THEN {rank}" for name, rank in PRIORITY_RANK.items())
    + " ELSE 99 END"
)


class QueueError(RuntimeError):
    """Queue store error (corrupt/unsupported schema, invalid request)."""


@dataclass(frozen=True, slots=True)
class QueueEntry:
    id: str
    seq: int
    workload: Workload
    priority: str
    owner_pid: int
    state: str
    created_at: float
    timeout_s: float | None
    deadline_mono: float | None
    boot_id: str
    attempts: int
    not_before_mono: float
    lease_id: str | None
    reason: str
    updated_at: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "seq": self.seq,
            "workload_id": self.workload.id,
            "priority": self.priority,
            "owner_pid": self.owner_pid,
            "state": self.state,
            "created_at": self.created_at,
            "timeout_s": self.timeout_s,
            "attempts": self.attempts,
            "lease_id": self.lease_id,
            "reason": self.reason,
            "updated_at": self.updated_at,
        }


@dataclass(frozen=True, slots=True)
class QueueAttempt:
    entry_id: str
    status: str
    lease: Lease | None = None
    denied: AdmissionDenied | None = None
    wait_s: float = 0.0
    reason: str = ""


class QueueManager:
    """SQLite WAL-backed admission queue; safe across processes/threads."""

    def __init__(
        self,
        db_path: str | Path = DEFAULT_QUEUE_PATH,
        *,
        now_fn: Callable[[], float] = time.time,
        mono_fn: Callable[[], float] = time.monotonic,
        boot_id_fn: Callable[[], str] = current_boot_id,
        backoff_base_s: float = DEFAULT_BACKOFF_BASE_S,
        backoff_max_s: float = DEFAULT_BACKOFF_MAX_S,
    ) -> None:
        self.db_path = Path(db_path)
        self._now_fn = now_fn
        self._mono_fn = mono_fn
        self._boot_id_fn = boot_id_fn
        self._backoff_base_s = max(float(backoff_base_s), 0.0)
        self._backoff_max_s = max(float(backoff_max_s), self._backoff_base_s)
        self._schema_ready = False
        self._ensure_lock = threading.Lock()
        self._ensure_schema()

    # ------------------------------------------------------------------ infra

    def _connect(self) -> sqlite3.Connection:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self.db_path), timeout=5.0, isolation_level=None)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA busy_timeout = 5000")
        return conn

    def _ensure_schema(self) -> None:
        with self._ensure_lock:
            if self.db_path.exists() and getattr(self, "_schema_ready", False):
                return
            conn = self._connect()
            try:
                conn.execute("PRAGMA journal_mode = WAL")
                conn.execute("PRAGMA synchronous = NORMAL")
                conn.execute("BEGIN IMMEDIATE")
                try:
                    conn.execute(
                        "CREATE TABLE IF NOT EXISTS meta ("
                        "key TEXT PRIMARY KEY, value TEXT NOT NULL)"
                    )
                    row = conn.execute("SELECT value FROM meta WHERE key = 'version'").fetchone()
                    if row is not None and str(row["value"]) != str(QUEUE_VERSION):
                        conn.execute("ROLLBACK")
                        raise QueueError(
                            f"unsupported queue schema version {row['value']!r} in {self.db_path}"
                        )
                    conn.execute(
                        "INSERT OR IGNORE INTO meta(key, value) VALUES ('version', ?)",
                        (str(QUEUE_VERSION),),
                    )
                    conn.execute(
                        "CREATE TABLE IF NOT EXISTS entries ("
                        "seq INTEGER PRIMARY KEY AUTOINCREMENT, "
                        "id TEXT NOT NULL UNIQUE, "
                        "workload_json TEXT NOT NULL, "
                        "priority TEXT NOT NULL, "
                        "owner_pid INTEGER NOT NULL, "
                        "owner_boot_id TEXT NOT NULL DEFAULT '', "
                        "owner_starttime INTEGER NOT NULL DEFAULT 0, "
                        "state TEXT NOT NULL, "
                        "created_at REAL NOT NULL, "
                        "timeout_s REAL, "
                        "deadline_mono REAL, "
                        "boot_id TEXT NOT NULL DEFAULT '', "
                        "attempts INTEGER NOT NULL DEFAULT 0, "
                        "not_before_mono REAL NOT NULL DEFAULT 0, "
                        "lease_id TEXT, "
                        "reason TEXT NOT NULL DEFAULT '', "
                        "updated_at REAL NOT NULL)"
                    )
                    conn.execute("COMMIT")
                except BaseException:
                    with contextlib.suppress(sqlite3.Error):
                        conn.execute("ROLLBACK")
                    raise
            finally:
                conn.close()
            for suffix in ("", "-wal", "-shm"):
                path = Path(f"{self.db_path}{suffix}")
                with contextlib.suppress(OSError):
                    if path.exists():
                        os.chmod(path, 0o600)
            self._schema_ready = True

    @staticmethod
    def _as_dict(row: sqlite3.Row) -> dict[str, Any]:
        return dict(row)

    @staticmethod
    def _row_to_entry(row: sqlite3.Row) -> QueueEntry:
        try:
            workload = Workload.from_dict(json.loads(row["workload_json"]))
        except (ValueError, json.JSONDecodeError) as exc:
            raise QueueError(f"corrupt workload in queue entry {row['id']}: {exc}") from exc
        return QueueEntry(
            id=str(row["id"]),
            seq=int(row["seq"]),
            workload=workload,
            priority=str(row["priority"]),
            owner_pid=int(row["owner_pid"]),
            state=str(row["state"]),
            created_at=float(row["created_at"]),
            timeout_s=None if row["timeout_s"] is None else float(row["timeout_s"]),
            deadline_mono=None if row["deadline_mono"] is None else float(row["deadline_mono"]),
            boot_id=str(row["boot_id"]),
            attempts=int(row["attempts"]),
            not_before_mono=float(row["not_before_mono"]),
            lease_id=row["lease_id"],
            reason=str(row["reason"]),
            updated_at=float(row["updated_at"]),
        )

    def _now(self) -> float:
        return float(self._now_fn())

    def _mono(self) -> float:
        return float(self._mono_fn())

    def _boot(self) -> str:
        return self._boot_id_fn()

    @staticmethod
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

    def _owner_alive(self, row: Mapping[str, Any], boot: str) -> bool:
        pid = int(row["owner_pid"])
        if not self._pid_alive(pid):
            return False
        owner_boot = str(row["owner_boot_id"] or "")
        if owner_boot and boot and owner_boot != boot:
            return False
        owner_start = int(row["owner_starttime"] or 0)
        if owner_boot and boot and owner_boot == boot and owner_start:
            actual = pid_starttime_ticks(pid)
            if actual and actual != owner_start:
                return False
        return True

    def _prune_unlocked(
        self, conn: sqlite3.Connection, now_wall: float, now_mono: float, boot: str
    ) -> list[QueueEntry]:
        rows = conn.execute("SELECT * FROM entries WHERE state = 'queued' ORDER BY seq").fetchall()
        pruned: list[QueueEntry] = []
        for row in rows:
            state: str | None = None
            reason = ""
            deadline = row["deadline_mono"]
            entry_boot = str(row["boot_id"] or "")
            if deadline is not None:
                if entry_boot and boot and entry_boot != boot:
                    state, reason = "expired", "boot_changed"
                elif now_mono > float(deadline):
                    state, reason = "expired", "queue_wait_timeout"
            if state is None and not self._owner_alive(row, boot):
                state, reason = "abandoned", "owner_dead"
            if state is None:
                continue
            conn.execute(
                "UPDATE entries SET state = ?, reason = ?, updated_at = ? WHERE seq = ?",
                (state, reason, now_wall, row["seq"]),
            )
            updated = conn.execute("SELECT * FROM entries WHERE seq = ?", (row["seq"],)).fetchone()
            if updated is not None:
                pruned.append(self._row_to_entry(updated))
        return pruned

    # --------------------------------------------------------------- mutation

    def submit(
        self,
        workload: Workload,
        *,
        owner_pid: int | None = None,
        timeout_s: float | None = None,
    ) -> QueueEntry:
        """Append a queued admission request (priority taken from workload)."""
        if timeout_s is not None and timeout_s <= 0:
            raise QueueError("queue timeout_s must be > 0")
        pid = int(owner_pid) if owner_pid is not None else os.getpid()
        now = self._now()
        mono = self._mono()
        boot = self._boot()
        starttime = pid_starttime_ticks(pid)
        entry_id = f"queue-{uuid.uuid4().hex[:12]}"
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            try:
                cursor = conn.execute(
                    "INSERT INTO entries("
                    "id, workload_json, priority, owner_pid, owner_boot_id, owner_starttime, "
                    "state, created_at, timeout_s, deadline_mono, boot_id, attempts, "
                    "not_before_mono, lease_id, reason, updated_at"
                    ") VALUES (?, ?, ?, ?, ?, ?, 'queued', ?, ?, ?, ?, 0, 0, NULL, '', ?)",
                    (
                        entry_id,
                        json.dumps(workload.to_dict(), sort_keys=True),
                        workload.priority,
                        pid,
                        boot,
                        starttime,
                        now,
                        timeout_s,
                        None if timeout_s is None else mono + float(timeout_s),
                        boot,
                        now,
                    ),
                )
                seq = int(cursor.lastrowid) if cursor.lastrowid is not None else 0
                row = conn.execute("SELECT * FROM entries WHERE seq = ?", (seq,)).fetchone()
                conn.execute("COMMIT")
            except BaseException:
                with contextlib.suppress(sqlite3.Error):
                    conn.execute("ROLLBACK")
                raise
        finally:
            conn.close()
        if row is None:
            raise QueueError("failed to read back submitted queue entry")
        return self._row_to_entry(row)

    def complete(self, entry_id: str, *, state: str = "completed", reason: str = "") -> bool:
        """Move a queued/granted entry to a terminal state (never overwrites terminal)."""
        if state not in _TERMINAL_STATES:
            raise QueueError(f"invalid terminal queue state: {state!r}")
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            try:
                cursor = conn.execute(
                    "UPDATE entries SET state = ?, reason = ?, updated_at = ? "
                    "WHERE id = ? AND state IN ('queued', 'granted')",
                    (state, reason, self._now(), entry_id),
                )
                conn.execute("COMMIT")
                return cursor.rowcount > 0
            except BaseException:
                with contextlib.suppress(sqlite3.Error):
                    conn.execute("ROLLBACK")
                raise
        finally:
            conn.close()

    def cancel(self, entry_id: str, *, reason: str = "cancelled") -> bool:
        """Cancel a still-queued entry."""
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            try:
                cursor = conn.execute(
                    "UPDATE entries SET state = 'cancelled', reason = ?, updated_at = ? "
                    "WHERE id = ? AND state = 'queued'",
                    (reason, self._now(), entry_id),
                )
                conn.execute("COMMIT")
                return cursor.rowcount > 0
            except BaseException:
                with contextlib.suppress(sqlite3.Error):
                    conn.execute("ROLLBACK")
                raise
        finally:
            conn.close()

    # ---------------------------------------------------------------- queries

    def prune(self) -> list[QueueEntry]:
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            try:
                now_wall = self._now()
                pruned = self._prune_unlocked(conn, now_wall, self._mono(), self._boot())
                conn.execute("COMMIT")
                return pruned
            except BaseException:
                with contextlib.suppress(sqlite3.Error):
                    conn.execute("ROLLBACK")
                raise
        finally:
            conn.close()

    def _head_unlocked(self, conn: sqlite3.Connection) -> QueueEntry | None:
        row = conn.execute(
            f"SELECT * FROM entries WHERE state = 'queued' "
            f"ORDER BY {_PRIORITY_ORDER_SQL}, seq LIMIT 1"
        ).fetchone()
        return None if row is None else self._row_to_entry(row)

    def head(self) -> QueueEntry | None:
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            try:
                self._prune_unlocked(conn, self._now(), self._mono(), self._boot())
                head = self._head_unlocked(conn)
                conn.execute("COMMIT")
                return head
            except BaseException:
                with contextlib.suppress(sqlite3.Error):
                    conn.execute("ROLLBACK")
                raise
        finally:
            conn.close()

    def get(self, entry_id: str) -> QueueEntry | None:
        conn = self._connect()
        try:
            row = conn.execute("SELECT * FROM entries WHERE id = ?", (entry_id,)).fetchone()
            return None if row is None else self._row_to_entry(row)
        finally:
            conn.close()

    def status(self, *, limit: int = 200) -> dict[str, Any]:
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            try:
                self._prune_unlocked(conn, self._now(), self._mono(), self._boot())
                head = self._head_unlocked(conn)
                rows = conn.execute(
                    "SELECT * FROM entries ORDER BY seq DESC LIMIT ?", (max(int(limit), 1),)
                ).fetchall()
                counts_rows = conn.execute(
                    "SELECT state, COUNT(*) AS n FROM entries GROUP BY state"
                ).fetchall()
                conn.execute("COMMIT")
            except BaseException:
                with contextlib.suppress(sqlite3.Error):
                    conn.execute("ROLLBACK")
                raise
        finally:
            conn.close()
        entries = [self._row_to_entry(row).to_dict() for row in rows]
        counts = {str(row["state"]): int(row["n"]) for row in counts_rows}
        return {
            "ok": True,
            "head": None if head is None else head.id,
            "queued": counts.get("queued", 0),
            "counts": dict(sorted(counts.items())),
            "entries": entries,
        }

    # -------------------------------------------------------------- admission

    def backoff_seconds(self, attempts: int) -> float:
        if attempts < 1:
            return self._backoff_base_s
        delay = self._backoff_base_s * (2 ** min(attempts - 1, 8))
        return min(delay, self._backoff_max_s)

    def attempt(
        self,
        entry_id: str,
        manager: LeaseManager,
        topology: Topology,
        *,
        command: str | Sequence[str] = "",
    ) -> QueueAttempt:
        """Try to admit the head entry (only its owner may call).

        Deterministic rule: only the current head (priority rank, then FIFO seq)
        may attempt, and only after its backoff deadline. A successful admission
        moves the entry to ``granted`` and returns the lease; a denial keeps it
        queued as head with exponential backoff.
        """
        now = self._now()
        mono = self._mono()
        boot = self._boot()
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            try:
                self._prune_unlocked(conn, now, mono, boot)
                row = conn.execute("SELECT * FROM entries WHERE id = ?", (entry_id,)).fetchone()
                if row is None:
                    conn.execute("COMMIT")
                    return QueueAttempt(entry_id=entry_id, status="missing", reason="unknown entry")
                entry = self._row_to_entry(row)
                if entry.state != "queued":
                    conn.execute("COMMIT")
                    return QueueAttempt(
                        entry_id=entry_id,
                        status=entry.state,
                        reason=entry.reason,
                        wait_s=0.0,
                    )
                if entry.owner_pid != os.getpid():
                    conn.execute("COMMIT")
                    return QueueAttempt(
                        entry_id=entry_id,
                        status="not_owner",
                        reason="only the entry owner process may attempt admission",
                    )
                head = self._head_unlocked(conn)
                if head is None or head.id != entry_id:
                    conn.execute("COMMIT")
                    return QueueAttempt(
                        entry_id=entry_id,
                        status="waiting",
                        reason="not head of queue",
                        wait_s=WAITING_POLL_S,
                    )
                remaining = entry.not_before_mono - mono
                if remaining > 0:
                    conn.execute("COMMIT")
                    return QueueAttempt(
                        entry_id=entry_id,
                        status="waiting",
                        reason="backoff",
                        wait_s=remaining,
                    )
                conn.execute("COMMIT")
            except BaseException:
                with contextlib.suppress(sqlite3.Error):
                    conn.execute("ROLLBACK")
                raise
        finally:
            conn.close()

        acquired = manager.acquire(entry.workload, topology, command=command, pid=os.getpid())
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            try:
                if isinstance(acquired, Lease):
                    conn.execute(
                        "UPDATE entries SET state = 'granted', lease_id = ?, attempts = attempts + 1, "
                        "reason = '', updated_at = ? WHERE id = ? AND state = 'queued'",
                        (acquired.lease_id, self._now(), entry_id),
                    )
                    conn.execute("COMMIT")
                    return QueueAttempt(entry_id=entry_id, status="granted", lease=acquired)
                attempts = entry.attempts + 1
                delay = self.backoff_seconds(attempts)
                reason = "; ".join(acquired.reasons) or acquired.advice or "admission_denied"
                conn.execute(
                    "UPDATE entries SET attempts = ?, not_before_mono = ?, reason = ?, "
                    "updated_at = ? WHERE id = ? AND state = 'queued'",
                    (
                        attempts,
                        self._mono() + delay,
                        reason[:500],
                        self._now(),
                        entry_id,
                    ),
                )
                conn.execute("COMMIT")
                return QueueAttempt(
                    entry_id=entry_id,
                    status="denied",
                    denied=acquired,
                    wait_s=delay,
                    reason=reason,
                )
            except BaseException:
                with contextlib.suppress(sqlite3.Error):
                    conn.execute("ROLLBACK")
                raise
        finally:
            conn.close()
