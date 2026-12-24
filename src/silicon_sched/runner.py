"""Supervised process runner.

Wraps a local command under a lease:

* acquires the lease, builds a strict allowlisted child environment (secrets
  and signing keys never leak to the child), and exports the correct
  vendor device-visibility variables (CUDA / HIP+ROCR / ZE) in receipt order;
* spawns the child in a new session and terminates the **entire process
  group** (``SIGTERM -> grace -> SIGKILL``) on timeout, thermal trip, reserve
  breach, telemetry loss or lease loss, verifying the group is gone before the
  lease is released;
* fails closed when telemetry fails N consecutive times and honours failed
  lease renewals (no more silent unsupervised execution);
* computes a rolling thermal slope during the run and trips on the projected
  temperature, not only on the instantaneous reading.
"""

from __future__ import annotations

import contextlib
import ctypes
import hashlib
import os
import shutil
import signal
import subprocess
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .adapters import DEFAULT_READY_TIMEOUT_S, is_http_ready, validate_loopback_http_url
from .capabilities import build_visibility_env
from .containment import ContainmentError, Scope, open_scope
from .lease import LeaseManager
from .models import AdmissionDenied, GPUDevice, Lease, Topology, Workload
from .ports import DEFAULT_PORTS_PATH, PortError, PortManager
from .probe import ProbeError, probe_live_outcome
from .queue import QueueManager
from .telemetry import RunTelemetryRecord, TelemetryRecorder, device_alias, device_class

TelemetryFn = Callable[[], Sequence[GPUDevice]]
MetricsFn = Callable[[], tuple[float | None, float | None]]

#: Child environment allowlist. Nothing else is inherited unless named in
#: ``env_pass``. The receipt signing key is never passed, even via ``env_pass``.
ALLOWED_ENV_KEYS: tuple[str, ...] = (
    "PATH",
    "HOME",
    "TMPDIR",
    "LANG",
    "LC_ALL",
    "TERM",
    "USER",
    "LOGNAME",
)
ALWAYS_STRIPPED_KEYS: tuple[str, ...] = (
    "SILICON_SCHED_RECEIPT_KEY",
    "SILICON_SCHED_RECEIPT_ED25519_KEY_FILE",
    "SILICON_SCHED_RECEIPT_PUBLIC_KEY",
)
STRIPPED_ENV_EXACT: tuple[str, ...] = (
    "HF_TOKEN",
    "HF_ENDPOINT",
    "LD_PRELOAD",
    "LD_LIBRARY_PATH",
)
STRIPPED_ENV_PREFIXES: tuple[str, ...] = ("OPENAI_", "ANTHROPIC_", "AWS_")
REMOTE_ENV_KEYS: tuple[str, ...] = (
    "HF_ENDPOINT",
    "HUGGINGFACE_HUB_ENDPOINT",
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "ALL_PROXY",
    "FTP_PROXY",
    "OPENAI_BASE_URL",
    "OPENAI_API_BASE",
    "ANTHROPIC_BASE_URL",
    "OLLAMA_HOST",
)

#: Default consecutive telemetry failures tolerated before failing closed.
DEFAULT_MAX_TELEMETRY_FAILURES = 3
#: Hysteresis on top of the lease allocation before a reserve breach trips.
DEFAULT_RESERVE_HYSTERESIS_MIB = 1024
#: Rolling window and projection horizon for the respiratory thermal slope trip.
SLOPE_WINDOW_S = 60.0
SLOPE_MIN_SPAN_S = 0.5
SLOPE_HORIZON_MIN = 2.0
PGID_POLL_S = 0.05


@dataclass(frozen=True, slots=True)
class RunResult:
    exit_code: int
    lease_id: str
    selected_uuids: tuple[str, ...]
    stop_reason: str
    duration_s: float
    released: bool
    denied: AdmissionDenied | None = None
    warnings: tuple[str, ...] = ()
    process_tree_alive: bool = False
    fencing_epoch: int = 0
    containment: dict[str, Any] = field(default_factory=dict)
    binary: dict[str, Any] = field(default_factory=dict)
    wait_status: dict[str, Any] = field(default_factory=dict)
    port: int | None = None
    queue_entry_id: str | None = None


def build_child_env(
    visibility_env: Mapping[str, str],
    *,
    env_source: Mapping[str, str] | None = None,
    env_pass: Sequence[str] = (),
    strip_remote_env: bool = False,
) -> dict[str, str]:
    """Build the child environment from an allowlist plus explicit opt-ins."""
    source = dict(os.environ if env_source is None else env_source)
    env: dict[str, str] = {}
    for key in ALLOWED_ENV_KEYS:
        if key in source:
            env[key] = source[key]
    for key in env_pass:
        upper = key.upper()
        if upper in ALWAYS_STRIPPED_KEYS:
            continue
        if strip_remote_env and upper in REMOTE_ENV_KEYS:
            continue
        if key in source:
            env[key] = source[key]
    env.update(visibility_env)
    return env


def _pdeathsig_preexec() -> None:
    """Ask Linux to SIGTERM the child if the runner dies unexpectedly."""
    if sys.platform != "linux":
        return
    try:
        libc = ctypes.CDLL(None, use_errno=True)
        pr_set_pdeathsig = 1
        libc.prctl(pr_set_pdeathsig, signal.SIGTERM, 0, 0, 0)
    except Exception:  # pragma: no cover - best effort only
        return


def default_telemetry() -> Sequence[GPUDevice]:
    """Live GPU telemetry. Raises ``ProbeError`` on failure: never silently empty."""
    outcome = probe_live_outcome()
    if outcome.topology is None:
        detail = "; ".join(outcome.errors) or "no GPU telemetry available"
        raise ProbeError(detail)
    if outcome.errors:
        raise ProbeError("degraded GPU telemetry: " + "; ".join(outcome.errors))
    return outcome.topology.gpus


def _pgid_alive(pgid: int) -> bool:
    try:
        os.killpg(pgid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _wait_pgid_gone(pgid: int, timeout_s: float) -> bool:
    deadline = time.monotonic() + max(timeout_s, 0.0)
    while time.monotonic() < deadline:
        if not _pgid_alive(pgid):
            return True
        time.sleep(PGID_POLL_S)
    return not _pgid_alive(pgid)


def _killpg(pgid: int, sig: int) -> None:
    with contextlib.suppress(ProcessLookupError, PermissionError):
        os.killpg(pgid, sig)


def _signal_pidfd(pidfd: int | None, sig: int) -> None:
    if pidfd is None or not hasattr(signal, "pidfd_send_signal"):
        return
    with contextlib.suppress(OSError):
        signal.pidfd_send_signal(pidfd, sig)


def _open_pidfd(pid: int) -> int | None:
    if sys.platform != "linux":
        return None
    try:
        return int(os.pidfd_open(pid))
    except (OSError, AttributeError):
        return None


def _executable_available(name: str, env: Mapping[str, str]) -> bool:
    candidate = Path(name) if "/" in name else None
    if candidate is not None:
        return candidate.is_file() and os.access(candidate, os.X_OK)
    search_path = env.get("PATH") or os.environ.get("PATH")
    return shutil.which(name, path=search_path) is not None


def _binary_fingerprint(command: Sequence[str]) -> dict[str, Any]:
    """Fingerprint the executable by SHA-256; never store a home path."""
    raw = command[0] if command else ""
    name = Path(raw).name if "/" in raw else raw
    resolved = raw if "/" in raw else shutil.which(raw)
    info: dict[str, Any] = {"name": name, "resolved": bool(resolved), "sha256": None}
    if resolved:
        try:
            digest = hashlib.sha256()
            with open(resolved, "rb") as handle:
                for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                    digest.update(chunk)
            info["sha256"] = digest.hexdigest()
        except OSError:
            info["sha256"] = None
    return info


def _terminate(
    proc: subprocess.Popen[bytes],
    grace_s: float,
    *,
    scope: Scope | None = None,
    pidfd: int | None = None,
) -> bool:
    """Terminate the child and every process in its group and scope.

    Returns ``True`` only when neither the process group nor the containment
    scope has survivors. A surviving tree is never hidden: the caller keeps
    the lease instead of releasing it.
    """
    pgid = proc.pid
    grace = max(grace_s, 0.0)
    deadline = time.monotonic() + grace
    scoped = scope is not None and scope.backend != "none"
    if scoped and scope is not None:
        scope.signal_all(signal.SIGTERM)
    if proc.poll() is None or _pgid_alive(pgid):
        _killpg(pgid, signal.SIGTERM)
        _signal_pidfd(pidfd, signal.SIGTERM)
    if proc.poll() is None:
        with contextlib.suppress(subprocess.TimeoutExpired):
            proc.wait(timeout=grace)
    while time.monotonic() < deadline and (
        _pgid_alive(pgid) or (scoped and scope is not None and scope.alive())
    ):
        time.sleep(PGID_POLL_S)
    still_alive = (
        proc.poll() is None or _pgid_alive(pgid) or (scoped and scope is not None and scope.alive())
    )
    if still_alive:
        if scoped and scope is not None:
            scope.kill()
        _killpg(pgid, signal.SIGKILL)
        _signal_pidfd(pidfd, signal.SIGKILL)
        if proc.poll() is None:
            with contextlib.suppress(subprocess.TimeoutExpired):
                proc.wait(timeout=5.0)
    scope_gone = True
    if scoped and scope is not None:
        scope_gone = scope.wait_gone(5.0)
    pgid_gone = _wait_pgid_gone(pgid, 5.0) if _pgid_alive(pgid) else True
    return proc.poll() is not None and pgid_gone and scope_gone


def _trip_from_samples(
    samples: Sequence[GPUDevice],
    gpu_by_uuid: dict[str, GPUDevice],
    lease: Lease,
    workload: Workload,
    *,
    reserve_hysteresis_mib: int = DEFAULT_RESERVE_HYSTERESIS_MIB,
) -> str | None:
    for sample in samples:
        if sample.uuid not in lease.uuid_allocations:
            continue
        gpu = gpu_by_uuid.get(sample.uuid)
        if gpu is None:
            continue
        if sample.temp_c >= min(gpu.temp_limit_c, workload.max_temp_c):
            return "thermal_trip"
        used_mib = max(sample.vram_total_mib - sample.vram_free_mib, 0)
        budget_mib = (
            lease.uuid_allocations[sample.uuid] + gpu.reserve_mib + max(reserve_hysteresis_mib, 0)
        )
        if used_mib > budget_mib:
            return "reserve_breach"
    return None


@dataclass(slots=True)
class _PeakState:
    vram_used: dict[str, int]
    temp: dict[str, float]
    slope_c_per_s: dict[str, float]
    previous: dict[str, tuple[float, float]]


def _track_samples(
    samples: Sequence[GPUDevice],
    lease: Lease,
    gpu_by_uuid: dict[str, GPUDevice],
    sample_time: float,
    state: _PeakState,
) -> None:
    for sample in samples:
        uuid = sample.uuid
        if uuid not in lease.uuid_allocations or uuid not in gpu_by_uuid:
            continue
        used_mib = max(sample.vram_total_mib - sample.vram_free_mib, 0)
        state.vram_used[uuid] = max(state.vram_used.get(uuid, 0), used_mib)
        state.temp[uuid] = max(state.temp.get(uuid, sample.temp_c), sample.temp_c)
        previous = state.previous.get(uuid)
        if previous is not None:
            previous_time, previous_temp = previous
            delta_s = sample_time - previous_time
            if delta_s > 0:
                slope = max((sample.temp_c - previous_temp) / delta_s, 0.0)
                state.slope_c_per_s[uuid] = max(state.slope_c_per_s.get(uuid, 0.0), slope)
        state.previous[uuid] = (sample_time, sample.temp_c)


def _slope_trip(
    samples: Sequence[GPUDevice],
    gpu_by_uuid: dict[str, GPUDevice],
    lease: Lease,
    workload: Workload,
    history: dict[str, list[tuple[float, float]]],
    now_mono: float,
) -> str | None:
    """Predictive thermal trip from a rolling least-squares slope (C/min)."""
    for sample in samples:
        uuid = sample.uuid
        if uuid not in lease.uuid_allocations or uuid not in gpu_by_uuid:
            continue
        gpu = gpu_by_uuid[uuid]
        points = history.setdefault(uuid, [])
        points.append((now_mono, sample.temp_c))
        cutoff = now_mono - SLOPE_WINDOW_S
        while points and points[0][0] < cutoff:
            points.pop(0)
        if len(points) < 3:
            continue
        span = points[-1][0] - points[0][0]
        if span < SLOPE_MIN_SPAN_S:
            continue
        count = len(points)
        mean_t = sum(point[0] for point in points) / count
        mean_v = sum(point[1] for point in points) / count
        denom = sum((point[0] - mean_t) ** 2 for point in points)
        if denom <= 0:
            continue
        slope_per_s = sum((point[0] - mean_t) * (point[1] - mean_v) for point in points) / denom
        if slope_per_s <= 0:
            continue
        ceiling = min(gpu.temp_limit_c, workload.max_temp_c)
        projected = sample.temp_c + slope_per_s * 60.0 * SLOPE_HORIZON_MIN
        if projected >= ceiling:
            return "thermal_slope"
    return None


def run_supervised(
    command: Sequence[str],
    workload: Workload,
    topology: Topology,
    manager: LeaseManager,
    *,
    telemetry_fn: TelemetryFn | None = None,
    poll_interval_s: float = 2.0,
    grace_s: float = 5.0,
    max_seconds: float | None = None,
    now_fn: Callable[[], float] = time.time,
    mono_fn: Callable[[], float] = time.monotonic,
    telemetry_recorder: TelemetryRecorder | None = None,
    metrics_fn: MetricsFn | None = None,
    env_source: Mapping[str, str] | None = None,
    env_pass: Sequence[str] = (),
    strip_remote_env: bool = False,
    allow_mixed_vendor: bool = False,
    max_telemetry_failures: int = DEFAULT_MAX_TELEMETRY_FAILURES,
    reserve_hysteresis_mib: int = DEFAULT_RESERVE_HYSTERESIS_MIB,
    pre_spawn: Callable[[], str | None] | None = None,
    containment: str = "auto",
    containment_memory_max_mib: int | None = None,
    containment_pids_max: int | None = None,
    containment_cpuset: str | None = None,
    containment_cgroup_root: str | Path | None = None,
    containment_unit: str | None = None,
    queue: QueueManager | None = None,
    queue_timeout_s: float | None = None,
    auto_port: bool = False,
    port_range: tuple[int, int] = (8080, 8189),
    port_store: str | Path | None = None,
    ready_url: str | None = None,
    ready_timeout_s: float = DEFAULT_READY_TIMEOUT_S,
) -> RunResult:
    """Run ``command`` under a lease with fail-closed supervision."""
    if not command:
        raise ValueError("run_supervised requires a non-empty command")
    if auto_port and not any("{port}" in arg for arg in command):
        raise ValueError("auto_port requires a {port} placeholder in the command")
    if auto_port and len(port_range) != 2:
        raise ValueError("port_range must be a (start, end) tuple")
    if ready_url is not None:
        validate_loopback_http_url(
            ready_url.replace("{port}", "65535") if auto_port else ready_url,
            label="ready_url",
        )
    warnings: list[str] = []
    acquired = manager.acquire(workload, topology, command=list(command))
    queue_entry_id: str | None = None
    if isinstance(acquired, AdmissionDenied) and queue is not None:
        if queue_timeout_s is not None and queue_timeout_s <= 0:
            raise ValueError("queue_timeout_s must be > 0")
        entry = queue.submit(workload, owner_pid=os.getpid(), timeout_s=queue_timeout_s)
        queue_entry_id = entry.id
        warnings.append(f"admission denied; queued as {entry.id} (priority={entry.priority})")
        queue_deadline = (
            None if queue_timeout_s is None else float(mono_fn()) + float(queue_timeout_s)
        )
        try:
            while True:
                if queue_deadline is not None and float(mono_fn()) >= queue_deadline:
                    queue.complete(entry.id, state="expired", reason="queue_wait_timeout")
                    return RunResult(
                        exit_code=3,
                        lease_id="",
                        selected_uuids=(),
                        stop_reason="queue_timeout",
                        duration_s=0.0,
                        released=False,
                        warnings=tuple(warnings),
                        queue_entry_id=entry.id,
                    )
                attempt = queue.attempt(entry.id, manager, topology, command=list(command))
                if attempt.lease is not None:
                    acquired = attempt.lease
                    break
                if attempt.status not in ("denied", "waiting"):
                    if attempt.status == "expired" and queue_timeout_s is not None:
                        return RunResult(
                            exit_code=3,
                            lease_id="",
                            selected_uuids=(),
                            stop_reason="queue_timeout",
                            duration_s=0.0,
                            released=False,
                            warnings=tuple(warnings),
                            queue_entry_id=entry.id,
                        )
                    return RunResult(
                        exit_code=2,
                        lease_id="",
                        selected_uuids=(),
                        stop_reason=f"queue_{attempt.status}",
                        duration_s=0.0,
                        released=False,
                        warnings=(*warnings, attempt.reason),
                        denied=attempt.denied,
                        queue_entry_id=entry.id,
                    )
                wait_s = max(attempt.wait_s, 0.01)
                if queue_deadline is not None:
                    wait_s = min(wait_s, max(queue_deadline - float(mono_fn()), 0.0))
                time.sleep(min(wait_s, 0.25))
        except BaseException:
            queue.complete(entry.id, state="cancelled", reason="interrupted")
            raise
    if isinstance(acquired, AdmissionDenied):
        return RunResult(
            exit_code=2,
            lease_id="",
            selected_uuids=(),
            stop_reason="admission_denied",
            duration_s=0.0,
            released=False,
            denied=acquired,
            queue_entry_id=queue_entry_id,
        )

    lease = acquired
    gpu_by_uuid = {gpu.uuid: gpu for gpu in topology.gpus}
    run_command = list(command)
    port_manager_obj: PortManager | None = None
    port_owner = ""
    allocated_port: int | None = None
    effective_ready_url: str | None = None

    def _finish_queue(state: str, reason: str) -> None:
        if queue_entry_id is not None and queue is not None:
            queue.complete(queue_entry_id, state=state, reason=reason)

    def _release_port() -> None:
        if port_manager_obj is not None and allocated_port is not None:
            with contextlib.suppress(PortError):
                port_manager_obj.release(owner=port_owner)

    selected_gpus = [gpu_by_uuid[uuid] for uuid in lease.uuids if uuid in gpu_by_uuid]
    try:
        visibility_env, vis_warnings = build_visibility_env(
            selected_gpus, allow_mixed_vendor=allow_mixed_vendor
        )
    except ValueError as exc:
        manager.release(lease.lease_id, reason="mixed_vendor_refused", healthy=False)
        _finish_queue("failed", "mixed_vendor_refused")
        return RunResult(
            exit_code=2,
            lease_id=lease.lease_id,
            selected_uuids=lease.uuids,
            stop_reason="mixed_vendor_refused",
            duration_s=0.0,
            released=True,
            warnings=(str(exc),),
            queue_entry_id=queue_entry_id,
        )
    warnings.extend(vis_warnings)
    env = build_child_env(
        visibility_env,
        env_source=env_source,
        env_pass=env_pass,
        strip_remote_env=strip_remote_env,
    )
    if pre_spawn is not None:
        denial = pre_spawn()
        if denial:
            manager.release(lease.lease_id, reason="policy_denied", healthy=False)
            _finish_queue("failed", "policy_denied")
            return RunResult(
                exit_code=2,
                lease_id=lease.lease_id,
                selected_uuids=lease.uuids,
                stop_reason="policy_denied",
                duration_s=0.0,
                released=True,
                warnings=(denial,),
                queue_entry_id=queue_entry_id,
            )

    if auto_port:
        port_manager_obj = PortManager(
            port_store if port_store is not None else DEFAULT_PORTS_PATH,
            range_start=port_range[0],
            range_end=port_range[1],
        )
        port_owner = f"lease:{lease.lease_id}:pid:{os.getpid()}"
        try:
            allocated_port = port_manager_obj.allocate(owner=port_owner, lease_id=lease.lease_id)
        except PortError as exc:
            manager.release(lease.lease_id, reason="port_unavailable", healthy=False)
            _finish_queue("failed", "port_unavailable")
            return RunResult(
                exit_code=1,
                lease_id=lease.lease_id,
                selected_uuids=lease.uuids,
                stop_reason="port_unavailable",
                duration_s=0.0,
                released=True,
                warnings=(str(exc),),
                fencing_epoch=lease.fencing_epoch,
                queue_entry_id=queue_entry_id,
            )
        run_command = [arg.replace("{port}", str(allocated_port)) for arg in run_command]
    if ready_url is not None:
        effective_ready_url = (
            ready_url.replace("{port}", str(allocated_port))
            if allocated_port is not None
            else ready_url
        )

    binary_info = _binary_fingerprint(run_command)
    if not _executable_available(run_command[0], env):
        _release_port()
        manager.release(lease.lease_id, reason="spawn_error", healthy=False)
        _finish_queue("failed", "spawn_error")
        return RunResult(
            exit_code=1,
            lease_id=lease.lease_id,
            selected_uuids=lease.uuids,
            stop_reason="spawn_error",
            duration_s=0.0,
            released=True,
            warnings=(f"spawn failed: executable not found: {run_command[0]}",),
            fencing_epoch=lease.fencing_epoch,
            containment={"backend": "none", "enforced": False},
            binary=binary_info,
            wait_status={},
            port=allocated_port,
            queue_entry_id=queue_entry_id,
        )

    scope: Scope | None = None
    try:
        scope = open_scope(
            run_command,
            backend=containment,
            memory_max_mib=containment_memory_max_mib,
            pids_max=containment_pids_max,
            cpuset=containment_cpuset,
            environment=env,
            cgroup_root=containment_cgroup_root,
            unit=containment_unit,
        )
    except ContainmentError as exc:
        _release_port()
        manager.release(lease.lease_id, reason="containment_failed", healthy=False)
        _finish_queue("failed", "containment_failed")
        return RunResult(
            exit_code=1,
            lease_id=lease.lease_id,
            selected_uuids=lease.uuids,
            stop_reason="containment_failed",
            duration_s=0.0,
            released=True,
            warnings=(f"containment failed: {exc}",),
            fencing_epoch=lease.fencing_epoch,
            containment={"backend": containment, "enforced": False, "error": str(exc)},
            port=allocated_port,
            queue_entry_id=queue_entry_id,
        )
    warnings.extend(scope.warnings)
    spawn_argv = scope.argv if scope is not None else list(run_command)
    spawn_env = dict(env)
    if scope is not None and scope.backend == "systemd":
        # Only the launcher (systemd-run) needs the session bus; the service
        # child receives the allowlisted env through the trampoline.
        for key in ("XDG_RUNTIME_DIR", "DBUS_SESSION_BUS_ADDRESS"):
            value = os.environ.get(key)
            if value:
                spawn_env[key] = value

    started_mono = float(mono_fn())
    proc: subprocess.Popen[bytes] | None = None
    pidfd: int | None = None
    exit_code = 1
    stop_reason = "exited"
    released = False
    tree_clean = True
    cleanup_warnings: list[str] = []
    wait_status: dict[str, Any] = {}
    peak_state = _PeakState(
        vram_used={uuid: 0 for uuid in lease.uuids},
        temp={
            uuid: (gpu_by_uuid[uuid].temp_c if uuid in gpu_by_uuid else 0.0) for uuid in lease.uuids
        },
        slope_c_per_s={uuid: 0.0 for uuid in lease.uuids},
        previous={},
    )
    slope_history: dict[str, list[tuple[float, float]]] = {uuid: [] for uuid in lease.uuids}

    try:
        try:
            proc = subprocess.Popen(
                spawn_argv,
                env=spawn_env,
                shell=False,
                start_new_session=True,
                preexec_fn=_pdeathsig_preexec if sys.platform == "linux" else None,
            )
        except OSError as exc:
            stop_reason = "spawn_error"
            exit_code = 1
            warnings.append(f"spawn failed: {exc}")

        if proc is not None:
            pidfd = _open_pidfd(proc.pid)
            if scope is not None and scope.active:
                if scope.attach(proc.pid):
                    ref = scope.ref()
                    if ref is not None:
                        manager.attach_containment(lease.lease_id, ref)
                else:
                    warnings.append(
                        "containment scope did not receive the child process; "
                        "process-group cleanup remains active"
                    )
            last_heartbeat = float(now_fn())
            consecutive_failures = 0
            ready = effective_ready_url is None
            while True:
                rc = proc.poll()
                if rc is not None:
                    break
                now = float(now_fn())
                now_mono = float(mono_fn())
                if max_seconds is not None and now_mono - started_mono >= max_seconds:
                    stop_reason = "timeout"
                    break
                if not ready and effective_ready_url is not None:
                    if now_mono - started_mono >= ready_timeout_s:
                        stop_reason = "readiness_failed"
                        break
                    ready = is_http_ready(effective_ready_url, timeout_s=0.25)
                if telemetry_fn is not None:
                    try:
                        samples: Sequence[GPUDevice] = telemetry_fn()
                    except Exception as exc:
                        consecutive_failures += 1
                        if consecutive_failures == 1:
                            warnings.append(
                                "telemetry failure "
                                f"{consecutive_failures}/{max_telemetry_failures}: "
                                f"{type(exc).__name__}: {exc}"
                            )
                        if consecutive_failures >= max_telemetry_failures:
                            stop_reason = "telemetry_lost"
                            break
                        samples = ()
                    else:
                        consecutive_failures = 0
                else:
                    samples = ()
                _track_samples(samples, lease, gpu_by_uuid, now_mono, peak_state)
                trip = _trip_from_samples(
                    samples,
                    gpu_by_uuid,
                    lease,
                    workload,
                    reserve_hysteresis_mib=reserve_hysteresis_mib,
                )
                if trip is None:
                    trip = _slope_trip(
                        samples, gpu_by_uuid, lease, workload, slope_history, now_mono
                    )
                if trip is not None:
                    stop_reason = trip
                    break
                if lease.ttl_s > 0 and now - last_heartbeat >= max(lease.ttl_s / 2.0, 0.5):
                    if not manager.renew(lease.lease_id):
                        warnings.append(
                            "lease_lost: lease renewal failed (reaped, expired or fenced); "
                            "terminating supervised process group"
                        )
                        stop_reason = "lease_lost"
                        break
                    last_heartbeat = now
                time.sleep(max(poll_interval_s, 0.0))
            tree_clean = _terminate(proc, grace_s, scope=scope, pidfd=pidfd)
            rc = proc.wait()
            wait_status = {
                "returncode": rc,
                "kind": "exited" if rc >= 0 else "signaled",
                "signal": None if rc >= 0 else -rc,
            }
            # Terminated by the supervisor uses the SIGTERM convention (143).
            exit_code = (rc if rc >= 0 else 128 - rc) if stop_reason == "exited" else 143
            if not tree_clean:
                stop_reason = "process_tree_survived"
                exit_code = 1
    finally:
        if proc is not None and (
            proc.poll() is None
            or _pgid_alive(proc.pid)
            or (scope is not None and scope.active and scope.alive())
        ):
            tree_clean = _terminate(proc, grace_s, scope=scope, pidfd=pidfd) and tree_clean
        if tree_clean:
            released = manager.release(
                lease.lease_id,
                reason=stop_reason,
                healthy=(stop_reason == "exited" and exit_code == 0),
            )
        else:
            stop_reason = "process_tree_survived"
            released = False
        if tree_clean:
            _release_port()
        _finish_queue(
            "completed"
            if (tree_clean and stop_reason == "exited" and exit_code == 0)
            else "failed",
            stop_reason,
        )
        if scope is not None:
            cleanup_warnings.extend(scope.cleanup())
        if pidfd is not None:
            with contextlib.suppress(OSError):
                os.close(pidfd)
    warnings.extend(cleanup_warnings)

    if telemetry_recorder is not None:
        pp_tok_s: float | None = None
        tg_tok_s: float | None = None
        if metrics_fn is not None:
            try:
                pp_tok_s, tg_tok_s = metrics_fn()
            except Exception:  # metrics reporting must never fail a run
                pp_tok_s, tg_tok_s = None, None
        timestamp = datetime.now(UTC).isoformat(timespec="seconds")
        for uuid in lease.uuids:
            gpu = gpu_by_uuid.get(uuid)
            if gpu is None:
                continue
            record = RunTelemetryRecord(
                ts=timestamp,
                workload=workload.id,
                device_class=device_class(gpu.vendor, gpu.compute_cap),
                device_alias=device_alias(uuid),
                peak_vram_mib=peak_state.vram_used.get(uuid, 0),
                peak_temp_c=round(peak_state.temp.get(uuid, gpu.temp_c), 2),
                thermal_slope_c_per_s=round(peak_state.slope_c_per_s.get(uuid, 0.0), 4),
                pp_tok_s=pp_tok_s,
                tg_tok_s=tg_tok_s,
                vram_total_mib=gpu.vram_total_mib,
                temp_limit_c=gpu.temp_limit_c,
            )
            with contextlib.suppress(OSError):
                telemetry_recorder.append(record)

    return RunResult(
        exit_code=exit_code,
        lease_id=lease.lease_id,
        selected_uuids=lease.uuids,
        stop_reason=stop_reason,
        duration_s=round(float(mono_fn()) - started_mono, 3),
        released=released,
        warnings=tuple(warnings),
        process_tree_alive=not tree_clean,
        fencing_epoch=lease.fencing_epoch,
        containment=scope.describe() if scope is not None else {"backend": "none"},
        binary=binary_info,
        wait_status=wait_status,
        port=allocated_port,
        queue_entry_id=queue_entry_id,
    )
