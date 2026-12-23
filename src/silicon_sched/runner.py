"""Supervised process runner.

Wraps any local command under a lease: acquires the lease, exports
``CUDA_VISIBLE_DEVICES`` in receipt order, polls injectable telemetry, and
terminates the child (SIGTERM -> grace -> SIGKILL) on thermal trip or reserve
breach. The lease is always released in ``finally``.
"""

from __future__ import annotations

import contextlib
import os
import signal
import subprocess
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone

from .lease import LeaseManager
from .models import AdmissionDenied, GPUDevice, Lease, Topology, Workload
from .probe import ProbeError, probe_live
from .telemetry import RunTelemetryRecord, TelemetryRecorder, device_alias, device_class

TelemetryFn = Callable[[], Sequence[GPUDevice]]
MetricsFn = Callable[[], tuple[float | None, float | None]]


@dataclass(frozen=True, slots=True)
class RunResult:
    exit_code: int
    lease_id: str
    selected_uuids: tuple[str, ...]
    stop_reason: str
    duration_s: float
    released: bool
    denied: AdmissionDenied | None = None


def default_telemetry() -> Sequence[GPUDevice]:
    """Best-effort live GPU telemetry; returns an empty sequence on probe failure."""
    try:
        return probe_live().gpus
    except ProbeError:
        return ()


def _terminate(proc: subprocess.Popen[bytes], grace_s: float) -> None:
    if proc.poll() is not None:
        return
    try:
        proc.send_signal(signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        proc.wait(timeout=max(grace_s, 0.0))
    except subprocess.TimeoutExpired:
        with contextlib.suppress(ProcessLookupError):
            proc.kill()
        with contextlib.suppress(subprocess.TimeoutExpired):
            proc.wait(timeout=5.0)


def _sample_telemetry(telemetry_fn: TelemetryFn | None) -> Sequence[GPUDevice]:
    if telemetry_fn is None:
        return ()
    try:
        return telemetry_fn()
    except Exception:  # telemetry must never crash the supervised child
        return ()


def _trip_from_samples(
    samples: Sequence[GPUDevice],
    gpu_by_uuid: dict[str, GPUDevice],
    lease: Lease,
    workload: Workload,
) -> str | None:
    for sample in samples:
        if sample.uuid not in lease.uuid_allocations:
            continue
        gpu = gpu_by_uuid.get(sample.uuid)
        if gpu is None:
            continue
        if sample.temp_c >= min(gpu.temp_limit_c, workload.max_temp_c):
            return "thermal_trip"
        if sample.vram_free_mib < gpu.reserve_mib:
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
    telemetry_recorder: TelemetryRecorder | None = None,
    metrics_fn: MetricsFn | None = None,
) -> RunResult:
    """Run ``command`` under a lease with thermal/reserve supervision."""
    if not command:
        raise ValueError("run_supervised requires a non-empty command")
    acquired = manager.acquire(workload, topology, command=" ".join(command))
    if isinstance(acquired, AdmissionDenied):
        return RunResult(
            exit_code=2,
            lease_id="",
            selected_uuids=(),
            stop_reason="admission_denied",
            duration_s=0.0,
            released=False,
            denied=acquired,
        )

    lease = acquired
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = ",".join(lease.uuids)
    gpu_by_uuid = {gpu.uuid: gpu for gpu in topology.gpus}
    started = float(now_fn())
    proc: subprocess.Popen[bytes] | None = None
    exit_code = 1
    stop_reason = "exited"
    released = False
    peak_state = _PeakState(
        vram_used={uuid: 0 for uuid in lease.uuids},
        temp={
            uuid: (gpu_by_uuid[uuid].temp_c if uuid in gpu_by_uuid else 0.0) for uuid in lease.uuids
        },
        slope_c_per_s={uuid: 0.0 for uuid in lease.uuids},
        previous={},
    )

    try:
        try:
            proc = subprocess.Popen(list(command), env=env, shell=False)
        except OSError:
            stop_reason = "spawn_error"
            exit_code = 1

        if proc is not None:
            last_heartbeat = started
            while True:
                rc = proc.poll()
                if rc is not None:
                    break
                now = float(now_fn())
                if max_seconds is not None and now - started >= max_seconds:
                    stop_reason = "timeout"
                    _terminate(proc, grace_s)
                    break
                samples = _sample_telemetry(telemetry_fn)
                _track_samples(samples, lease, gpu_by_uuid, now, peak_state)
                trip = _trip_from_samples(samples, gpu_by_uuid, lease, workload)
                if trip is not None:
                    stop_reason = trip
                    _terminate(proc, grace_s)
                    break
                if lease.ttl_s > 0 and now - last_heartbeat >= max(lease.ttl_s / 2.0, 0.5):
                    manager.renew(lease.lease_id)
                    last_heartbeat = now
                time.sleep(max(poll_interval_s, 0.0))
            rc = proc.wait()
            # Terminated by the supervisor uses the SIGTERM convention (143).
            exit_code = (rc if rc >= 0 else 128 - rc) if stop_reason == "exited" else 143
    finally:
        if proc is not None and proc.poll() is None:
            _terminate(proc, grace_s)
        released = manager.release(
            lease.lease_id,
            reason=stop_reason,
            healthy=(stop_reason == "exited" and exit_code == 0),
        )

    if telemetry_recorder is not None:
        pp_tok_s: float | None = None
        tg_tok_s: float | None = None
        if metrics_fn is not None:
            try:
                pp_tok_s, tg_tok_s = metrics_fn()
            except Exception:  # metrics reporting must never fail a run
                pp_tok_s, tg_tok_s = None, None
        timestamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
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
        duration_s=round(float(now_fn()) - started, 3),
        released=released,
    )
