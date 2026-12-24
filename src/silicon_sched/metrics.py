"""Prometheus and OTLP/JSON metrics for the local control plane (v0.9).

``collect_metrics`` gathers a count-only, redacted snapshot: lease counts,
queue counts by state, reserved port count, policy hash and (optionally) the
effective containment backend. No workload ids, model paths, hostnames or GPU
identifiers are exported. ``render_prometheus`` produces text exposition
format for the loopback ``/metrics`` endpoint; ``build_otlp_metrics`` and
``export_otlp`` push the same snapshot as OTLP/HTTP JSON.
"""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping
from typing import Any
from urllib.parse import urlparse

from . import __version__
from .containment import detect_capabilities
from .lease import LeaseManager
from .policy import host_is_loopback
from .ports import PortError, PortManager
from .queue import QueueError, QueueManager

METRICS_CONTENT_TYPE = "text/plain; version=0.0.4; charset=utf-8"


class MetricsError(RuntimeError):
    """Metrics collection or OTLP export error."""


def collect_metrics(
    *,
    store_path: str,
    queue_db_path: str | None = None,
    port_store_path: str | None = None,
    policy_hash: str | None = None,
    containment_backend: str | None = None,
    include_containment: bool = False,
) -> dict[str, Any]:
    """Collect a redacted count-only metrics snapshot."""
    store = LeaseManager(store_path)
    status = store.status()
    doctor = store.doctor(fix=False)
    queue_path = queue_db_path or str(store.store_path.with_name("queue.db"))
    queue_counts: dict[str, int] = {}
    queue_queued = 0
    head = None
    if os.path.exists(queue_path):
        try:
            queue_status = QueueManager(queue_path).status(limit=1)
        except QueueError as exc:
            raise MetricsError(f"queue metrics unavailable: {exc}") from exc
        queue_counts = {str(k): int(v) for k, v in queue_status.get("counts", {}).items()}
        queue_queued = int(queue_status.get("queued", 0))
        head = queue_status.get("head")
    port_path = port_store_path or str(store.store_path.with_name("ports.json"))
    reserved_ports = 0
    if os.path.exists(port_path):
        try:
            reserved_ports = len(PortManager(port_path).status().get("ports", []))
        except PortError as exc:
            raise MetricsError(f"port metrics unavailable: {exc}") from exc
    backend = containment_backend
    if backend is None and include_containment:
        backend = detect_capabilities().effective
    return {
        "version": __version__,
        "leases": {
            "active": int(status.get("active_count", 0)),
            "stale": int(status.get("stale_count", 0)),
            "total": int(status.get("total", 0)),
            "cooldown_markers": int(doctor.get("cooldown_markers", 0)),
        },
        "queue": {
            "queued": queue_queued,
            "head": head,
            "counts": dict(sorted(queue_counts.items())),
        },
        "ports": {"reserved": reserved_ports},
        "policy_hash": policy_hash,
        "containment_backend": backend,
    }


def _escape_label(value: str) -> str:
    return value.replace("\\", "\\\\").replace("\n", "\\n").replace('"', '\\"')


def render_prometheus(snapshot: Mapping[str, Any]) -> str:
    """Render a snapshot in Prometheus text exposition format (0.0.4)."""
    lines: list[str] = []

    def metric(name: str, help_text: str, kind: str, samples: list[tuple[str, float]]) -> None:
        lines.append(f"# HELP {name} {help_text}")
        lines.append(f"# TYPE {name} {kind}")
        for labels, value in samples:
            suffix = f"{{{labels}}}" if labels else ""
            lines.append(f"{name}{suffix} {value}")

    version = str(snapshot.get("version", __version__))
    metric(
        "silicon_sched_info",
        "silicon-sched build info.",
        "gauge",
        [(f'version="{_escape_label(version)}"', 1.0)],
    )
    leases = snapshot.get("leases", {})
    for key, help_text in (
        ("active", "Active leases currently in the store."),
        ("stale", "Stale leases detected in the store."),
        ("total", "Total lease records stored."),
        ("cooldown_markers", "Stored failed-admission cooldown markers."),
    ):
        metric(
            f"silicon_sched_leases_{key}",
            help_text,
            "gauge",
            [("", float(leases.get(key, 0)))],
        )
    queue = snapshot.get("queue", {})
    counts = queue.get("counts", {}) if isinstance(queue, Mapping) else {}
    queue_samples = [
        (f'state="{_escape_label(str(state))}"', float(count)) for state, count in counts.items()
    ]
    metric(
        "silicon_sched_queue_entries",
        "Admission queue entries by state.",
        "gauge",
        queue_samples or [('state="queued"', 0.0)],
    )
    metric(
        "silicon_sched_ports_reserved",
        "Loopback TCP ports currently reserved by lease-scoped allocation.",
        "gauge",
        [("", float(snapshot.get("ports", {}).get("reserved", 0)))],
    )
    backend = snapshot.get("containment_backend")
    if backend:
        metric(
            "silicon_sched_containment_backend",
            "Effective containment backend (1 for the active backend).",
            "gauge",
            [(f'backend="{_escape_label(str(backend))}"', 1.0)],
        )
    policy_hash = snapshot.get("policy_hash")
    if policy_hash:
        metric(
            "silicon_sched_policy_info",
            "Active policy hash.",
            "gauge",
            [(f'hash="{_escape_label(str(policy_hash))}"', 1.0)],
        )
    return "\n".join(lines) + "\n"


def _otlp_attributes(attributes: Mapping[str, str] | None = None) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for key, value in sorted((attributes or {}).items()):
        items.append({"key": key, "value": {"stringValue": str(value)}})
    return items


def build_otlp_metrics(
    snapshot: Mapping[str, Any],
    *,
    service_name: str = "silicon-sched",
    time_unix_nano: int | None = None,
) -> dict[str, Any]:
    """Build an OTLP/HTTP JSON ExportMetricsServiceRequest for the snapshot."""
    now_ns = time_unix_nano if time_unix_nano is not None else time.time_ns()
    metrics: list[dict[str, Any]] = []

    def gauge(name: str, value: int, attributes: Mapping[str, str] | None = None) -> None:
        metrics.append(
            {
                "name": name,
                "unit": "1",
                "gauge": {
                    "dataPoints": [
                        {
                            "asInt": str(int(value)),
                            "timeUnixNano": str(now_ns),
                            "attributes": _otlp_attributes(attributes),
                        }
                    ]
                },
            }
        )

    leases = snapshot.get("leases", {})
    gauge("silicon_sched_leases_active", int(leases.get("active", 0)))
    gauge("silicon_sched_leases_stale", int(leases.get("stale", 0)))
    gauge("silicon_sched_leases_total", int(leases.get("total", 0)))
    gauge("silicon_sched_cooldown_markers", int(leases.get("cooldown_markers", 0)))
    queue = snapshot.get("queue", {})
    counts = queue.get("counts", {}) if isinstance(queue, Mapping) else {}
    if counts:
        for state, count in counts.items():
            gauge("silicon_sched_queue_entries", int(count), {"state": str(state)})
    else:
        gauge("silicon_sched_queue_entries", 0, {"state": "queued"})
    gauge("silicon_sched_ports_reserved", int(snapshot.get("ports", {}).get("reserved", 0)))
    if snapshot.get("containment_backend"):
        gauge(
            "silicon_sched_containment_backend",
            1,
            {"backend": str(snapshot["containment_backend"])},
        )
    if snapshot.get("policy_hash"):
        gauge("silicon_sched_policy_info", 1, {"hash": str(snapshot["policy_hash"])})
    return {
        "resourceMetrics": [
            {
                "resource": {
                    "attributes": _otlp_attributes(
                        {
                            "service.name": service_name,
                            "service.version": str(snapshot.get("version", __version__)),
                        }
                    )
                },
                "scopeMetrics": [
                    {
                        "scope": {"name": "silicon_sched", "version": __version__},
                        "metrics": metrics,
                    }
                ],
            }
        ]
    }


def export_otlp(
    snapshot: Mapping[str, Any],
    endpoint: str,
    *,
    timeout_s: float = 10.0,
    allow_non_loopback: bool = False,
    opener: Callable[..., Any] = urllib.request.urlopen,
    time_unix_nano: int | None = None,
) -> int:
    """POST the OTLP/JSON snapshot to an OTLP HTTP metrics endpoint."""
    parsed = urlparse(endpoint)
    if parsed.scheme not in ("http", "https"):
        raise MetricsError(f"OTLP endpoint must be http(s), got {endpoint!r}")
    if not parsed.hostname:
        raise MetricsError("OTLP endpoint is missing a host")
    if not host_is_loopback(parsed.hostname) and not allow_non_loopback:
        raise MetricsError(
            f"refusing non-loopback OTLP endpoint {endpoint!r} "
            "(pass --allow-non-loopback to export explicitly)"
        )
    payload = json.dumps(
        build_otlp_metrics(snapshot, time_unix_nano=time_unix_nano), sort_keys=True
    ).encode("utf-8")
    request = urllib.request.Request(
        endpoint,
        data=payload,
        headers={"Content-Type": "application/json", "Accept": "application/json"},
        method="POST",
    )
    try:
        with opener(request, timeout=timeout_s) as response:
            status = int(response.status)
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:200] if exc.fp else ""
        raise MetricsError(f"OTLP export failed: HTTP {exc.code}: {detail}") from exc
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise MetricsError(f"OTLP export failed: {exc}") from exc
    if not 200 <= status < 300:
        raise MetricsError(f"OTLP export failed: HTTP {status}")
    return status
