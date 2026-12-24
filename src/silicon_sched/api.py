"""Hardened loopback-only stdlib HTTP server (read-only planning API).

Endpoints:

* ``GET /health`` / ``GET /healthz`` -> service health (degraded if last probe failed)
* ``GET /status``        -> masked topology summary + masked lease store snapshot
* ``GET /v1/topology``   -> masked topology + probe metadata (aliases only)
* ``GET /v1/leases``     -> masked lease store snapshot (read-only, no reaping)
* ``GET /v1/plan``       -> dry-run placement from ``?preset=`` or ``?workload=`` JSON
* ``POST /plan`` / ``POST /v1/plan`` -> dry-run placement from workload JSON body
* ``GET /v1/policy``     -> policy hash + document
* ``GET /metrics``       -> Prometheus text metrics (counts only, redacted)
* ``POST /v1/verify-receipt`` -> structural/hash-chain verification (HMAC with
  bearer token; Ed25519 with a pinned ``public_key`` supplied in the request)

Hardening: 5 s socket timeout, bounded request body (default 64 KiB), required
``Content-Type: application/json`` on POST, a concurrency semaphore returning
429 when saturated, strict ``Host`` allowlist and cross-origin ``Origin``
rejection (DNS-rebinding protection), masked identifiers everywhere, and
single-line JSON request logs to stderr. No endpoint executes commands and
every plan endpoint is read-only.
"""

from __future__ import annotations

import contextlib
import hmac
import json
import os
import sys
import threading
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import parse_qs, urlparse

from . import __version__
from .canonical import sanitize_string, stable_alias
from .lease import LeaseError, LeaseManager
from .metrics import METRICS_CONTENT_TYPE, MetricsError, collect_metrics, render_prometheus
from .models import PlacementReceipt, Topology, Workload
from .policy import Policy, evaluate_policy
from .profiles import get_preset
from .receipts import (
    NO_POLICY_HASH,
    masked_topology_record,
    signing_key_from_env,
    verify_receipts,
)
from .scheduler import DEFAULT_HORIZON_MIN, plan_placement

LOOPBACK_HOSTS = frozenset({"127.0.0.1", "::1", "localhost"})
HOST_HEADER_ALLOWLIST = frozenset({"127.0.0.1", "localhost", "::1"})
MAX_BODY_BYTES = 64 * 1024
MAX_CONCURRENT_REQUESTS = 32
REQUEST_TIMEOUT_S = 5.0
TOPOLOGY_CACHE_TTL_S = 10.0
EXIT_OK = 0
EXIT_STORE_ERROR = 1
EXIT_REJECTED = 2
EXIT_BUSY = 3
EXIT_INPUT_ERROR = 4


class _InputError(ValueError):
    """Malformed HTTP input (maps to 400 / exit_code 4)."""


class _PayloadTooLargeError(_InputError):
    """Request body exceeds the configured limit (maps to 413)."""


class _AuthError(ValueError):
    """Missing/invalid bearer token (maps to 401)."""


def _utc_now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds").replace("+00:00", "Z")


def _hostname_from_header(value: str) -> str | None:
    """Extract a lowercase hostname from a Host header or Origin URL."""
    text = value.strip()
    if not text:
        return None
    if "://" in text:
        parsed = urlparse(text)
        return parsed.hostname.lower() if parsed.hostname else None
    if text.startswith("["):
        end = text.find("]")
        if end < 0:
            return None
        return text[1:end].lower()
    return text.rsplit(":", 1)[0].lower() if ":" in text else text.lower()


class _TopologyCache:
    """Short-TTL topology cache with last probe error preserved."""

    def __init__(
        self,
        topology: Topology,
        provider: Callable[[], Topology] | None,
        ttl_s: float,
    ) -> None:
        self._topology = topology
        self._provider = provider
        self._ttl_s = max(ttl_s, 0.0)
        self._fetched_mono = time.monotonic()
        self._probed_at_wall = time.time()
        self._probe_error: str | None = None
        self._lock = threading.Lock()

    def current(self) -> tuple[Topology, str | None, float]:
        with self._lock:
            if self._provider is not None and time.monotonic() - self._fetched_mono >= self._ttl_s:
                try:
                    self._topology = self._provider()
                    self._probe_error = None
                except Exception as exc:
                    self._probe_error = f"{type(exc).__name__}: {exc}"
                self._fetched_mono = time.monotonic()
                self._probed_at_wall = time.time()
            return self._topology, self._probe_error, self._probed_at_wall


@dataclass(slots=True)
class ApiContext:
    topology: Topology
    manager: LeaseManager
    horizon_min: float = DEFAULT_HORIZON_MIN
    policy: Policy | None = None
    topology_provider: Callable[[], Topology] | None = None
    topology_ttl_s: float = TOPOLOGY_CACHE_TTL_S
    max_body_bytes: int = MAX_BODY_BYTES
    api_token: str | None = None
    max_concurrent: int = MAX_CONCURRENT_REQUESTS
    allowed_hosts: frozenset[str] = HOST_HEADER_ALLOWLIST
    queue_db_path: str | None = None
    port_store_path: str | None = None
    containment_backend: str | None = None
    _cache: _TopologyCache = field(init=False)
    _semaphore: threading.BoundedSemaphore = field(init=False)

    def __post_init__(self) -> None:
        self._cache = _TopologyCache(self.topology, self.topology_provider, self.topology_ttl_s)
        self._semaphore = threading.BoundedSemaphore(max(self.max_concurrent, 1))


class _Handler(BaseHTTPRequestHandler):
    ctx: ApiContext
    server_version = f"silicon-sched/{__version__}"
    protocol_version = "HTTP/1.1"
    timeout = REQUEST_TIMEOUT_S

    def handle_one_request(self) -> None:
        self._started_mono = time.monotonic()
        super().handle_one_request()

    def log_message(self, format: str, *args: Any) -> None:
        return  # structured JSON request logs are emitted from log_request

    def log_request(self, code: int | str = "-", size: int | str = "-") -> None:
        entry = {
            "ts": _utc_now(),
            "level": "info",
            "component": "silicon_sched.api",
            "event": "request",
            "method": getattr(self, "command", None),
            "path": urlparse(getattr(self, "path", "")).path or "/",
            "status": int(code) if isinstance(code, int) or str(code).isdigit() else code,
            "duration_ms": round(
                (time.monotonic() - getattr(self, "_started_mono", 0.0)) * 1000, 1
            ),
        }
        with contextlib.suppress(OSError):
            sys.stderr.write(json.dumps(entry, sort_keys=True) + "\n")

    # --------------------------------------------------------------- framing

    def _respond(self, status: int, payload: Mapping[str, Any]) -> None:
        body = json.dumps(payload, sort_keys=True).encode("utf-8")
        try:
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            return

    def _respond_text(self, status: int, body_text: str, content_type: str) -> None:
        body = body_text.encode("utf-8")
        try:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            return

    def _error(self, http_status: int, exit_code: int, message: str) -> None:
        self._respond(
            http_status,
            {"ok": False, "exit_code": exit_code, "error": sanitize_string(message)},
        )

    def _headers_allowed(self) -> bool:
        host_value = self.headers.get("Host")
        if host_value is None:
            return False
        hostname = _hostname_from_header(host_value)
        if hostname is None or hostname not in self.ctx.allowed_hosts:
            return False
        origin = self.headers.get("Origin")
        if origin is None:
            return True
        if origin.strip().lower() == "null":
            return False
        parsed = urlparse(origin)
        if parsed.scheme not in ("http", "https") or not parsed.hostname:
            return False
        return parsed.hostname.lower() in self.ctx.allowed_hosts

    def _permit_request(self) -> bool:
        if not self._headers_allowed():
            self._error(403, EXIT_INPUT_ERROR, "forbidden Host/Origin header")
            return False
        if not self.ctx._semaphore.acquire(blocking=False):
            self._error(429, EXIT_BUSY, "too many concurrent requests")
            return False
        return True

    def _release_request(self) -> None:
        self.ctx._semaphore.release()

    def _current_topology(self) -> tuple[Topology, str | None, float]:
        return self.ctx._cache.current()

    # --------------------------------------------------------------- payloads

    def _health_payload(self) -> dict[str, Any]:
        _topology, probe_error, probed_at = self._current_topology()
        return {
            "ok": probe_error is None,
            "degraded": probe_error is not None,
            "probe_error": sanitize_string(probe_error) if probe_error else None,
            "probed_at": datetime.fromtimestamp(probed_at, UTC)
            .isoformat(timespec="seconds")
            .replace("+00:00", "Z"),
            "service": "silicon-sched",
            "version": __version__,
        }

    def _masked_leases(self, topology: Topology) -> dict[str, Any]:
        status = self.ctx.manager.status()
        aliases = {gpu.uuid: stable_alias(gpu.uuid) for gpu in topology.gpus}
        redacted_leases: list[dict[str, Any]] = []
        for entry in status.get("leases", []):
            if not isinstance(entry, dict):
                continue
            clean = dict(entry)
            allocations = clean.get("uuid_allocations")
            if isinstance(allocations, Mapping):
                clean["uuid_allocations"] = {
                    aliases.get(str(key), stable_alias(str(key))): value
                    for key, value in allocations.items()
                }
            clean.pop("command_preview", None)
            containment = clean.get("containment")
            if isinstance(containment, Mapping):
                clean["containment"] = {
                    key: value for key, value in containment.items() if key != "root"
                }
            redacted_leases.append(clean)
        redacted = dict(status)
        # Never expose filesystem paths (store/cooldown locations) over HTTP.
        redacted.pop("store", None)
        redacted.pop("cooldown_file", None)
        redacted["leases"] = redacted_leases
        epochs = redacted.get("fencing_epochs")
        if isinstance(epochs, Mapping):
            redacted["fencing_epochs"] = {
                aliases.get(str(key), stable_alias(str(key))): value
                for key, value in epochs.items()
            }
        return redacted

    def _masked_topology(self, topology: Topology) -> dict[str, Any]:
        return masked_topology_record(topology)

    def _status_payload(self) -> dict[str, Any]:
        topology, probe_error, _probed_at = self._current_topology()
        masked = masked_topology_record(topology)
        return {
            "ok": probe_error is None,
            "degraded": probe_error is not None,
            "service": "silicon-sched",
            "version": __version__,
            "topology": {
                "timestamp": topology.timestamp,
                "gpus": masked["gpus"],
                "host": masked["host"],
                "p2p_pairs": len(topology.p2p_matrix),
            },
            "leases": self._masked_leases(topology),
        }

    def _mask_placement(self, topology: Topology, payload: dict[str, Any]) -> dict[str, Any]:
        aliases = {gpu.uuid: stable_alias(gpu.uuid) for gpu in topology.gpus}
        selected = payload.get("selected_uuids")
        if isinstance(selected, list):
            payload["selected_uuids"] = [
                aliases.get(str(uuid_value), stable_alias(str(uuid_value)))
                for uuid_value in selected
            ]
        cuda_visible = payload.get("cuda_visible_devices")
        if isinstance(cuda_visible, str) and cuda_visible:
            payload["cuda_visible_devices"] = ",".join(
                aliases.get(part, stable_alias(part)) for part in cuda_visible.split(",")
            )
        for key in ("score_breakdown", "rejected_candidates"):
            entries = payload.get(key)
            if isinstance(entries, list):
                for entry in entries:
                    if isinstance(entry, dict) and isinstance(entry.get("uuid"), str):
                        raw_uuid = entry["uuid"]
                        entry["uuid"] = aliases.get(raw_uuid, stable_alias(raw_uuid))
        return payload

    def _plan_receipt(self, workload: Workload, topology: Topology) -> PlacementReceipt:
        active = self.ctx.manager.active_leases()
        cooldowns = self.ctx.manager.active_cooldown_uuids()
        return plan_placement(
            topology,
            workload,
            active,
            horizon_min=self.ctx.horizon_min,
            cooldown_uuids=cooldowns,
        )

    def _plan_payload(self, workload: Workload) -> dict[str, Any]:
        topology, _probe_error, _probed_at = self._current_topology()
        receipt = self._plan_receipt(workload, topology)
        payload = self._mask_placement(topology, receipt.to_dict())
        if self.ctx.policy is not None:
            decision = evaluate_policy(self.ctx.policy, topology, workload, receipt)
            payload["policy_decision"] = decision.to_dict()
            payload["policy_hash"] = decision.policy_hash
            payload["placement_ok"] = receipt.ok
            payload["ok"] = receipt.ok and decision.allowed
            payload["exit_code"] = EXIT_OK if payload["ok"] else EXIT_REJECTED
        else:
            payload["ok"] = receipt.ok
            payload["exit_code"] = EXIT_OK if receipt.ok else EXIT_REJECTED
        return payload

    # ------------------------------------------------------------------ GET

    def do_GET(self) -> None:
        if not self._permit_request():
            return
        try:
            self._handle_get()
        finally:
            self._release_request()

    def _handle_get(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path.rstrip("/") or "/"
        if path in ("/health", "/healthz"):
            self._respond(200, self._health_payload())
            return
        if path == "/status":
            try:
                payload = self._status_payload()
            except LeaseError:
                self._error(500, EXIT_STORE_ERROR, "lease store error")
                return
            self._respond(200, payload)
            return
        if path == "/v1/topology":
            topology, probe_error, probed_at = self._current_topology()
            self._respond(
                200,
                {
                    "ok": probe_error is None,
                    "degraded": probe_error is not None,
                    "service": "silicon-sched",
                    "version": __version__,
                    "probed_at": datetime.fromtimestamp(probed_at, UTC)
                    .isoformat(timespec="seconds")
                    .replace("+00:00", "Z"),
                    "topology": self._masked_topology(topology),
                },
            )
            return
        if path == "/v1/leases":
            try:
                topology, _probe_error, _probed_at = self._current_topology()
                status = self._masked_leases(topology)
            except LeaseError:
                self._error(500, EXIT_STORE_ERROR, "lease store error")
                return
            self._respond(200, {"ok": True, **status})
            return
        if path == "/v1/policy":
            policy = self.ctx.policy
            if policy is None:
                self._respond(200, {"ok": True, "policy_hash": NO_POLICY_HASH, "policy": None})
            else:
                self._respond(
                    200,
                    {
                        "ok": True,
                        "policy_hash": policy.policy_hash(),
                        "policy": policy.to_document(),
                    },
                )
            return
        if path == "/metrics":
            try:
                snapshot = collect_metrics(
                    store_path=os.fspath(self.ctx.manager.store_path),
                    queue_db_path=self.ctx.queue_db_path,
                    port_store_path=self.ctx.port_store_path,
                    policy_hash=(
                        self.ctx.policy.policy_hash() if self.ctx.policy is not None else None
                    ),
                    containment_backend=self.ctx.containment_backend,
                )
            except (LeaseError, MetricsError):
                self._error(500, EXIT_STORE_ERROR, "metrics unavailable")
                return
            self._respond_text(200, render_prometheus(snapshot), METRICS_CONTENT_TYPE)
            return
        if path == "/v1/plan":
            try:
                workload = self._workload_from_query(parse_qs(parsed.query))
            except _InputError as exc:
                self._error(400, EXIT_INPUT_ERROR, str(exc))
                return
            try:
                payload = self._plan_payload(workload)
            except LeaseError:
                self._error(500, EXIT_STORE_ERROR, "lease store error")
                return
            self._respond(200, payload)
            return
        self._error(404, EXIT_INPUT_ERROR, f"not found: {path}")

    def _workload_from_query(self, query: Mapping[str, list[str]]) -> Workload:
        unknown = sorted(set(query) - {"preset", "workload"})
        if unknown:
            raise _InputError(f"unknown query parameter(s): {', '.join(unknown)}")
        presets = query.get("preset", [])
        workloads = query.get("workload", [])
        if len(presets) > 1 or len(workloads) > 1:
            raise _InputError("provide each query parameter at most once")
        if bool(presets) == bool(workloads):
            raise _InputError("specify exactly one of ?preset=<name> or ?workload=<json>")
        if presets:
            try:
                return get_preset(presets[0])
            except ValueError as exc:
                raise _InputError(str(exc)) from exc
        try:
            data = json.loads(workloads[0])
        except json.JSONDecodeError as exc:
            raise _InputError(f"invalid workload: invalid JSON: {exc}") from exc
        if not isinstance(data, dict):
            raise _InputError("invalid workload: body must be a JSON object")
        try:
            return Workload.from_dict(data)
        except ValueError as exc:
            raise _InputError(f"invalid workload: {exc}") from exc

    def _read_json_body(self) -> Any:
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError as exc:
            raise _InputError("invalid Content-Length") from exc
        if length <= 0:
            raise _InputError("body must be a non-empty JSON document")
        if length > self.ctx.max_body_bytes:
            raise _PayloadTooLargeError(f"body exceeds {self.ctx.max_body_bytes} byte limit")
        raw = self.rfile.read(length)
        try:
            return json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise _InputError(f"invalid JSON: {exc}") from exc

    def _workload_from_body(self) -> Workload:
        data = self._read_json_body()
        if not isinstance(data, dict):
            raise _InputError("invalid workload: body must be a JSON object")
        try:
            return Workload.from_dict(data)
        except ValueError as exc:
            raise _InputError(f"invalid workload: {exc}") from exc

    def _verify_receipt_payload(self, body: Any) -> dict[str, Any]:
        public_key: str | None = None
        if isinstance(body, dict):
            if "receipts" in body:
                unknown = sorted(set(body) - {"receipts", "public_key"})
                if unknown:
                    raise _InputError(f"unknown field(s) in verify request: {', '.join(unknown)}")
                raw_receipts = body["receipts"]
                if not isinstance(raw_receipts, list) or not raw_receipts:
                    raise _InputError("receipts must be a non-empty list of receipt objects")
                receipts = raw_receipts
                if "public_key" in body:
                    candidate = body["public_key"]
                    if not isinstance(candidate, str):
                        raise _InputError("public_key must be a 64-character hex string")
                    public_key = candidate
            else:
                receipts = [body]
        elif isinstance(body, list) and body:
            receipts = body
        else:
            raise _InputError(
                'body must be a receipt object, a receipts list, or {"receipts": [...]}'
            )
        if self.ctx.api_token is not None:
            authorization = self.headers.get("Authorization", "")
            expected = f"Bearer {self.ctx.api_token}"
            if not hmac.compare_digest(authorization, expected):
                raise _AuthError("missing or invalid bearer token")
            result = verify_receipts(receipts, key=signing_key_from_env(), public_key=public_key)
        elif public_key is not None:
            # Public-key verification uses no host secret; the caller pins the
            # Ed25519 public key, so no HMAC verification oracle is exposed.
            result = verify_receipts(receipts, key=None, public_key=public_key)
        else:
            # No bearer token configured: structural/hash-chain verification only.
            # Signatures are ignored rather than checked against the host key, so
            # an unauthenticated caller never gets an HMAC verification oracle.
            stripped: list[Mapping[str, Any]] = []
            for item in receipts:
                if isinstance(item, Mapping):
                    stripped.append(
                        {
                            key_name: value
                            for key_name, value in item.items()
                            if key_name != "signature"
                        }
                    )
                else:
                    stripped.append(item)
            result = verify_receipts(stripped, key=None)
        payload = result.to_dict()
        payload["valid"] = result.ok
        payload["exit_code"] = EXIT_OK if result.ok else EXIT_REJECTED
        return payload

    # ----------------------------------------------------------------- POST

    def do_POST(self) -> None:
        if not self._permit_request():
            return
        try:
            self._handle_post()
        finally:
            self._release_request()

    def _handle_post(self) -> None:
        path = urlparse(self.path).path.rstrip("/") or "/"
        if path not in ("/plan", "/v1/plan", "/v1/verify-receipt"):
            self._error(404, EXIT_INPUT_ERROR, f"not found: {path}")
            return
        content_type = self.headers.get("Content-Type", "").split(";", 1)[0].strip().lower()
        if content_type != "application/json":
            self._error(415, EXIT_INPUT_ERROR, "Content-Type must be application/json")
            return
        if path == "/v1/verify-receipt":
            try:
                body = self._read_json_body()
                payload = self._verify_receipt_payload(body)
            except _PayloadTooLargeError as exc:
                self._error(413, EXIT_INPUT_ERROR, str(exc))
                return
            except _AuthError as exc:
                self._error(401, EXIT_INPUT_ERROR, str(exc))
                return
            except _InputError as exc:
                self._error(400, EXIT_INPUT_ERROR, str(exc))
                return
            self._respond(200, payload)
            return
        try:
            workload = self._workload_from_body()
        except _PayloadTooLargeError as exc:
            self._error(413, EXIT_INPUT_ERROR, str(exc))
            return
        except _InputError as exc:
            self._error(400, EXIT_INPUT_ERROR, str(exc))
            return
        try:
            payload = self._plan_payload(workload)
        except LeaseError:
            self._error(500, EXIT_STORE_ERROR, "lease store error")
            return
        if path == "/plan":
            payload.pop("exit_code", None)
        self._respond(200, payload)

    def _method_not_allowed(self) -> None:
        self._respond(405, {"ok": False, "error": "method not allowed"})

    def do_PUT(self) -> None:
        self._method_not_allowed()

    def do_DELETE(self) -> None:
        self._method_not_allowed()

    def do_PATCH(self) -> None:
        self._method_not_allowed()


class _HardenedThreadingHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True
    request_queue_size = 64


def make_server(
    host: str,
    port: int,
    topology: Topology,
    manager: LeaseManager,
    *,
    allow_non_loopback: bool = False,
    horizon_min: float = DEFAULT_HORIZON_MIN,
    policy: Policy | None = None,
    topology_provider: Callable[[], Topology] | None = None,
    topology_ttl_s: float = TOPOLOGY_CACHE_TTL_S,
    api_token: str | None = None,
    max_body_bytes: int = MAX_BODY_BYTES,
    max_concurrent: int = MAX_CONCURRENT_REQUESTS,
    queue_db_path: str | None = None,
    port_store_path: str | None = None,
    containment_backend: str | None = None,
) -> ThreadingHTTPServer:
    """Create a hardened loopback-only HTTP server."""
    if host not in LOOPBACK_HOSTS and not allow_non_loopback:
        raise ValueError(
            f"refusing to bind non-loopback host {host!r}; "
            "pass allow_non_loopback=True (--allow-non-loopback) to override explicitly"
        )
    allowed_hosts = set(HOST_HEADER_ALLOWLIST)
    if host not in LOOPBACK_HOSTS:
        allowed_hosts.add(host.lower())
    ctx = ApiContext(
        topology=topology,
        manager=manager,
        horizon_min=horizon_min,
        policy=policy,
        topology_provider=topology_provider,
        topology_ttl_s=topology_ttl_s,
        max_body_bytes=max_body_bytes,
        api_token=api_token,
        max_concurrent=max_concurrent,
        allowed_hosts=frozenset(allowed_hosts),
        queue_db_path=queue_db_path,
        port_store_path=port_store_path,
        containment_backend=containment_backend,
    )
    handler_cls: type[BaseHTTPRequestHandler] = type(
        "SiliconSchedHandler", (_Handler,), {"ctx": ctx}
    )
    return _HardenedThreadingHTTPServer((host, port), handler_cls)
