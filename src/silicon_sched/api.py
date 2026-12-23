"""Loopback-only stdlib HTTP server.

Legacy endpoints:

* ``GET /health``   -> service health
* ``GET /status``   -> topology summary + lease store snapshot
* ``POST /plan``    -> workload JSON in, ``PlacementReceipt`` JSON out

v0.3 read-only endpoints:

* ``GET /healthz``      -> service health (alias of ``/health``)
* ``GET /v1/topology``  -> full topology JSON
* ``GET /v1/leases``    -> lease store snapshot (read-only, no reaping)
* ``GET /v1/plan``      -> dry-run placement from ``?preset=`` or ``?workload=`` JSON
* ``POST /v1/plan``     -> dry-run placement from workload JSON body

Every plan endpoint returns the placement receipt plus an exit-equivalent
status (``exit_code``: 0 admitted, 2 rejected, 4 malformed input, 1 store
error) and never mutates the lease store or cooldown file. There is no code
path from HTTP input to process execution: unknown workload fields (including
anything resembling a command) are rejected with ``400``.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import parse_qs, urlparse

from . import __version__
from .lease import LeaseError, LeaseManager
from .models import PlacementReceipt, Topology, Workload
from .policy import Policy, evaluate_policy
from .profiles import get_preset
from .receipts import NO_POLICY_HASH, signing_key_from_env, verify_receipts
from .scheduler import DEFAULT_HORIZON_MIN, plan_placement

LOOPBACK_HOSTS = frozenset({"127.0.0.1", "::1", "localhost"})
MAX_BODY_BYTES = 1 << 20
EXIT_OK = 0
EXIT_STORE_ERROR = 1
EXIT_REJECTED = 2
EXIT_INPUT_ERROR = 4


class _InputError(ValueError):
    """Malformed HTTP input (maps to 400 / exit_code 4)."""


@dataclass(frozen=True, slots=True)
class ApiContext:
    topology: Topology
    manager: LeaseManager
    horizon_min: float = DEFAULT_HORIZON_MIN
    policy: Policy | None = None


class _Handler(BaseHTTPRequestHandler):
    ctx: ApiContext
    server_version = f"silicon-sched/{__version__}"
    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: Any) -> None:
        return  # keep stdout/stderr clean; the server is a local utility

    def _respond(self, status: int, payload: Mapping[str, Any]) -> None:
        body = json.dumps(payload, sort_keys=True).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _error(self, http_status: int, exit_code: int, message: str) -> None:
        self._respond(http_status, {"ok": False, "exit_code": exit_code, "error": message})

    def _health_payload(self) -> dict[str, Any]:
        return {"ok": True, "service": "silicon-sched", "version": __version__}

    def _status_payload(self) -> dict[str, Any]:
        topology = self.ctx.topology
        return {
            "ok": True,
            "service": "silicon-sched",
            "version": __version__,
            "topology": {
                "timestamp": topology.timestamp,
                "gpus": [
                    {
                        "uuid": gpu.uuid,
                        "name": gpu.name,
                        "compute_cap": gpu.compute_cap,
                        "vram_total_mib": gpu.vram_total_mib,
                        "vram_free_mib": gpu.vram_free_mib,
                        "reserve_mib": gpu.reserve_mib,
                        "temp_c": gpu.temp_c,
                        "temp_limit_c": gpu.temp_limit_c,
                        "display_attached": gpu.display_attached,
                    }
                    for gpu in topology.gpus
                ],
                "host": topology.host.to_dict(),
                "p2p_pairs": len(topology.p2p_matrix),
            },
            "leases": self.ctx.manager.status(),
        }

    def _plan_receipt(self, workload: Workload) -> PlacementReceipt:
        active = self.ctx.manager.active_leases()
        return plan_placement(self.ctx.topology, workload, active, horizon_min=self.ctx.horizon_min)

    def _plan_payload(self, workload: Workload) -> dict[str, Any]:
        receipt = self._plan_receipt(workload)
        payload = receipt.to_dict()
        if self.ctx.policy is not None:
            decision = evaluate_policy(self.ctx.policy, self.ctx.topology, workload, receipt)
            payload["policy_decision"] = decision.to_dict()
            payload["policy_hash"] = decision.policy_hash
            payload["placement_ok"] = receipt.ok
            payload["ok"] = receipt.ok and decision.allowed
            payload["exit_code"] = EXIT_OK if payload["ok"] else EXIT_REJECTED
        else:
            payload["ok"] = receipt.ok
            payload["exit_code"] = EXIT_OK if receipt.ok else EXIT_REJECTED
        return payload

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path.rstrip("/") or "/"
        if path in ("/health", "/healthz"):
            self._respond(200, self._health_payload())
            return
        if path == "/status":
            try:
                payload = self._status_payload()
            except LeaseError as exc:
                self._error(500, EXIT_STORE_ERROR, str(exc))
                return
            self._respond(200, payload)
            return
        if path == "/v1/topology":
            self._respond(
                200,
                {
                    "ok": True,
                    "service": "silicon-sched",
                    "version": __version__,
                    "topology": self.ctx.topology.to_dict(),
                },
            )
            return
        if path == "/v1/leases":
            try:
                status = self.ctx.manager.status()
            except LeaseError as exc:
                self._error(500, EXIT_STORE_ERROR, str(exc))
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
        if path == "/v1/plan":
            try:
                workload = self._workload_from_query(parse_qs(parsed.query))
            except _InputError as exc:
                self._error(400, EXIT_INPUT_ERROR, str(exc))
                return
            try:
                payload = self._plan_payload(workload)
            except LeaseError as exc:
                self._error(500, EXIT_STORE_ERROR, str(exc))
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
        if length <= 0 or length > MAX_BODY_BYTES:
            raise _InputError(f"body must be 1..{MAX_BODY_BYTES} bytes of JSON")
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
        if isinstance(body, dict):
            if "receipts" in body:
                raw_receipts = body["receipts"]
                if not isinstance(raw_receipts, list) or not raw_receipts:
                    raise _InputError("receipts must be a non-empty list of receipt objects")
                receipts = raw_receipts
            else:
                receipts = [body]
        elif isinstance(body, list) and body:
            receipts = body
        else:
            raise _InputError(
                'body must be a receipt object, a receipts list, or {"receipts": [...]}'
            )
        result = verify_receipts(receipts, key=signing_key_from_env())
        payload = result.to_dict()
        payload["valid"] = result.ok
        payload["exit_code"] = EXIT_OK if result.ok else EXIT_REJECTED
        return payload

    def do_POST(self) -> None:
        path = urlparse(self.path).path.rstrip("/") or "/"
        if path not in ("/plan", "/v1/plan", "/v1/verify-receipt"):
            self._error(404, EXIT_INPUT_ERROR, f"not found: {path}")
            return
        if path == "/v1/verify-receipt":
            try:
                body = self._read_json_body()
                payload = self._verify_receipt_payload(body)
            except _InputError as exc:
                self._error(400, EXIT_INPUT_ERROR, str(exc))
                return
            self._respond(200, payload)
            return
        try:
            workload = self._workload_from_body()
        except _InputError as exc:
            self._error(400, EXIT_INPUT_ERROR, str(exc))
            return
        try:
            payload = self._plan_payload(workload)
        except LeaseError as exc:
            self._error(500, EXIT_STORE_ERROR, str(exc))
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


def make_server(
    host: str,
    port: int,
    topology: Topology,
    manager: LeaseManager,
    *,
    allow_non_loopback: bool = False,
    horizon_min: float = DEFAULT_HORIZON_MIN,
    policy: Policy | None = None,
) -> ThreadingHTTPServer:
    """Create a loopback-only HTTP server; refuses non-loopback hosts by default."""
    if host not in LOOPBACK_HOSTS and not allow_non_loopback:
        raise ValueError(
            f"refusing to bind non-loopback host {host!r}; "
            "pass allow_non_loopback=True (--allow-non-loopback) to override explicitly"
        )
    ctx = ApiContext(topology=topology, manager=manager, horizon_min=horizon_min, policy=policy)
    handler_cls: type[BaseHTTPRequestHandler] = type(
        "SiliconSchedHandler", (_Handler,), {"ctx": ctx}
    )
    server = ThreadingHTTPServer((host, port), handler_cls)
    server.daemon_threads = True
    return server
