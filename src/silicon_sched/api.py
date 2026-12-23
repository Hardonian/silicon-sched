"""Loopback-only stdlib HTTP API.

Endpoints:

* ``GET /health``  -> service health
* ``GET /status``  -> topology summary + lease store snapshot
* ``POST /plan``   -> workload JSON in, ``PlacementReceipt`` JSON out

There is no code path from HTTP input to process execution: unknown workload
fields (including anything resembling a command) are rejected with ``400``.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import urlparse

from . import __version__
from .lease import LeaseError, LeaseManager
from .models import Topology, Workload
from .scheduler import DEFAULT_HORIZON_MIN, plan_placement

LOOPBACK_HOSTS = frozenset({"127.0.0.1", "::1", "localhost"})
MAX_BODY_BYTES = 1 << 20


@dataclass(frozen=True, slots=True)
class ApiContext:
    topology: Topology
    manager: LeaseManager
    horizon_min: float = DEFAULT_HORIZON_MIN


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

    def do_GET(self) -> None:
        path = urlparse(self.path).path.rstrip("/") or "/"
        if path == "/health":
            self._respond(200, {"ok": True, "service": "silicon-sched", "version": __version__})
            return
        if path == "/status":
            try:
                payload = self._status_payload()
            except LeaseError as exc:
                self._respond(500, {"ok": False, "error": str(exc)})
                return
            self._respond(200, payload)
            return
        self._respond(404, {"ok": False, "error": f"not found: {path}"})

    def do_POST(self) -> None:
        path = urlparse(self.path).path.rstrip("/") or "/"
        if path != "/plan":
            self._respond(404, {"ok": False, "error": f"not found: {path}"})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            self._respond(400, {"ok": False, "error": "invalid Content-Length"})
            return
        if length <= 0 or length > MAX_BODY_BYTES:
            self._respond(
                400, {"ok": False, "error": f"body must be 1..{MAX_BODY_BYTES} bytes of JSON"}
            )
            return
        raw = self.rfile.read(length)
        try:
            data = json.loads(raw.decode("utf-8"))
            if not isinstance(data, dict):
                raise ValueError("body must be a JSON object")
            workload = Workload.from_dict(data)
        except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
            self._respond(400, {"ok": False, "error": f"invalid workload: {exc}"})
            return
        try:
            active = self.ctx.manager.active_leases()
        except LeaseError as exc:
            self._respond(500, {"ok": False, "error": str(exc)})
            return
        receipt = plan_placement(
            self.ctx.topology, workload, active, horizon_min=self.ctx.horizon_min
        )
        self._respond(200, receipt.to_dict())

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
) -> ThreadingHTTPServer:
    """Create a loopback-only HTTP server; refuses non-loopback hosts by default."""
    if host not in LOOPBACK_HOSTS and not allow_non_loopback:
        raise ValueError(
            f"refusing to bind non-loopback host {host!r}; "
            "pass allow_non_loopback=True (--allow-non-loopback) to override explicitly"
        )
    ctx = ApiContext(topology=topology, manager=manager, horizon_min=horizon_min)
    handler_cls: type[BaseHTTPRequestHandler] = type(
        "SiliconSchedHandler", (_Handler,), {"ctx": ctx}
    )
    server = ThreadingHTTPServer((host, port), handler_cls)
    server.daemon_threads = True
    return server
