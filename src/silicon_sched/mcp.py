"""Read-only stdio MCP server for silicon-sched (v0.9).

Implements the Model Context Protocol over newline-delimited JSON-RPC 2.0 on
stdin/stdout: ``initialize``, ``notifications/initialized``, ``ping``,
``tools/list`` and ``tools/call``. Tools are read-only planning/status/verify
operations (no command execution, no lease mutation, no file arguments):
``plan``, ``emit_cmd``, ``lease_status``, ``queue_status``, ``doctor``,
``verify_receipt`` and ``metrics``. Diagnostics never go to stdout; stdout
carries protocol messages only.
"""

from __future__ import annotations

import json
import os
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, TextIO

from . import __version__
from .canonical import sanitize_data
from .codegen import CommandPlan, generate_command
from .lease import LeaseManager
from .metrics import collect_metrics
from .models import PlacementReceipt, Topology, Workload
from .policy import Policy, PolicyError, evaluate_policy, load_policy
from .probe import ProbeError, probe_live
from .profiles import PRESET_NAMES, get_preset
from .queue import QueueError, QueueManager
from .receipts import signing_key_from_env, verify_receipts
from .scheduler import DEFAULT_HORIZON_MIN, plan_placement

MCP_PROTOCOL_VERSIONS = ("2025-06-18", "2025-03-26", "2024-11-05")
DEFAULT_PROTOCOL_VERSION = "2025-06-18"
SERVER_NAME = "silicon-sched"

JSONRPC_PARSE_ERROR = -32700
JSONRPC_INVALID_REQUEST = -32600
JSONRPC_METHOD_NOT_FOUND = -32601
JSONRPC_INVALID_PARAMS = -32602
JSONRPC_INTERNAL_ERROR = -32603


class McpToolError(ValueError):
    """Tool input or execution error (reported as a tool result with isError)."""


@dataclass(frozen=True, slots=True)
class McpServerConfig:
    store_path: str = os.path.expanduser("~/.local/state/silicon-sched/leases.json")
    queue_db_path: str | None = None
    policy_path: str | None = None
    horizon_min: float = DEFAULT_HORIZON_MIN

    def resolved_queue_db(self) -> str:
        if self.queue_db_path:
            return self.queue_db_path
        return os.path.join(os.path.dirname(self.store_path), "queue.db")


def _tool(
    name: str, description: str, properties: dict[str, Any], required: list[str]
) -> dict[str, Any]:
    return {
        "name": name,
        "description": description,
        "inputSchema": {
            "type": "object",
            "properties": properties,
            "required": required,
            "additionalProperties": False,
        },
    }


_WORKLOAD_INPUT = {
    "preset": {
        "type": "string",
        "enum": list(PRESET_NAMES),
        "description": "Built-in workload preset name.",
    },
    "workload": {
        "type": "object",
        "description": "Workload JSON object (same schema as workload files).",
    },
    "topology": {
        "type": "object",
        "description": "Optional topology JSON object; omit to probe the live host (read-only).",
    },
}

TOOL_DEFINITIONS: tuple[dict[str, Any], ...] = (
    _tool(
        "plan",
        "Dry-run placement: deterministic GPU selection, VRAM budget, policy decision. Read-only.",
        dict(_WORKLOAD_INPUT),
        [],
    ),
    _tool(
        "emit_cmd",
        "Generate an engine command for a placement (llama, sdcli or single-GPU vllm). Never executes it.",
        {
            **_WORKLOAD_INPUT,
            "engine": {"type": "string", "enum": ["llama", "sdcli", "vllm"]},
            "binary": {"type": "string", "enum": ["llama-server", "llama-cli"]},
            "model": {"type": "string"},
            "host": {"type": "string"},
            "port": {"type": "integer"},
            "allow_mixed_vendor": {"type": "boolean"},
        },
        [],
    ),
    _tool(
        "lease_status",
        "Read-only lease store summary (counts and lease ids/states; no reaping).",
        {},
        [],
    ),
    _tool(
        "queue_status",
        "Admission queue summary: head, queued count and entries by state.",
        {"limit": {"type": "integer"}},
        [],
    ),
    _tool(
        "doctor",
        "Non-destructive lease store health check (read-only, never fixes).",
        {},
        [],
    ),
    _tool(
        "verify_receipt",
        "Verify receipt hash/chain/seq and signatures (pinned Ed25519 public key or HMAC key env).",
        {
            "receipt": {
                "oneOf": [{"type": "object"}, {"type": "array", "items": {"type": "object"}}],
                "description": "Receipt object or list of receipts.",
            },
            "require_signature": {"type": "boolean"},
            "public_key": {"type": "string", "description": "Pinned Ed25519 public key (64 hex)."},
        },
        ["receipt"],
    ),
    _tool(
        "metrics",
        "Redacted count-only metrics snapshot (leases, queue, ports, policy/containment info).",
        {"include_containment": {"type": "boolean"}},
        [],
    ),
)


def _command_dict(command: CommandPlan) -> dict[str, Any]:
    return {
        "ok": command.ok,
        "mode": command.mode,
        "engine": command.engine,
        "profile": command.profile,
        "mtp_enabled": command.mtp_enabled,
        "argv": list(command.argv),
        "shell_line": command.shell_line,
        "warnings": list(command.warnings),
        "refusal_reasons": list(command.refusal_reasons),
        "environment": dict(command.environment),
    }


class McpServer:
    """In-process MCP request handler (stdio transport calls ``handle_line``)."""

    def __init__(self, config: McpServerConfig | None = None) -> None:
        self.config = config or McpServerConfig()
        self._policy: Policy | None = None
        if self.config.policy_path:
            try:
                self._policy = load_policy(self.config.policy_path)
            except PolicyError as exc:
                raise McpToolError(f"cannot load policy: {exc}") from exc

    # --------------------------------------------------------------- helpers

    def _workload(self, args: Mapping[str, Any]) -> Workload:
        has_preset = "preset" in args
        has_workload = "workload" in args
        if has_preset == has_workload:
            raise McpToolError("provide exactly one of 'preset' or 'workload'")
        if has_preset:
            name = args["preset"]
            if not isinstance(name, str):
                raise McpToolError("'preset' must be a string")
            try:
                return get_preset(name)
            except KeyError as exc:
                raise McpToolError(
                    f"unknown preset {name!r}; available: {', '.join(PRESET_NAMES)}"
                ) from exc
        payload = args["workload"]
        if not isinstance(payload, Mapping):
            raise McpToolError("'workload' must be an object")
        try:
            return Workload.from_dict(dict(payload))
        except (ValueError, KeyError, TypeError) as exc:
            raise McpToolError(f"invalid workload: {exc}") from exc

    def _topology(self, args: Mapping[str, Any]) -> Topology:
        if "topology" in args:
            payload = args["topology"]
            if not isinstance(payload, Mapping):
                raise McpToolError("'topology' must be an object")
            try:
                return Topology.from_dict(dict(payload))
            except (ValueError, KeyError, TypeError) as exc:
                raise McpToolError(f"invalid topology: {exc}") from exc
        try:
            return probe_live()
        except ProbeError as exc:
            raise McpToolError(f"live topology probe failed: {exc}") from exc

    def _plan(
        self, args: Mapping[str, Any]
    ) -> tuple[Topology, Workload, PlacementReceipt, dict[str, Any]]:
        topology = self._topology(args)
        workload = self._workload(args)
        manager = LeaseManager(self.config.store_path)
        receipt = plan_placement(
            topology,
            workload,
            manager.active_leases(),
            horizon_min=self.config.horizon_min,
            cooldown_uuids=manager.active_cooldown_uuids(),
        )
        payload: dict[str, Any] = {"ok": receipt.ok, "placement": receipt.to_dict()}
        if self._policy is not None:
            decision = evaluate_policy(self._policy, topology, workload, receipt)
            payload["policy_decision"] = decision.to_dict()
            payload["policy_hash"] = decision.policy_hash
            payload["ok"] = receipt.ok and decision.allowed
        return topology, workload, receipt, payload

    # ------------------------------------------------------------- tools

    def _tool_plan(self, args: Mapping[str, Any]) -> dict[str, Any]:
        _topology, _workload, _receipt, payload = self._plan(args)
        return payload

    def _tool_emit_cmd(self, args: Mapping[str, Any]) -> dict[str, Any]:
        topology, workload, receipt, payload = self._plan(args)
        unknown = sorted(
            set(args)
            - {
                "preset",
                "workload",
                "topology",
                "engine",
                "binary",
                "model",
                "host",
                "port",
                "allow_mixed_vendor",
            }
        )
        if unknown:
            raise McpToolError(f"unknown argument(s): {', '.join(unknown)}")
        engine = str(args.get("engine", "llama"))
        if engine not in ("llama", "sdcli", "vllm"):
            raise McpToolError("engine must be one of llama, sdcli, vllm")
        port = args.get("port", 8080)
        if isinstance(port, bool) or not isinstance(port, int):
            raise McpToolError("port must be an integer")
        host = args.get("host", "127.0.0.1")
        if not isinstance(host, str):
            raise McpToolError("host must be a string")
        model = args.get("model")
        if model is not None and not isinstance(model, str):
            raise McpToolError("model must be a string")
        payload["command"] = _command_dict(
            generate_command(
                receipt,
                workload,
                topology,
                engine=engine,
                binary=str(args.get("binary", "llama-server")),
                model_path=model,
                host=host,
                port=port,
                allow_mixed_vendor=bool(args.get("allow_mixed_vendor", False)),
            )
        )
        return payload

    def _tool_lease_status(self, _args: Mapping[str, Any]) -> dict[str, Any]:
        status = LeaseManager(self.config.store_path).status()
        return {
            "active_count": status["active_count"],
            "stale_count": status["stale_count"],
            "total": status["total"],
            "leases": [
                {
                    "lease_id": lease.get("lease_id"),
                    "state": lease.get("state"),
                    "workload_id": lease.get("workload_id"),
                    "priority": lease.get("priority"),
                }
                for lease in status.get("leases", [])
            ],
        }

    def _tool_queue_status(self, args: Mapping[str, Any]) -> dict[str, Any]:
        limit = args.get("limit", 50)
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
            raise McpToolError("limit must be a positive integer")
        queue_path = self.config.resolved_queue_db()
        if not os.path.exists(queue_path):
            return {"ok": True, "head": None, "queued": 0, "counts": {}, "entries": []}
        try:
            return QueueManager(queue_path).status(limit=min(limit, 200))
        except QueueError as exc:
            raise McpToolError(f"queue status failed: {exc}") from exc

    def _tool_doctor(self, _args: Mapping[str, Any]) -> dict[str, Any]:
        report = LeaseManager(self.config.store_path).doctor(fix=False)
        safe = {
            key: report.get(key)
            for key in (
                "ok",
                "active_leases",
                "stale_leases",
                "cooldown_markers",
                "lock_held",
                "issues",
                "fixed",
            )
        }
        sanitized = sanitize_data(safe)
        return dict(sanitized) if isinstance(sanitized, Mapping) else {}

    def _tool_verify_receipt(self, args: Mapping[str, Any]) -> dict[str, Any]:
        receipt = args.get("receipt")
        public_key = args.get("public_key")
        if public_key is not None and not isinstance(public_key, str):
            raise McpToolError("public_key must be a string")
        require_signature = bool(args.get("require_signature", False))
        if isinstance(receipt, Mapping):
            items: Sequence[Mapping[str, Any]] = [receipt]
            require_first_prev_none = False
        elif isinstance(receipt, list) and all(isinstance(item, Mapping) for item in receipt):
            items = list(receipt)
            require_first_prev_none = True
        else:
            raise McpToolError("'receipt' must be an object or a list of objects")
        result = verify_receipts(
            items,
            key=signing_key_from_env(),
            public_key=public_key,
            require_first_prev_none=require_first_prev_none,
            require_signature=require_signature,
        )
        return result.to_dict()

    def _tool_metrics(self, args: Mapping[str, Any]) -> dict[str, Any]:
        return collect_metrics(
            store_path=self.config.store_path,
            queue_db_path=self.config.resolved_queue_db(),
            policy_hash=self._policy.policy_hash() if self._policy is not None else None,
            include_containment=bool(args.get("include_containment", False)),
        )

    def _call_tool(self, name: str, arguments: Mapping[str, Any]) -> dict[str, Any]:
        handlers = {
            "plan": self._tool_plan,
            "emit_cmd": self._tool_emit_cmd,
            "lease_status": self._tool_lease_status,
            "queue_status": self._tool_queue_status,
            "doctor": self._tool_doctor,
            "verify_receipt": self._tool_verify_receipt,
            "metrics": self._tool_metrics,
        }
        handler = handlers.get(name)
        if handler is None:
            raise KeyError(name)
        return handler(arguments)

    # ------------------------------------------------------------ protocol

    @staticmethod
    def _error(request_id: Any, code: int, message: str) -> dict[str, Any]:
        return {"jsonrpc": "2.0", "id": request_id, "error": {"code": code, "message": message}}

    def handle_request(self, request: Mapping[str, Any]) -> dict[str, Any] | None:
        if request.get("jsonrpc") != "2.0" or not isinstance(request.get("method"), str):
            return self._error(
                request.get("id"),
                JSONRPC_INVALID_REQUEST,
                "invalid JSON-RPC 2.0 request",
            )
        has_id = "id" in request
        request_id = request.get("id")
        method = str(request["method"])
        if not has_id:
            return None
        params = request.get("params")
        if params is not None and not isinstance(params, Mapping):
            return self._error(request_id, JSONRPC_INVALID_PARAMS, "params must be an object")
        params_map: Mapping[str, Any] = params or {}
        try:
            if method == "initialize":
                requested = params_map.get("protocolVersion")
                version = (
                    requested
                    if isinstance(requested, str) and requested in MCP_PROTOCOL_VERSIONS
                    else DEFAULT_PROTOCOL_VERSION
                )
                return {
                    "jsonrpc": "2.0",
                    "id": request_id,
                    "result": {
                        "protocolVersion": version,
                        "capabilities": {"tools": {"listChanged": False}},
                        "serverInfo": {"name": SERVER_NAME, "version": __version__},
                        "instructions": (
                            "Read-only local GPU control-plane tools. No tool executes "
                            "commands or mutates leases."
                        ),
                    },
                }
            if method == "ping":
                return {"jsonrpc": "2.0", "id": request_id, "result": {}}
            if method == "tools/list":
                return {
                    "jsonrpc": "2.0",
                    "id": request_id,
                    "result": {"tools": list(TOOL_DEFINITIONS)},
                }
            if method == "tools/call":
                name = params_map.get("name")
                if not isinstance(name, str) or not name:
                    return self._error(request_id, JSONRPC_INVALID_PARAMS, "tool name is required")
                arguments = params_map.get("arguments", {})
                if arguments is None:
                    arguments = {}
                if not isinstance(arguments, Mapping):
                    return self._error(
                        request_id, JSONRPC_INVALID_PARAMS, "tool arguments must be an object"
                    )
                if name not in {tool["name"] for tool in TOOL_DEFINITIONS}:
                    return self._error(request_id, JSONRPC_INVALID_PARAMS, f"unknown tool: {name}")
                try:
                    output = self._call_tool(name, arguments)
                except (McpToolError, ValueError, OSError) as exc:
                    return {
                        "jsonrpc": "2.0",
                        "id": request_id,
                        "result": {
                            "content": [{"type": "text", "text": str(exc)}],
                            "isError": True,
                        },
                    }
                return {
                    "jsonrpc": "2.0",
                    "id": request_id,
                    "result": {
                        "content": [{"type": "text", "text": json.dumps(output, sort_keys=True)}],
                        "isError": False,
                    },
                }
            return self._error(request_id, JSONRPC_METHOD_NOT_FOUND, f"method not found: {method}")
        except PolicyError as exc:
            return self._error(request_id, JSONRPC_INTERNAL_ERROR, f"policy error: {exc}")
        except Exception as exc:  # pragma: no cover - defensive protocol boundary
            return self._error(
                request_id, JSONRPC_INTERNAL_ERROR, f"internal error: {type(exc).__name__}"
            )

    def handle_line(self, line: str) -> dict[str, Any] | None:
        try:
            parsed = json.loads(line)
        except json.JSONDecodeError:
            return self._error(None, JSONRPC_PARSE_ERROR, "parse error")
        if not isinstance(parsed, Mapping):
            return self._error(None, JSONRPC_INVALID_REQUEST, "request must be a JSON object")
        return self.handle_request(parsed)


def serve_stdio(
    server: McpServer,
    *,
    instream: TextIO | None = None,
    outstream: TextIO | None = None,
) -> int:
    """Run the newline-delimited JSON-RPC loop until EOF; stdout is protocol-only."""
    reader = instream if instream is not None else sys.stdin
    writer = outstream if outstream is not None else sys.stdout
    for raw_line in reader:
        line = raw_line.strip()
        if not line:
            continue
        response = server.handle_line(line)
        if response is None:
            continue
        writer.write(json.dumps(response, separators=(",", ":"), sort_keys=True) + "\n")
        writer.flush()
    return 0
