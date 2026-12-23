"""Offline receipt replay and deterministic drift audit (S21)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from .canonical import canonical_json, sanitize_data
from .codegen import generate_command
from .models import Topology, Workload
from .policy import Policy, evaluate_policy
from .receipts import (
    SUPPORTED_SCHEMA_VERSIONS,
    ReceiptError,
    build_placement_summary,
    compute_receipt_hash,
    topology_from_masked_record,
)
from .scheduler import plan_placement

_REPLAY_ENGINES = ("llama", "sdcli")


def _argv_hints(argv: Sequence[str]) -> dict[str, Any] | None:
    if not argv:
        return None
    binary = argv[0]
    if binary in ("llama-server", "llama-cli"):
        hints: dict[str, Any] = {
            "engine": "llama",
            "binary": binary,
            "host": "127.0.0.1",
            "port": 8080,
        }
    elif binary == "sd-cli":
        hints = {"engine": "sdcli", "binary": "sd-cli"}
    else:
        return None
    tokens = list(argv)
    for index, token in enumerate(tokens):
        if token == "-m" and index + 1 < len(tokens):
            hints["model_path"] = tokens[index + 1]
        elif token == "--host" and index + 1 < len(tokens):
            hints["host"] = tokens[index + 1]
        elif token == "--port" and index + 1 < len(tokens):
            try:
                hints["port"] = int(tokens[index + 1])
            except ValueError:
                hints["port"] = 8080
    return hints


def _canonical_equal(left: Any, right: Any) -> bool:
    return canonical_json(sanitize_data(left)) == canonical_json(sanitize_data(right))


def replay_receipt(
    receipt: Mapping[str, Any],
    *,
    policy: Policy | None = None,
    base_dir: Path | None = None,
) -> dict[str, Any]:
    """Re-evaluate a receipt's recorded topology/workload under current logic.

    Pure: never touches lease stores, cooldown files, or the network.
    """
    for required in ("schema_version", "topology_masked", "workload", "placement_summary"):
        if required not in receipt:
            raise ReceiptError(f"receipt missing field required for replay: {required}")
    if receipt.get("schema_version") not in SUPPORTED_SCHEMA_VERSIONS:
        raise ReceiptError(f"unsupported schema_version: {receipt.get('schema_version')!r}")
    expected_hash = receipt.get("receipt_hash")
    computed_hash = compute_receipt_hash(receipt)
    if not isinstance(expected_hash, str) or expected_hash != computed_hash:
        raise ReceiptError("receipt_hash mismatch: refusing to replay tampered receipt")
    topology_record = receipt["topology_masked"]
    workload_record = receipt["workload"]
    if not isinstance(topology_record, Mapping) or not isinstance(workload_record, Mapping):
        raise ReceiptError("receipt topology_masked/workload must be JSON objects")
    topology: Topology = topology_from_masked_record(topology_record)
    workload = Workload.from_dict(dict(workload_record))
    recorded_summary = receipt["placement_summary"]
    if not isinstance(recorded_summary, Mapping):
        raise ReceiptError("receipt placement_summary must be a JSON object")

    new_receipt = plan_placement(topology, workload)
    new_summary = build_placement_summary(topology, workload, new_receipt)
    drift: list[dict[str, Any]] = []

    def add_drift(field: str, recorded: Any, current: Any) -> None:
        if not _canonical_equal(recorded, current):
            drift.append(
                {
                    "field": field,
                    "recorded": sanitize_data(recorded),
                    "current": sanitize_data(current),
                }
            )

    for field in (
        "mode",
        "selected_aliases",
        "estimated_peak_vram_mib",
        "thermal_margin_c",
        "cpu_offload_recommended",
        "vram_budget",
        "score_breakdown",
    ):
        add_drift(f"placement.{field}", recorded_summary.get(field), new_summary.get(field))

    recorded_policy = receipt.get("policy_decision")
    current_policy: dict[str, Any] | None = None
    if policy is not None:
        recorded_engine = str(receipt.get("engine", "llama"))
        engine_name = recorded_engine if recorded_engine in _REPLAY_ENGINES else "llama"
        recorded_argv = [str(token) for token in receipt.get("emitted_argv", [])]
        decision = evaluate_policy(
            policy,
            topology,
            workload,
            new_receipt,
            engine=engine_name,
            model_path=workload.model_path,
            argv=recorded_argv,
            base_dir=base_dir,
        )
        current_policy = decision.to_dict()
        add_drift("policy.decision", recorded_policy, current_policy)
        add_drift("policy.hash", receipt.get("policy_hash"), decision.policy_hash)
    elif isinstance(recorded_policy, Mapping):
        add_drift("policy.hash", receipt.get("policy_hash"), recorded_policy.get("policy_hash"))

    recorded_argv_list = [str(token) for token in receipt.get("emitted_argv", [])]
    hints = _argv_hints(recorded_argv_list) if recorded_argv_list else None
    if hints is not None:
        recorded_engine = str(receipt.get("engine", "llama"))
        engine_name = recorded_engine if recorded_engine in _REPLAY_ENGINES else "llama"
        try:
            command = generate_command(
                new_receipt,
                workload,
                topology,
                engine=engine_name,
                binary=str(hints.get("binary", "llama-server")),
                host=str(hints.get("host", "127.0.0.1")),
                port=int(hints.get("port", 8080)),
                model_path=str(hints.get("model_path", workload.model_path)),
            )
        except ValueError as exc:
            add_drift("emitted_argv", recorded_argv_list, f"command error: {exc}")
        else:
            current_argv = list(command.argv) if command.ok else []
            add_drift("emitted_argv", recorded_argv_list, current_argv)
            if not command.ok:
                add_drift("command.refusal_reasons", [], list(command.refusal_reasons))

    return {
        "ok": not drift,
        "receipt_id": receipt.get("receipt_id"),
        "engine": receipt.get("engine"),
        "drift": drift,
        "placement": sanitize_data(new_summary),
        "policy": sanitize_data(current_policy),
        "lease_mutations": False,
        "cooldown_mutations": False,
    }


def format_replay(report: Mapping[str, Any]) -> str:
    lines: list[str] = [
        f"receipt: {report.get('receipt_id')} (engine={report.get('engine')})",
        "placement: mode={mode} selected={selected}".format(
            mode=report["placement"].get("mode"),
            selected=",".join(report["placement"].get("selected_aliases", [])) or "(none)",
        ),
        "lease mutations: no | cooldown mutations: no",
    ]
    drift = report.get("drift", [])
    if not drift:
        lines.append("drift: none (deterministic match with current scheduler/policy)")
    else:
        lines.append(f"drift: {len(drift)} difference(s)")
        for entry in drift:
            lines.append(
                f"  - {entry['field']}: recorded={entry['recorded']!r} current={entry['current']!r}"
            )
    return "\n".join(lines)
