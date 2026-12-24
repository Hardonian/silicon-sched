"""argparse CLI for silicon-sched.

Stable JSON exit-code contract (suitable for shell wrappers):

* ``0`` — OK
* ``1`` — other error (doctor found issues, unexpected runtime error)
* ``2`` — admission rejected / hard guard refusal (placement, lease, emit-cmd)
* ``3`` — lease store busy (lock timeout) or supervised run timeout
* ``4`` — config / input error (bad args, bad workload, bad config, bad tool)

No raw tracebacks for normal CLI usage.
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import sys
import threading
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from types import FrameType
from typing import Any, NoReturn

from . import __version__
from .anchors import (
    AnchorError,
    create_anchor,
    default_anchors_path,
    list_anchors,
    verify_anchors,
)
from .api import LOOPBACK_HOSTS, make_server
from .calibration import (
    DEFAULT_CALIBRATION_PATH,
    apply_calibration,
    commit_calibration,
    load_calibration,
    observed_peaks,
)
from .capabilities import capability_warnings_for_gpus
from .codegen import CommandPlan, generate_command
from .comfyui import (
    DEFAULT_COMFYUI_URL,
    ComfyUIError,
    load_workflow,
    submit_prompt,
    wait_for_result,
)
from .config import Config, ConfigError, apply_config, load_config
from .containment import BACKENDS, detect_capabilities
from .demo import format_demo, run_demo
from .ed25519 import Ed25519Error, generate_seed, load_seed_file, public_key_hex, write_seed_file
from .engine_probe import EngineProbeError, doctor_engines, probe_engine
from .explain import build_explanation, format_explanation
from .gguf import budget_model, parse_gguf, workload_from_gguf
from .lease import (
    DEFAULT_STORE_PATH,
    LeaseBusyError,
    LeaseError,
    LeaseManager,
    LeaseStoreError,
)
from .mcp import McpServer, McpServerConfig, McpToolError, serve_stdio
from .metrics import (
    MetricsError,
    build_otlp_metrics,
    collect_metrics,
    export_otlp,
    render_prometheus,
)
from .mini_yaml import MiniYamlError
from .models import KV_CACHE_TYPES, AdmissionDenied, PlacementReceipt, Topology, Workload
from .policy import Policy, PolicyDecision, PolicyError, evaluate_policy, load_policy
from .ports import PortError
from .probe import ProbeError, load_topology, load_workload, probe_live, probe_live_outcome
from .profiles import PRESET_NAMES, get_preset
from .queue import QueueError, QueueManager
from .receipts import (
    ReceiptError,
    ReceiptLog,
    build_receipt,
    ed25519_key_id,
    lease_state_hash,
    verify_receipt_file,
    write_receipt_file,
)
from .replay import format_replay, replay_receipt
from .runner import default_telemetry, run_supervised
from .scheduler import DEFAULT_HORIZON_MIN, plan_placement
from .simulate import format_simulation, run_simulation
from .telemetry import TelemetryRecorder, device_alias, read_records, summarize_telemetry

EXIT_OK = 0
EXIT_ERROR = 1
EXIT_DENIED = 2
EXIT_BUSY = 3
EXIT_INPUT = 4

API_TOKEN_ENV = "SILICON_SCHED_API_TOKEN"


class CliError(RuntimeError):
    """User-facing CLI error (printed without a traceback; exit code 4)."""


class _Parser(argparse.ArgumentParser):
    def error(self, message: str) -> NoReturn:
        raise CliError(f"{message} (see --help)")


def _json_dump(payload: Any) -> str:
    return json.dumps(payload, indent=2, sort_keys=True)


def _load_policy(path: str | None) -> Policy | None:
    if not path:
        return None
    try:
        return load_policy(path)
    except PolicyError as exc:
        raise CliError(f"invalid policy: {exc}") from exc


def _policy_lines(decision: PolicyDecision) -> list[str]:
    status = "ALLOWED" if decision.allowed else "DENIED"
    lines = [f"policy: {status} (hash {decision.policy_hash})"]
    for violation in decision.violations:
        lines.append(f"  - [{violation.rule}] {violation.message}")
    return lines


def _detect_engine(command: Sequence[str]) -> str:
    if command:
        name = Path(command[0]).name
        if name.startswith("sd-cli"):
            return "sdcli"
        if name.startswith("vllm"):
            return "vllm"
    return "llama"


def _write_receipt(
    path: str | None,
    *,
    topology: Topology,
    workload: Workload,
    receipt: PlacementReceipt,
    engine: str,
    emitted_argv: Sequence[str],
    policy_decision: PolicyDecision | None,
    warnings: Sequence[str] = (),
    lease_pre_hash: str | None = None,
    lease_post_hash: str | None = None,
    exit_code: int = 0,
    duration_s: float = 0.0,
    fencing_epoch: int | None = None,
    containment: Mapping[str, Any] | None = None,
    binary: Mapping[str, Any] | None = None,
    wait_status: Mapping[str, Any] | None = None,
    port: int | None = None,
) -> None:
    if not path:
        return
    try:
        document = build_receipt(
            topology=topology,
            workload=workload,
            receipt=receipt,
            engine=engine,
            emitted_argv=emitted_argv,
            policy_decision=policy_decision,
            warnings=warnings,
            lease_pre_hash=lease_pre_hash,
            lease_post_hash=lease_post_hash,
            exit_code=exit_code,
            duration_s=duration_s,
            fencing_epoch=fencing_epoch,
            containment=containment,
            binary=binary,
            wait_status=wait_status,
            port=port,
        )
        if path.endswith(".jsonl"):
            ReceiptLog(path).append(document)
        else:
            write_receipt_file(path, document)
    except (ReceiptError, OSError) as exc:
        raise CliError(f"cannot write receipt: {exc}") from exc


# ------------------------------------------------------------------ resolution


def _optional_config(args: argparse.Namespace) -> Config | None:
    config_path = getattr(args, "config", None)
    return load_config(config_path) if config_path else None


def _resolve_store(args: argparse.Namespace, config: Config | None) -> str:
    explicit = getattr(args, "store", None)
    if explicit:
        return str(explicit)
    if config is not None and config.defaults.store:
        return config.defaults.store
    return str(DEFAULT_STORE_PATH)


def _resolve_topology(path: str | None, config: Config | None = None) -> Topology:
    topology = load_topology(path) if path else probe_live()
    if config is not None:
        return apply_config(topology, config)
    return topology


def _resolve_workload(spec: str | None, config: Config | None = None) -> Workload:
    if spec is None:
        if config is not None and config.defaults.preset:
            return get_preset(config.defaults.preset)
        raise CliError(
            "no workload given and no defaults.preset in config "
            f"(presets: {', '.join(PRESET_NAMES)})"
        )
    candidate = Path(spec)
    if candidate.is_file():
        return load_workload(candidate)
    if spec in PRESET_NAMES:
        return get_preset(spec)
    stripped = spec.lstrip()
    if stripped.startswith("{"):
        try:
            raw = json.loads(stripped)
        except json.JSONDecodeError as exc:
            raise CliError(f"inline workload is not valid JSON: {exc}") from exc
        if not isinstance(raw, dict):
            raise CliError("inline workload must be a JSON object")
        try:
            return Workload.from_dict(raw)
        except ValueError as exc:
            raise CliError(f"invalid workload: {exc}") from exc
    raise CliError(
        f"workload {spec!r} is neither a file, a built-in preset "
        f"({', '.join(PRESET_NAMES)}), nor inline JSON"
    )


def _add_gguf_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--from-gguf",
        metavar="PATH",
        default=None,
        help="derive workload VRAM from a GGUF header (weights + KV + buffers); cannot be combined with WORKLOAD",
    )
    parser.add_argument(
        "--ctx",
        type=int,
        default=None,
        help="context length override for --from-gguf (default: model context_length)",
    )
    parser.add_argument(
        "--cache-type-k",
        choices=KV_CACHE_TYPES,
        default="f16",
        help="K cache type for --from-gguf (default: f16)",
    )
    parser.add_argument(
        "--cache-type-v",
        choices=KV_CACHE_TYPES,
        default="f16",
        help="V cache type for --from-gguf (default: f16)",
    )
    parser.add_argument(
        "--workload-id",
        default=None,
        help="workload id for --from-gguf (default: gguf:<stem>)",
    )
    parser.add_argument(
        "--compute-buffer-mib",
        type=int,
        default=None,
        help="compute buffer override for --from-gguf (default: max(256, 5%% of weights+KV))",
    )
    parser.add_argument(
        "--context-overhead-mib",
        type=int,
        default=None,
        help="context overhead allowance for --from-gguf (default: 384 + 256 per extra GPU)",
    )
    parser.add_argument(
        "--calibration",
        metavar="PATH",
        default=None,
        help="calibration state file for --from-gguf (default: state dir calibration.json)",
    )
    parser.add_argument(
        "--no-calibration",
        action="store_true",
        help="ignore calibration state for --from-gguf",
    )
    parser.add_argument(
        "--allow-cpu-offload",
        action="store_true",
        help="allow CPU/RAM offload for a MoE GGUF workload",
    )


def _resolve_workload_with_model(
    args: argparse.Namespace, config: Config | None
) -> tuple[Workload, dict[str, Any] | None]:
    """Resolve the workload, optionally deriving it from a GGUF header."""
    from_gguf = getattr(args, "from_gguf", None)
    if not from_gguf:
        return _resolve_workload(args.workload, config), None
    if args.workload is not None:
        raise CliError("--from-gguf cannot be combined with a positional workload")
    info = parse_gguf(from_gguf)
    budget = budget_model(
        info,
        ctx=args.ctx,
        cache_type_k=args.cache_type_k,
        cache_type_v=args.cache_type_v,
        compute_buffer_mib=args.compute_buffer_mib,
        context_overhead_mib=args.context_overhead_mib,
    )
    workload = workload_from_gguf(
        info,
        budget,
        workload_id=args.workload_id,
        allow_cpu_offload=bool(args.allow_cpu_offload),
    )
    calibration_info: dict[str, Any] | None = None
    if not bool(args.no_calibration):
        cal_path = Path(args.calibration) if args.calibration else DEFAULT_CALIBRATION_PATH
        if args.calibration and not cal_path.exists():
            raise CliError(f"calibration state not found: {cal_path}")
        entries = load_calibration(cal_path) if cal_path.exists() else {}
        entry = entries.get(workload.id)
        if entry is not None:
            adjusted, calibration_info = apply_calibration(workload.vram_required_mib, entry)
            if adjusted != workload.vram_required_mib:
                workload = replace(workload, vram_required_mib=adjusted)
    payload: dict[str, Any] = {
        "model": info.to_dict(),
        "vram_budget": budget.to_dict(),
        "calibration": calibration_info,
    }
    return workload, payload


def _print_model_summary(payload: Mapping[str, Any]) -> None:
    info = payload.get("model")
    if isinstance(info, Mapping):
        print(
            f"model: {info.get('name')} [{info.get('architecture')}, {info.get('quantization')}] "
            f"layers={info.get('layers')} ctx={info.get('context_length')} "
            f"heads={info.get('head_count')}/{info.get('head_count_kv')} "
            f"weights={info.get('weights_mib')} MiB sha256={str(info.get('sha256'))[:12]}"
        )
    budget = payload.get("vram_budget")
    if isinstance(budget, Mapping):
        print(
            f"budget: weights={budget.get('weights_mib')} MiB "
            f"kv({budget.get('cache_type_k')}/{budget.get('cache_type_v')})="
            f"{budget.get('kv_cache_mib')} MiB compute={budget.get('compute_buffer_mib')} MiB "
            f"overhead={budget.get('context_overhead_mib')} MiB "
            f"total={budget.get('total_mib')} MiB ctx={budget.get('ctx_size')}"
        )
    calibration = payload.get("calibration")
    if isinstance(calibration, Mapping) and calibration.get("applied"):
        print(
            f"calibration: required VRAM raised {calibration.get('from_mib')} -> "
            f"{calibration.get('to_mib')} MiB (observed peak "
            f"{calibration.get('observed_peak_vram_mib')} MiB, headroom "
            f"{calibration.get('headroom')})"
        )
    elif isinstance(calibration, Mapping) and "observed_peak_vram_mib" in calibration:
        print(
            f"calibration: observed peak {calibration.get('observed_peak_vram_mib')} MiB "
            f"does not exceed derived budget"
        )


def _horizon_min(config: Config | None) -> float:
    return config.defaults.horizon_min if config is not None else DEFAULT_HORIZON_MIN


def _masked_topology(topology: Topology) -> Topology:
    """Replace raw device ids/PCI addresses with synthetic aliases for display."""
    aliases = {gpu.uuid: device_alias(gpu.uuid) for gpu in topology.gpus}
    masked_gpus = tuple(
        replace(gpu, uuid=aliases[gpu.uuid], pci_bus_id="masked") for gpu in topology.gpus
    )
    pairs: dict[str, str] = {}
    for key, link in topology.p2p_matrix.items():
        first, _, second = key.partition("|")
        if first in aliases and second in aliases:
            a, b = aliases[first], aliases[second]
            pairs[f"{a}|{b}" if a <= b else f"{b}|{a}"] = link
    return Topology(
        gpus=masked_gpus,
        host=topology.host,
        p2p_matrix=pairs,
        timestamp=topology.timestamp,
    )


# -------------------------------------------------------------------- render


def format_receipt_text(receipt: PlacementReceipt, *, explain: bool = False) -> str:
    """Human-readable receipt. ``explain`` adds score breakdown and rejections."""
    lines: list[str] = [
        f"workload: {receipt.workload_id}",
        f"result: {'ADMITTED' if receipt.ok else 'REJECTED'} (mode={receipt.mode})",
    ]
    if receipt.selected_uuids:
        lines.append(f"selected: {', '.join(receipt.selected_uuids)}")
        lines.append(f"CUDA_VISIBLE_DEVICES={receipt.cuda_visible_devices}")
    if receipt.layer_split_ratios:
        ratios = ", ".join(f"{ratio:.3f}" for ratio in receipt.layer_split_ratios)
        lines.append(f"layer split ratios: {ratios}")
    if receipt.ok:
        lines.append(f"estimated peak VRAM: {receipt.estimated_peak_vram_mib} MiB")
        lines.append(f"thermal margin: {receipt.thermal_margin_c} C")
    if receipt.cpu_offload_recommended:
        lines.append("CPU offload recommended: yes")
    if receipt.cpu_offload_note:
        lines.append(f"note: {receipt.cpu_offload_note}")
    if explain and receipt.score_breakdown:
        lines.append("score breakdown:")
        for entry in receipt.score_breakdown:
            if "option" in entry:
                parts = ", ".join(
                    f"{key}={value}" for key, value in sorted(entry.items()) if key != "option"
                )
                lines.append(f"  [option {entry['option']}] {parts}")
                continue
            components = entry.get("components", {})
            comp_text = ", ".join(f"{key}={components[key]}" for key in components)
            lines.append(
                f"  {entry.get('uuid')} ({entry.get('name')}): "
                f"score={entry.get('score')} [{comp_text}]"
            )
    if explain and receipt.rejected_candidates:
        lines.append("rejected candidates:")
        for entry in receipt.rejected_candidates:
            reasons = "; ".join(entry.get("reasons", []))
            lines.append(f"  {entry.get('uuid')} ({entry.get('name')}): {reasons}")
    if receipt.advice:
        lines.append(f"advice: {receipt.advice}")
    return "\n".join(lines)


# ------------------------------------------------------------------- commands


def _cmd_probe(args: argparse.Namespace) -> int:
    warnings: tuple[str, ...] = ()
    probe_errors: tuple[str, ...] = ()
    if args.mock:
        topology = load_topology(args.mock)
    else:
        outcome = probe_live_outcome()
        if outcome.topology is None:
            raise ProbeError("; ".join(outcome.errors) or "no GPU detected")
        topology = outcome.topology
        warnings = outcome.warnings
        probe_errors = outcome.errors
    masked = not bool(args.show_uuids)
    display = _masked_topology(topology) if masked else topology
    for warning in warnings:
        print(f"warning: {warning}", file=sys.stderr)
    for errored in probe_errors:
        print(f"probe_error: {errored}", file=sys.stderr)
    if args.json:
        payload = display.to_dict()
        payload["identifiers"] = "masked" if masked else "raw"
        payload["warnings"] = list(warnings)
        payload["probe_errors"] = list(probe_errors)
        print(_json_dump(payload))
        return EXIT_OK
    host = display.host
    print(f"timestamp: {display.timestamp or 'static'}")
    print(
        f"identifiers: {'masked (dev-<hash>; pass --show-uuids to reveal raw device ids)' if masked else 'raw'}"
    )
    print(
        f"host: {host.arch}, {host.physical_cores} cores/{host.logical_cores} threads, "
        f"{host.numa_nodes} NUMA, avx512={'yes' if host.has_avx512 else 'no'}, "
        f"RAM {host.ram_free_gb:.1f}/{host.ram_total_gb:.1f} GiB free"
    )
    print("gpus:")
    for gpu in display.gpus:
        print(
            f"  {gpu.uuid} | {gpu.name} | {gpu.vendor} {gpu.compute_cap} | "
            f"{gpu.vram_free_mib}/{gpu.vram_total_mib} MiB free | "
            f"{gpu.temp_c:.0f}/{gpu.temp_limit_c:.0f} C | "
            f"{gpu.mem_type} {gpu.bandwidth_gbs:.0f} GB/s | "
            f"display={'yes' if gpu.display_attached else 'no'}"
        )
    if display.p2p_matrix:
        print("p2p:")
        for key in sorted(display.p2p_matrix):
            print(f"  {key}: {display.p2p_matrix[key]}")
    else:
        print("p2p: no pairs")
    return EXIT_OK


def _cmd_plan(args: argparse.Namespace) -> int:
    config = _optional_config(args)
    workload, model_payload = _resolve_workload_with_model(args, config)
    topology = _resolve_topology(args.topology, config)
    manager = LeaseManager(_resolve_store(args, config))
    horizon = _horizon_min(config)
    policy = _load_policy(args.policy)
    cap_warnings = capability_warnings_for_gpus(topology.gpus)
    for warning in cap_warnings:
        print(f"warning: {warning}", file=sys.stderr)
    receipt = plan_placement(
        topology,
        workload,
        manager.active_leases(),
        horizon_min=horizon,
        cooldown_uuids=manager.active_cooldown_uuids(),
    )
    command: CommandPlan | None = None
    if args.emit_cmd:
        command = generate_command(
            receipt,
            workload,
            topology,
            model_path=args.model,
            horizon_min=horizon,
            engine=args.engine,
        )
    policy_decision: PolicyDecision | None = None
    if policy is not None:
        policy_argv = command.argv if command is not None and command.ok else ()
        policy_decision = evaluate_policy(
            policy,
            topology,
            workload,
            receipt,
            engine=args.engine,
            model_path=args.model,
            argv=policy_argv,
            env=os.environ,
        )
    policy_allowed = policy_decision.allowed if policy_decision is not None else True
    ok = receipt.ok and (command is None or command.ok) and policy_allowed
    exit_code = EXIT_OK if ok else EXIT_DENIED
    if args.json:
        payload = receipt.to_dict()
        if model_payload is not None:
            payload["model"] = model_payload["model"]
            payload["vram_budget"] = model_payload["vram_budget"]
            if model_payload.get("calibration") is not None:
                payload["calibration"] = model_payload["calibration"]
        if command is not None:
            payload["command"] = command.to_dict()
        if policy_decision is not None:
            payload["policy_decision"] = policy_decision.to_dict()
            payload["policy_hash"] = policy_decision.policy_hash
            payload["placement_ok"] = receipt.ok
            payload["ok"] = ok
        print(_json_dump(payload))
    else:
        if model_payload is not None:
            _print_model_summary(model_payload)
        print(format_receipt_text(receipt, explain=bool(args.explain)))
        if policy_decision is not None:
            for line in _policy_lines(policy_decision):
                print(line)
        if command is not None:
            if not command.ok:
                print("command: REFUSED")
                for reason in command.refusal_reasons:
                    print(f"  {reason}")
            elif policy_allowed:
                print("")
                print(f"command: {command.shell_line}")
                for warning in command.warnings:
                    print(f"warning: {warning}", file=sys.stderr)
            else:
                print("command: BLOCKED BY POLICY")
    if args.receipt_out:
        _write_receipt(
            args.receipt_out,
            topology=topology,
            workload=workload,
            receipt=receipt,
            engine=args.engine,
            emitted_argv=command.argv
            if command is not None and command.ok and policy_allowed
            else (),
            policy_decision=policy_decision,
            warnings=command.warnings if command is not None else (),
            exit_code=exit_code,
        )
    return exit_code


def _cmd_emit_cmd(args: argparse.Namespace) -> int:
    config = _optional_config(args)
    workload = _resolve_workload(args.workload, config)
    topology = _resolve_topology(args.topology, config)
    manager = LeaseManager(_resolve_store(args, config))
    horizon = _horizon_min(config)
    policy = _load_policy(args.policy)
    cap_warnings = capability_warnings_for_gpus(topology.gpus)
    for warning in cap_warnings:
        print(f"warning: {warning}", file=sys.stderr)
    receipt = plan_placement(
        topology,
        workload,
        manager.active_leases(),
        horizon_min=horizon,
        cooldown_uuids=manager.active_cooldown_uuids(),
    )
    supported_flags: frozenset[str] | None = None
    if bool(getattr(args, "probe_engine", False)):
        if args.engine == "vllm":
            raise CliError(
                "--probe-engine supports llama and sdcli engines only; "
                "vllm serve flags are not probed here"
            )
        binary_name = args.binary if args.engine == "llama" else "sd-cli"
        try:
            capabilities = probe_engine(binary_name, cache_path=args.engine_cache)
        except EngineProbeError as exc:
            raise CliError(str(exc)) from exc
        supported_flags = capabilities.flags
    command = generate_command(
        receipt,
        workload,
        topology,
        binary=args.binary,
        model_path=args.model,
        host=args.host,
        port=args.port,
        horizon_min=horizon,
        engine=args.engine,
        allow_mixed_vendor=bool(args.allow_mixed_vendor),
        supported_flags=supported_flags,
    )
    policy_decision: PolicyDecision | None = None
    if policy is not None:
        policy_decision = evaluate_policy(
            policy,
            topology,
            workload,
            receipt,
            engine=args.engine,
            model_path=args.model,
            endpoint_host=args.host,
            argv=command.argv if command.ok else (),
            env=os.environ,
        )
    if command.ok and manager.active_leases():
        command = replace(
            command,
            warnings=(
                *command.warnings,
                f"--port {args.port} may collide with {len(manager.active_leases())} active "
                "lease(s); pass --port to choose a free port",
            ),
        )
    policy_allowed = policy_decision.allowed if policy_decision is not None else True
    success = command.ok and policy_allowed
    exit_code = EXIT_OK if success else EXIT_DENIED
    if args.json:
        payload: dict[str, Any] = {
            "workload": workload.id,
            "placement_mode": receipt.mode,
            **command.to_dict(),
            "command_ok": command.ok,
            "ok": success,
        }
        if policy_decision is not None:
            payload["policy_decision"] = policy_decision.to_dict()
            payload["policy_hash"] = policy_decision.policy_hash
        print(_json_dump(payload))
    elif command.ok and policy_allowed:
        print(command.shell_line)
        for warning in command.warnings:
            print(f"warning: {warning}", file=sys.stderr)
    elif not command.ok:
        print("REFUSED: " + "; ".join(command.refusal_reasons), file=sys.stderr)
    else:
        assert policy_decision is not None
        print(
            "POLICY DENIED: " + "; ".join(v.message for v in policy_decision.violations),
            file=sys.stderr,
        )
    if args.receipt_out:
        _write_receipt(
            args.receipt_out,
            topology=topology,
            workload=workload,
            receipt=receipt,
            engine=args.engine,
            emitted_argv=command.argv if success else (),
            policy_decision=policy_decision,
            warnings=command.warnings,
            exit_code=exit_code,
        )
    return exit_code


def _cmd_lease(args: argparse.Namespace) -> int:
    config = _optional_config(args)
    store = _resolve_store(args, config)
    manager = LeaseManager(store)
    action = args.lease_action
    if action == "status":
        print(_json_dump(manager.status()))
        return EXIT_OK
    if action == "reap":
        reaped = manager.reap()
        print(_json_dump({"ok": True, "count": len(reaped), "reaped": reaped}))
        return EXIT_OK
    if action == "migrate":
        report = manager.migrate()
        if getattr(args, "json", False):
            print(_json_dump(report))
        elif report["migrated"]:
            print(
                f"migrated lease store v{report['from_version']} -> v{report['to_version']} "
                f"({report['leases']} lease(s); backup={report['backup']})"
            )
        else:
            print(
                f"lease store already at v{report['to_version']} "
                f"({report['leases']} lease(s)); nothing to migrate"
            )
        return EXIT_OK
    if action == "acquire":
        workload = _resolve_workload(args.workload, config)
        topology = _resolve_topology(args.topology, config)
        if (args.pid is not None) == bool(args.hold):
            raise CliError(
                "lease acquire requires exactly one of --pid <target_pid> or --hold; "
                "the short-lived CLI process cannot hold a lease by itself"
            )
        owner_pid = args.pid if args.pid is not None else os.getpid()
        result = manager.acquire(
            workload,
            topology,
            command=args.command or "",
            wait_timeout_s=args.timeout,
            pid=owner_pid,
        )
        if isinstance(result, AdmissionDenied):
            if args.json:
                print(_json_dump(result.to_dict()))
            else:
                print(f"ADMISSION DENIED: {result.advice or '; '.join(result.reasons)}")
            return EXIT_DENIED
        if args.json:
            print(_json_dump(result.to_dict()))
        else:
            print(
                f"{result.lease_id} uuids={','.join(result.uuids)} "
                f"owner_pid={result.pid} expires_at={result.expires_at:.0f}"
            )
        if args.hold:
            stop = threading.Event()

            def _handle_signal(signum: int, frame: FrameType | None) -> None:
                stop.set()

            previous: dict[signal.Signals, Any] = {}
            for sig in (signal.SIGINT, signal.SIGTERM):
                previous[sig] = signal.getsignal(sig)
                signal.signal(sig, _handle_signal)
            try:
                while not stop.wait(0.2):
                    pass
            finally:
                for sig, handler in previous.items():
                    signal.signal(sig, handler)
                manager.release(result.lease_id, reason="manual", healthy=True)
        return EXIT_OK
    if action == "release":
        released = manager.release(args.lease_id, reason=args.reason)
        if not released:
            raise CliError(f"lease {args.lease_id!r} not found in {store}")
        print(_json_dump({"ok": True, "released": args.lease_id}))
        return EXIT_OK
    raise CliError(f"unknown lease action: {action!r}")


def _parse_port_range(text: str) -> tuple[int, int]:
    raw = text.strip()
    left, sep, right = raw.partition("-")
    if not sep:
        raise CliError("--port-range must be START-END, e.g. 8080-8189")
    try:
        start = int(left)
        end = int(right)
    except ValueError as exc:
        raise CliError(f"--port-range must contain integers: {text!r}") from exc
    if not (1 <= start <= end <= 65535):
        raise CliError("--port-range must satisfy 1 <= START <= END <= 65535")
    return start, end


def _resolve_queue_db(args: argparse.Namespace, config: Config | None) -> Path:
    explicit = getattr(args, "db", None) or getattr(args, "queue_db", None)
    if explicit:
        return Path(explicit)
    return Path(_resolve_store(args, config)).with_name("queue.db")


def _cmd_queue(args: argparse.Namespace) -> int:
    config = _optional_config(args)
    manager = QueueManager(_resolve_queue_db(args, config))
    action = args.queue_action
    if action == "status":
        report = manager.status()
        if args.json:
            print(_json_dump(report))
        else:
            print(
                f"queue: head={report['head'] or 'none'} queued={report['queued']} "
                f"states={report['counts']}"
            )
            for entry in report["entries"]:
                reason = f" reason={entry['reason']}" if entry["reason"] else ""
                print(
                    f"  {entry['id']} state={entry['state']} priority={entry['priority']} "
                    f"workload={entry['workload_id']} attempts={entry['attempts']}{reason}"
                )
        return EXIT_OK
    if action == "cancel":
        cancelled = manager.cancel(args.entry_id, reason=args.reason)
        if args.json:
            print(_json_dump({"ok": cancelled, "cancelled": args.entry_id if cancelled else None}))
        elif cancelled:
            print(f"cancelled: {args.entry_id}")
        else:
            print(f"not cancelled (unknown or not queued): {args.entry_id}")
        return EXIT_OK if cancelled else EXIT_DENIED
    raise CliError(f"unknown queue action: {action!r}")


def _cmd_comfyui(args: argparse.Namespace) -> int:
    if args.comfyui_action != "submit":
        raise CliError(f"unknown comfyui action: {args.comfyui_action!r}")
    workflow = load_workflow(args.workflow)
    prompt_id = submit_prompt(workflow, url=args.url)
    completed = False
    result_entry: dict[str, Any] | None = None
    if not bool(args.no_wait):
        result_entry = wait_for_result(
            prompt_id,
            url=args.url,
            timeout_s=args.timeout,
            poll_s=args.poll_interval,
        )
        completed = True
    if args.json:
        payload: dict[str, Any] = {"ok": True, "prompt_id": prompt_id, "completed": completed}
        if result_entry is not None:
            outputs = result_entry.get("outputs")
            payload["outputs"] = (
                sorted(str(key) for key in outputs) if isinstance(outputs, Mapping) else []
            )
        print(_json_dump(payload))
    else:
        print(f"prompt_id: {prompt_id}")
        if completed:
            outputs = result_entry.get("outputs") if result_entry is not None else None
            count = len(outputs) if isinstance(outputs, Mapping) else 0
            print(f"completed: yes (output nodes: {count})")
        else:
            print("completed: no (submitted, not waiting)")
    return EXIT_OK


def _cmd_run(args: argparse.Namespace) -> int:
    config = _optional_config(args)
    workload = _resolve_workload(args.workload, config)
    topology = _resolve_topology(args.topology, config)
    store_path = _resolve_store(args, config)
    manager = LeaseManager(store_path)
    horizon = _horizon_min(config)
    policy = _load_policy(args.policy)
    command = list(args.cmd)
    engine = _detect_engine(command)
    planned = plan_placement(
        topology,
        workload,
        manager.active_leases(),
        horizon_min=horizon,
        cooldown_uuids=manager.active_cooldown_uuids(),
    )
    if args.dry_run:
        policy_decision: PolicyDecision | None = None
        if policy is not None:
            policy_decision = evaluate_policy(
                policy,
                topology,
                workload,
                planned,
                engine=engine,
                argv=tuple(command),
                env=os.environ,
            )
        policy_allowed = policy_decision.allowed if policy_decision is not None else True
        ok = planned.ok and policy_allowed
        exit_code = EXIT_OK if ok else EXIT_DENIED
        if args.json:
            payload = planned.to_dict()
            if policy_decision is not None:
                payload["policy_decision"] = policy_decision.to_dict()
                payload["policy_hash"] = policy_decision.policy_hash
            print(_json_dump(payload))
        else:
            print(format_receipt_text(planned, explain=bool(args.explain)))
            if policy_decision is not None:
                for line in _policy_lines(policy_decision):
                    print(line)
        if args.receipt_out:
            _write_receipt(
                args.receipt_out,
                topology=topology,
                workload=workload,
                receipt=planned,
                engine=engine,
                emitted_argv=tuple(command) if ok else (),
                policy_decision=policy_decision,
                exit_code=exit_code,
            )
        return exit_code
    if not command:
        raise CliError("run requires a command after '--' (use --dry-run to only plan)")
    policy_decision = None
    if policy is not None:
        policy_decision = evaluate_policy(
            policy,
            topology,
            workload,
            planned,
            engine=engine,
            argv=tuple(command),
            env=os.environ,
        )
    if policy_decision is not None and not policy_decision.allowed:
        message = "; ".join(v.message for v in policy_decision.violations)
        if args.json:
            print(
                _json_dump(
                    {
                        "ok": False,
                        "exit_code": EXIT_DENIED,
                        "policy_decision": policy_decision.to_dict(),
                        "error": message,
                    }
                )
            )
        else:
            print(f"POLICY DENIED: {message}")
        if args.receipt_out:
            _write_receipt(
                args.receipt_out,
                topology=topology,
                workload=workload,
                receipt=planned,
                engine=engine,
                emitted_argv=(),
                policy_decision=policy_decision,
                exit_code=EXIT_DENIED,
            )
        return EXIT_DENIED
    telemetry_path = args.telemetry or (config.defaults.telemetry if config else None)
    recorder = TelemetryRecorder(telemetry_path) if telemetry_path else None
    use_live_telemetry = bool(args.live_telemetry) or args.topology is None
    if not use_live_telemetry:
        print(
            "warning: --topology FILE without --live-telemetry: live thermal/reserve telemetry "
            "is disabled (lease + process-group supervision only)",
            file=sys.stderr,
        )
    metrics_fn = None
    if args.pp_tok_s is not None or args.tg_tok_s is not None:
        pp_value: float | None = args.pp_tok_s
        tg_value: float | None = args.tg_tok_s

        def _metrics() -> tuple[float | None, float | None]:
            return pp_value, tg_value

        metrics_fn = _metrics
    lease_pre_hash = lease_state_hash(manager.store_path)
    queue_manager: QueueManager | None = None
    if bool(getattr(args, "queue", False)):
        queue_timeout = getattr(args, "queue_timeout", None)
        if queue_timeout is not None and queue_timeout <= 0:
            raise CliError("--queue-timeout must be > 0")
        queue_db = (
            Path(args.queue_db)
            if getattr(args, "queue_db", None)
            else Path(store_path).with_name("queue.db")
        )
        queue_manager = QueueManager(queue_db)
    port_range = _parse_port_range(getattr(args, "port_range", "8080-8189"))
    port_store = (
        Path(args.port_store)
        if getattr(args, "port_store", None)
        else Path(store_path).with_name("ports.json")
    )
    pre_spawn = None
    if policy is not None:

        def _recheck_policy() -> str | None:
            decision = evaluate_policy(
                policy,
                topology,
                workload,
                planned,
                engine=engine,
                argv=tuple(command),
                env=os.environ,
            )
            if decision.allowed:
                return None
            return "POLICY DENIED: " + "; ".join(v.message for v in decision.violations)

        pre_spawn = _recheck_policy
    result = run_supervised(
        command,
        workload,
        topology,
        manager,
        telemetry_fn=default_telemetry if use_live_telemetry else None,
        poll_interval_s=args.poll_interval,
        grace_s=args.grace,
        max_seconds=args.max_seconds,
        telemetry_recorder=recorder,
        metrics_fn=metrics_fn,
        env_pass=tuple(args.env_pass or ()),
        strip_remote_env=policy is not None and policy.privacy_tier == "local_only",
        allow_mixed_vendor=bool(args.allow_mixed_vendor),
        pre_spawn=pre_spawn,
        containment=args.containment,
        containment_memory_max_mib=args.memory_max_mib,
        containment_pids_max=args.pids_max,
        containment_cpuset=args.cpuset_cpus,
        queue=queue_manager,
        queue_timeout_s=getattr(args, "queue_timeout", None),
        auto_port=bool(getattr(args, "auto_port", False)),
        port_range=port_range,
        port_store=port_store,
        ready_url=getattr(args, "ready_url", None),
        ready_timeout_s=float(getattr(args, "ready_timeout", 30.0)),
    )
    for warning in result.warnings:
        print(f"warning: {warning}", file=sys.stderr)
    lease_post_hash = lease_state_hash(manager.store_path)
    if result.denied is not None:
        if args.json:
            print(_json_dump(result.denied.to_dict()))
        else:
            print(f"ADMISSION DENIED: {result.denied.advice or '; '.join(result.denied.reasons)}")
        if args.receipt_out:
            _write_receipt(
                args.receipt_out,
                topology=topology,
                workload=workload,
                receipt=planned,
                engine=engine,
                emitted_argv=(),
                policy_decision=policy_decision,
                lease_pre_hash=lease_pre_hash,
                lease_post_hash=lease_post_hash,
                exit_code=EXIT_DENIED,
                duration_s=result.duration_s,
            )
        return EXIT_DENIED
    payload = {
        "exit_code": result.exit_code,
        "lease_id": result.lease_id,
        "selected_uuids": list(result.selected_uuids),
        "stop_reason": result.stop_reason,
        "duration_s": result.duration_s,
        "released": result.released,
        "fencing_epoch": result.fencing_epoch,
        "containment": result.containment,
        "binary": result.binary,
        "wait_status": result.wait_status,
        "port": result.port,
        "queue_entry_id": result.queue_entry_id,
        "process_tree_alive": result.process_tree_alive,
        "warnings": list(result.warnings),
    }
    if policy_decision is not None:
        payload["policy_decision"] = policy_decision.to_dict()
    if args.json:
        print(_json_dump(payload))
    else:
        print(
            f"exit={result.exit_code} stop_reason={result.stop_reason} "
            f"lease={result.lease_id} released={'yes' if result.released else 'no'} "
            f"duration={result.duration_s:.2f}s"
        )
    if result.stop_reason == "spawn_error":
        cli_exit = EXIT_INPUT
    elif result.stop_reason in ("timeout", "queue_timeout"):
        cli_exit = EXIT_BUSY
    elif result.stop_reason.startswith("queue_"):
        cli_exit = EXIT_DENIED
    elif result.stop_reason == "readiness_failed" or result.stop_reason in (
        "thermal_trip",
        "thermal_slope",
        "reserve_breach",
        "telemetry_lost",
        "lease_lost",
    ):
        cli_exit = 143
    else:
        cli_exit = result.exit_code if 0 <= result.exit_code <= 255 else EXIT_ERROR
    if args.receipt_out:
        _write_receipt(
            args.receipt_out,
            topology=topology,
            workload=workload,
            receipt=planned,
            engine=engine,
            emitted_argv=tuple(command),
            policy_decision=policy_decision,
            lease_pre_hash=lease_pre_hash,
            lease_post_hash=lease_post_hash,
            exit_code=cli_exit,
            duration_s=result.duration_s,
            fencing_epoch=result.fencing_epoch,
            containment=result.containment,
            binary=result.binary,
            wait_status=result.wait_status,
            port=result.port,
        )
    return cli_exit


def _cmd_doctor(args: argparse.Namespace) -> int:
    config = _optional_config(args)
    manager = LeaseManager(_resolve_store(args, config))
    report = manager.doctor(fix=bool(args.fix))
    containment_report: dict[str, Any] | None = None
    if bool(args.containment):
        caps = detect_capabilities()
        containment_report = caps.to_dict()
        report["containment"] = containment_report
    engines_report: list[dict[str, Any]] | None = None
    if bool(getattr(args, "engines", False)):
        engines_report = list(
            doctor_engines(cache_path=getattr(args, "engine_cache", None))["engines"]
        )
        report["engines"] = engines_report
    if args.json:
        print(_json_dump(report))
    else:
        print(f"store: {report['store']}")
        print(f"status: {'OK' if report['ok'] else 'ATTENTION NEEDED'}")
        print(
            f"active leases: {report['active_leases']} | stale leases: {report['stale_leases']} "
            f"| cooldown markers: {report['cooldown_markers']} "
            f"| lock held: {'yes' if report['lock_held'] else 'no'}"
        )
        for item in report["fixed"]:
            print(f"fixed: {item}")
        for issue in report["issues"]:
            print(f"issue [{issue['code']}]: {issue['detail']}")
        if containment_report is not None:
            systemd = containment_report["systemd_user"]
            cgroupfs = containment_report["cgroupfs"]
            print(f"containment: {containment_report['effective']}")
            print(
                f"  systemd --user: {'available' if systemd['available'] else 'unavailable'} "
                f"({systemd['reason']})"
            )
            print(
                f"  cgroupfs: {'available' if cgroupfs['available'] else 'unavailable'} "
                f"({cgroupfs['reason']})"
            )
        if engines_report is not None:
            print("engines:")
            for engine in engines_report:
                if not engine.get("found"):
                    print(f"  {engine.get('name')}: not found on PATH")
                    continue
                cache_note = (
                    f"cached flags={engine.get('cached_flags')}"
                    if engine.get("cache")
                    else "no flag cache (use emit-cmd --probe-engine)"
                )
                print(
                    f"  {engine.get('name')}: {engine.get('path')} "
                    f"sha256={str(engine.get('sha256'))[:12]} "
                    f"version={engine.get('version') or 'unknown'} ({cache_note})"
                )
        if report["ok"] and not report["fixed"]:
            print("no issues found")
    return EXIT_OK if report["ok"] else EXIT_ERROR


def _cmd_calibrate(args: argparse.Namespace) -> int:
    config = _optional_config(args)
    path = args.telemetry or (config.defaults.telemetry if config else None)
    if not path:
        raise CliError("calibrate requires --telemetry PATH (or defaults.telemetry in --config)")
    if args.window <= 0:
        raise CliError("--window must be > 0")
    records = read_records(path)
    summary = summarize_telemetry(records, window=args.window)
    commit_payload: dict[str, Any] | None = None
    if bool(getattr(args, "commit", False)):
        peaks = observed_peaks(records)
        cal_path = (
            Path(args.calibration)
            if getattr(args, "calibration", None)
            else DEFAULT_CALIBRATION_PATH
        )
        merged = commit_calibration(cal_path, peaks)
        commit_payload = {"workloads": merged, "committed_this_run": len(peaks)}
        summary["calibration_commit"] = commit_payload
    if args.json:
        print(_json_dump(summary))
        return EXIT_OK
    print(f"records: {summary['records']} (window={summary['window']})")
    temp = summary["temp_c"]
    if temp is not None:
        print(f"temp C: p50={temp['p50']} p95={temp['p95']} max={temp['max']}")
    vram = summary["peak_vram_mib"]
    if vram is not None:
        print(f"peak VRAM MiB: p50={vram['p50']} p95={vram['p95']} max={vram['max']}")
    slope = summary["thermal_slope_c_per_s"]
    if slope is not None:
        print(f"thermal slope C/s: p50={slope['p50']} p95={slope['p95']} max={slope['max']}")
    if summary["pp_tok_s"] is not None:
        print(f"PP tok/s: p50={summary['pp_tok_s']['p50']} p95={summary['pp_tok_s']['p95']}")
    if summary["tg_tok_s"] is not None:
        print(f"TG tok/s: p50={summary['tg_tok_s']['p50']} p95={summary['tg_tok_s']['p95']}")
    print(f"headroom drift C: {summary['headroom_drift_c']}")
    if summary["suggested_reserve_mib"] is not None:
        print(f"suggested reserve_mib: {summary['suggested_reserve_mib']}")
    for suggestion in summary["suggestions"]:
        print(f"suggestion: {suggestion}")
    if commit_payload is not None:
        print(
            f"calibration committed: {commit_payload['committed_this_run']} workload(s) this run; "
            f"state now tracks {len(commit_payload['workloads'])} workload(s)"
        )
    print("config not modified; cooldown file not touched")
    return EXIT_OK


def _cmd_demo(args: argparse.Namespace) -> int:
    report = run_demo()
    if args.json:
        print(_json_dump(report))
    else:
        print(format_demo(report))
    return EXIT_OK if report["ok"] else EXIT_ERROR


def _cmd_explain(args: argparse.Namespace) -> int:
    config = _optional_config(args)
    workload, model_payload = _resolve_workload_with_model(args, config)
    topology = _resolve_topology(args.topology, config)
    manager = LeaseManager(_resolve_store(args, config))
    data = build_explanation(
        topology,
        workload,
        manager.active_leases(),
        horizon_min=_horizon_min(config),
        cooldown_uuids=manager.active_cooldown_uuids(),
    )
    if model_payload is not None:
        data["model"] = model_payload["model"]
        data["vram_budget"] = model_payload["vram_budget"]
        if model_payload.get("calibration") is not None:
            data["calibration"] = model_payload["calibration"]
    if args.json:
        print(_json_dump(data))
    else:
        if model_payload is not None:
            _print_model_summary(model_payload)
        print(format_explanation(data))
    return EXIT_OK if bool(data["ok"]) else EXIT_DENIED


def _cmd_simulate(args: argparse.Namespace) -> int:
    report = run_simulation()
    if args.json:
        print(_json_dump(report))
    else:
        print(format_simulation(report))
    return EXIT_OK if bool(report["ok"]) else EXIT_ERROR


def _metric_paths(args: argparse.Namespace, config: Config | None) -> tuple[Path, Path, Path]:
    store = Path(_resolve_store(args, config))
    queue_db = Path(args.queue_db) if args.queue_db else store.with_name("queue.db")
    port_store = Path(args.port_store) if args.port_store else store.with_name("ports.json")
    return store, queue_db, port_store


def _cmd_keygen(args: argparse.Namespace) -> int:
    out = Path(args.out)
    seed = generate_seed()
    write_seed_file(out, seed)
    public_hex = public_key_hex(seed)
    key_id = ed25519_key_id(public_hex)
    payload = {
        "ok": True,
        "algorithm": "ed25519",
        "key_file": args.out,
        "public_key": public_hex,
        "key_id": key_id,
    }
    if args.json:
        print(_json_dump(payload))
    else:
        print(f"key_file: {args.out} (0600)")
        print(f"public_key: {public_hex}")
        print(f"key_id: {key_id}")
        print("keep the key file off-host; share only the public key for verification")
    return EXIT_OK


def _cmd_anchor(args: argparse.Namespace) -> int:
    action = args.anchor_action
    if action == "create":
        anchors_path = Path(args.anchors) if args.anchors else default_anchors_path(args.log)
        try:
            seed = load_seed_file(args.key_file) if args.key_file else None
        except Ed25519Error as exc:
            raise CliError(str(exc)) from exc
        anchor = create_anchor(args.log, anchors_path, seed=seed)
        if args.json:
            print(_json_dump({"ok": True, "anchors": os.fspath(anchors_path), "anchor": anchor}))
        else:
            signed = "yes" if "signature" in anchor else "no (unsigned)"
            print(f"anchor seq: {anchor['seq']}")
            print(f"receipts: {anchor['receipt_count']}")
            print(f"tail_hash: {anchor['tail_hash']}")
            print(f"signed: {signed}")
            if "signature" in anchor:
                print(f"public_key: {anchor['signature']['public_key']}")
        return EXIT_OK
    if action == "verify":
        result = verify_anchors(
            args.log,
            args.anchors,
            public_key=args.public_key,
            require_signature=bool(args.require_signature),
        )
        if args.json:
            print(_json_dump(result))
        else:
            verdict = "VALID" if result["ok"] else "INVALID"
            auth = "authenticated" if result["authenticated"] else "unauthenticated"
            print(f"anchor verify: {verdict} ({auth})")
            print(f"anchors checked: {result['anchors_checked']}")
            print(f"signatures verified: {result['signatures_verified']}")
            print(f"receipts checked: {result['receipts_checked']}")
            print(f"anchored receipts: {result['anchored_count']}")
            print(f"unanchored receipts: {result['unanchored_receipts']}")
            for error in result["errors"]:
                print(f"  - {error}")
        return EXIT_OK if result["ok"] else EXIT_DENIED
    if action == "list":
        anchors = list_anchors(args.anchors)
        if args.json:
            print(_json_dump({"ok": True, "count": len(anchors), "anchors": anchors}))
        else:
            for anchor in anchors:
                signed = "signed" if "signature" in anchor else "unsigned"
                print(
                    f"seq={anchor.get('seq')} receipts={anchor.get('receipt_count')} "
                    f"tail={anchor.get('tail_hash')} {signed}"
                )
        return EXIT_OK
    raise CliError(f"unknown anchor action: {action!r}")


def _cmd_metrics(args: argparse.Namespace) -> int:
    config = _optional_config(args)
    store, queue_db, port_store = _metric_paths(args, config)
    policy = _load_policy(getattr(args, "policy", None))
    snapshot = collect_metrics(
        store_path=os.fspath(store),
        queue_db_path=os.fspath(queue_db),
        port_store_path=os.fspath(port_store),
        policy_hash=policy.policy_hash() if policy is not None else None,
        include_containment=bool(getattr(args, "containment", False)),
    )
    output_format = getattr(args, "format", "prometheus")
    if output_format == "prometheus":
        sys.stdout.write(render_prometheus(snapshot))
        sys.stdout.flush()
    elif output_format == "json":
        print(_json_dump(snapshot))
    elif output_format == "otlp":
        print(_json_dump(build_otlp_metrics(snapshot)))
    else:  # pragma: no cover - argparse choices guard
        raise CliError(f"unknown metrics format: {output_format!r}")
    return EXIT_OK


def _cmd_export_metrics(args: argparse.Namespace) -> int:
    config = _optional_config(args)
    store, queue_db, port_store = _metric_paths(args, config)
    policy = _load_policy(getattr(args, "policy", None))
    snapshot = collect_metrics(
        store_path=os.fspath(store),
        queue_db_path=os.fspath(queue_db),
        port_store_path=os.fspath(port_store),
        policy_hash=policy.policy_hash() if policy is not None else None,
        include_containment=bool(getattr(args, "containment", False)),
    )
    status = export_otlp(
        snapshot,
        args.endpoint,
        timeout_s=float(args.timeout),
        allow_non_loopback=bool(args.allow_non_loopback),
    )
    if args.json:
        print(_json_dump({"ok": True, "status": status}))
    else:
        print(f"export-metrics: HTTP {status}")
    return EXIT_OK


def _cmd_mcp(args: argparse.Namespace) -> int:
    config = _optional_config(args)
    store = Path(_resolve_store(args, config))
    queue_db = Path(args.queue_db) if args.queue_db else store.with_name("queue.db")
    server = McpServer(
        McpServerConfig(
            store_path=os.fspath(store),
            queue_db_path=os.fspath(queue_db),
            policy_path=getattr(args, "policy", None),
            horizon_min=_horizon_min(config),
        )
    )
    return serve_stdio(server)


def _cmd_verify_receipt(args: argparse.Namespace) -> int:
    path = Path(args.path)
    if not path.exists():
        raise CliError(f"receipt not found: {args.path}")
    if not path.is_file():
        raise CliError(f"receipt path is not a file: {args.path}")
    try:
        result = verify_receipt_file(
            path,
            public_key=getattr(args, "public_key", None),
            require_signature=bool(args.require_signature),
            expected_count=args.expected_count,
            expected_tail_hash=args.expected_tail_hash,
        )
    except (ReceiptError, OSError) as exc:
        raise CliError(f"cannot read receipt: {exc}") from exc
    if args.json:
        print(_json_dump(result.to_dict()))
    else:
        verdict = "VALID" if result.ok else "INVALID"
        auth = "authenticated" if result.authenticated else "unauthenticated"
        print(f"verify-receipt: {verdict} ({auth})")
        print(f"receipts checked: {result.receipts_checked}")
        print(f"signatures verified: {result.signatures_verified}")
        if result.first_hash:
            print(f"first hash: {result.first_hash}")
        if result.last_hash:
            print(f"last hash: {result.last_hash}")
        for error in result.errors:
            print(f"  - {error}")
    return EXIT_OK if result.ok else EXIT_DENIED


def _cmd_replay(args: argparse.Namespace) -> int:
    path = Path(args.receipt_path)
    if not path.is_file():
        raise CliError(f"receipt not found: {args.receipt_path}")
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise CliError(f"cannot read receipt: {exc}") from exc
    if not isinstance(document, dict):
        raise CliError("receipt must be a JSON object")
    policy = _load_policy(args.policy)
    try:
        report = replay_receipt(document, policy=policy)
    except ReceiptError as exc:
        if args.json:
            print(_json_dump({"ok": False, "exit_code": EXIT_DENIED, "error": str(exc)}))
        else:
            print(f"replay: INVALID ({exc})")
        return EXIT_DENIED
    if args.json:
        print(_json_dump(report))
    else:
        print(format_replay(report))
    return EXIT_OK if bool(report["ok"]) else EXIT_DENIED


def _cmd_serve(args: argparse.Namespace) -> int:
    config = _optional_config(args)
    topology = _resolve_topology(args.topology, config)
    manager = LeaseManager(_resolve_store(args, config))
    policy = _load_policy(args.policy)
    topology_provider = None if args.topology else probe_live
    server = make_server(
        args.host,
        args.port,
        topology,
        manager,
        allow_non_loopback=bool(args.allow_non_loopback),
        horizon_min=_horizon_min(config),
        policy=policy,
        topology_provider=topology_provider,
        api_token=os.environ.get(API_TOKEN_ENV) or None,
        queue_db_path=os.fspath(Path(manager.store_path).with_name("queue.db")),
        port_store_path=os.fspath(Path(manager.store_path).with_name("ports.json")),
        containment_backend=detect_capabilities().effective,
    )
    raw_host = server.server_address[0]
    bind_host = (
        raw_host.decode("ascii", "replace") if isinstance(raw_host, bytes) else str(raw_host)
    )
    bind_port = int(server.server_address[1])
    loopback = "yes" if bind_host in LOOPBACK_HOSTS else "NO"
    print(
        f"silicon-sched API listening on http://{bind_host}:{bind_port} (loopback={loopback})",
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return EXIT_OK


# -------------------------------------------------------------------- parser


def _add_store_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--store", default=None, help="lease store path")
    parser.add_argument("--config", metavar="FILE", default=None, help="TOML config file")


def _add_workload_arg(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "workload",
        nargs="?",
        default=None,
        help=(
            f"workload JSON/YAML file, built-in preset ({', '.join(PRESET_NAMES)}), or inline JSON"
        ),
    )


def build_parser() -> argparse.ArgumentParser:
    parser = _Parser(
        prog="silicon-sched",
        description=(
            "Capability-aware GPU placement planner and lease-managed supervised launcher "
            "for single-host mixed multi-GPU + big-RAM AI rigs (no queue daemon, no "
            "preemption; leases are userspace coordination, not a security boundary)."
        ),
    )
    parser.add_argument("--version", action="version", version=f"silicon-sched {__version__}")
    sub = parser.add_subparsers(dest="subcommand", required=True)

    probe = sub.add_parser("probe", help="read-only hardware probe (or load --mock topology)")
    probe.add_argument("--mock", metavar="FILE", help="load a topology file instead of probing")
    probe.add_argument("--json", action="store_true", help="emit JSON")
    probe.add_argument(
        "--show-uuids",
        action="store_true",
        help="reveal raw device ids (default: masked to synthetic dev-<hash> aliases)",
    )

    plan = sub.add_parser("plan", help="compute a placement receipt")
    _add_workload_arg(plan)
    _add_gguf_args(plan)
    plan.add_argument("--topology", metavar="FILE", help="topology file (default: live probe)")
    _add_store_args(plan)
    plan.add_argument("--explain", action="store_true", help="show scores and rejections")
    plan.add_argument("--json", action="store_true", help="emit JSON")
    plan.add_argument(
        "--emit-cmd", action="store_true", help="also emit a llama.cpp command for the placement"
    )
    plan.add_argument("--model", metavar="PATH", default=None, help="model path for --emit-cmd")
    plan.add_argument(
        "--engine",
        choices=["llama", "sdcli", "vllm"],
        default="llama",
        help="command engine for --emit-cmd (default: llama)",
    )
    plan.add_argument("--policy", metavar="FILE", default=None, help="TOML policy file")
    plan.add_argument(
        "--receipt-out",
        metavar="PATH",
        default=None,
        help="write signed audit receipt (JSON/.jsonl; not proof of execution)",
    )

    emit = sub.add_parser("emit-cmd", help="emit a llama.cpp / sd-cli command for a workload")
    _add_workload_arg(emit)
    emit.add_argument("--topology", metavar="FILE")
    _add_store_args(emit)
    emit.add_argument("--model", metavar="PATH", default=None)
    emit.add_argument("--binary", choices=["llama-server", "llama-cli"], default="llama-server")
    emit.add_argument(
        "--engine",
        choices=["llama", "sdcli", "vllm"],
        default="llama",
        help="llama = llama-server/llama-cli (default); sdcli = sd-cli; vllm = single-GPU vllm serve",
    )
    emit.add_argument("--host", default="127.0.0.1")
    emit.add_argument("--port", type=int, default=8080)
    emit.add_argument(
        "--probe-engine",
        action="store_true",
        help="probe the engine binary (--version/--help), cache flags by SHA-256, and emit only advertised flags",
    )
    emit.add_argument(
        "--engine-cache",
        metavar="PATH",
        default=None,
        help="engine capability cache path for --probe-engine (default: state dir engine-capabilities.json)",
    )
    emit.add_argument(
        "--allow-mixed-vendor",
        action="store_true",
        help="allow a multi-GPU placement spanning vendors (device masking is then advisory)",
    )
    emit.add_argument("--json", action="store_true")
    emit.add_argument("--policy", metavar="FILE", default=None, help="TOML policy file")
    emit.add_argument(
        "--receipt-out",
        metavar="PATH",
        default=None,
        help="write signed audit receipt (JSON/.jsonl; not proof of execution)",
    )

    explain = sub.add_parser(
        "explain", help="explain a placement: per-device scores, rejections, VRAM budget"
    )
    _add_workload_arg(explain)
    _add_gguf_args(explain)
    explain.add_argument("--topology", metavar="FILE", help="topology file (default: live probe)")
    _add_store_args(explain)
    explain.add_argument("--json", action="store_true")

    simulate = sub.add_parser(
        "simulate", help="step a synthetic multi-job queue to prove thermal/lease/cooldown rules"
    )
    simulate.add_argument("--json", action="store_true")

    lease = sub.add_parser("lease", help="inspect or manage GPU leases")
    lease_sub = lease.add_subparsers(dest="lease_action", required=True)
    lease_status = lease_sub.add_parser("status", help="show lease store snapshot")
    _add_store_args(lease_status)
    lease_status.add_argument("--json", action="store_true")
    lease_acquire = lease_sub.add_parser("acquire", help="acquire a lease for a workload")
    _add_workload_arg(lease_acquire)
    lease_acquire.add_argument("--topology", metavar="FILE")
    _add_store_args(lease_acquire)
    lease_acquire.add_argument(
        "--command", default="", help="command annotation (stored sanitized + hashed)"
    )
    lease_acquire.add_argument(
        "--pid",
        type=int,
        default=None,
        help="PID of the process that will own the work (recorded with boot id + start time)",
    )
    lease_acquire.add_argument(
        "--hold",
        action="store_true",
        help="block keeping the lease alive until SIGINT/SIGTERM, then release it",
    )
    lease_acquire.add_argument(
        "--timeout",
        type=float,
        default=None,
        help="seconds to wait for the store lock before failing with exit code 3",
    )
    lease_acquire.add_argument("--json", action="store_true")
    lease_release = lease_sub.add_parser(
        "release", help="release a lease and emit a lifecycle marker"
    )
    lease_release.add_argument("lease_id")
    _add_store_args(lease_release)
    lease_release.add_argument("--reason", default="manual")
    lease_release.add_argument("--json", action="store_true")
    lease_reap = lease_sub.add_parser("reap", help="reap dead-PID and TTL-expired leases")
    _add_store_args(lease_reap)
    lease_reap.add_argument("--json", action="store_true")
    lease_migrate = lease_sub.add_parser(
        "migrate", help="back up and upgrade a legacy lease store to the current schema"
    )
    _add_store_args(lease_migrate)
    lease_migrate.add_argument("--json", action="store_true")

    run = sub.add_parser(
        "run", help="run a command under a lease: run <workload> [opts] -- <cmd...>"
    )
    _add_workload_arg(run)
    run.add_argument("--topology", metavar="FILE")
    _add_store_args(run)
    run.add_argument("--dry-run", action="store_true", help="plan only; do not lease or spawn")
    run.add_argument("--explain", action="store_true")
    run.add_argument("--json", action="store_true")
    run.add_argument("--poll-interval", type=float, default=2.0)
    run.add_argument("--grace", type=float, default=5.0)
    run.add_argument("--max-seconds", type=float, default=None)
    run.add_argument(
        "--telemetry", metavar="PATH", default=None, help="opt-in JSONL run telemetry path"
    )
    run.add_argument(
        "--live-telemetry",
        action="store_true",
        help=(
            "with --topology FILE, still probe live GPU telemetry (fail-closed if the probe "
            "fails); without it, file topologies run with lease + process-group supervision only"
        ),
    )
    run.add_argument(
        "--env-pass",
        action="append",
        default=[],
        metavar="KEY",
        help="explicitly pass one host env var to the child (secrets/signing key still blocked)",
    )
    run.add_argument(
        "--containment",
        choices=BACKENDS,
        default="auto",
        help="process containment backend: auto (systemd -> cgroupfs -> none), systemd, cgroupfs, none",
    )
    run.add_argument(
        "--memory-max-mib",
        type=int,
        default=None,
        help="cgroup memory ceiling for the job (MemoryMax / memory.max)",
    )
    run.add_argument(
        "--pids-max",
        type=int,
        default=None,
        help="cgroup task ceiling for the job (TasksMax / pids.max)",
    )
    run.add_argument(
        "--cpuset-cpus",
        default=None,
        metavar="CPUS",
        help="allowed CPU list for the job (AllowedCPUs / cpuset.cpus), e.g. 0-7",
    )
    run.add_argument(
        "--queue",
        action="store_true",
        help="if admission is denied, enqueue durably and wait (priority rank then FIFO)",
    )
    run.add_argument(
        "--queue-timeout",
        type=float,
        default=None,
        metavar="S",
        help="max seconds to wait in the queue before expiry (default: no limit)",
    )
    run.add_argument(
        "--queue-db",
        metavar="PATH",
        default=None,
        help="queue database path (default: store sibling queue.db)",
    )
    run.add_argument(
        "--auto-port",
        action="store_true",
        help="allocate a lease-scoped free loopback port and substitute {port} in argv/--ready-url",
    )
    run.add_argument(
        "--port-range",
        default="8080-8189",
        metavar="START-END",
        help="port range for --auto-port (default: 8080-8189)",
    )
    run.add_argument(
        "--port-store",
        metavar="PATH",
        default=None,
        help="port reservation store path (default: store sibling ports.json)",
    )
    run.add_argument(
        "--ready-url",
        metavar="URL",
        default=None,
        help="loopback HTTP readiness URL (2xx = ready); readiness_failed if not ready in time",
    )
    run.add_argument(
        "--ready-timeout",
        type=float,
        default=30.0,
        metavar="S",
        help="seconds to wait for --ready-url (default: 30)",
    )
    run.add_argument(
        "--allow-mixed-vendor",
        action="store_true",
        help="allow a multi-GPU placement spanning vendors (device masking is then advisory)",
    )
    run.add_argument("--pp-tok-s", type=float, default=None, help="observed prompt tok/s")
    run.add_argument("--tg-tok-s", type=float, default=None, help="observed generation tok/s")
    run.add_argument("--policy", metavar="FILE", default=None, help="TOML policy file")
    run.add_argument(
        "--receipt-out",
        metavar="PATH",
        default=None,
        help="write signed audit receipt (JSON/.jsonl; not proof of execution)",
    )

    doctor = sub.add_parser("doctor", help="check lease store health")
    _add_store_args(doctor)
    doctor.add_argument(
        "--fix", action="store_true", help="reap stale leases and quarantine corrupt files"
    )
    doctor.add_argument("--json", action="store_true")
    doctor.add_argument(
        "--containment",
        action="store_true",
        help="also report available containment enforcement (systemd --user / cgroupfs / none)",
    )
    doctor.add_argument(
        "--engines",
        action="store_true",
        help="also report detected engine binaries (llama-server, llama-cli, sd-cli) and flag-cache state",
    )
    doctor.add_argument(
        "--engine-cache",
        metavar="PATH",
        default=None,
        help="engine capability cache path for --engines (default: state dir engine-capabilities.json)",
    )

    calibrate = sub.add_parser(
        "calibrate",
        aliases=["stats"],
        help="summarize opt-in telemetry and suggest reserve/thermal adjustments",
    )
    calibrate.add_argument("--telemetry", metavar="PATH", default=None)
    calibrate.add_argument("--config", metavar="FILE", default=None)
    calibrate.add_argument("--window", type=int, default=50)
    calibrate.add_argument(
        "--commit",
        action="store_true",
        help="merge observed per-workload peak VRAM into the local calibration state file",
    )
    calibrate.add_argument(
        "--calibration",
        metavar="PATH",
        default=None,
        help="calibration state file for --commit (default: state dir calibration.json)",
    )
    calibrate.add_argument("--json", action="store_true")

    queue = sub.add_parser("queue", help="inspect or cancel the durable admission queue")
    queue_sub = queue.add_subparsers(dest="queue_action", required=True)
    queue_status = queue_sub.add_parser("status", help="show queue head, counts and entries")
    _add_store_args(queue_status)
    queue_status.add_argument(
        "--db",
        metavar="PATH",
        default=None,
        help="queue database path (default: store sibling queue.db)",
    )
    queue_status.add_argument("--json", action="store_true")
    queue_cancel = queue_sub.add_parser("cancel", help="cancel a still-queued entry")
    queue_cancel.add_argument("entry_id")
    _add_store_args(queue_cancel)
    queue_cancel.add_argument("--db", metavar="PATH", default=None)
    queue_cancel.add_argument("--reason", default="manual")
    queue_cancel.add_argument("--json", action="store_true")

    comfy = sub.add_parser(
        "comfyui", help="local ComfyUI adapter: submit an API-format workflow and poll /history"
    )
    comfy_sub = comfy.add_subparsers(dest="comfyui_action", required=True)
    comfy_submit = comfy_sub.add_parser("submit", help="POST workflow to ComfyUI /prompt")
    comfy_submit.add_argument("workflow", help="ComfyUI API-format workflow JSON file")
    comfy_submit.add_argument(
        "--url", default=DEFAULT_COMFYUI_URL, help="ComfyUI base URL (loopback only)"
    )
    comfy_submit.add_argument("--timeout", type=float, default=300.0)
    comfy_submit.add_argument("--poll-interval", type=float, default=0.5)
    comfy_submit.add_argument(
        "--no-wait", action="store_true", help="return right after /prompt without polling history"
    )
    comfy_submit.add_argument("--json", action="store_true")

    keygen = sub.add_parser(
        "keygen", help="generate a 0600 Ed25519 receipt-signing seed file and print its public key"
    )
    keygen.add_argument(
        "--out", metavar="PATH", required=True, help="new key file path (must not exist)"
    )
    keygen.add_argument("--json", action="store_true")

    anchor = sub.add_parser("anchor", help="create/verify/list append-only transparency anchors")
    anchor_sub = anchor.add_subparsers(dest="anchor_action", required=True)
    anchor_create = anchor_sub.add_parser(
        "create", help="append an anchor of the receipt log's current tail"
    )
    anchor_create.add_argument("--log", metavar="PATH", required=True)
    anchor_create.add_argument("--anchors", metavar="PATH", default=None)
    anchor_create.add_argument(
        "--key-file",
        metavar="PATH",
        default=None,
        help="Ed25519 seed file (0600) to sign the anchor",
    )
    anchor_create.add_argument("--json", action="store_true")
    anchor_verify = anchor_sub.add_parser(
        "verify", help="verify anchors against the log (prefix tails, truncation, signatures)"
    )
    anchor_verify.add_argument("--log", metavar="PATH", required=True)
    anchor_verify.add_argument("--anchors", metavar="PATH", default=None)
    anchor_verify.add_argument(
        "--public-key", metavar="HEX", default=None, help="pinned Ed25519 public key (64 hex)"
    )
    anchor_verify.add_argument("--require-signature", action="store_true")
    anchor_verify.add_argument("--json", action="store_true")
    anchor_list = anchor_sub.add_parser("list", help="list anchors in an anchors file")
    anchor_list.add_argument("--anchors", metavar="PATH", required=True)
    anchor_list.add_argument("--json", action="store_true")

    metrics = sub.add_parser(
        "metrics", help="print count-only metrics (Prometheus text, JSON snapshot or OTLP JSON)"
    )
    _add_store_args(metrics)
    metrics.add_argument("--queue-db", metavar="PATH", default=None)
    metrics.add_argument("--port-store", metavar="PATH", default=None)
    metrics.add_argument("--policy", metavar="FILE", default=None)
    metrics.add_argument(
        "--containment", action="store_true", help="probe and include containment backend"
    )
    metrics.add_argument("--format", choices=["prometheus", "json", "otlp"], default="prometheus")

    export_metrics = sub.add_parser(
        "export-metrics", help="push OTLP/HTTP JSON metrics to a collector endpoint"
    )
    _add_store_args(export_metrics)
    export_metrics.add_argument("--endpoint", metavar="URL", required=True)
    export_metrics.add_argument("--timeout", type=float, default=10.0, metavar="S")
    export_metrics.add_argument(
        "--allow-non-loopback",
        action="store_true",
        help="explicitly allow exporting to a non-loopback collector",
    )
    export_metrics.add_argument("--queue-db", metavar="PATH", default=None)
    export_metrics.add_argument("--port-store", metavar="PATH", default=None)
    export_metrics.add_argument("--policy", metavar="FILE", default=None)
    export_metrics.add_argument("--containment", action="store_true")
    export_metrics.add_argument("--json", action="store_true")

    mcp = sub.add_parser(
        "mcp", help="run the read-only stdio MCP server (JSON-RPC on stdin/stdout)"
    )
    _add_store_args(mcp)
    mcp.add_argument("--queue-db", metavar="PATH", default=None)
    mcp.add_argument("--policy", metavar="FILE", default=None)

    demo = sub.add_parser(
        "demo", help="run synthetic mixed-GPU demo scenarios (no live hardware/state)"
    )
    demo.add_argument("--json", action="store_true")

    serve = sub.add_parser(
        "serve",
        help=(
            "serve the hardened loopback-only HTTP API (set SILICON_SCHED_API_TOKEN to "
            "require a bearer token for /v1/verify-receipt signature checks)"
        ),
    )
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=11490)
    serve.add_argument("--topology", metavar="FILE")
    _add_store_args(serve)
    serve.add_argument("--policy", metavar="FILE", default=None, help="TOML policy file")
    serve.add_argument(
        "--allow-non-loopback",
        action="store_true",
        help="explicitly allow binding a non-loopback address",
    )

    verify_receipt = sub.add_parser(
        "verify-receipt", help="verify receipt hash, chain, seq and optional HMAC signature"
    )
    verify_receipt.add_argument("path", help="receipt JSON file or JSONL receipt log")
    verify_receipt.add_argument("--json", action="store_true")
    verify_receipt.add_argument(
        "--public-key",
        metavar="HEX",
        default=None,
        help="pinned Ed25519 public key (64 hex) for Ed25519-signed receipts",
    )
    verify_receipt.add_argument(
        "--require-signature",
        action="store_true",
        help="fail unless every receipt verifies with the HMAC key (authenticated)",
    )
    verify_receipt.add_argument(
        "--expected-count",
        type=int,
        default=None,
        help="fail if the log does not contain exactly this many receipts (tail-truncation check)",
    )
    verify_receipt.add_argument(
        "--expected-tail-hash",
        default=None,
        metavar="SHA256",
        help="fail if the last receipt hash differs from this externally anchored value",
    )

    replay = sub.add_parser(
        "replay", help="replay a receipt against current scheduler/policy (offline drift diff)"
    )
    replay.add_argument("receipt_path", help="receipt JSON file")
    replay.add_argument("--policy", metavar="FILE", default=None, help="current TOML policy file")
    replay.add_argument("--json", action="store_true")
    return parser


_HANDLERS = {
    "probe": _cmd_probe,
    "plan": _cmd_plan,
    "emit-cmd": _cmd_emit_cmd,
    "lease": _cmd_lease,
    "run": _cmd_run,
    "doctor": _cmd_doctor,
    "calibrate": _cmd_calibrate,
    "stats": _cmd_calibrate,
    "demo": _cmd_demo,
    "explain": _cmd_explain,
    "simulate": _cmd_simulate,
    "queue": _cmd_queue,
    "comfyui": _cmd_comfyui,
    "keygen": _cmd_keygen,
    "anchor": _cmd_anchor,
    "metrics": _cmd_metrics,
    "export-metrics": _cmd_export_metrics,
    "mcp": _cmd_mcp,
    "verify-receipt": _cmd_verify_receipt,
    "replay": _cmd_replay,
    "serve": _cmd_serve,
}


def _fail(code: int, message: str, as_json: bool) -> int:
    if as_json:
        print(
            json.dumps({"ok": False, "exit_code": code, "error": message}, sort_keys=True),
            file=sys.stderr,
        )
    else:
        print(f"error: {message}", file=sys.stderr)
    return code


def main(argv: Sequence[str] | None = None) -> int:
    raw = list(sys.argv[1:] if argv is None else argv)
    json_mode = "--json" in raw
    head, tail = raw, []
    if "--" in raw:
        index = raw.index("--")
        head, tail = raw[:index], raw[index + 1 :]
    parser = build_parser()
    try:
        try:
            args = parser.parse_args(head)
        except SystemExit as exc:  # --help / --version
            return int(exc.code) if isinstance(exc.code, int) else EXIT_OK
        vars(args)["cmd"] = tail
        handler = _HANDLERS[args.subcommand]
        return int(handler(args))
    except LeaseBusyError as exc:
        return _fail(EXIT_BUSY, str(exc), json_mode)
    except LeaseStoreError as exc:
        return _fail(EXIT_INPUT, str(exc), json_mode)
    except (
        CliError,
        ConfigError,
        ProbeError,
        MiniYamlError,
        EngineProbeError,
        QueueError,
        PortError,
        ComfyUIError,
        AnchorError,
        Ed25519Error,
        MetricsError,
        McpToolError,
        ValueError,
        OSError,
    ) as exc:
        return _fail(EXIT_INPUT, str(exc), json_mode)
    except LeaseError as exc:
        return _fail(EXIT_ERROR, str(exc), json_mode)
    except KeyboardInterrupt:
        print("interrupted", file=sys.stderr)
        return 130


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
