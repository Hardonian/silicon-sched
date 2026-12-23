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
import sys
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any, NoReturn

from . import __version__
from .api import LOOPBACK_HOSTS, make_server
from .codegen import CommandPlan, generate_command
from .config import Config, ConfigError, apply_config, load_config
from .demo import format_demo, run_demo
from .explain import build_explanation, format_explanation
from .lease import (
    DEFAULT_STORE_PATH,
    LeaseBusyError,
    LeaseError,
    LeaseManager,
    LeaseStoreError,
)
from .mini_yaml import MiniYamlError
from .models import AdmissionDenied, PlacementReceipt, Topology, Workload
from .probe import ProbeError, load_topology, load_workload, probe_live
from .profiles import PRESET_NAMES, get_preset
from .runner import default_telemetry, run_supervised
from .scheduler import DEFAULT_HORIZON_MIN, plan_placement
from .simulate import format_simulation, run_simulation
from .telemetry import TelemetryRecorder, device_alias, read_records, summarize_telemetry

EXIT_OK = 0
EXIT_ERROR = 1
EXIT_DENIED = 2
EXIT_BUSY = 3
EXIT_INPUT = 4


class CliError(RuntimeError):
    """User-facing CLI error (printed without a traceback; exit code 4)."""


class _Parser(argparse.ArgumentParser):
    def error(self, message: str) -> NoReturn:
        raise CliError(f"{message} (see --help)")


def _json_dump(payload: Any) -> str:
    return json.dumps(payload, indent=2, sort_keys=True)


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
    topology = load_topology(args.mock) if args.mock else probe_live()
    masked = not bool(args.show_uuids)
    display = _masked_topology(topology) if masked else topology
    if args.json:
        payload = display.to_dict()
        payload["identifiers"] = "masked" if masked else "raw"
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
    workload = _resolve_workload(args.workload, config)
    topology = _resolve_topology(args.topology, config)
    manager = LeaseManager(_resolve_store(args, config))
    horizon = _horizon_min(config)
    receipt = plan_placement(topology, workload, manager.active_leases(), horizon_min=horizon)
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
    if args.json:
        payload = receipt.to_dict()
        if command is not None:
            payload["command"] = command.to_dict()
        print(_json_dump(payload))
    else:
        print(format_receipt_text(receipt, explain=bool(args.explain)))
        if command is not None:
            if command.ok:
                print("")
                print(f"command: {command.shell_line}")
                for warning in command.warnings:
                    print(f"warning: {warning}", file=sys.stderr)
            else:
                print("command: REFUSED")
                for reason in command.refusal_reasons:
                    print(f"  {reason}")
    ok = receipt.ok and (command is None or command.ok)
    return EXIT_OK if ok else EXIT_DENIED


def _cmd_emit_cmd(args: argparse.Namespace) -> int:
    config = _optional_config(args)
    workload = _resolve_workload(args.workload, config)
    topology = _resolve_topology(args.topology, config)
    manager = LeaseManager(_resolve_store(args, config))
    horizon = _horizon_min(config)
    receipt = plan_placement(topology, workload, manager.active_leases(), horizon_min=horizon)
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
    )
    if args.json:
        payload = {
            "workload": workload.id,
            "placement_mode": receipt.mode,
            **command.to_dict(),
        }
        print(_json_dump(payload))
    elif command.ok:
        print(command.shell_line)
        for warning in command.warnings:
            print(f"warning: {warning}", file=sys.stderr)
    else:
        print("REFUSED: " + "; ".join(command.refusal_reasons), file=sys.stderr)
    return EXIT_OK if command.ok else EXIT_DENIED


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
    if action == "acquire":
        workload = _resolve_workload(args.workload, config)
        topology = _resolve_topology(args.topology, config)
        result = manager.acquire(
            workload,
            topology,
            command=args.command or "",
            wait_timeout_s=args.timeout,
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
                f"expires_at={result.expires_at:.0f}"
            )
        return EXIT_OK
    if action == "release":
        released = manager.release(args.lease_id, reason=args.reason)
        if not released:
            raise CliError(f"lease {args.lease_id!r} not found in {store}")
        print(_json_dump({"ok": True, "released": args.lease_id}))
        return EXIT_OK
    raise CliError(f"unknown lease action: {action!r}")


def _cmd_run(args: argparse.Namespace) -> int:
    config = _optional_config(args)
    workload = _resolve_workload(args.workload, config)
    topology = _resolve_topology(args.topology, config)
    manager = LeaseManager(_resolve_store(args, config))
    horizon = _horizon_min(config)
    if args.dry_run:
        receipt = plan_placement(topology, workload, manager.active_leases(), horizon_min=horizon)
        if args.json:
            print(_json_dump(receipt.to_dict()))
        else:
            print(format_receipt_text(receipt, explain=bool(args.explain)))
        return EXIT_OK if receipt.ok else EXIT_DENIED
    command = list(args.cmd)
    if not command:
        raise CliError("run requires a command after '--' (use --dry-run to only plan)")
    telemetry_path = args.telemetry or (config.defaults.telemetry if config else None)
    recorder = TelemetryRecorder(telemetry_path) if telemetry_path else None
    metrics_fn = None
    if args.pp_tok_s is not None or args.tg_tok_s is not None:
        pp_value: float | None = args.pp_tok_s
        tg_value: float | None = args.tg_tok_s

        def _metrics() -> tuple[float | None, float | None]:
            return pp_value, tg_value

        metrics_fn = _metrics
    result = run_supervised(
        command,
        workload,
        topology,
        manager,
        telemetry_fn=default_telemetry,
        poll_interval_s=args.poll_interval,
        grace_s=args.grace,
        max_seconds=args.max_seconds,
        telemetry_recorder=recorder,
        metrics_fn=metrics_fn,
    )
    if result.denied is not None:
        if args.json:
            print(_json_dump(result.denied.to_dict()))
        else:
            print(f"ADMISSION DENIED: {result.denied.advice or '; '.join(result.denied.reasons)}")
        return EXIT_DENIED
    payload = {
        "exit_code": result.exit_code,
        "lease_id": result.lease_id,
        "selected_uuids": list(result.selected_uuids),
        "stop_reason": result.stop_reason,
        "duration_s": result.duration_s,
        "released": result.released,
    }
    if args.json:
        print(_json_dump(payload))
    else:
        print(
            f"exit={result.exit_code} stop_reason={result.stop_reason} "
            f"lease={result.lease_id} released={'yes' if result.released else 'no'} "
            f"duration={result.duration_s:.2f}s"
        )
    if result.stop_reason == "spawn_error":
        return EXIT_INPUT
    if result.stop_reason == "timeout":
        return EXIT_BUSY
    if result.stop_reason in ("thermal_trip", "reserve_breach"):
        return 143
    return result.exit_code if 0 <= result.exit_code <= 255 else EXIT_ERROR


def _cmd_doctor(args: argparse.Namespace) -> int:
    config = _optional_config(args)
    manager = LeaseManager(_resolve_store(args, config))
    report = manager.doctor(fix=bool(args.fix))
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
    workload = _resolve_workload(args.workload, config)
    topology = _resolve_topology(args.topology, config)
    manager = LeaseManager(_resolve_store(args, config))
    data = build_explanation(
        topology,
        workload,
        manager.active_leases(),
        horizon_min=_horizon_min(config),
    )
    if args.json:
        print(_json_dump(data))
    else:
        print(format_explanation(data))
    return EXIT_OK if bool(data["ok"]) else EXIT_DENIED


def _cmd_simulate(args: argparse.Namespace) -> int:
    report = run_simulation()
    if args.json:
        print(_json_dump(report))
    else:
        print(format_simulation(report))
    return EXIT_OK if bool(report["ok"]) else EXIT_ERROR


def _cmd_serve(args: argparse.Namespace) -> int:
    config = _optional_config(args)
    topology = _resolve_topology(args.topology, config)
    manager = LeaseManager(_resolve_store(args, config))
    server = make_server(
        args.host,
        args.port,
        topology,
        manager,
        allow_non_loopback=bool(args.allow_non_loopback),
        horizon_min=_horizon_min(config),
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
            "Capability-aware, thermal-slope-aware, crash-proof scheduler for "
            "mixed multi-GPU + big-RAM AI rigs."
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
        choices=["llama", "sdcli"],
        default="llama",
        help="command engine for --emit-cmd (default: llama)",
    )

    emit = sub.add_parser("emit-cmd", help="emit a llama.cpp / sd-cli command for a workload")
    _add_workload_arg(emit)
    emit.add_argument("--topology", metavar="FILE")
    _add_store_args(emit)
    emit.add_argument("--model", metavar="PATH", default=None)
    emit.add_argument("--binary", choices=["llama-server", "llama-cli"], default="llama-server")
    emit.add_argument(
        "--engine",
        choices=["llama", "sdcli"],
        default="llama",
        help="llama = llama-server/llama-cli (default); sdcli = sd-cli for image workloads",
    )
    emit.add_argument("--host", default="127.0.0.1")
    emit.add_argument("--port", type=int, default=8080)
    emit.add_argument("--json", action="store_true")

    explain = sub.add_parser(
        "explain", help="explain a placement: per-device scores, rejections, VRAM budget"
    )
    _add_workload_arg(explain)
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
    lease_acquire.add_argument("--command", default="", help="command annotation for the audit log")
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
    run.add_argument("--pp-tok-s", type=float, default=None, help="observed prompt tok/s")
    run.add_argument("--tg-tok-s", type=float, default=None, help="observed generation tok/s")

    doctor = sub.add_parser("doctor", help="check lease store health")
    _add_store_args(doctor)
    doctor.add_argument(
        "--fix", action="store_true", help="reap stale leases and quarantine corrupt files"
    )
    doctor.add_argument("--json", action="store_true")

    calibrate = sub.add_parser(
        "calibrate",
        aliases=["stats"],
        help="summarize opt-in telemetry and suggest reserve/thermal adjustments",
    )
    calibrate.add_argument("--telemetry", metavar="PATH", default=None)
    calibrate.add_argument("--config", metavar="FILE", default=None)
    calibrate.add_argument("--window", type=int, default=50)
    calibrate.add_argument("--json", action="store_true")

    demo = sub.add_parser(
        "demo", help="run synthetic mixed-GPU demo scenarios (no live hardware/state)"
    )
    demo.add_argument("--json", action="store_true")

    serve = sub.add_parser("serve", help="serve the loopback-only HTTP API")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=11490)
    serve.add_argument("--topology", metavar="FILE")
    _add_store_args(serve)
    serve.add_argument(
        "--allow-non-loopback",
        action="store_true",
        help="explicitly allow binding a non-loopback address",
    )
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
    except (CliError, ConfigError, ProbeError, MiniYamlError, ValueError, OSError) as exc:
        return _fail(EXIT_INPUT, str(exc), json_mode)
    except LeaseError as exc:
        return _fail(EXIT_ERROR, str(exc), json_mode)
    except KeyboardInterrupt:
        print("interrupted", file=sys.stderr)
        return 130


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
