"""argparse CLI for silicon-sched.

Exit codes: ``0`` OK, ``2`` admission denied / incompatible, ``1`` error.
No raw tracebacks for normal CLI usage.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any, NoReturn

from . import __version__
from .api import LOOPBACK_HOSTS, make_server
from .lease import DEFAULT_STORE_PATH, LeaseError, LeaseManager
from .mini_yaml import MiniYamlError
from .models import AdmissionDenied, PlacementReceipt, Topology, Workload
from .probe import ProbeError, load_topology, load_workload, probe_live
from .runner import default_telemetry, run_supervised
from .scheduler import plan_placement

EXIT_OK = 0
EXIT_ERROR = 1
EXIT_DENIED = 2


class CliError(RuntimeError):
    """User-facing CLI error (printed without a traceback)."""


class _Parser(argparse.ArgumentParser):
    def error(self, message: str) -> NoReturn:
        raise CliError(f"{message} (see --help)")


def _json_dump(payload: Any) -> str:
    return json.dumps(payload, indent=2, sort_keys=True)


def _resolve_topology(path: str | None) -> Topology:
    if path:
        return load_topology(path)
    return probe_live()


def _resolve_workload(spec: str) -> Workload:
    candidate = Path(spec)
    if candidate.is_file():
        return load_workload(candidate)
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
    raise CliError(f"workload {spec!r} is neither an existing file nor inline JSON")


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


def _cmd_probe(args: argparse.Namespace) -> int:
    topology = load_topology(args.mock) if args.mock else probe_live()
    if args.json:
        print(_json_dump(topology.to_dict()))
        return EXIT_OK
    host = topology.host
    print(f"timestamp: {topology.timestamp or 'static'}")
    print(
        f"host: {host.arch}, {host.physical_cores} cores/{host.logical_cores} threads, "
        f"{host.numa_nodes} NUMA, avx512={'yes' if host.has_avx512 else 'no'}, "
        f"RAM {host.ram_free_gb:.1f}/{host.ram_total_gb:.1f} GiB free"
    )
    print("gpus:")
    for gpu in topology.gpus:
        print(
            f"  {gpu.uuid} | {gpu.name} | sm_{gpu.compute_cap} | "
            f"{gpu.vram_free_mib}/{gpu.vram_total_mib} MiB free | "
            f"{gpu.temp_c:.0f}/{gpu.temp_limit_c:.0f} C | "
            f"{gpu.mem_type} {gpu.bandwidth_gbs:.0f} GB/s | "
            f"display={'yes' if gpu.display_attached else 'no'}"
        )
    if topology.p2p_matrix:
        print("p2p:")
        for key in sorted(topology.p2p_matrix):
            print(f"  {key}: {topology.p2p_matrix[key]}")
    else:
        print("p2p: no pairs")
    return EXIT_OK


def _cmd_plan(args: argparse.Namespace) -> int:
    workload = _resolve_workload(args.workload)
    topology = _resolve_topology(args.topology)
    manager = LeaseManager(args.store)
    receipt = plan_placement(topology, workload, manager.active_leases())
    if args.json:
        print(_json_dump(receipt.to_dict()))
    else:
        print(format_receipt_text(receipt, explain=bool(args.explain)))
    return EXIT_OK if receipt.ok else EXIT_DENIED


def _cmd_lease(args: argparse.Namespace) -> int:
    manager = LeaseManager(args.store)
    action = args.lease_action
    if action == "status":
        print(_json_dump(manager.status()))
        return EXIT_OK
    if action == "reap":
        reaped = manager.reap()
        print(_json_dump({"ok": True, "count": len(reaped), "reaped": reaped}))
        return EXIT_OK
    if action == "acquire":
        workload = _resolve_workload(args.workload)
        topology = _resolve_topology(args.topology)
        result = manager.acquire(workload, topology, command=args.command or "")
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
            raise CliError(f"lease {args.lease_id!r} not found in {args.store}")
        print(_json_dump({"ok": True, "released": args.lease_id}))
        return EXIT_OK
    raise CliError(f"unknown lease action: {action!r}")


def _cmd_run(args: argparse.Namespace) -> int:
    workload = _resolve_workload(args.workload)
    topology = _resolve_topology(args.topology)
    manager = LeaseManager(args.store)
    if args.dry_run:
        receipt = plan_placement(topology, workload, manager.active_leases())
        if args.json:
            print(_json_dump(receipt.to_dict()))
        else:
            print(format_receipt_text(receipt, explain=bool(args.explain)))
        return EXIT_OK if receipt.ok else EXIT_DENIED
    command = list(args.cmd)
    if not command:
        raise CliError("run requires a command after '--' (use --dry-run to only plan)")
    result = run_supervised(
        command,
        workload,
        topology,
        manager,
        telemetry_fn=default_telemetry,
        poll_interval_s=args.poll_interval,
        grace_s=args.grace,
        max_seconds=args.max_seconds,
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
    return result.exit_code if 0 <= result.exit_code <= 255 else EXIT_ERROR


def _cmd_doctor(args: argparse.Namespace) -> int:
    manager = LeaseManager(args.store)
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


def _cmd_serve(args: argparse.Namespace) -> int:
    topology = _resolve_topology(args.topology)
    manager = LeaseManager(args.store)
    server = make_server(
        args.host,
        args.port,
        topology,
        manager,
        allow_non_loopback=bool(args.allow_non_loopback),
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

    plan = sub.add_parser("plan", help="compute a placement receipt")
    plan.add_argument("workload", help="workload JSON/YAML file or inline JSON object")
    plan.add_argument("--topology", metavar="FILE", help="topology file (default: live probe)")
    plan.add_argument("--store", default=str(DEFAULT_STORE_PATH), help="lease store path")
    plan.add_argument("--explain", action="store_true", help="show scores and rejections")
    plan.add_argument("--json", action="store_true", help="emit JSON")

    lease = sub.add_parser("lease", help="inspect or manage GPU leases")
    lease_sub = lease.add_subparsers(dest="lease_action", required=True)
    lease_status = lease_sub.add_parser("status", help="show lease store snapshot")
    lease_status.add_argument("--store", default=str(DEFAULT_STORE_PATH))
    lease_status.add_argument("--json", action="store_true")
    lease_acquire = lease_sub.add_parser("acquire", help="acquire a lease for a workload")
    lease_acquire.add_argument("workload")
    lease_acquire.add_argument("--topology", metavar="FILE")
    lease_acquire.add_argument("--store", default=str(DEFAULT_STORE_PATH))
    lease_acquire.add_argument("--command", default="", help="command annotation for the audit log")
    lease_acquire.add_argument("--json", action="store_true")
    lease_release = lease_sub.add_parser(
        "release", help="release a lease and emit a lifecycle marker"
    )
    lease_release.add_argument("lease_id")
    lease_release.add_argument("--store", default=str(DEFAULT_STORE_PATH))
    lease_release.add_argument("--reason", default="manual")
    lease_release.add_argument("--json", action="store_true")
    lease_reap = lease_sub.add_parser("reap", help="reap dead-PID and TTL-expired leases")
    lease_reap.add_argument("--store", default=str(DEFAULT_STORE_PATH))
    lease_reap.add_argument("--json", action="store_true")

    run = sub.add_parser(
        "run", help="run a command under a lease: run <workload> [opts] -- <cmd...>"
    )
    run.add_argument("workload")
    run.add_argument("--topology", metavar="FILE")
    run.add_argument("--store", default=str(DEFAULT_STORE_PATH))
    run.add_argument("--dry-run", action="store_true", help="plan only; do not lease or spawn")
    run.add_argument("--explain", action="store_true")
    run.add_argument("--json", action="store_true")
    run.add_argument("--poll-interval", type=float, default=2.0)
    run.add_argument("--grace", type=float, default=5.0)
    run.add_argument("--max-seconds", type=float, default=None)

    doctor = sub.add_parser("doctor", help="check lease store health")
    doctor.add_argument("--store", default=str(DEFAULT_STORE_PATH))
    doctor.add_argument(
        "--fix", action="store_true", help="reap stale leases and quarantine corrupt files"
    )
    doctor.add_argument("--json", action="store_true")

    serve = sub.add_parser("serve", help="serve the loopback-only HTTP API")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8765)
    serve.add_argument("--topology", metavar="FILE")
    serve.add_argument("--store", default=str(DEFAULT_STORE_PATH))
    serve.add_argument(
        "--allow-non-loopback",
        action="store_true",
        help="explicitly allow binding a non-loopback address",
    )
    return parser


_HANDLERS = {
    "probe": _cmd_probe,
    "plan": _cmd_plan,
    "lease": _cmd_lease,
    "run": _cmd_run,
    "doctor": _cmd_doctor,
    "serve": _cmd_serve,
}


def main(argv: Sequence[str] | None = None) -> int:
    raw = list(sys.argv[1:] if argv is None else argv)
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
    except (CliError, ProbeError, LeaseError, MiniYamlError, ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_ERROR
    except KeyboardInterrupt:
        print("interrupted", file=sys.stderr)
        return 130


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
