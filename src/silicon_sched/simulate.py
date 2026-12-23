"""Deterministic synthetic multi-job simulation.

Steps a short queue through a real :class:`LeaseManager` on an ephemeral store
(never the user's state directory) with a deterministic clock, deterministic
lease ids, and synthetic hardware. Proves:

* thermal backoff (a hot GPU is disqualified and the job reroutes),
* lease contention (active leases block a second job and it is rejected),
* cooldown preservation (failed admissions never touch the cooldown file),
* FP8 hard-guard rejection and GPU+RAM offload with the no-AVX-512 advisory.
"""

from __future__ import annotations

import json
import tempfile
from dataclasses import replace
from pathlib import Path
from typing import Any

from .demo import synthetic_topology
from .lease import LeaseManager
from .models import AdmissionDenied, Lease, Topology, Workload
from .profiles import get_preset
from .scheduler import plan_placement

CURRENT_HORIZON_MIN = 10.0


class _SimClock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


def _deterministic_lease_ids() -> Any:
    counter = {"n": 0}

    def next_id() -> str:
        counter["n"] += 1
        return f"lease-sim-{counter['n']:03d}"

    return next_id


def _with_temps(base: Topology, temps: dict[str, float]) -> Topology:
    gpus = tuple(replace(gpu, temp_c=temps.get(gpu.uuid, gpu.temp_c)) for gpu in base.gpus)
    return Topology(
        gpus=gpus,
        host=base.host,
        p2p_matrix=base.p2p_matrix,
        timestamp=base.timestamp,
    )


def _snapshot(path: Path) -> tuple[bytes | None, int | None, int | None]:
    if not path.exists():
        return None, None, None
    stat = path.stat()
    return path.read_bytes(), stat.st_mtime_ns, stat.st_ino


def _cooldown_marker_count(manager: LeaseManager) -> int:
    path = manager.cooldown_path
    if not path.exists():
        return 0
    data = json.loads(path.read_text(encoding="utf-8"))
    markers = data.get("markers", [])
    return len(markers) if isinstance(markers, list) else 0


def _fp8_workload() -> Workload:
    return Workload.from_dict(
        {
            "id": "fp8-hard-guard",
            "kind": "llm",
            "priority": "interactive",
            "vram_required_mib": 13000,
            "requires_dtypes": ["fp8"],
            "requires_flash_attn": True,
            "allow_multi_gpu": False,
            "preferred_mem_class": "hbm",
            "max_temp_c": 85.0,
            "ttl_s": 1800,
            "tags": ["fp8", "hard-guard"],
        }
    )


def _flat_reasons(receipt_rejected: tuple[dict[str, Any], ...]) -> list[str]:
    return [str(reason) for entry in receipt_rejected for reason in entry.get("reasons", [])]


def _run_step(
    *,
    step: str,
    description: str,
    workload: Workload,
    base: Topology,
    temps: dict[str, float],
    manager: LeaseManager,
    clock: _SimClock,
    heat_c: dict[str, float] | None = None,
    duration_s: float = 0.0,
    release_after: bool = False,
) -> dict[str, Any]:
    topology = _with_temps(base, temps)
    before = _snapshot(manager.cooldown_path)
    pre_active = manager.active_leases()
    pre_receipt = plan_placement(topology, workload, pre_active, horizon_min=CURRENT_HORIZON_MIN)
    result = manager.acquire(workload, topology)
    if isinstance(result, Lease):
        lease = result
        selected = list(lease.uuids)
        heat = heat_c or {}
        for uuid in selected:
            temps[uuid] = round(min(temps.get(uuid, 50.0) + float(heat.get(uuid, 0.0)), 105.0), 1)
        clock.now = round(clock.now + duration_s, 3)
        released = False
        if release_after:
            released = manager.release(lease.lease_id, reason="simulation_complete", healthy=True)
        after = _snapshot(manager.cooldown_path)
        names = {gpu.uuid: gpu.name for gpu in base.gpus}
        rejected_flat = _flat_reasons(pre_receipt.rejected_candidates)
        thermal_reroute = any("temperature" in reason.lower() for reason in rejected_flat)
        report: dict[str, Any] = {
            "step": step,
            "description": description,
            "workload": workload.id,
            "action": "admitted",
            "mode": pre_receipt.mode,
            "selected_uuids": selected,
            "selected_names": [names.get(uuid, uuid) for uuid in selected],
            "lease_id": lease.lease_id,
            "released": released,
            "duration_s": duration_s,
            "sim_time_s": clock.now,
            "cooldown_changed": after != before,
            "cooldown_preserved": None,
            "thermal_reroute": thermal_reroute,
            "reasons": [],
            "advice": "",
            "cpu_offload_recommended": pre_receipt.cpu_offload_recommended,
            "cpu_offload_note": pre_receipt.cpu_offload_note,
            "gpu_temps_c": {uuid: temps[uuid] for uuid in sorted(temps)},
        }
        return report

    denied = result if isinstance(result, AdmissionDenied) else None
    after = _snapshot(manager.cooldown_path)
    reasons = (
        list(denied.reasons)
        if denied is not None
        else _flat_reasons(pre_receipt.rejected_candidates)
    )
    advice = denied.advice if denied is not None else pre_receipt.advice
    return {
        "step": step,
        "description": description,
        "workload": workload.id,
        "action": "rejected",
        "mode": "rejected",
        "selected_uuids": [],
        "selected_names": [],
        "lease_id": None,
        "released": False,
        "duration_s": 0.0,
        "sim_time_s": clock.now,
        "cooldown_changed": after != before,
        "cooldown_preserved": after == before,
        "thermal_reroute": False,
        "reasons": reasons,
        "advice": advice,
        "cpu_offload_recommended": False,
        "cpu_offload_note": "",
        "gpu_temps_c": {uuid: temps[uuid] for uuid in sorted(temps)},
    }


def run_simulation() -> dict[str, Any]:
    """Run the deterministic synthetic queue; returns a JSON-serializable report."""
    base = synthetic_topology()
    names = {gpu.uuid: gpu.name for gpu in base.gpus}
    v100 = "GPU-synth-v100-16g"
    p40 = "GPU-synth-p40-24g"
    rtx = "GPU-synth-rtx3060-12g"
    temps: dict[str, float] = {gpu.uuid: gpu.temp_c for gpu in base.gpus}
    clock = _SimClock()
    steps: list[dict[str, Any]] = []

    with tempfile.TemporaryDirectory(prefix="silicon-sched-sim-") as tmp:
        store = Path(tmp) / "leases.json"
        manager = LeaseManager(
            store,
            now_fn=clock,
            is_pid_alive=lambda _pid: True,
            lease_id_factory=_deterministic_lease_ids(),
        )
        steps.append(
            _run_step(
                step="warmup-image",
                description="image GGUF runs on P40-class card and releases healthy",
                workload=get_preset("image-gguf-safe"),
                base=base,
                temps=temps,
                manager=manager,
                clock=clock,
                heat_c={p40: 10.0},
                duration_s=30.0,
                release_after=True,
            )
        )
        steps.append(
            _run_step(
                step="long-agent-64k",
                description="64K LLM holds a long lease on the HBM2 card and heats it",
                workload=get_preset("agent-64k"),
                base=base,
                temps=temps,
                manager=manager,
                clock=clock,
                heat_c={v100: 34.0},
                duration_s=60.0,
                release_after=False,
            )
        )
        steps.append(
            _run_step(
                step="agent-64k-thermal-backoff",
                description="next 64K job sees the hot/leased card and reroutes to the P40",
                workload=get_preset("agent-64k"),
                base=base,
                temps=temps,
                manager=manager,
                clock=clock,
                heat_c={p40: 8.0},
                duration_s=20.0,
                release_after=True,
            )
        )
        steps.append(
            _run_step(
                step="image-hold",
                description="image job takes the P40 lease and heats it while holding",
                workload=get_preset("image-gguf-safe"),
                base=base,
                temps=temps,
                manager=manager,
                clock=clock,
                heat_c={p40: 16.0},
                duration_s=40.0,
                release_after=False,
            )
        )
        steps.append(
            _run_step(
                step="agent-contention",
                description="new 64K job blocked by active leases (contention rejection)",
                workload=get_preset("agent-64k"),
                base=base,
                temps=temps,
                manager=manager,
                clock=clock,
            )
        )
        steps.append(
            _run_step(
                step="fp8-hard-guard",
                description="FP8 job rejected by hard capability guard",
                workload=_fp8_workload(),
                base=base,
                temps=temps,
                manager=manager,
                clock=clock,
            )
        )
        steps.append(
            _run_step(
                step="moe-ram-offload",
                description="oversized MoE falls back to GPU+RAM offload on the remaining card",
                workload=get_preset("moe-ram-offload"),
                base=base,
                temps=temps,
                manager=manager,
                clock=clock,
                heat_c={rtx: 6.0},
                duration_s=120.0,
                release_after=True,
            )
        )
        # Cleanup: release remaining simulation leases (explicit healthy hook).
        cleanup_released: list[str] = []
        for lease in manager.active_leases():
            if manager.release(lease.lease_id, reason="simulation_end", healthy=True):
                cleanup_released.append(lease.lease_id)
        clock.now = round(clock.now + 1.0, 3)
        marker_count = _cooldown_marker_count(manager)
        active_left = len(manager.active_leases())

    admitted_steps = [step for step in steps if step["action"] == "admitted"]
    rejected_steps = [step for step in steps if step["action"] == "rejected"]
    thermal_backoff = any(
        step["action"] == "admitted" and bool(step.get("thermal_reroute")) for step in steps
    )
    lease_contention = False
    fp8_rejected = False
    moe_offload = False
    for step in steps:
        if step["action"] == "rejected":
            joined = " ".join(step["reasons"]).lower()
            if "active leases" in joined or "no usable vram" in joined:
                lease_contention = True
            if "fp8" in joined:
                fp8_rejected = True
        elif step["mode"] == "gpu_plus_ram_offload" and "AVX-512" in str(
            step.get("cpu_offload_note", "")
        ):
            moe_offload = True
    cooldown_ok = all(bool(step["cooldown_preserved"]) for step in rejected_steps)
    proof = {
        "thermal_backoff_observed": thermal_backoff,
        "lease_contention_observed": lease_contention,
        "fp8_rejected_observed": fp8_rejected,
        "moe_offload_observed": moe_offload,
        "cooldown_preserved_through_rejections": cooldown_ok,
        "rejected_steps": len(rejected_steps),
        "admitted_steps": len(admitted_steps),
        "cooldown_markers_from_healthy_releases": marker_count,
        "cleanup_released_leases": cleanup_released,
        "active_leases_after_cleanup": active_left,
    }
    ok = (
        proof["thermal_backoff_observed"]
        and proof["lease_contention_observed"]
        and proof["fp8_rejected_observed"]
        and proof["moe_offload_observed"]
        and proof["cooldown_preserved_through_rejections"]
        and marker_count > 0
        and active_left == 0
    )
    return {
        "ok": ok,
        "topology": "synthetic",
        "gpu_names": names,
        "sim_time_s": clock.now,
        "steps": steps,
        "proof": proof,
    }


def format_simulation(report: dict[str, Any]) -> str:
    """Human-readable simulation transcript."""
    lines: list[str] = [
        "silicon-sched simulate (synthetic mixed-GPU rig; deterministic queue)",
        "identifiers are synthetic; ephemeral lease store is discarded after run",
        "",
    ]
    for step in report["steps"]:
        action = "ADMITTED" if step["action"] == "admitted" else "REJECTED"
        targets = ", ".join(step.get("selected_names") or step.get("selected_uuids") or ["-"])
        lines.append(
            f"[{action}] {step['step']} ({step['workload']}): mode={step['mode']} "
            f"targets={targets} t={step['sim_time_s']:.0f}s"
        )
        if step["action"] == "admitted":
            if step["lease_id"]:
                lines.append(
                    f"  lease={step['lease_id']} released={'yes' if step['released'] else 'no'} "
                    f"cooldown_changed={'yes' if step['cooldown_changed'] else 'no'}"
                )
            if step.get("cpu_offload_note"):
                lines.append(f"  note: {step['cpu_offload_note']}")
        else:
            lines.append(
                "  cooldown_preserved="
                f"{'yes' if step['cooldown_preserved'] else 'NO'}"
                f" reasons={len(step['reasons'])}"
            )
            for reason in step["reasons"][:3]:
                lines.append(f"  - {reason}")
        temps = ", ".join(f"{uuid}={temp:.1f}C" for uuid, temp in step["gpu_temps_c"].items())
        lines.append(f"  temps: {temps}")
        lines.append("")
    proof = report["proof"]
    lines.append(
        "proof: thermal_backoff={thermal_backoff_observed} "
        "lease_contention={lease_contention_observed} "
        "fp8_rejected={fp8_rejected_observed} moe_offload={moe_offload_observed} "
        "cooldown_preserved={cooldown_preserved_through_rejections} "
        "cooldown_markers={cooldown_markers_from_healthy_releases}".format(**proof)
    )
    lines.append("simulate: " + ("ALL PROOFS PASS" if report["ok"] else "FAILED"))
    return "\n".join(lines)
