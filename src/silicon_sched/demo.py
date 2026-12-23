"""Synthetic demo scenarios (no live hardware access, no host state writes).

``silicon-sched demo`` exercises the full planning + command-generation path
on an embedded mixed-GPU fixture (V100-class HBM2 + P40-class 24G + RTX
3060-class display card, no P2P, no AVX-512 host CPU).
"""

from __future__ import annotations

import secrets
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .codegen import CommandPlan, generate_command
from .models import GPUDevice, HostCPU, PlacementReceipt, Topology, Workload
from .policy import Policy, evaluate_policy
from .profiles import get_preset
from .receipts import ReceiptLog, build_receipt, verify_receipts
from .scheduler import plan_placement

V100_UUID = "GPU-synth-v100-16g"
P40_UUID = "GPU-synth-p40-24g"
RTX_UUID = "GPU-synth-rtx3060-12g"


def synthetic_topology() -> Topology:
    """Embedded synthetic mixed-GPU topology (never derived from live host)."""
    v100 = GPUDevice(
        uuid=V100_UUID,
        pci_bus_id="synth-pci-0001",
        name="Tesla V100-SXM2-16GB",
        compute_cap="7.0",
        vram_total_mib=16384,
        vram_free_mib=15000,
        temp_c=52.0,
        temp_limit_c=90.0,
        temp_slope_c_per_min=0.2,
        power_w=45.5,
        power_limit_w=300.0,
        bandwidth_gbs=900.0,
        mem_type="hbm2",
    )
    p40 = GPUDevice(
        uuid=P40_UUID,
        pci_bus_id="synth-pci-0002",
        name="Tesla P40",
        compute_cap="6.1",
        vram_total_mib=24576,
        vram_free_mib=23000,
        temp_c=42.0,
        temp_limit_c=86.0,
        temp_slope_c_per_min=0.1,
        power_w=47.7,
        power_limit_w=250.0,
        bandwidth_gbs=346.0,
        mem_type="gddr5",
    )
    rtx = GPUDevice(
        uuid=RTX_UUID,
        pci_bus_id="synth-pci-0003",
        name="NVIDIA GeForce RTX 3060",
        compute_cap="8.6",
        vram_total_mib=12288,
        vram_free_mib=11000,
        temp_c=50.0,
        temp_limit_c=93.0,
        temp_slope_c_per_min=0.3,
        power_w=15.8,
        power_limit_w=187.0,
        bandwidth_gbs=360.0,
        mem_type="gddr6",
        display_attached=True,
    )
    host = HostCPU(
        arch="x86_64",
        physical_cores=32,
        logical_cores=64,
        numa_nodes=1,
        has_avx512=False,
        ram_total_gb=256.0,
        ram_free_gb=200.0,
        ram_bandwidth_gbs=190.0,
    )
    p2p = {
        f"{P40_UUID}|{RTX_UUID}": "no_p2p",
        f"{P40_UUID}|{V100_UUID}": "no_p2p",
        f"{RTX_UUID}|{V100_UUID}": "no_p2p",
    }
    return Topology(
        gpus=(v100, p40, rtx),
        host=host,
        p2p_matrix=p2p,
        timestamp="synthetic-demo",
    )


def _fp8_demo_workload() -> Workload:
    return Workload.from_dict(
        {
            "id": "fp8-demo",
            "kind": "llm",
            "priority": "interactive",
            "vram_required_mib": 13000,
            "requires_dtypes": ["fp8"],
            "requires_flash_attn": True,
            "allow_multi_gpu": False,
            "preferred_mem_class": "hbm",
            "max_temp_c": 85.0,
            "ttl_s": 1800,
            "tags": ["demo", "fp8"],
        }
    )


@dataclass(frozen=True, slots=True)
class DemoStep:
    name: str
    expected: str
    passed: bool
    summary: str
    receipt: PlacementReceipt | None
    command: CommandPlan | None
    extra: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "name": self.name,
            "expected": self.expected,
            "passed": self.passed,
            "summary": self.summary,
            "receipt": self.receipt.to_dict() if self.receipt is not None else None,
            "command": self.command.to_dict() if self.command is not None else None,
        }
        if self.extra is not None:
            payload["extra"] = self.extra
        return payload


def _step(
    name: str,
    expected: str,
    workload: Workload,
    topology: Topology,
    *,
    expect_ok: bool,
    expect_mode: str,
    expect_uuid: str | None = None,
    expect_note: str | None = None,
    expect_flag: str | None = None,
    expect_warning: str | None = None,
) -> DemoStep:
    receipt = plan_placement(topology, workload)
    command: CommandPlan | None = None
    checks: list[bool] = [receipt.ok is expect_ok, receipt.mode == expect_mode]
    if expect_uuid is not None:
        checks.append(receipt.selected_uuids == (expect_uuid,))
    if expect_note is not None:
        checks.append(expect_note.lower() in receipt.cpu_offload_note.lower())
    if expect_ok:
        command = generate_command(receipt, workload, topology)
        checks.append(command.ok)
        if expect_flag is not None:
            checks.append(expect_flag in command.argv)
        if expect_warning is not None:
            checks.append(any(expect_warning in warning for warning in command.warnings))
    else:
        checks.append(
            any("fp8" in entry.get("reasons", [])[0] for entry in receipt.rejected_candidates)
        )
    passed = all(checks)
    selected_names = [
        entry["name"]
        for entry in receipt.score_breakdown
        if "name" in entry and entry.get("uuid") in receipt.selected_uuids
    ]
    if expect_ok:
        summary = f"mode={receipt.mode} selected={', '.join(selected_names) or 'none'}"
    else:
        summary = f"mode={receipt.mode} advice={receipt.advice}"
    return DemoStep(
        name=name,
        expected=expected,
        passed=passed,
        summary=summary,
        receipt=receipt,
        command=command,
    )


def _policy_remote_endpoint_step(topology: Topology) -> DemoStep:
    policy = Policy(privacy_tier="local_only")
    workload = get_preset("image-gguf-safe")
    placement = plan_placement(topology, workload)
    remote_url = "https://models.example.invalid/image.gguf"
    argv = ("llama-server", "-m", remote_url, "--host", "0.0.0.0")
    decision = evaluate_policy(
        policy,
        topology,
        workload,
        placement,
        model_path=remote_url,
        endpoint_host="0.0.0.0",
        argv=argv,
    )
    rules = sorted({violation.rule for violation in decision.violations})
    passed = (not decision.allowed) and "privacy_tier" in rules
    summary = (
        f"policy_allowed={decision.allowed} violations={len(decision.violations)} "
        f"rules={','.join(rules)}"
    )
    return DemoStep(
        name="policy-remote-endpoint-denied",
        expected="local_only policy refuses remote endpoint + remote model URL (exit code 2)",
        passed=passed,
        summary=summary,
        receipt=None,
        command=None,
        extra={"policy_decision": decision.to_dict()},
    )


def _receipt_chain_step(topology: Topology) -> DemoStep:
    workload = get_preset("image-gguf-safe")
    placement = plan_placement(topology, workload)
    command = generate_command(placement, workload, topology)
    policy = Policy(privacy_tier="local_only")
    decision = evaluate_policy(
        policy,
        topology,
        workload,
        placement,
        model_path=workload.model_path,
        argv=command.argv if command.ok else (),
    )
    key = secrets.token_hex(32)
    with tempfile.TemporaryDirectory(prefix="silicon-sched-demo-") as tmp:
        log = ReceiptLog(Path(tmp) / "receipts.jsonl")
        for index in range(2):
            document = build_receipt(
                topology=topology,
                workload=workload,
                receipt=placement,
                engine="llama",
                emitted_argv=command.argv if command.ok else (),
                policy_decision=decision,
                warnings=command.warnings,
                exit_code=0,
                duration_s=0.0,
                timestamp_utc=f"2026-01-01T00:00:0{index}Z",
                receipt_id=f"rcpt-demo-{index + 1:04d}",
            )
            log.append(document, signing_key=key)
        verified = verify_receipts(log.read_receipts(), key=key)
    del key  # never logged, stored, or returned
    passed = verified.ok and verified.receipts_checked == 2 and verified.signatures_verified == 2
    summary = (
        f"receipts={verified.receipts_checked} signatures_verified={verified.signatures_verified} "
        f"chain_valid={verified.ok}"
    )
    return DemoStep(
        name="receipt-chain-verified",
        expected="signed two-receipt chain verifies (canonical hash + prev chain + HMAC)",
        passed=passed,
        summary=summary,
        receipt=None,
        command=None,
        extra={
            "receipts_checked": verified.receipts_checked,
            "signatures_verified": verified.signatures_verified,
            "chain_valid": verified.ok,
            "errors": list(verified.errors),
        },
    )


def run_demo() -> dict[str, Any]:
    """Run the synthetic demo scenarios; returns a JSON-serializable report."""
    topology = synthetic_topology()
    steps = [
        _step(
            "fp8-rejection",
            "FP8 request rejected on Pascal/Volta/Ampere silicon (exit code 2)",
            _fp8_demo_workload(),
            topology,
            expect_ok=False,
            expect_mode="rejected",
        ),
        _step(
            "image-gguf-safe",
            "image GGUF routed to the 24G P40-class card (capacity headroom)",
            get_preset("image-gguf-safe"),
            topology,
            expect_ok=True,
            expect_mode="single_gpu",
            expect_uuid=P40_UUID,
            expect_flag="--cache-ram",
        ),
        _step(
            "agent-64k",
            "64K LLM routed to the V100-class HBM2 card (bandwidth + tensor cores)",
            get_preset("agent-64k"),
            topology,
            expect_ok=True,
            expect_mode="single_gpu",
            expect_uuid=V100_UUID,
            expect_warning="PP regression",
        ),
        _step(
            "moe-ram-offload",
            "oversized MoE falls back to GPU+RAM offload with no-AVX-512 warning",
            get_preset("moe-ram-offload"),
            topology,
            expect_ok=True,
            expect_mode="gpu_plus_ram_offload",
            expect_note="AVX-512",
            expect_flag="--n-cpu-moe",
            expect_warning="AVX-512",
        ),
        _policy_remote_endpoint_step(topology),
        _receipt_chain_step(topology),
    ]
    return {
        "ok": all(step.passed for step in steps),
        "topology": "synthetic",
        "steps": [step.to_dict() for step in steps],
    }


def format_demo(report: dict[str, Any]) -> str:
    """Human-readable demo report."""
    lines: list[str] = [
        "silicon-sched demo (synthetic mixed-GPU rig: V100-class + P40-class + RTX 3060-class)",
        "identifiers are synthetic; no live hardware or host state is touched",
        "",
    ]
    for step in report["steps"]:
        status = "PASS" if step["passed"] else "FAIL"
        lines.append(f"[{status}] {step['name']}: {step['expected']}")
        lines.append(f"  result: {step['summary']}")
        command = step.get("command")
        if command is not None and command.get("ok"):
            lines.append(f"  cmd: {command['shell_line']}")
            for warning in command.get("warnings", []):
                lines.append(f"  warn: {warning}")
        lines.append("")
    lines.append("demo: " + ("ALL SCENARIOS PASS" if report["ok"] else "FAILED"))
    return "\n".join(lines)
