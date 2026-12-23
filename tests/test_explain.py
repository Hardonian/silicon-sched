"""Explainability and simulation tests (S15 gate)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from conftest import EXAMPLES
from silicon_sched.cli import main
from silicon_sched.explain import (
    build_explanation,
    compute_vram_budget,
    format_explanation,
)
from silicon_sched.models import Lease, Workload
from silicon_sched.probe import load_topology
from silicon_sched.profiles import get_preset
from silicon_sched.simulate import format_simulation, run_simulation

FRANKENSTEIN = str(EXAMPLES / "frankenstein_3gpu_no_p2p.json")
MULTIGPU = str(EXAMPLES / "multi_gpu_hetero_no_p2p.json")
MULTI_GPU_SPLIT = str(EXAMPLES / "workloads" / "multi-gpu-split.json")
FP8_WORKLOAD = str(EXAMPLES / "workloads" / "fp8-llm.json")


def test_explain_single_gpu_image_budget_and_devices() -> None:
    topology = load_topology(FRANKENSTEIN)
    data = build_explanation(topology, get_preset("image-gguf-safe"))
    assert data["explanation_version"] == 1
    assert data["ok"] is True
    assert data["mode"] == "single_gpu"
    assert data["selected_uuids"] == ["GPU-synth-p40-24g"]
    assert data["p2p_penalty"] == 0.0
    budget = data["vram_budget"]
    assert budget["required_mib"] == 9000
    assert budget["kv_cache_mib"] == 0
    assert budget["compute_buffer_mib"] == 450
    assert budget["weights_mib"] == 8550
    assert budget["reserve_mib"] == 512
    assert budget["total_mib"] == 9000 + 512
    assert budget["heuristic"] is True
    devices = {device["uuid"]: device for device in data["devices"]}
    p40 = devices["GPU-synth-p40-24g"]
    assert p40["selected"] is True and p40["status"] == "selected"
    assert p40["eligible"] is True
    assert p40["score"] is not None
    assert set(p40["components"]) == {
        "bandwidth",
        "capacity",
        "tensor",
        "display",
        "thermal_headroom",
        "thermal_slope",
        "mem_class",
    }
    assert p40["rejection_reasons"] == []
    assert p40["bandwidth_tier"] in ("moderate", "high")
    v100 = devices["GPU-synth-v100-16g"]
    assert v100["selected"] is False and v100["status"] == "rejected"
    assert v100["score"] is not None  # eligible but outscored
    assert v100["rejection_reasons"]
    assert v100["usable_vram_mib"] == 15000 - 512
    assert p40["projected_temp_c"] == 43.0
    json.dumps(data)


def test_explain_multi_gpu_p2p_penalty_and_split_components() -> None:
    topology = load_topology(MULTIGPU)
    workload = Workload.from_dict(json.loads(Path(MULTI_GPU_SPLIT).read_text(encoding="utf-8")))
    data = build_explanation(topology, workload)
    assert data["mode"] == "multi_gpu_split"
    assert len(data["selected_uuids"]) == 3
    assert len(data["layer_split_ratios"]) == 3
    assert data["p2p_penalty"] == -120.0  # 3 no-P2P pairs x -40
    assert any(
        entry.get("option") == "multi_gpu_split" and entry.get("p2p_penalty") == -120.0
        for entry in data["score_breakdown"]
    )
    assert data["vram_budget"]["reserve_mib"] == 3 * 512
    assert data["vram_budget"]["kv_cache_mib"] == 9600
    assert data["vram_budget"]["compute_buffer_mib"] == 2400
    assert data["vram_budget"]["weights_mib"] == 48000 - 9600 - 2400
    text = format_explanation(data)
    assert "p2p penalty: -120.0" in text
    assert "layer split ratios:" in text
    assert "weights=" in text and "kv_cache=" in text
    assert text.count("[SELECTED]") == 3


def test_explain_rejected_fp8_has_exact_reasons() -> None:
    topology = load_topology(FRANKENSTEIN)
    fp8 = Workload.from_dict(json.loads(Path(FP8_WORKLOAD).read_text(encoding="utf-8")))
    data = build_explanation(topology, fp8)
    assert data["ok"] is False
    assert data["mode"] == "rejected"
    assert data["selected_uuids"] == []
    assert all(device["selected"] is False for device in data["devices"])
    p40 = next(device for device in data["devices"] if device["uuid"] == "GPU-synth-p40-24g")
    assert p40["eligible"] is False and p40["score"] is None and p40["components"] is None
    joined = " ".join(p40["rejection_reasons"]).lower()
    assert "fp8" in joined and "flashattention" in joined
    assert data["advice"]
    text = format_explanation(data)
    assert "REJECTED" in text and "rejection reasons:" in text and "advice:" in text


def test_explain_accounts_for_active_leases() -> None:
    topology = load_topology(FRANKENSTEIN)
    holder = Lease(
        lease_id="lease-test",
        workload_id="holder",
        priority="interactive",
        uuid_allocations={"GPU-synth-v100-16g": 14488},
        pid=1,
        started_at=0.0,
        ttl_s=3600,
    )
    data = build_explanation(topology, get_preset("agent-64k"), [holder])
    assert data["selected_uuids"] == ["GPU-synth-p40-24g"]
    v100 = next(device for device in data["devices"] if device["uuid"] == "GPU-synth-v100-16g")
    assert v100["usable_vram_mib"] == 0
    assert any("active leases" in reason for reason in v100["rejection_reasons"])


def test_compute_vram_budget_explicit_overrides_and_heuristic() -> None:
    topology = load_topology(FRANKENSTEIN)
    workload = Workload.from_dict(
        {
            "id": "explicit",
            "kind": "llm",
            "vram_required_mib": 10000,
            "requires_dtypes": ["fp16"],
            "kv_cache_vram_mib": 2500,
            "compute_buffer_mib": 700,
        }
    )
    budget = compute_vram_budget(workload, topology, ("GPU-synth-v100-16g",))
    assert budget["kv_cache_mib"] == 2500
    assert budget["compute_buffer_mib"] == 700
    assert budget["weights_mib"] == 6800
    assert budget["reserve_mib"] == 512
    assert budget["total_mib"] == 10512
    assert budget["heuristic"] is False

    heuristic = compute_vram_budget(get_preset("agent-64k"), topology, ())
    assert heuristic["heuristic"] is True
    assert heuristic["reserve_mib"] == 512  # min reserve across topology when none selected
    assert heuristic["compute_buffer_mib"] == 650
    assert heuristic["kv_cache_mib"] == 2600
    assert heuristic["weights_mib"] == 9750


def test_explain_cli_text_and_json(capsys: pytest.CaptureFixture[str], tmp_path: Path) -> None:
    store = str(tmp_path / "state" / "leases.json")
    code = main(
        [
            "explain",
            "image-gguf-safe",
            "--topology",
            FRANKENSTEIN,
            "--store",
            store,
        ]
    )
    captured = capsys.readouterr()
    assert code == 0
    assert "result: ADMITTED (mode=single_gpu)" in captured.out
    assert "vram budget (predicted):" in captured.out
    assert "[SELECTED] GPU-synth-p40-24g" in captured.out
    assert "[REJECTED] GPU-synth-v100-16g" in captured.out
    assert "components: bandwidth=" in captured.out
    assert "thermal_headroom=" in captured.out
    assert "GPU-synth-v100-16g" in captured.out

    code = main(
        [
            "explain",
            "image-gguf-safe",
            "--topology",
            FRANKENSTEIN,
            "--store",
            store,
            "--json",
        ]
    )
    captured = capsys.readouterr()
    assert code == 0
    payload = json.loads(captured.out)
    assert payload["ok"] is True
    assert len(payload["devices"]) == 3

    code = main(["explain", FP8_WORKLOAD, "--topology", FRANKENSTEIN, "--store", store])
    captured = capsys.readouterr()
    assert code == 2
    assert "REJECTED" in captured.out
    assert "fp8" in captured.out


def test_simulation_proofs_and_determinism(tmp_path: Path) -> None:
    report = run_simulation()
    proof = report["proof"]
    assert report["ok"] is True
    assert report["topology"] == "synthetic"
    assert proof["thermal_backoff_observed"] is True
    assert proof["lease_contention_observed"] is True
    assert proof["fp8_rejected_observed"] is True
    assert proof["moe_offload_observed"] is True
    assert proof["cooldown_preserved_through_rejections"] is True
    assert proof["admitted_steps"] == 5
    assert proof["rejected_steps"] == 2
    assert proof["cooldown_markers_from_healthy_releases"] == 5
    assert proof["active_leases_after_cleanup"] == 0
    steps = {step["step"]: step for step in report["steps"]}
    assert steps["agent-64k-thermal-backoff"]["action"] == "admitted"
    assert steps["agent-64k-thermal-backoff"]["thermal_reroute"] is True
    assert steps["agent-64k-thermal-backoff"]["selected_uuids"] == ["GPU-synth-p40-24g"]
    assert steps["long-agent-64k"]["selected_uuids"] == ["GPU-synth-v100-16g"]
    assert steps["long-agent-64k"]["gpu_temps_c"]["GPU-synth-v100-16g"] == 86.0
    for name in ("agent-contention", "fp8-hard-guard"):
        assert steps[name]["action"] == "rejected"
        assert steps[name]["cooldown_preserved"] is True
        assert steps[name]["cooldown_changed"] is False
    assert steps["moe-ram-offload"]["mode"] == "gpu_plus_ram_offload"
    assert "AVX-512" in steps["moe-ram-offload"]["cpu_offload_note"]
    # Deterministic: identical structure, ids, clock, and temps on a fresh run.
    assert json.dumps(report, sort_keys=True) == json.dumps(run_simulation(), sort_keys=True)
    # Ephemeral store is cleaned up: simulation leaves no files in tmp_path.
    assert list(tmp_path.iterdir()) == []


def test_simulation_human_and_cli(
    capsys: pytest.CaptureFixture[str],
) -> None:
    report = run_simulation()
    text = format_simulation(report)
    assert "ALL PROOFS PASS" in text
    assert "[ADMITTED]" in text and "[REJECTED]" in text
    assert "thermal_backoff=True" in text
    assert "cooldown_preserved=True" in text
    assert "AVX-512" in text
    assert "GPU-synth" in text

    code = main(["simulate"])
    captured = capsys.readouterr()
    assert code == 0
    assert "ALL PROOFS PASS" in captured.out

    code = main(["simulate", "--json"])
    captured = capsys.readouterr()
    assert code == 0
    payload = json.loads(captured.out)
    assert payload["ok"] is True
    assert payload["proof"]["cooldown_preserved_through_rejections"] is True
