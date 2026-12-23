"""Synthetic demo & masked-probe tests (S12 gate)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from silicon_sched.cli import main
from silicon_sched.demo import format_demo, run_demo, synthetic_topology


def test_run_demo_all_scenarios_pass() -> None:
    report = run_demo()
    assert report["ok"] is True
    assert report["topology"] == "synthetic"
    steps = {step["name"]: step for step in report["steps"]}
    assert set(steps) == {
        "fp8-rejection",
        "image-gguf-safe",
        "agent-64k",
        "moe-ram-offload",
        "policy-remote-endpoint-denied",
        "receipt-chain-verified",
    }
    assert all(step["passed"] for step in report["steps"])

    fp8 = steps["fp8-rejection"]
    assert fp8["receipt"]["ok"] is False
    assert fp8["receipt"]["mode"] == "rejected"
    assert "fp8" in fp8["receipt"]["advice"]

    image = steps["image-gguf-safe"]
    assert image["receipt"]["mode"] == "single_gpu"
    assert image["receipt"]["selected_uuids"] == ["GPU-synth-p40-24g"]
    assert image["command"]["ok"] is True
    assert "--cache-ram" in image["command"]["argv"]

    agent = steps["agent-64k"]
    assert agent["receipt"]["selected_uuids"] == ["GPU-synth-v100-16g"]
    assert agent["command"]["mtp_enabled"] is False
    assert any("PP regression" in warning for warning in agent["command"]["warnings"])

    moe = steps["moe-ram-offload"]
    assert moe["receipt"]["mode"] == "gpu_plus_ram_offload"
    assert moe["receipt"]["cpu_offload_recommended"] is True
    assert "AVX-512" in moe["receipt"]["cpu_offload_note"]
    assert "--n-cpu-moe" in moe["command"]["argv"]
    assert any("AVX-512" in warning for warning in moe["command"]["warnings"])

    policy_step = steps["policy-remote-endpoint-denied"]
    assert policy_step["receipt"] is None and policy_step["command"] is None
    decision = policy_step["extra"]["policy_decision"]
    assert decision["allowed"] is False
    assert any(violation["rule"] == "privacy_tier" for violation in decision["violations"])
    assert any("local_only" in violation["message"] for violation in decision["violations"])

    chain_step = steps["receipt-chain-verified"]
    assert chain_step["receipt"] is None
    assert chain_step["extra"]["chain_valid"] is True
    assert chain_step["extra"]["receipts_checked"] == 2
    assert chain_step["extra"]["signatures_verified"] == 2
    assert chain_step["extra"]["errors"] == []
    json.dumps(report)


def test_synthetic_topology_has_no_pci_bdf_or_real_ids() -> None:
    topology = synthetic_topology()
    for gpu in topology.gpus:
        assert gpu.uuid.startswith("GPU-synth-")
        assert gpu.pci_bus_id.startswith("synth-pci-")
    assert topology.host.has_avx512 is False


def test_format_demo_contains_expected_sections() -> None:
    text = format_demo(run_demo())
    assert text.count("[PASS]") == 6
    assert "identifiers are synthetic" in text
    assert "ALL SCENARIOS PASS" in text
    assert "AVX-512" in text
    assert "policy-remote-endpoint-denied" in text
    assert "receipt-chain-verified" in text


def test_cli_demo_success_and_no_files(
    capsys: pytest.CaptureFixture[str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    code = main(["demo"])
    captured = capsys.readouterr()
    assert code == 0
    assert "ALL SCENARIOS PASS" in captured.out
    assert captured.err == ""
    assert list(tmp_path.iterdir()) == []

    code = main(["demo", "--json"])
    captured = capsys.readouterr()
    assert code == 0
    payload = json.loads(captured.out)
    assert payload["ok"] is True
    assert len(payload["steps"]) == 6


def test_cli_demo_never_probes_live_hardware(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    def explode() -> object:
        raise RuntimeError("live probe must not be called by demo")

    monkeypatch.setattr("silicon_sched.cli.probe_live", explode)
    code = main(["demo", "--json"])
    captured = capsys.readouterr()
    assert code == 0
    assert json.loads(captured.out)["ok"] is True


def test_cli_probe_masks_identifiers_by_default(capsys: pytest.CaptureFixture[str]) -> None:
    from conftest import EXAMPLES

    fixture = str(EXAMPLES / "frankenstein_3gpu_no_p2p.json")
    code = main(["probe", "--mock", fixture])
    captured = capsys.readouterr()
    assert code == 0
    assert "GPU-synth-v100-16g" not in captured.out
    assert "synth-pci-0001" not in captured.out
    assert "dev-" in captured.out
    assert "identifiers: masked" in captured.out

    code = main(["probe", "--mock", fixture, "--json"])
    captured = capsys.readouterr()
    payload = json.loads(captured.out)
    assert payload["identifiers"] == "masked"
    assert len(payload["gpus"]) == 3
    assert all(gpu["uuid"].startswith("dev-") for gpu in payload["gpus"])
    assert all(gpu["pci_bus_id"] == "masked" for gpu in payload["gpus"])
    assert "GPU-synth-v100-16g" not in captured.out
    assert "synth-pci-0001" not in captured.out

    code = main(["probe", "--mock", fixture, "--show-uuids"])
    captured = capsys.readouterr()
    assert code == 0
    assert "GPU-synth-v100-16g" in captured.out
    assert "identifiers: raw" in captured.out
