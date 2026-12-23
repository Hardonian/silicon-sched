"""Supervised runner tests (S5 gate): env injection, trips, cleanup."""

from __future__ import annotations

import json
import sys
from dataclasses import replace
from pathlib import Path

import pytest

from conftest import make_gpu, make_topology, make_workload
from silicon_sched.lease import LeaseManager
from silicon_sched.models import GPUDevice, Topology, Workload
from silicon_sched.probe import ProbeError, ProbeOutcome
from silicon_sched.runner import default_telemetry, run_supervised

SINGLE: Topology = make_topology([make_gpu("GPU-run-a", vram_total_mib=12288, vram_free_mib=11000)])
WORKLOAD: Workload = make_workload(id="run-workload", vram_required_mib=2048, ttl_s=60)


def _manager(tmp_path: Path) -> LeaseManager:
    return LeaseManager(tmp_path / "state" / "leases.json")


def test_run_supervised_sets_cuda_visible_devices_and_releases(tmp_path: Path) -> None:
    manager = _manager(tmp_path)
    out = tmp_path / "out.txt"
    code = f"import os; open({str(out)!r}, 'w').write(os.environ.get('CUDA_VISIBLE_DEVICES', ''))"
    result = run_supervised(
        [sys.executable, "-c", code], WORKLOAD, SINGLE, manager, poll_interval_s=0.05
    )
    assert result.exit_code == 0
    assert result.stop_reason == "exited"
    assert result.released is True
    assert result.selected_uuids == ("GPU-run-a",)
    assert result.denied is None
    assert out.read_text(encoding="utf-8") == "GPU-run-a"
    assert manager.status()["active_count"] == 0
    markers = json.loads(manager.cooldown_path.read_text(encoding="utf-8"))["markers"]
    assert markers[0]["healthy"] is True
    assert markers[0]["reason"] == "exited"


def test_run_supervised_preserves_multi_gpu_uuid_order(tmp_path: Path) -> None:
    gpus = [
        make_gpu("GPU-run-z", vram_total_mib=12288, vram_free_mib=12288),
        make_gpu("GPU-run-a", vram_total_mib=12288, vram_free_mib=12288),
    ]
    topology = make_topology(gpus)
    manager = _manager(tmp_path)
    out = tmp_path / "out.txt"
    code = f"import os; open({str(out)!r}, 'w').write(os.environ.get('CUDA_VISIBLE_DEVICES', ''))"
    workload = make_workload(id="split", vram_required_mib=20000, allow_cpu_offload=False)
    result = run_supervised(
        [sys.executable, "-c", code], workload, topology, manager, poll_interval_s=0.05
    )
    assert result.exit_code == 0
    assert result.selected_uuids == ("GPU-run-a", "GPU-run-z")
    assert out.read_text(encoding="utf-8") == "GPU-run-a,GPU-run-z"


def test_run_supervised_admission_denied_does_not_spawn(tmp_path: Path) -> None:
    manager = _manager(tmp_path)
    bad = make_workload(id="bad", requires_dtypes=["fp8"], vram_required_mib=1024)
    out = tmp_path / "should_not_exist.txt"
    code = f"open({str(out)!r}, 'w').write('ran')"
    result = run_supervised(
        [sys.executable, "-c", code], bad, SINGLE, manager, poll_interval_s=0.05
    )
    assert result.exit_code == 2
    assert result.stop_reason == "admission_denied"
    assert result.denied is not None
    assert result.denied.ok is False
    assert not out.exists()
    assert not manager.cooldown_path.exists()


def test_run_supervised_terminates_on_thermal_trip(tmp_path: Path) -> None:
    manager = _manager(tmp_path)
    gpu = SINGLE.gpus[0]
    calls = {"count": 0}

    def telemetry() -> list[GPUDevice]:
        calls["count"] += 1
        return [replace(gpu, temp_c=95.0)]

    result = run_supervised(
        [sys.executable, "-c", "import time; time.sleep(30)"],
        make_workload(id="hot", max_temp_c=83.0),
        SINGLE,
        manager,
        telemetry_fn=telemetry,
        poll_interval_s=0.05,
        grace_s=1.0,
    )
    assert result.stop_reason == "thermal_trip"
    assert result.exit_code == 143
    assert result.released is True
    assert calls["count"] >= 1
    assert result.duration_s < 15.0
    assert manager.status()["active_count"] == 0
    markers = json.loads(manager.cooldown_path.read_text(encoding="utf-8"))["markers"]
    assert markers[0]["healthy"] is False
    assert markers[0]["reason"] == "thermal_trip"


def test_run_supervised_terminates_on_reserve_breach(tmp_path: Path) -> None:
    manager = _manager(tmp_path)
    gpu = SINGLE.gpus[0]

    def telemetry() -> list[GPUDevice]:
        return [replace(gpu, vram_free_mib=100)]  # below 512 MiB safety reserve

    result = run_supervised(
        [sys.executable, "-c", "import time; time.sleep(30)"],
        WORKLOAD,
        SINGLE,
        manager,
        telemetry_fn=telemetry,
        poll_interval_s=0.05,
        grace_s=1.0,
    )
    assert result.stop_reason == "reserve_breach"
    assert result.exit_code == 143
    assert result.released is True
    assert manager.status()["active_count"] == 0


def test_run_supervised_spawn_error_releases_lease(tmp_path: Path) -> None:
    manager = _manager(tmp_path)
    result = run_supervised(
        ["/nonexistent-binary-silicon-sched"],
        WORKLOAD,
        SINGLE,
        manager,
        poll_interval_s=0.05,
    )
    assert result.exit_code == 1
    assert result.stop_reason == "spawn_error"
    assert result.released is True
    assert manager.status()["active_count"] == 0


def test_run_supervised_fails_closed_on_persistent_telemetry_failure(tmp_path: Path) -> None:
    manager = _manager(tmp_path)

    def broken() -> list[GPUDevice]:
        raise RuntimeError("probe exploded")

    result = run_supervised(
        [sys.executable, "-c", "import time; time.sleep(30)"],
        WORKLOAD,
        SINGLE,
        manager,
        telemetry_fn=broken,
        poll_interval_s=0.01,
        grace_s=1.0,
    )
    assert result.stop_reason == "telemetry_lost"
    assert result.exit_code == 143
    assert result.released is True
    assert any("telemetry failure" in warning for warning in result.warnings)
    assert manager.status()["active_count"] == 0


def test_run_supervised_ignores_foreign_uuids_in_telemetry(tmp_path: Path) -> None:
    manager = _manager(tmp_path)
    foreign = make_gpu("GPU-foreign", temp_c=99.0, temp_limit_c=80.0)

    def telemetry() -> list[GPUDevice]:
        return [foreign]

    result = run_supervised(
        [sys.executable, "-c", "import time; time.sleep(0.15)"],
        WORKLOAD,
        SINGLE,
        manager,
        telemetry_fn=telemetry,
        poll_interval_s=0.01,
    )
    assert result.stop_reason == "exited"
    assert result.exit_code == 0


def test_run_supervised_timeout_terminates(tmp_path: Path) -> None:
    manager = _manager(tmp_path)
    result = run_supervised(
        [sys.executable, "-c", "import time; time.sleep(30)"],
        WORKLOAD,
        SINGLE,
        manager,
        poll_interval_s=0.05,
        grace_s=1.0,
        max_seconds=0.3,
    )
    assert result.stop_reason == "timeout"
    assert result.exit_code == 143
    assert result.released is True


def test_run_supervised_propagates_child_exit_code(tmp_path: Path) -> None:
    manager = _manager(tmp_path)
    result = run_supervised(
        [sys.executable, "-c", "raise SystemExit(7)"],
        WORKLOAD,
        SINGLE,
        manager,
        poll_interval_s=0.05,
    )
    assert result.exit_code == 7
    assert result.stop_reason == "exited"
    assert result.released is True
    markers = json.loads(manager.cooldown_path.read_text(encoding="utf-8"))["markers"]
    assert markers[0]["healthy"] is False


def test_run_supervised_rejects_empty_command(tmp_path: Path) -> None:
    manager = _manager(tmp_path)
    with pytest.raises(ValueError, match="non-empty command"):
        run_supervised([], WORKLOAD, SINGLE, manager)


def test_run_supervised_renews_long_lease(tmp_path: Path) -> None:
    manager = _manager(tmp_path)
    short_lease = make_workload(id="short-ttl", vram_required_mib=2048, ttl_s=1)
    result = run_supervised(
        [sys.executable, "-c", "import time; time.sleep(1.2)"],
        short_lease,
        SINGLE,
        manager,
        poll_interval_s=0.05,
    )
    assert result.exit_code == 0
    assert result.released is True
    assert manager.status()["active_count"] == 0


def test_default_telemetry_handles_probe_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    def broken() -> ProbeOutcome:
        return ProbeOutcome(topology=None, errors=("nvidia probe failed: nvidia-smi missing",))

    monkeypatch.setattr("silicon_sched.runner.probe_live_outcome", broken)
    with pytest.raises(ProbeError, match="nvidia-smi missing"):
        default_telemetry()


def test_default_telemetry_returns_gpus(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "silicon_sched.runner.probe_live_outcome",
        lambda: ProbeOutcome(topology=SINGLE),
    )
    assert list(default_telemetry()) == list(SINGLE.gpus)
