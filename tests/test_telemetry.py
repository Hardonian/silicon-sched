"""Telemetry recorder and calibration tests (S11 gate)."""

from __future__ import annotations

import json
import stat
import sys
from pathlib import Path
from typing import Any

import pytest

from conftest import EXAMPLES, make_gpu, make_topology, make_workload
from silicon_sched.cli import main
from silicon_sched.lease import LeaseManager
from silicon_sched.models import GPUDevice
from silicon_sched.runner import run_supervised
from silicon_sched.telemetry import (
    RunTelemetryRecord,
    TelemetryRecorder,
    device_alias,
    device_class,
    read_records,
    summarize_telemetry,
)

FRANKENSTEIN = str(EXAMPLES / "frankenstein_3gpu_no_p2p.json")
IMAGE_WORKLOAD = str(EXAMPLES / "workloads" / "image-gguf.json")
SINGLE_TOPOLOGY = make_topology([make_gpu("GPU-run-a", vram_total_mib=12288, vram_free_mib=11000)])


def _record(**overrides: Any) -> RunTelemetryRecord:
    base: dict[str, Any] = {
        "ts": "2026-01-01T00:00:00+00:00",
        "workload": "agent-64k",
        "device_class": "nvidia:8.6",
        "device_alias": "dev-aaaaaaaa",
        "peak_vram_mib": 12000,
        "peak_temp_c": 70.0,
        "thermal_slope_c_per_s": 0.05,
        "pp_tok_s": 500.0,
        "tg_tok_s": 60.0,
        "vram_total_mib": 24576,
        "temp_limit_c": 90.0,
    }
    base.update(overrides)
    return RunTelemetryRecord.from_dict(base)


def test_device_alias_and_class_do_not_expose_raw_ids() -> None:
    raw = "GPU-very-secret-id"
    alias = device_alias(raw)
    assert alias.startswith("dev-")
    assert len(alias) == 12
    assert raw not in alias
    assert alias == device_alias(raw)
    assert device_class("nvidia", "8.6") == "nvidia:8.6"
    assert device_class("amd", "MI300X") == "amd:cdna3"
    assert device_class("apple", "Apple M2 Pro") == "apple:m2"
    assert device_class("intel", "unknown") == "intel:unknown"


def test_recorder_appends_jsonl_with_owner_only_permissions(tmp_path: Path) -> None:
    path = tmp_path / "nested" / "telemetry.jsonl"
    recorder = TelemetryRecorder(path)
    recorder.append(_record())
    recorder.append(_record(peak_temp_c=75.0))
    records = read_records(path)
    assert len(records) == 2
    assert records[0].workload == "agent-64k"
    assert records[1].peak_temp_c == 75.0
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    lines = path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    assert json.loads(lines[0])["device_alias"] == "dev-aaaaaaaa"


def test_read_records_errors(tmp_path: Path) -> None:
    missing = tmp_path / "missing.jsonl"
    with pytest.raises(OSError):
        read_records(missing)
    bad_json = tmp_path / "bad.jsonl"
    bad_json.write_text("{not json\n", encoding="utf-8")
    with pytest.raises(ValueError, match="line 1"):
        read_records(bad_json)
    not_object = tmp_path / "list.jsonl"
    not_object.write_text("[1, 2]\n", encoding="utf-8")
    with pytest.raises(ValueError, match="expected an object"):
        read_records(not_object)
    bad_field = tmp_path / "field.jsonl"
    bad_field.write_text(json.dumps({"peak_vram_mib": "huge"}) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="must be a number"):
        read_records(bad_field)
    blank_ok = tmp_path / "ok.jsonl"
    blank_ok.write_text("\n" + json.dumps(_record().to_dict()) + "\n\n", encoding="utf-8")
    assert len(read_records(blank_ok)) == 1


def test_summarize_empty() -> None:
    summary = summarize_telemetry([])
    assert summary["ok"] is True
    assert summary["records"] == 0
    assert summary["temp_c"] is None
    assert summary["suggestions"]
    assert summary["config_edited"] is False
    assert summary["cooldown_touched"] is False
    with pytest.raises(ValueError, match="window"):
        summarize_telemetry([], window=0)


def test_summarize_percentiles_drift_and_reserve_suggestion() -> None:
    temps = [60, 62, 64, 66, 68, 70, 72, 74, 76, 78]
    peaks = [20000, 20500, 21000, 21500, 22000, 22500, 23000, 23500, 23800, 24000]
    records = [
        _record(
            ts=f"2026-01-01T00:0{index}:00+00:00",
            peak_temp_c=float(temp),
            peak_vram_mib=peak,
            vram_total_mib=24576,
            temp_limit_c=90.0,
            thermal_slope_c_per_s=0.02,
            pp_tok_s=400.0 + index,
            tg_tok_s=50.0 + index,
        )
        for index, (temp, peak) in enumerate(zip(temps, peaks, strict=True))
    ]
    summary = summarize_telemetry(records, window=50)
    assert summary["records"] == 10
    assert summary["window"] == 10
    assert summary["temp_c"] == {"p50": 68.0, "p95": 78.0, "max": 78.0}
    assert summary["peak_vram_mib"]["p50"] == 22000.0
    assert summary["peak_vram_mib"]["p95"] == 24000.0
    assert summary["thermal_slope_c_per_s"]["p50"] == 0.02
    assert summary["pp_tok_s"]["p50"] == 404.0
    assert summary["tg_tok_s"]["p50"] == 54.0
    assert summary["headroom_drift_c"] == 10.0
    assert summary["suggested_reserve_mib"] == 1967  # ceil(0.08 * 24576)
    assert any("reserve_mib=1967" in item for item in summary["suggestions"])
    assert any("trend up" in item for item in summary["suggestions"])
    assert summary["config_edited"] is False
    assert summary["cooldown_touched"] is False
    # Window bounds the recent slice.
    windowed = summarize_telemetry(records, window=4)
    assert windowed["window"] == 4
    assert windowed["records"] == 10
    assert windowed["temp_c"]["max"] == 78.0


def test_summarize_high_temp_slope_and_thermal_headroom() -> None:
    records = [
        _record(
            peak_temp_c=86.0,
            temp_limit_c=90.0,
            thermal_slope_c_per_s=0.25,
            peak_vram_mib=10000,
            vram_total_mib=24576,
        )
        for _ in range(4)
    ]
    summary = summarize_telemetry(records)
    suggestions = " ".join(summary["suggestions"])
    assert "p95 peak temperature" in suggestions
    assert "thermal slope" in suggestions
    assert "Thermal headroom is only" in suggestions
    assert summary["suggested_reserve_mib"] is None


def test_runner_records_telemetry_without_raw_uuids(tmp_path: Path) -> None:
    manager = LeaseManager(tmp_path / "state" / "leases.json")
    recorder_path = tmp_path / "telemetry.jsonl"
    recorder = TelemetryRecorder(recorder_path)
    gpu = SINGLE_TOPOLOGY.gpus[0]
    calls = {"count": 0}

    def telemetry() -> list[GPUDevice]:
        calls["count"] += 1
        return [
            GPUDevice(
                uuid=gpu.uuid,
                pci_bus_id=gpu.pci_bus_id,
                name=gpu.name,
                compute_cap=gpu.compute_cap,
                vram_total_mib=gpu.vram_total_mib,
                vram_free_mib=11000 - 400 * calls["count"],
                temp_c=50.0 + 2.0 * calls["count"],
                temp_limit_c=gpu.temp_limit_c,
                reserve_mib=gpu.reserve_mib,
                bandwidth_gbs=gpu.bandwidth_gbs,
                mem_type=gpu.mem_type,
            )
        ]

    result = run_supervised(
        [sys.executable, "-c", "import time; time.sleep(0.35)"],
        make_workload(id="agent-64k", vram_required_mib=2048, ttl_s=60),
        SINGLE_TOPOLOGY,
        manager,
        telemetry_fn=telemetry,
        poll_interval_s=0.05,
        telemetry_recorder=recorder,
        metrics_fn=lambda: (512.5, 64.25),
    )
    assert result.exit_code == 0
    records = read_records(recorder_path)
    assert len(records) == 1
    record = records[0]
    assert record.workload == "agent-64k"
    assert record.device_class == "nvidia:8.6"
    assert record.device_alias == device_alias("GPU-run-a")
    assert record.peak_vram_mib >= 2000
    assert record.peak_temp_c >= 54.0
    assert record.thermal_slope_c_per_s > 0.0
    assert record.pp_tok_s == 512.5
    assert record.tg_tok_s == 64.25
    assert record.vram_total_mib == 12288
    assert record.temp_limit_c == 90.0
    text = recorder_path.read_text(encoding="utf-8")
    assert "GPU-run-a" not in text


def test_runner_telemetry_survives_broken_metrics(tmp_path: Path) -> None:
    manager = LeaseManager(tmp_path / "state" / "leases.json")
    recorder_path = tmp_path / "telemetry.jsonl"
    recorder = TelemetryRecorder(recorder_path)

    def broken_metrics() -> tuple[float | None, float | None]:
        raise RuntimeError("metrics source down")

    result = run_supervised(
        [sys.executable, "-c", "pass"],
        make_workload(id="m", vram_required_mib=2048, ttl_s=60),
        SINGLE_TOPOLOGY,
        manager,
        poll_interval_s=0.05,
        telemetry_recorder=recorder,
        metrics_fn=broken_metrics,
    )
    assert result.exit_code == 0
    record = read_records(recorder_path)[0]
    assert record.pp_tok_s is None and record.tg_tok_s is None


def test_runner_no_recorder_writes_nothing(tmp_path: Path) -> None:
    manager = LeaseManager(tmp_path / "state" / "leases.json")
    result = run_supervised(
        [sys.executable, "-c", "pass"],
        make_workload(id="m", vram_required_mib=2048, ttl_s=60),
        SINGLE_TOPOLOGY,
        manager,
        poll_interval_s=0.05,
    )
    assert result.exit_code == 0
    assert list(tmp_path.rglob("*.jsonl")) == []


def test_cli_run_with_telemetry_and_calibrate(
    capsys: pytest.CaptureFixture[str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import silicon_sched.cli as cli

    monkeypatch.setattr(cli, "default_telemetry", lambda: ())
    store = str(tmp_path / "state" / "leases.json")
    telemetry_path = tmp_path / "telemetry.jsonl"
    code = main(
        [
            "run",
            "image-gguf-safe",
            "--topology",
            FRANKENSTEIN,
            "--store",
            store,
            "--poll-interval",
            "0.05",
            "--telemetry",
            str(telemetry_path),
            "--pp-tok-s",
            "100",
            "--tg-tok-s",
            "40",
            "--json",
            "--",
            sys.executable,
            "-c",
            "import time; time.sleep(0.15)",
        ]
    )
    captured = capsys.readouterr()
    assert code == 0, captured.err
    payload = json.loads(captured.out)
    assert payload["exit_code"] == 0
    records = read_records(telemetry_path)
    assert len(records) == 1
    assert records[0].workload == "image-gguf-safe"
    assert records[0].device_class == "nvidia:6.1"
    assert records[0].pp_tok_s == 100.0
    assert records[0].tg_tok_s == 40.0
    raw = telemetry_path.read_text(encoding="utf-8")
    assert "GPU-synth-p40-24g" not in raw
    assert "synth-pci-0002" not in raw

    before_bytes = telemetry_path.read_bytes()
    cooldown_path = tmp_path / "state" / "cooldown.json"
    assert cooldown_path.exists()  # written by the explicit healthy release hook
    cooldown_before = cooldown_path.read_bytes()
    cooldown_stat_before = cooldown_path.stat()
    code = main(["calibrate", "--telemetry", str(telemetry_path), "--json"])
    captured = capsys.readouterr()
    assert code == 0
    summary = json.loads(captured.out)
    assert summary["ok"] is True
    assert summary["records"] == 1
    assert summary["config_edited"] is False
    assert summary["cooldown_touched"] is False
    assert cooldown_path.read_bytes() == cooldown_before
    assert cooldown_path.stat().st_mtime_ns == cooldown_stat_before.st_mtime_ns
    assert telemetry_path.read_bytes() == before_bytes

    code = main(["stats", "--telemetry", str(telemetry_path)])
    captured = capsys.readouterr()
    assert code == 0
    assert "records: 1" in captured.out
    assert "config not modified; cooldown file not touched" in captured.out


def test_cli_calibrate_errors(capsys: pytest.CaptureFixture[str], tmp_path: Path) -> None:
    code = main(["calibrate"])
    captured = capsys.readouterr()
    assert code == 4
    assert "requires --telemetry" in captured.err
    code = main(["calibrate", "--telemetry", str(tmp_path / "missing.jsonl")])
    captured = capsys.readouterr()
    assert code == 4
    assert "error:" in captured.err
    path = tmp_path / "telemetry.jsonl"
    path.write_text("", encoding="utf-8")
    code = main(["calibrate", "--telemetry", str(path), "--window", "0"])
    captured = capsys.readouterr()
    assert code == 4
    assert "window" in captured.err
