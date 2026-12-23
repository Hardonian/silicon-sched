"""Multi-vendor capability matrix and graceful probe tests (S8 gate)."""

from __future__ import annotations

import json
import subprocess

import pytest

from conftest import make_workload
from silicon_sched.capabilities import (
    ARCH_TABLES,
    BANDWIDTH_TIER_GBS,
    capability_for,
    check_compatibility,
    infer_arch_from_name,
    supported_dtypes,
    tier_bandwidth_gbs,
)
from silicon_sched.models import GPUDevice, HostCPU
from silicon_sched.probe import (
    ProbeError,
    build_apple_gpu,
    parse_apple_chip,
    parse_apple_system_profiler,
    parse_rocm_smi,
    parse_xpu_smi,
    probe_amd,
    probe_apple,
    probe_intel,
    probe_live,
    probe_nvidia,
)


def _vendor_gpu(vendor: str, arch: str, name: str | None = None) -> GPUDevice:
    return GPUDevice(
        uuid=f"GPU-test-{vendor}-{arch}",
        pci_bus_id="synth-pci-9000",
        name=name or f"{vendor} {arch}",
        vendor=vendor,
        compute_cap=arch,
        vram_total_mib=16384,
        vram_free_mib=16384,
    )


def test_nvidia_table_covers_sm61_through_sm100() -> None:
    for compute_cap in ("6.1", "7.0", "7.5", "8.0", "8.6", "8.7", "8.9", "9.0", "10.0", "12.0"):
        cap = capability_for(compute_cap, "nvidia")
        assert cap is not None, compute_cap
        assert cap.vendor == "nvidia"
    assert capability_for("6.1").tensor_cores is False  # type: ignore[union-attr]
    assert capability_for("10.0").tensor_cores is True  # type: ignore[union-attr]


def test_amd_cdna_and_rdna_tables() -> None:
    assert set(ARCH_TABLES["amd"]) == {"cdna2", "cdna3", "rdna3", "rdna4"}
    cdna2 = capability_for("cdna2", "amd")
    cdna3 = capability_for("cdna3", "amd")
    rdna3 = capability_for("rdna3", "amd")
    rdna4 = capability_for("rdna4", "amd")
    assert cdna2 is not None and cdna3 is not None and rdna3 is not None and rdna4 is not None
    assert cdna2.tensor_cores and cdna3.tensor_cores and rdna3.tensor_cores and rdna4.tensor_cores
    assert "bf16" in cdna2.dtypes and "bf16" in rdna3.dtypes
    assert "fp8" not in cdna2.dtypes and "fp8" in cdna3.dtypes
    assert "fp8" not in rdna3.dtypes and "fp8" in rdna4.dtypes
    assert cdna3.bandwidth_tier == "very_high" and rdna3.bandwidth_tier == "high"
    assert cdna3.flash_attn is True and rdna3.flash_attn is True


def test_amd_product_name_resolution() -> None:
    assert capability_for("gfx1100", "amd").compute_cap == "rdna3"  # type: ignore[union-attr]
    assert capability_for("RX 7900 XTX", "amd").compute_cap == "rdna3"  # type: ignore[union-attr]
    assert capability_for("MI300X", "amd").compute_cap == "cdna3"  # type: ignore[union-attr]
    assert capability_for("gfx90a", "amd").compute_cap == "cdna2"  # type: ignore[union-attr]
    assert capability_for("RX 9070 XT", "amd").compute_cap == "rdna4"  # type: ignore[union-attr]
    assert capability_for("gfx9999", "amd") is None


def test_amd_hard_guards() -> None:
    fp8 = make_workload(requires_dtypes=["fp8"])
    ok, reasons = check_compatibility(_vendor_gpu("amd", "rdna3", "Radeon RX 7900 XTX"), fp8)
    assert ok is False
    assert any("fp8" in reason for reason in reasons)
    ok, reasons = check_compatibility(_vendor_gpu("amd", "cdna3", "Instinct MI300X"), fp8)
    assert ok is True and reasons == []
    bf16 = make_workload(requires_dtypes=["bf16"])
    ok, _reasons = check_compatibility(_vendor_gpu("amd", "cdna2", "Instinct MI250"), bf16)
    assert ok is True
    assert supported_dtypes("cdna3", "amd") >= {"fp8", "bf16", "fp16"}


def test_intel_arc_tables_and_guards() -> None:
    assert set(ARCH_TABLES["intel"]) == {"alchemist", "battlemage"}
    alchemist = capability_for("alchemist", "intel")
    battlemage = capability_for("battlemage", "intel")
    assert alchemist is not None and battlemage is not None
    assert alchemist.tensor_cores and battlemage.tensor_cores
    assert {"fp16", "bf16"} <= alchemist.dtypes and {"fp16", "bf16"} <= battlemage.dtypes
    assert "fp8" not in alchemist.dtypes and "fp8" not in battlemage.dtypes
    assert alchemist.flash_attn is False and battlemage.flash_attn is False
    assert capability_for("Intel Arc B580", "intel").compute_cap == "battlemage"  # type: ignore[union-attr]
    assert capability_for("Arc A770", "intel").compute_cap == "alchemist"  # type: ignore[union-attr]
    assert capability_for("Mystery GPU", "intel") is None
    fp8 = make_workload(requires_dtypes=["fp8"])
    ok, reasons = check_compatibility(_vendor_gpu("intel", "battlemage", "Arc B580"), fp8)
    assert ok is False and any("fp8" in reason for reason in reasons)
    flash = make_workload(requires_flash_attn=True)
    ok, reasons = check_compatibility(_vendor_gpu("intel", "alchemist", "Arc A770"), flash)
    assert ok is False and any("FlashAttention" in reason for reason in reasons)
    bf16 = make_workload(requires_dtypes=["bf16"])
    ok, _reasons = check_compatibility(_vendor_gpu("intel", "battlemage", "Arc B580"), bf16)
    assert ok is True


def test_apple_silicon_tables_unified_memory_caveat() -> None:
    assert set(ARCH_TABLES["apple"]) == {"m1", "m2", "m3", "m4"}
    m1 = capability_for("m1", "apple")
    m4 = capability_for("m4", "apple")
    assert m1 is not None and m4 is not None
    assert m1.unified_memory is True and m4.unified_memory is True
    assert "bf16" not in m1.dtypes and "bf16" in m4.dtypes
    assert m1.flash_attn is False and m4.flash_attn is False
    assert "shared with host RAM" in m1.notes
    assert capability_for("Apple M2 Pro", "apple").compute_cap == "m2"  # type: ignore[union-attr]
    assert capability_for("M3 Max", "apple").compute_cap == "m3"  # type: ignore[union-attr]
    assert capability_for("M5", "apple") is None  # fail closed until a table entry exists
    fp8 = make_workload(requires_dtypes=["fp8"])
    ok, reasons = check_compatibility(_vendor_gpu("apple", "m4", "Apple M4"), fp8)
    assert ok is False and any("fp8" in reason for reason in reasons)
    bf16 = make_workload(requires_dtypes=["bf16"])
    ok, reasons = check_compatibility(_vendor_gpu("apple", "m4", "Apple M4"), bf16)
    assert ok is True and reasons == []
    assert infer_arch_from_name("apple", "Apple M2 Pro") == "m2"
    assert infer_arch_from_name("amd", "Radeon RX 7900 XTX") == "rdna3"
    assert infer_arch_from_name("intel", "Intel Arc B580") == "battlemage"
    assert infer_arch_from_name("nvidia", "Anything") == "unknown"


def test_unknown_vendor_fails_closed() -> None:
    assert capability_for("foo", "acme") is None
    gpu = GPUDevice(
        uuid="GPU-test-acme",
        pci_bus_id="synth-pci-9001",
        name="Acme GPU",
        vendor="acme",
        compute_cap="foo",
        vram_total_mib=8192,
        vram_free_mib=8192,
    )
    ok, reasons = check_compatibility(gpu, make_workload())
    assert ok is False
    assert any("unknown acme architecture" in reason for reason in reasons)


def test_bandwidth_tiers_documented() -> None:
    assert set(BANDWIDTH_TIER_GBS) == {"entry", "moderate", "high", "very_high", "unknown"}
    assert tier_bandwidth_gbs("very_high") > tier_bandwidth_gbs("high") > 0
    assert tier_bandwidth_gbs("nonsense") == 0.0


ROCM_OUTPUT = json.dumps(
    {
        "card0": {
            "Card series": "Radeon RX 7900 XTX",
            "Card model": "0x744c",
            "Unique ID": "rocm-synth-0001",
            "PCI Bus": "synth-pci-9001",
            "VRAM Total Memory (B)": "25753026560",
            "VRAM Used Memory (B)": "1073741824",
            "Temperature (Sensor edge) (C)": "41.0",
            "Average Graphics Package Power (W)": "38.5",
        },
        "system": {"Driver version": "6.8"},
    }
)


def test_parse_rocm_smi_synthetic() -> None:
    gpus = parse_rocm_smi(ROCM_OUTPUT)
    assert len(gpus) == 1
    gpu = gpus[0]
    total = round(25753026560 / (1024 * 1024))
    assert gpu.name == "Radeon RX 7900 XTX"
    assert gpu.vendor == "amd"
    assert gpu.compute_cap == "rdna3"
    assert gpu.uuid == "rocm-synth-0001"
    assert gpu.pci_bus_id == "synth-pci-9001"
    assert gpu.vram_total_mib == total
    assert gpu.vram_free_mib == total - 1024
    assert gpu.temp_c == 41.0
    assert gpu.power_w == 38.5
    assert gpu.mem_type == "gddr"
    assert gpu.bandwidth_gbs == 450.0


def test_parse_rocm_smi_nested_and_errors() -> None:
    nested = json.dumps(
        {
            "card1": {
                "Card series": "Instinct MI300X",
                "Unique ID": "rocm-synth-0002",
                "PCI Bus": "synth-pci-9002",
                "VRAM": {"Total Memory (B)": "206158430208", "Used Memory (B)": "0"},
                "Temperature": {"Sensor edge (C)": "39 C"},
            }
        }
    )
    gpus = parse_rocm_smi(nested)
    assert gpus[0].compute_cap == "cdna3"
    assert gpus[0].mem_type == "hbm"
    assert gpus[0].bandwidth_gbs == 1500.0
    with pytest.raises(ProbeError, match="invalid rocm-smi JSON"):
        parse_rocm_smi("{not json")
    with pytest.raises(ProbeError, match="must be an object"):
        parse_rocm_smi("[]")
    with pytest.raises(ProbeError, match="no card entries"):
        parse_rocm_smi(json.dumps({"system": {}}))
    with pytest.raises(ProbeError, match="could not parse VRAM total"):
        parse_rocm_smi(json.dumps({"card0": {"Card series": "Mystery", "Unique ID": "x"}}))


XPU_OUTPUT = json.dumps(
    {
        "devices": [
            {
                "device_id": "0",
                "device_name": "Intel(R) Arc(TM) B580 Graphics",
                "pci_bdf": "synth-pci-9101",
                "memory_total_mib": 12288,
                "memory_free_mib": 10000,
                "temperature_c": 42.0,
                "power_w": 35.0,
            }
        ]
    }
)


def test_parse_xpu_smi_synthetic() -> None:
    gpus = parse_xpu_smi(XPU_OUTPUT)
    assert len(gpus) == 1
    gpu = gpus[0]
    assert gpu.vendor == "intel"
    assert gpu.compute_cap == "battlemage"
    assert gpu.uuid == "intel-xpu-0"
    assert gpu.pci_bus_id == "synth-pci-9101"
    assert gpu.vram_total_mib == 12288
    assert gpu.vram_free_mib == 10000
    assert gpu.temp_c == 42.0
    assert gpu.bandwidth_gbs == 450.0
    direct = parse_xpu_smi(
        json.dumps(
            [
                {
                    "device_id": 1,
                    "device_name": "Intel Arc A770",
                    "memory_physical_size_byte": 17179869184,
                }
            ]
        )
    )
    assert direct[0].compute_cap == "alchemist"
    assert direct[0].vram_total_mib == 16384
    assert direct[0].vram_free_mib == 16384
    with pytest.raises(ProbeError, match="invalid xpu-smi JSON"):
        parse_xpu_smi("nope")
    with pytest.raises(ProbeError, match="no parseable devices"):
        parse_xpu_smi("[]")


def test_apple_parsers_and_builder() -> None:
    assert parse_apple_chip("Apple M1") == "m1"
    assert parse_apple_chip("Apple M2 Pro") == "m2"
    assert parse_apple_chip("Apple M4 Max") == "m4"
    assert parse_apple_chip("Intel Core i9") == "unknown"
    profiler = json.dumps(
        {"SPDisplaysDataType": [{"sppci_model": "Apple M3 Max"}, {"_name": "Apple GPU"}]}
    )
    assert parse_apple_system_profiler(profiler) == ["Apple M3 Max", "Apple GPU"]
    with pytest.raises(ProbeError, match="invalid system_profiler JSON"):
        parse_apple_system_profiler("{")
    gpu = build_apple_gpu("Apple M2 Pro", 32 * 1024**3)
    assert gpu.vendor == "apple"
    assert gpu.compute_cap == "m2"
    assert gpu.vram_total_mib == 32768
    assert gpu.vram_free_mib == 24576
    assert gpu.mem_type == "unified"
    assert gpu.memory_model == "unified_estimated"
    assert gpu.pci_bus_id == "unified"
    assert gpu.reserve_mib == 4096
    assert gpu.bandwidth_gbs == 120.0
    with pytest.raises(ProbeError, match="unified memory size"):
        build_apple_gpu("Apple M1", 0)


def test_vendor_probes_return_empty_when_tool_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    def missing(*args: object, **kwargs: object) -> subprocess.CompletedProcess[str]:
        raise FileNotFoundError("tool")

    monkeypatch.setattr("silicon_sched.probe.subprocess.run", missing)
    assert probe_nvidia() == []
    assert probe_amd() == []
    assert probe_intel() == []
    assert probe_apple() == []
    with pytest.raises(ProbeError, match="no GPU detected"):
        probe_live()


def test_vendor_probes_return_empty_on_timeout_and_nonzero(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def timeout(*args: object, **kwargs: object) -> subprocess.CompletedProcess[str]:
        raise subprocess.TimeoutExpired(cmd="tool", timeout=5)

    monkeypatch.setattr("silicon_sched.probe.subprocess.run", timeout)
    assert probe_amd() == [] and probe_intel() == [] and probe_apple() == []

    def failing(args: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(args, 1, stdout="", stderr="boom")

    monkeypatch.setattr("silicon_sched.probe.subprocess.run", failing)
    assert (
        probe_nvidia() == [] and probe_amd() == [] and probe_intel() == [] and probe_apple() == []
    )


def test_probe_apple_with_sysctl(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_run(args: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        joined = " ".join(args)
        if "hw.memsize" in joined:
            return subprocess.CompletedProcess(args, 0, stdout="17179869184\n", stderr="")
        if "brand_string" in joined:
            return subprocess.CompletedProcess(args, 0, stdout="Apple M2 Pro\n", stderr="")
        return subprocess.CompletedProcess(args, 0, stdout="", stderr="")

    monkeypatch.setattr("silicon_sched.probe.subprocess.run", fake_run)
    gpus = probe_apple()
    assert len(gpus) == 1
    assert gpus[0].compute_cap == "m2"
    assert gpus[0].vram_total_mib == 16384


def test_probe_apple_falls_back_to_system_profiler(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_sysctl(name: str) -> str:
        if name == "hw.memsize":
            return str(32 * 1024**3)
        raise ProbeError("brand not available")

    profiler = json.dumps({"SPDisplaysDataType": [{"sppci_model": "Apple M3 Max"}]})
    monkeypatch.setattr("silicon_sched.probe.run_sysctl", fake_sysctl)
    monkeypatch.setattr("silicon_sched.probe._run_optional_tool", lambda args: profiler)
    gpus = probe_apple()
    assert len(gpus) == 1
    assert gpus[0].compute_cap == "m3"


def test_probe_live_aggregates_all_vendors(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("silicon_sched.probe.probe_nvidia", lambda: [_vendor_gpu("nvidia", "8.6")])
    monkeypatch.setattr("silicon_sched.probe.probe_amd", lambda: [_vendor_gpu("amd", "cdna3")])
    monkeypatch.setattr(
        "silicon_sched.probe.probe_intel", lambda: [_vendor_gpu("intel", "battlemage")]
    )
    monkeypatch.setattr("silicon_sched.probe.probe_apple", lambda: [_vendor_gpu("apple", "m2")])
    monkeypatch.setattr(
        "silicon_sched.probe.probe_host",
        lambda: HostCPU(arch="x86_64", physical_cores=8, logical_cores=16),
    )
    topology = probe_live()
    assert len(topology.gpus) == 4
    assert {gpu.vendor for gpu in topology.gpus} == {"nvidia", "amd", "intel", "apple"}
    assert len(topology.p2p_matrix) == 6
    assert all(link == "no_p2p" for link in topology.p2p_matrix.values())
    assert topology.timestamp
