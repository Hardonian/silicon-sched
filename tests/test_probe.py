"""Safe read-only hardware probe, loaders and mini-YAML parser (S2 gate)."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import pytest

from conftest import EXAMPLES
from silicon_sched.mini_yaml import MiniYamlError, parse_yaml
from silicon_sched.models import HostCPU, Topology
from silicon_sched.probe import (
    ProbeError,
    load_topology,
    load_workload,
    parse_lscpu,
    parse_meminfo,
    parse_nvidia_smi,
    probe_host,
    probe_live,
    run_nvidia_smi,
)

SMI_OUTPUT = (
    "GPU-synth-v100, synth-pci-0001, Tesla V100-SXM2-16GB, 7.0, 16384, 1000, 15000, "
    "52, 45.51, 300.00, 0x0000000000000000\n"
    "GPU-synth-p40, synth-pci-0002, Tesla P40, 6.1, 24576, 1500, 23000, "
    "42, [N/A], 250.00, 0x0000000000000000\n"
)

MEMINFO = (
    "MemTotal:       263362560 kB\nMemFree:         18667128 kB\nMemAvailable:   200000000 kB\n"
)

LSCPU_ZEN2 = """Architecture: x86_64
CPU(s): 64
Core(s) per socket: 32
Socket(s): 1
NUMA node(s): 1
Flags: fpu vme de pse avx2 sse4_2
"""

LSCPU_AVX512 = """Architecture: x86_64
CPU(s): 16
Core(s) per socket: 8
Socket(s): 2
NUMA node(s): 2
Flags: fpu vme avx512f avx512dq
"""


def test_parse_nvidia_smi_fields_and_reference_enrichment() -> None:
    gpus = parse_nvidia_smi(SMI_OUTPUT)
    assert len(gpus) == 2
    v100, p40 = gpus
    assert v100.uuid == "GPU-synth-v100"
    assert v100.name == "Tesla V100-SXM2-16GB"
    assert v100.compute_cap == "7.0"
    assert v100.vram_total_mib == 16384
    assert v100.vram_free_mib == 15000
    assert v100.temp_c == 52.0
    assert v100.temp_limit_c == 90.0
    assert v100.power_w == 45.51
    assert v100.power_limit_w == 300.0
    assert v100.mem_type == "hbm2"
    assert v100.bandwidth_gbs == 900.0
    assert p40.power_w == 0.0  # [N/A] tolerated
    assert p40.mem_type == "gddr5"
    assert p40.compute_cap == "6.1"


def test_parse_nvidia_smi_rejects_malformed_rows() -> None:
    with pytest.raises(ProbeError, match="expected 11 columns"):
        parse_nvidia_smi("GPU-x, synth-pci-0001, Tesla P40\n")
    with pytest.raises(ProbeError, match="no GPU rows"):
        parse_nvidia_smi("\n\n")
    with pytest.raises(ProbeError, match="missing uuid or name"):
        parse_nvidia_smi(", , Tesla P40, 6.1, 24576, 0, 24576, 40, 10, 250, 0x0\n")
    with pytest.raises(ProbeError, match="invalid compute capability"):
        parse_nvidia_smi(
            "GPU-x, synth-pci-0001, Tesla P40, weird, 24576, 0, 24576, 40, 10, 250, 0x0\n"
        )
    with pytest.raises(ProbeError, match="non-positive memory"):
        parse_nvidia_smi("GPU-x, synth-pci-0001, Tesla P40, 6.1, 0, 0, 0, 40, 10, 250, 0x0\n")


def test_run_nvidia_smi_success(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, Any] = {}

    def fake_run(args: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        captured["args"] = args
        captured["kwargs"] = kwargs
        return subprocess.CompletedProcess(args, 0, stdout=SMI_OUTPUT, stderr="")

    monkeypatch.setattr("silicon_sched.probe.subprocess.run", fake_run)
    assert run_nvidia_smi() == SMI_OUTPUT
    args = captured["args"]
    assert args[0] == "nvidia-smi"
    kwargs = captured["kwargs"]
    assert kwargs["shell"] is False
    assert kwargs["timeout"] == 5.0


def test_run_nvidia_smi_missing_binary(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_run(*args: object, **kwargs: object) -> subprocess.CompletedProcess[str]:
        raise FileNotFoundError("nvidia-smi")

    monkeypatch.setattr("silicon_sched.probe.subprocess.run", fake_run)
    with pytest.raises(ProbeError, match="nvidia-smi not found"):
        run_nvidia_smi()


def test_run_nvidia_smi_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_run(*args: object, **kwargs: object) -> subprocess.CompletedProcess[str]:
        raise subprocess.TimeoutExpired(cmd="nvidia-smi", timeout=5)

    monkeypatch.setattr("silicon_sched.probe.subprocess.run", fake_run)
    with pytest.raises(ProbeError, match="timed out"):
        run_nvidia_smi()


def test_run_nvidia_smi_nonzero_exit(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_run(args: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(
            args, 9, stdout="", stderr="NVML: driver not loaded\nmore"
        )

    monkeypatch.setattr("silicon_sched.probe.subprocess.run", fake_run)
    with pytest.raises(ProbeError, match=r"exit 9.*NVML"):
        run_nvidia_smi()


def test_parse_meminfo() -> None:
    total, free = parse_meminfo(MEMINFO)
    assert total == pytest.approx(251.17, abs=0.01)
    assert free == pytest.approx(190.73, abs=0.01)  # MemAvailable preferred
    with pytest.raises(ProbeError, match="MemTotal"):
        parse_meminfo("Nothing useful: 123 kB\n")


def test_parse_lscpu_zen2_and_avx512() -> None:
    zen2 = parse_lscpu(LSCPU_ZEN2)
    assert zen2.arch == "x86_64"
    assert zen2.physical_cores == 32
    assert zen2.logical_cores == 64
    assert zen2.numa_nodes == 1
    assert zen2.has_avx512 is False
    modern = parse_lscpu(LSCPU_AVX512)
    assert modern.physical_cores == 16
    assert modern.logical_cores == 16
    assert modern.numa_nodes == 2
    assert modern.has_avx512 is True


def test_probe_host_live_is_read_only() -> None:
    host = probe_host()
    assert isinstance(host, HostCPU)
    assert host.logical_cores >= host.physical_cores >= 1
    assert host.numa_nodes >= 1
    assert host.ram_free_gb <= host.ram_total_gb


def test_probe_live_combines_probe_and_conservative_p2p(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("silicon_sched.probe.run_nvidia_smi", lambda: SMI_OUTPUT)
    monkeypatch.setattr(
        "silicon_sched.probe.probe_host",
        lambda: HostCPU(
            arch="x86_64", physical_cores=8, logical_cores=16, ram_total_gb=64.0, ram_free_gb=32.0
        ),
    )
    topology = probe_live()
    assert isinstance(topology, Topology)
    assert len(topology.gpus) == 2
    assert topology.timestamp
    assert topology.p2p("GPU-synth-v100", "GPU-synth-p40") == "no_p2p"
    assert topology.p2p("GPU-synth-v100", "GPU-synth-v100") == "nvlink"
    assert topology.p2p("GPU-synth-v100", "GPU-missing") == "no_p2p"


def test_load_example_frankenstein_topology() -> None:
    topology = load_topology(EXAMPLES / "frankenstein_3gpu_no_p2p.json")
    assert len(topology.gpus) == 3
    assert [gpu.compute_cap for gpu in topology.gpus] == ["7.0", "6.1", "8.6"]
    assert topology.host.has_avx512 is False
    assert topology.host.ram_total_gb == 256.0
    assert len(topology.p2p_matrix) == 3
    assert all(link == "no_p2p" for link in topology.p2p_matrix.values())
    assert topology.gpu("GPU-synth-p40-24g") is not None
    assert topology.gpu("GPU-nope") is None
    assert topology.gpu("GPU-synth-p40-24g").vram_total_mib == 24576  # type: ignore[union-attr]


def test_load_topology_yaml_subset(tmp_path: Path) -> None:
    yaml_text = """# synthetic YAML topology
gpus:
  - uuid: GPU-yaml-1
    pci_bus_id: synth-pci-0001
    name: Test GPU One
    compute_cap: "8.6"
    vram_total_mib: 12288
    vram_free_mib: 10000
    temp_c: 45.5
    display_attached: true
host:
  arch: x86_64
  physical_cores: 8
  logical_cores: 16
  numa_nodes: 1
  has_avx512: true
  ram_total_gb: 64
  ram_free_gb: 32
  ram_bandwidth_gbs: 51.2
p2p_matrix: {}
timestamp: "static"
"""
    path = tmp_path / "topology.yaml"
    path.write_text(yaml_text, encoding="utf-8")
    topology = load_topology(path)
    assert len(topology.gpus) == 1
    gpu = topology.gpus[0]
    assert gpu.uuid == "GPU-yaml-1"
    assert gpu.compute_cap == "8.6"
    assert gpu.temp_c == 45.5
    assert gpu.display_attached is True
    assert topology.host.has_avx512 is True
    assert topology.host.ram_free_gb == 32.0


def test_load_topology_errors(tmp_path: Path) -> None:
    with pytest.raises(ProbeError, match="cannot read"):
        load_topology(tmp_path / "missing.json")
    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{not json", encoding="utf-8")
    with pytest.raises(ProbeError, match="invalid JSON"):
        load_topology(bad_json)
    list_json = tmp_path / "list.json"
    list_json.write_text("[1, 2, 3]", encoding="utf-8")
    with pytest.raises(ProbeError, match="must contain an object"):
        load_topology(list_json)
    bad_shape = tmp_path / "shape.json"
    bad_shape.write_text(json.dumps({"gpus": []}), encoding="utf-8")
    with pytest.raises(ProbeError, match="invalid topology"):
        load_topology(bad_shape)
    tab_yaml = tmp_path / "tab.yaml"
    tab_yaml.write_text("gpus:\n\t- uuid: x\n", encoding="utf-8")
    with pytest.raises(ProbeError, match="invalid YAML"):
        load_topology(tab_yaml)


def test_load_workload_examples_and_errors(tmp_path: Path) -> None:
    workload = load_workload(EXAMPLES / "workloads" / "fp8-llm.json")
    assert workload.id == "fp8-llm-demo"
    assert workload.requires_dtypes == ("fp8",)
    bad = tmp_path / "bad-workload.json"
    bad.write_text(
        json.dumps({"id": "x", "vram_required_mib": 100, "kind": "nope"}), encoding="utf-8"
    )
    with pytest.raises(ProbeError, match="invalid workload"):
        load_workload(bad)
    list_file = tmp_path / "list-workload.json"
    list_file.write_text("[]", encoding="utf-8")
    with pytest.raises(ProbeError, match="must contain an object"):
        load_workload(list_file)


def test_mini_yaml_subset_features() -> None:
    text = """# comment
name: widget
count: 3
ratio: 1.5
negative: -4
enabled: true
missing: null
quoted: "hello # not a comment"
single: 'it''s fine'
inline_list: ["a", "b"]
inline_map: {"x": 1}
nested:
  a: 1
  b:
    - one
    - two
  items:
    - id: x
      value: 10
    - id: y
      value:
        deep: 5
"""
    data = parse_yaml(text)
    assert data["name"] == "widget"
    assert data["count"] == 3
    assert data["ratio"] == 1.5
    assert data["negative"] == -4
    assert data["enabled"] is True
    assert data["missing"] is None
    assert data["quoted"] == "hello # not a comment"
    assert data["single"] == "it's fine"
    assert data["inline_list"] == ["a", "b"]
    assert data["inline_map"] == {"x": 1}
    assert data["nested"]["a"] == 1
    assert data["nested"]["b"] == ["one", "two"]
    assert data["nested"]["items"] == [{"id": "x", "value": 10}, {"id": "y", "value": {"deep": 5}}]
    assert parse_yaml("") == {}
    assert parse_yaml("---\nkey: value\n") == {"key": "value"}


@pytest.mark.parametrize(
    ("text", "match"),
    [
        ("key:\n\tvalue: 1\n", "tabs"),
        ("a: &anchor value\n", "unsupported YAML feature"),
        ("a: |\n  block\n", "block scalars"),
        ("---\na: 1\n---\nb: 2\n", "multi-document"),
        ("a: [1, 2\n", "flow collections"),
        ('a: "unterminated\n', "unterminated"),
        ("a: 1\na: 2\n", "duplicate key"),
        ("a: 1\n   b: 2\n", "unexpected indentation"),
        ("- item\n   bad: 1\n", "indentation"),
    ],
)
def test_mini_yaml_rejections(text: str, match: str) -> None:
    with pytest.raises(MiniYamlError, match=match):
        parse_yaml(text)
