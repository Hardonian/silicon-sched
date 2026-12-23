"""Shared test fixtures and builders (all hardware identities are synthetic)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from silicon_sched.models import GPUDevice, HostCPU, Topology, Workload
from silicon_sched.probe import load_topology

REPO_ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = REPO_ROOT / "examples"
SRC_DIR = REPO_ROOT / "src"


def make_gpu(
    uuid: str,
    *,
    compute_cap: str = "8.6",
    name: str = "Test GPU",
    vram_total_mib: int = 12288,
    vram_free_mib: int | None = None,
    reserve_mib: int = 512,
    temp_c: float = 45.0,
    temp_limit_c: float = 90.0,
    temp_slope_c_per_min: float = 0.0,
    bandwidth_gbs: float = 360.0,
    mem_type: str = "gddr6",
    display_attached: bool = False,
) -> GPUDevice:
    return GPUDevice(
        uuid=uuid,
        pci_bus_id="synth-pci-0001",
        name=name,
        compute_cap=compute_cap,
        vram_total_mib=vram_total_mib,
        vram_free_mib=vram_total_mib if vram_free_mib is None else vram_free_mib,
        reserve_mib=reserve_mib,
        temp_c=temp_c,
        temp_limit_c=temp_limit_c,
        temp_slope_c_per_min=temp_slope_c_per_min,
        bandwidth_gbs=bandwidth_gbs,
        mem_type=mem_type,
        display_attached=display_attached,
    )


def make_host(
    *,
    has_avx512: bool = False,
    ram_total_gb: float = 256.0,
    ram_free_gb: float = 200.0,
) -> HostCPU:
    return HostCPU(
        arch="x86_64",
        physical_cores=32,
        logical_cores=64,
        numa_nodes=1,
        has_avx512=has_avx512,
        ram_total_gb=ram_total_gb,
        ram_free_gb=ram_free_gb,
        ram_bandwidth_gbs=190.0,
    )


def make_topology(
    gpus: list[GPUDevice],
    *,
    host: HostCPU | None = None,
    p2p: dict[str, str] | None = None,
) -> Topology:
    return Topology(
        gpus=tuple(gpus),
        host=host or make_host(),
        p2p_matrix=p2p or {},
        timestamp="static",
    )


def make_workload(**overrides: Any) -> Workload:
    base: dict[str, Any] = {
        "id": "test-workload",
        "kind": "llm",
        "priority": "background",
        "vram_required_mib": 4096,
        "requires_dtypes": ["fp16"],
        "ttl_s": 60,
    }
    base.update(overrides)
    return Workload.from_dict(base)


@pytest.fixture
def frankenstein() -> Topology:
    return load_topology(EXAMPLES / "frankenstein_3gpu_no_p2p.json")
