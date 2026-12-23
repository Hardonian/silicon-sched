"""Deterministic physics-aware placement solver (S3 gate)."""

from __future__ import annotations

import json

import pytest

from conftest import EXAMPLES, make_gpu, make_host, make_topology, make_workload
from silicon_sched.models import Lease, Topology
from silicon_sched.probe import load_topology, load_workload
from silicon_sched.scheduler import WEIGHTS, plan_placement, reserved_by_uuid


def test_fp8_blocked_on_p40_v100_and_rtx3060(frankenstein: Topology) -> None:
    workload = make_workload(
        id="fp8",
        requires_dtypes=["fp8"],
        requires_flash_attn=True,
        vram_required_mib=4000,
    )
    receipt = plan_placement(frankenstein, workload)
    assert receipt.ok is False
    assert receipt.mode == "rejected"
    assert receipt.selected_uuids == ()
    rejected = {entry["uuid"]: entry["reasons"] for entry in receipt.rejected_candidates}
    assert any("fp8" in reason for reason in rejected["GPU-synth-p40-24g"])
    assert any("fp8" in reason for reason in rejected["GPU-synth-v100-16g"])
    assert any("fp8" in reason for reason in rejected["GPU-synth-rtx3060-12g"])
    assert "Ada" in receipt.advice
    assert "requires bf16" not in receipt.advice
    assert "FlashAttention requires" in receipt.advice
    assert json.loads(json.dumps(receipt.to_dict()))["ok"] is False


def test_image_gguf_prefers_p40_24g(frankenstein: Topology) -> None:
    workload = load_workload(EXAMPLES / "workloads" / "image-gguf.json")
    receipt = plan_placement(frankenstein, workload)
    assert receipt.ok is True
    assert receipt.mode == "single_gpu"
    assert receipt.selected_uuids == ("GPU-synth-p40-24g",)
    assert receipt.cuda_visible_devices == "GPU-synth-p40-24g"
    rejected = {entry["uuid"]: entry["reasons"] for entry in receipt.rejected_candidates}
    assert any("lower score" in reason for reason in rejected["GPU-synth-v100-16g"])
    assert any("lower score" in reason for reason in rejected["GPU-synth-rtx3060-12g"])


def test_llm_64k_favors_v100_hbm2(frankenstein: Topology) -> None:
    workload = load_workload(EXAMPLES / "workloads" / "llm-64k.json")
    receipt = plan_placement(frankenstein, workload)
    assert receipt.ok is True
    assert receipt.mode == "single_gpu"
    assert receipt.selected_uuids == ("GPU-synth-v100-16g",)
    breakdown = {entry["uuid"]: entry for entry in receipt.score_breakdown}
    assert breakdown["GPU-synth-v100-16g"]["components"]["mem_class"] == 8.0
    rejected = {entry["uuid"]: entry["reasons"] for entry in receipt.rejected_candidates}
    assert any(
        "lower score than selected GPU" in reason for reason in rejected["GPU-synth-p40-24g"]
    )
    assert any("insufficient VRAM" in reason for reason in rejected["GPU-synth-rtx3060-12g"])


def test_thermal_climbing_card_deprioritized() -> None:
    cool = make_gpu("GPU-cool", temp_c=45.0, temp_limit_c=90.0, temp_slope_c_per_min=0.2)
    climbing = make_gpu("GPU-climb", temp_c=45.0, temp_limit_c=90.0, temp_slope_c_per_min=3.0)
    topology = make_topology([cool, climbing])
    receipt = plan_placement(topology, make_workload(vram_required_mib=4096))
    assert receipt.ok is True
    assert receipt.selected_uuids == ("GPU-cool",)
    assert len(receipt.score_breakdown) == 1
    assert receipt.score_breakdown[0]["components"]["thermal_slope"] == -0.2


def test_thermal_projection_rejects_rising_card() -> None:
    gpu = make_gpu("GPU-hot", temp_c=70.0, temp_limit_c=85.0, temp_slope_c_per_min=2.0)
    topology = make_topology([gpu])
    receipt = plan_placement(topology, make_workload(max_temp_c=83.0), horizon_min=10.0)
    assert receipt.ok is False
    reasons = receipt.rejected_candidates[0]["reasons"]
    assert any("projected temperature" in reason for reason in reasons)
    assert "no cooldown files were written" in receipt.advice


def test_thermal_ceiling_rejects_hot_gpu() -> None:
    gpu = make_gpu("GPU-toasty", temp_c=84.0, temp_limit_c=95.0)
    topology = make_topology([gpu])
    receipt = plan_placement(topology, make_workload(max_temp_c=83.0))
    assert receipt.ok is False
    reasons = receipt.rejected_candidates[0]["reasons"]
    assert any("at or above workload ceiling" in reason for reason in reasons)


def test_single_gpu_favored_over_split_when_fitting(frankenstein: Topology) -> None:
    receipt = plan_placement(frankenstein, make_workload(vram_required_mib=10000))
    assert receipt.ok is True
    assert receipt.mode == "single_gpu"
    assert len(receipt.selected_uuids) == 1


def test_multi_gpu_split_when_single_cannot_fit(frankenstein: Topology) -> None:
    workload = make_workload(
        id="split",
        kind="moe_hybrid",
        vram_required_mib=36000,
        allow_multi_gpu=True,
        allow_cpu_offload=False,
    )
    receipt = plan_placement(frankenstein, workload)
    assert receipt.ok is True
    assert receipt.mode == "multi_gpu_split"
    assert receipt.selected_uuids == ("GPU-synth-p40-24g", "GPU-synth-v100-16g")
    assert receipt.cuda_visible_devices == "GPU-synth-p40-24g,GPU-synth-v100-16g"
    assert receipt.layer_split_ratios == (0.6082, 0.3918)
    assert round(sum(receipt.layer_split_ratios), 6) == 1.0
    option_entries = [
        entry for entry in receipt.score_breakdown if entry.get("option") == "multi_gpu_split"
    ]
    assert len(option_entries) == 1
    assert option_entries[0]["p2p_penalty"] == -40.0


def test_nvlink_pair_preferred_over_pcie_and_no_p2p() -> None:
    first = make_gpu(
        "GPU-nv-a",
        compute_cap="7.0",
        name="Tesla V100",
        vram_total_mib=16384,
        vram_free_mib=16000,
        bandwidth_gbs=900.0,
        mem_type="hbm2",
        temp_c=40.0,
        temp_limit_c=90.0,
    )
    second = make_gpu(
        "GPU-nv-b",
        compute_cap="7.0",
        name="Tesla V100",
        vram_total_mib=16384,
        vram_free_mib=16000,
        bandwidth_gbs=900.0,
        mem_type="hbm2",
        temp_c=40.0,
        temp_limit_c=90.0,
    )
    third = make_gpu(
        "GPU-nv-c",
        compute_cap="8.6",
        name="RTX 3060",
        vram_total_mib=12288,
        vram_free_mib=11000,
        temp_c=40.0,
    )
    topology = make_topology(
        [first, second, third],
        p2p={
            "GPU-nv-a|GPU-nv-b": "nvlink",
            "GPU-nv-a|GPU-nv-c": "pcie",
            "GPU-nv-b|GPU-nv-c": "no_p2p",
        },
    )
    receipt = plan_placement(
        topology,
        make_workload(id="nvsplit", vram_required_mib=25000, allow_cpu_offload=False),
    )
    assert receipt.ok is True
    assert receipt.mode == "multi_gpu_split"
    assert receipt.selected_uuids == ("GPU-nv-a", "GPU-nv-b")
    option_entries = [
        entry for entry in receipt.score_breakdown if entry.get("option") == "multi_gpu_split"
    ]
    assert option_entries[0]["p2p_penalty"] == 0.0


def test_oversized_moe_triggers_ram_offload_without_avx512(frankenstein: Topology) -> None:
    workload = load_workload(EXAMPLES / "workloads" / "moe-oversized.json")
    receipt = plan_placement(frankenstein, workload)
    assert receipt.ok is True
    assert receipt.mode == "gpu_plus_ram_offload"
    assert receipt.cpu_offload_recommended is True
    assert len(receipt.selected_uuids) == 1
    assert "AVX-512" in receipt.cpu_offload_note
    assert "offload" in receipt.cpu_offload_note
    assert "KV cache" in receipt.cpu_offload_note
    assert receipt.estimated_peak_vram_mib == 14488
    assert any(entry.get("option") == "gpu_plus_ram_offload" for entry in receipt.score_breakdown)


def test_offload_note_has_no_avx512_warning_when_supported() -> None:
    workload = load_workload(EXAMPLES / "workloads" / "moe-oversized.json")
    topology = make_topology(
        [make_gpu("GPU-big", vram_total_mib=24576, vram_free_mib=23000)],
        host=make_host(has_avx512=True),
    )
    receipt = plan_placement(topology, workload)
    assert receipt.ok is True
    assert receipt.mode == "gpu_plus_ram_offload"
    assert "lacks AVX-512" not in receipt.cpu_offload_note


def test_offload_rejected_when_ram_insufficient() -> None:
    topology = make_topology(
        [make_gpu("GPU-solo", vram_total_mib=8192, vram_free_mib=8000)],
        host=make_host(ram_total_gb=16.0, ram_free_gb=4.0),
    )
    workload = make_workload(
        id="no-ram",
        vram_required_mib=40000,
        allow_multi_gpu=False,
        allow_cpu_offload=True,
        kv_cache_ram_gb=8.0,
    )
    receipt = plan_placement(topology, workload)
    assert receipt.ok is False
    assert receipt.mode == "rejected"
    assert "vram_required_mib" in receipt.advice


def test_multi_gpu_disabled_rejected_with_advice(frankenstein: Topology) -> None:
    workload = make_workload(
        id="no-split",
        kind="moe_hybrid",
        vram_required_mib=36000,
        allow_multi_gpu=False,
        allow_cpu_offload=False,
    )
    receipt = plan_placement(frankenstein, workload)
    assert receipt.ok is False
    assert receipt.mode == "rejected"
    assert "allow_multi_gpu" in receipt.advice
    assert "allow_cpu_offload" in receipt.advice


def test_active_lease_reserve_blocks_gpu(frankenstein: Topology) -> None:
    lease = Lease(
        lease_id="lease-test",
        workload_id="other",
        priority="interactive",
        uuid_allocations={"GPU-synth-v100-16g": 15000},
        pid=12345,
        started_at=0.0,
        ttl_s=3600,
    )
    assert reserved_by_uuid([lease]) == {"GPU-synth-v100-16g": 15000}
    workload = load_workload(EXAMPLES / "workloads" / "llm-64k.json")
    receipt = plan_placement(frankenstein, workload, [lease])
    assert receipt.ok is True
    assert receipt.selected_uuids == ("GPU-synth-p40-24g",)
    rejected = {entry["uuid"]: entry["reasons"] for entry in receipt.rejected_candidates}
    assert any("no usable VRAM" in reason for reason in rejected["GPU-synth-v100-16g"])
    dict_receipt = plan_placement(frankenstein, workload, [lease.to_dict()])
    assert dict_receipt.to_dict() == receipt.to_dict()


def test_reserved_by_uuid_tolerates_malformed_dicts() -> None:
    totals = reserved_by_uuid(
        [
            {"uuid_allocations": {"GPU-x": 100, "GPU-y": "oops", "GPU-z": True}},
            {"uuid_allocations": {"GPU-x": 50}},
            {"uuid_allocations": "not-a-mapping"},
        ]
    )
    assert totals == {"GPU-x": 150}


def test_plan_is_deterministic_and_order_independent(frankenstein: Topology) -> None:
    workload = make_workload(id="split3", kind="moe_hybrid", vram_required_mib=40000)
    first = plan_placement(frankenstein, workload)
    second = plan_placement(frankenstein, workload)
    assert first.to_dict() == second.to_dict()
    assert first.mode == "multi_gpu_split"
    assert len(first.selected_uuids) == 3
    reversed_topology = Topology(
        gpus=tuple(reversed(frankenstein.gpus)),
        host=frankenstein.host,
        p2p_matrix=frankenstein.p2p_matrix,
        timestamp=frankenstein.timestamp,
    )
    assert plan_placement(reversed_topology, workload).to_dict() == first.to_dict()
    assert json.loads(json.dumps(first.to_dict())) == first.to_dict()


def test_all_thermal_rejections_produce_advice_without_candidates() -> None:
    hot = make_gpu("GPU-hot", temp_c=95.0, temp_limit_c=95.0)
    topology = make_topology([hot])
    receipt = plan_placement(topology, make_workload(max_temp_c=83.0))
    assert receipt.ok is False
    assert "thermal ceiling" in receipt.advice
    assert "no cooldown files were written" in receipt.advice


def test_empty_topology_is_rejected_cleanly() -> None:
    topology = make_topology([])
    receipt = plan_placement(topology, make_workload())
    assert receipt.ok is False
    assert receipt.rejected_candidates == ()
    assert "No GPU passed hard eligibility" in receipt.advice


def test_score_breakdown_is_transparent() -> None:
    receipt = plan_placement(
        load_topology(EXAMPLES / "frankenstein_3gpu_no_p2p.json"),
        make_workload(vram_required_mib=4096),
    )
    entry = receipt.score_breakdown[0]
    components = entry["components"]
    assert set(components) == {
        "bandwidth",
        "capacity",
        "tensor",
        "display",
        "thermal_headroom",
        "thermal_slope",
        "mem_class",
    }
    assert round(sum(components.values()), 3) == entry["score"]
    for weights in WEIGHTS.values():
        assert {"bandwidth", "capacity", "tensor", "display", "thermal", "mem_class"} <= set(
            weights
        )


@pytest.mark.parametrize(
    ("field", "value", "match"),
    [
        ("kind", "video", "unknown kind"),
        ("priority", "urgent", "unknown priority"),
        ("vram_required_mib", 0, "vram_required_mib"),
        ("ttl_s", 0, "ttl_s"),
        ("preferred_mem_class", "gpu", "preferred_mem_class"),
        ("max_temp_c", 0, "max_temp_c"),
        ("kv_cache_ram_gb", -1, "kv_cache_ram_gb"),
    ],
)
def test_workload_validation(field: str, value: object, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        make_workload(**{field: value})


def test_unknown_workload_field_is_rejected() -> None:
    with pytest.raises(ValueError, match="unknown field"):
        make_workload(command="rm -rf /")


def test_receipt_rejects_unknown_mode() -> None:
    from silicon_sched.models import PlacementReceipt

    with pytest.raises(ValueError, match="unknown mode"):
        PlacementReceipt(ok=True, mode="magic", workload_id="w")
