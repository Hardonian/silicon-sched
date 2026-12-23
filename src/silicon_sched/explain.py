"""Placement explainability: per-device scoring, rejection reasons, VRAM budget."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

from .capabilities import capability_for
from .models import Lease, Topology, Workload
from .scheduler import (
    DEFAULT_HORIZON_MIN,
    evaluate_device,
    plan_placement,
    reserved_by_uuid,
)

EXPLANATION_VERSION = 1
DEFAULT_COMPUTE_BUFFER_RATIO = 0.05
DEFAULT_KV_CACHE_RATIO = 0.20


def compute_vram_budget(
    workload: Workload,
    topology: Topology,
    selected_uuids: Sequence[str],
) -> dict[str, Any]:
    """Predicted VRAM budget: weights + KV cache + compute buffer + reserve.

    Explicit ``workload.kv_cache_vram_mib`` / ``compute_buffer_mib`` values
    override the deterministic heuristic (5% compute buffer, 20% KV cache for
    LLM/MoE workloads, 0 for image workloads).
    """
    required = workload.vram_required_mib
    heuristic = False
    if workload.compute_buffer_mib > 0:
        compute_buffer = min(workload.compute_buffer_mib, required)
    else:
        heuristic = True
        compute_buffer = min(max(256, math.ceil(required * DEFAULT_COMPUTE_BUFFER_RATIO)), required)
    if workload.kv_cache_vram_mib > 0:
        kv_cache = min(workload.kv_cache_vram_mib, max(required - compute_buffer, 0))
    else:
        heuristic = True
        if workload.kind in ("llm", "moe_hybrid"):
            kv_cache = min(
                math.ceil(required * DEFAULT_KV_CACHE_RATIO), max(required - compute_buffer, 0)
            )
        else:
            kv_cache = 0
    weights = max(required - kv_cache - compute_buffer, 0)
    selected_gpus = [gpu for uuid in selected_uuids if (gpu := topology.gpu(uuid)) is not None]
    if selected_gpus:
        reserve = sum(gpu.reserve_mib for gpu in selected_gpus)
    elif topology.gpus:
        reserve = min(gpu.reserve_mib for gpu in topology.gpus)
    else:
        reserve = 0
    return {
        "weights_mib": weights,
        "kv_cache_mib": kv_cache,
        "compute_buffer_mib": compute_buffer,
        "reserve_mib": reserve,
        "required_mib": required,
        "total_mib": weights + kv_cache + compute_buffer + reserve,
        "heuristic": heuristic,
        "host_kv_cache_ram_gb": workload.kv_cache_ram_gb,
    }


def _option_p2p_penalty(receipt_breakdown: Sequence[Mapping[str, Any]]) -> float:
    for entry in receipt_breakdown:
        if entry.get("option") == "multi_gpu_split":
            value = entry.get("p2p_penalty", 0.0)
            if isinstance(value, int | float):
                return float(value)
    return 0.0


def build_explanation(
    topology: Topology,
    workload: Workload,
    active_leases: Sequence[Lease | Mapping[str, Any]] = (),
    *,
    horizon_min: float = DEFAULT_HORIZON_MIN,
    cooldown_uuids: Sequence[str] = (),
) -> dict[str, Any]:
    """Return a JSON-serializable explanation of a placement decision."""
    cooldowns = set(cooldown_uuids)
    receipt = plan_placement(
        topology,
        workload,
        active_leases,
        horizon_min=horizon_min,
        cooldown_uuids=tuple(cooldowns),
    )
    reserved = reserved_by_uuid(active_leases)
    rejection_map = {
        str(entry.get("uuid")): list(entry.get("reasons", []))
        for entry in receipt.rejected_candidates
    }
    selected = set(receipt.selected_uuids)
    devices: list[dict[str, Any]] = []
    for gpu in sorted(topology.gpus, key=lambda item: item.uuid):
        candidate, hard_reasons = evaluate_device(
            gpu,
            workload,
            reserved.get(gpu.uuid, 0),
            horizon_min,
            in_cooldown=gpu.uuid in cooldowns,
        )
        capability = capability_for(gpu.compute_cap, gpu.vendor)
        projected_temp = gpu.temp_c + (gpu.temp_slope_c_per_min or 0.0) * horizon_min
        usable_mib = max(gpu.vram_free_mib - reserved.get(gpu.uuid, 0) - gpu.reserve_mib, 0)
        if gpu.uuid in selected:
            status = "selected"
            reasons: list[str] = []
        else:
            status = "rejected"
            reasons = rejection_map.get(gpu.uuid, hard_reasons)
        devices.append(
            {
                "uuid": gpu.uuid,
                "name": gpu.name,
                "vendor": gpu.vendor,
                "compute_cap": gpu.compute_cap,
                "bandwidth_tier": capability.bandwidth_tier if capability else "unknown",
                "status": status,
                "eligible": candidate is not None,
                "selected": gpu.uuid in selected,
                "score": candidate.score if candidate is not None else None,
                "components": (
                    {key: value for key, value in candidate.breakdown.items() if key != "total"}
                    if candidate is not None
                    else None
                ),
                "usable_vram_mib": candidate.usable_mib if candidate is not None else usable_mib,
                "reserve_mib": gpu.reserve_mib,
                "temp_c": gpu.temp_c,
                "temp_limit_c": gpu.temp_limit_c,
                "temp_slope_c_per_min": gpu.temp_slope_c_per_min,
                "slope_measured": gpu.temp_slope_c_per_min is not None,
                "projected_temp_c": round(projected_temp, 1),
                "thermal_margin_c": round(gpu.temp_limit_c - projected_temp, 1),
                "rejection_reasons": reasons,
            }
        )
    budget = compute_vram_budget(workload, topology, receipt.selected_uuids)
    return {
        "explanation_version": EXPLANATION_VERSION,
        "ok": receipt.ok,
        "workload_id": workload.id,
        "mode": receipt.mode,
        "selected_uuids": list(receipt.selected_uuids),
        "cuda_visible_devices": receipt.cuda_visible_devices,
        "layer_split_ratios": list(receipt.layer_split_ratios),
        "estimated_peak_vram_mib": receipt.estimated_peak_vram_mib,
        "thermal_margin_c": receipt.thermal_margin_c,
        "p2p_penalty": _option_p2p_penalty(receipt.score_breakdown),
        "score_breakdown": [dict(entry) for entry in receipt.score_breakdown],
        "devices": devices,
        "rejected_candidates": [dict(entry) for entry in receipt.rejected_candidates],
        "vram_budget": budget,
        "advice": receipt.advice,
    }


def format_explanation(data: Mapping[str, Any]) -> str:
    """Human-readable explanation report."""
    lines: list[str] = [
        f"workload: {data['workload_id']}",
        f"result: {'ADMITTED' if data['ok'] else 'REJECTED'} (mode={data['mode']})",
    ]
    if data["selected_uuids"]:
        lines.append(f"selected: {', '.join(data['selected_uuids'])}")
        lines.append(f"CUDA_VISIBLE_DEVICES={data['cuda_visible_devices']}")
    if data["layer_split_ratios"]:
        ratios = ", ".join(f"{ratio:.3f}" for ratio in data["layer_split_ratios"])
        lines.append(f"layer split ratios: {ratios}")
    if data["p2p_penalty"]:
        lines.append(f"p2p penalty: {data['p2p_penalty']}")
    budget = data["vram_budget"]
    lines.append(
        "vram budget (predicted): "
        f"weights={budget['weights_mib']} + kv_cache={budget['kv_cache_mib']} + "
        f"compute_buffer={budget['compute_buffer_mib']} + reserve={budget['reserve_mib']} "
        f"= {budget['total_mib']} MiB ({'heuristic' if budget['heuristic'] else 'explicit'})"
    )
    lines.append("devices:")
    for device in data["devices"]:
        marker = "SELECTED" if device["selected"] else "REJECTED"
        score_text = f"score={device['score']}" if device["score"] is not None else "score=n/a"
        lines.append(
            f"  [{marker}] {device['uuid']} ({device['name']}) "
            f"{device['vendor']} {device['compute_cap']} "
            f"tier={device['bandwidth_tier']} {score_text} eligible={device['eligible']}"
        )
        components = device["components"]
        if components:
            comp_text = ", ".join(f"{key}={components[key]}" for key in components)
            lines.append(f"    components: {comp_text}")
        slope = device.get("temp_slope_c_per_min")
        slope_text = f"{slope:.2f} C/min" if isinstance(slope, int | float) else "unmeasured"
        lines.append(
            f"    thermal: {device['temp_c']:.1f} C (slope {slope_text}) -> projected "
            f"{device['projected_temp_c']} C "
            f"(limit {device['temp_limit_c']:.1f} C, margin {device['thermal_margin_c']} C) | "
            f"usable_vram={device['usable_vram_mib']} MiB reserve={device['reserve_mib']} MiB"
        )
        if device["rejection_reasons"]:
            lines.append("    rejection reasons:")
            for reason in device["rejection_reasons"]:
                lines.append(f"      - {reason}")
    if data["advice"]:
        lines.append(f"advice: {data['advice']}")
    return "\n".join(lines)
