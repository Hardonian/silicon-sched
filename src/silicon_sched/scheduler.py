"""Deterministic, physics-aware placement solver.

``plan_placement`` is pure: identical inputs produce identical receipts and
the result does not depend on the order of GPUs in the topology. Every GPU
that is not selected appears in ``rejected_candidates`` with exact reasons,
and every score is a documented weighted sum (no hidden state, no ML).
"""

from __future__ import annotations

import itertools
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from .capabilities import REFERENCE_BANDWIDTH_GBS, capability_for, check_compatibility
from .models import GPUDevice, Lease, PlacementReceipt, Topology, Workload

#: Transparent per-workload scoring weights. Each component contributes at
#: most +/- its weight. ``display`` and ``thermal_slope`` are penalties.
WEIGHTS: dict[str, dict[str, float]] = {
    "llm": {
        "bandwidth": 30.0,
        "capacity": 10.0,
        "tensor": 15.0,
        "display": 12.0,
        "thermal": 10.0,
        "mem_class": 8.0,
    },
    "image": {
        "bandwidth": 6.0,
        "capacity": 40.0,
        "tensor": 2.0,
        "display": 15.0,
        "thermal": 10.0,
        "mem_class": 4.0,
    },
    "embedding": {
        "bandwidth": 20.0,
        "capacity": 10.0,
        "tensor": 10.0,
        "display": 10.0,
        "thermal": 10.0,
        "mem_class": 6.0,
    },
    "moe_hybrid": {
        "bandwidth": 20.0,
        "capacity": 20.0,
        "tensor": 10.0,
        "display": 10.0,
        "thermal": 10.0,
        "mem_class": 6.0,
    },
}

#: Option-level penalties. ``nvlink`` is free, ``pcie`` is moderate, and
#: ``no_p2p`` is strong (a layer split over PCIe without P2P is very slow).
P2P_PENALTY: dict[str, float] = {"nvlink": 0.0, "pcie": 15.0, "no_p2p": 40.0}
OFFLOAD_PENALTY = 15.0
NO_AVX512_PENALTY = 5.0
CAPACITY_REFERENCE_MIB = 24576.0
SLOPE_REFERENCE_C_PER_MIN = 10.0
DEFAULT_HORIZON_MIN = 10.0
MIN_SPLIT_CHUNK_MIB = 256
MAX_OFFLOAD_CAPACITY_BONUS_GIB = 32.0


def _round(value: float, digits: int = 3) -> float:
    rounded = round(value, digits)
    return 0.0 if rounded == 0 else rounded


def lease_allocations(lease: Lease | Mapping[str, Any]) -> dict[str, int]:
    """Extract ``uuid -> reserved MiB`` from a :class:`Lease` or lease dict."""
    if isinstance(lease, Lease):
        return dict(lease.uuid_allocations)
    raw = lease.get("uuid_allocations", {})
    if not isinstance(raw, Mapping):
        return {}
    result: dict[str, int] = {}
    for key, value in raw.items():
        if isinstance(key, str) and isinstance(value, int | float) and not isinstance(value, bool):
            result[key] = max(int(value), 0)
    return result


def reserved_by_uuid(active_leases: Sequence[Lease | Mapping[str, Any]] = ()) -> dict[str, int]:
    """Total MiB reserved per GPU UUID across all active leases."""
    totals: dict[str, int] = {}
    for lease in active_leases:
        for uuid, mib in lease_allocations(lease).items():
            totals[uuid] = totals.get(uuid, 0) + mib
    return totals


@dataclass(frozen=True, slots=True)
class _Candidate:
    gpu: GPUDevice
    usable_mib: int
    projected_temp_c: float
    score: float
    breakdown: dict[str, float]


def _projected_temp(gpu: GPUDevice, horizon_min: float) -> float:
    # A single-shot probe cannot measure a slope (None); treat unknown slope as
    # zero for projection only and never claim it was measured.
    slope = gpu.temp_slope_c_per_min or 0.0
    return gpu.temp_c + slope * horizon_min


def _score_gpu(
    gpu: GPUDevice, workload: Workload, usable_mib: int, horizon_min: float
) -> dict[str, float]:
    weights = WEIGHTS[workload.kind]
    capability = capability_for(gpu.compute_cap, gpu.vendor)
    projected = _projected_temp(gpu, horizon_min)

    bandwidth = weights["bandwidth"] * min(gpu.bandwidth_gbs / REFERENCE_BANDWIDTH_GBS, 1.0)
    slack_mib = max(usable_mib - workload.vram_required_mib, 0)
    capacity = weights["capacity"] * min(slack_mib / CAPACITY_REFERENCE_MIB, 1.0)
    tensor = 0.0
    if (
        capability is not None
        and capability.tensor_cores
        and any(dtype in ("fp16", "bf16") for dtype in workload.requires_dtypes)
    ):
        tensor = weights["tensor"]
    display = -weights["display"] if gpu.display_attached else 0.0
    headroom_ratio = max(0.0, min((gpu.temp_limit_c - projected) / gpu.temp_limit_c, 1.0))
    thermal_headroom = weights["thermal"] * headroom_ratio
    slope_ratio = min(max(gpu.temp_slope_c_per_min or 0.0, 0.0) / SLOPE_REFERENCE_C_PER_MIN, 1.0)
    thermal_slope = -weights["thermal"] * slope_ratio
    mem_class = 0.0
    if workload.preferred_mem_class and gpu.mem_type.startswith(workload.preferred_mem_class):
        mem_class = weights["mem_class"]

    components: dict[str, float] = {
        "bandwidth": _round(bandwidth),
        "capacity": _round(capacity),
        "tensor": _round(tensor),
        "display": _round(display),
        "thermal_headroom": _round(thermal_headroom),
        "thermal_slope": _round(thermal_slope),
        "mem_class": _round(mem_class),
    }
    components["total"] = _round(sum(components.values()))
    return components


def _evaluate_gpu(
    gpu: GPUDevice,
    workload: Workload,
    reserved_mib: int,
    horizon_min: float,
    *,
    in_cooldown: bool = False,
) -> tuple[_Candidate | None, list[str]]:
    """Apply hard eligibility filters to one GPU; return (candidate, reasons)."""
    reasons: list[str] = []
    compatible, compat_reasons = check_compatibility(gpu, workload)
    if not compatible:
        reasons.extend(compat_reasons)

    if in_cooldown:
        reasons.append(
            "GPU is in a post-failure cooldown window after an unhealthy release; "
            "wait for the cooldown to expire"
        )

    usable_mib = gpu.vram_free_mib - reserved_mib - gpu.reserve_mib
    if usable_mib <= 0:
        reasons.append(
            "no usable VRAM: "
            f"free {gpu.vram_free_mib} MiB - active leases {reserved_mib} MiB "
            f"- safety reserve {gpu.reserve_mib} MiB = {usable_mib} MiB"
        )

    projected = _projected_temp(gpu, horizon_min)
    if gpu.temp_c >= workload.max_temp_c:
        reasons.append(
            f"temperature {gpu.temp_c:.1f} C is at or above workload ceiling "
            f"{workload.max_temp_c:.1f} C"
        )
    if projected >= gpu.temp_limit_c:
        reasons.append(
            f"projected temperature {projected:.1f} C over {horizon_min:.0f} min reaches GPU "
            f"limit {gpu.temp_limit_c:.1f} C (slope {gpu.temp_slope_c_per_min:.1f} C/min)"
        )

    if reasons:
        return None, reasons
    breakdown = _score_gpu(gpu, workload, usable_mib, horizon_min)
    candidate = _Candidate(
        gpu=gpu,
        usable_mib=usable_mib,
        projected_temp_c=projected,
        score=breakdown["total"],
        breakdown=breakdown,
    )
    return candidate, []


def evaluate_device(
    gpu: GPUDevice,
    workload: Workload,
    reserved_mib: int,
    horizon_min: float = DEFAULT_HORIZON_MIN,
    *,
    in_cooldown: bool = False,
) -> tuple[_Candidate | None, list[str]]:
    """Public wrapper around the hard filter + scoring for one device.

    Used by explainability / simulation so every device gets the same exact
    eligibility reasons and score components as the solver.
    """
    return _evaluate_gpu(gpu, workload, reserved_mib, horizon_min, in_cooldown=in_cooldown)


def _pick_best(candidates: Sequence[_Candidate]) -> _Candidate:
    return min(candidates, key=lambda cand: (-cand.score, cand.gpu.uuid))


def _thermal_margin(topology: Topology, uuids: Sequence[str], horizon_min: float) -> float:
    margins: list[float] = []
    for uuid in uuids:
        gpu = topology.gpu(uuid)
        if gpu is not None:
            margins.append(gpu.temp_limit_c - _projected_temp(gpu, horizon_min))
    return _round(min(margins), 2) if margins else 0.0


def _gpu_entry(candidate: _Candidate) -> dict[str, Any]:
    return {
        "uuid": candidate.gpu.uuid,
        "name": candidate.gpu.name,
        "score": candidate.score,
        "components": {key: value for key, value in candidate.breakdown.items() if key != "total"},
    }


def _build_rejected(
    *,
    topology: Topology,
    selected_uuids: Sequence[str],
    candidates: Mapping[str, _Candidate],
    hard_rejections: Mapping[str, list[str]],
    required_mib: int,
    mode: str,
    selected_score: float = 0.0,
) -> tuple[dict[str, Any], ...]:
    selected = set(selected_uuids)
    entries: list[dict[str, Any]] = []
    for gpu in sorted(topology.gpus, key=lambda item: item.uuid):
        if gpu.uuid in selected:
            continue
        if gpu.uuid in hard_rejections:
            reasons = list(hard_rejections[gpu.uuid])
        else:
            cand = candidates[gpu.uuid]
            if mode == "single_gpu":
                if cand.usable_mib < required_mib:
                    reasons = [
                        "insufficient VRAM for single-GPU placement: "
                        f"need {required_mib} MiB, usable {cand.usable_mib} MiB"
                    ]
                else:
                    reasons = [
                        f"not selected: lower score than selected GPU "
                        f"({cand.score:.2f} vs {selected_score:.2f})"
                    ]
            elif mode == "multi_gpu_split":
                reasons = [
                    "not selected: better-scoring GPU subset chosen "
                    f"(usable {cand.usable_mib} MiB, score {cand.score:.2f})"
                ]
            elif mode == "gpu_plus_ram_offload":
                reasons = [
                    "not selected: lower offload utility than chosen GPU "
                    f"(usable {cand.usable_mib} MiB, score {cand.score:.2f})"
                ]
            elif cand.usable_mib < required_mib:
                reasons = [
                    f"insufficient VRAM: need {required_mib} MiB, usable {cand.usable_mib} MiB"
                ]
            else:
                reasons = ["not selected: no placement option available"]
        entries.append({"uuid": gpu.uuid, "name": gpu.name, "reasons": reasons})
    return tuple(entries)


def _layer_split_ratios(usable: Sequence[int]) -> tuple[float, ...]:
    total = sum(usable)
    if total <= 0 or len(usable) < 2:
        return tuple(1.0 for _ in usable)
    parts = [round(value / total, 4) for value in usable[:-1]]
    remainder = round(1.0 - sum(parts), 4)
    return (*parts, max(remainder, 0.0))


@dataclass(frozen=True, slots=True)
class _SplitOption:
    uuids: tuple[str, ...]
    candidates: tuple[_Candidate, ...]
    p2p_penalty: float
    utility: float
    ratios: tuple[float, ...]


def _best_split(
    topology: Topology, candidates: Sequence[_Candidate], required_mib: int
) -> _SplitOption | None:
    best: _SplitOption | None = None
    ordered = sorted(candidates, key=lambda cand: cand.gpu.uuid)
    for size in range(2, len(ordered) + 1):
        for combo in itertools.combinations(ordered, size):
            if any(cand.usable_mib < MIN_SPLIT_CHUNK_MIB for cand in combo):
                continue
            if sum(cand.usable_mib for cand in combo) < required_mib:
                continue
            uuids = tuple(cand.gpu.uuid for cand in combo)
            penalty = 0.0
            for first, second in itertools.combinations(uuids, 2):
                penalty += P2P_PENALTY[topology.p2p(first, second)]
            utility = sum(cand.score for cand in combo) / size - penalty
            option = _SplitOption(
                uuids=uuids,
                candidates=combo,
                p2p_penalty=penalty,
                utility=utility,
                ratios=_layer_split_ratios([cand.usable_mib for cand in combo]),
            )
            if best is None or _split_sort_key(option) < _split_sort_key(best):
                best = option
    return best


def _split_sort_key(option: _SplitOption) -> tuple[float, int, float, tuple[str, ...]]:
    return (
        round(option.p2p_penalty, 6),
        len(option.uuids),
        -round(option.utility, 6),
        option.uuids,
    )


def _offload_utility(candidate: _Candidate, topology: Topology) -> float:
    capacity_bonus = min(candidate.usable_mib / 1024.0, MAX_OFFLOAD_CAPACITY_BONUS_GIB)
    avx_penalty = 0.0 if topology.host.has_avx512 else NO_AVX512_PENALTY
    return candidate.score + capacity_bonus - OFFLOAD_PENALTY - avx_penalty


def _offload_note(topology: Topology, candidate: _Candidate, workload: Workload) -> str:
    offloaded_mib = max(workload.vram_required_mib - candidate.usable_mib, 0)
    on_gpu_mib = min(workload.vram_required_mib, candidate.usable_mib)
    host = topology.host
    note = (
        f"Place {on_gpu_mib / 1024.0:.1f} GiB on {candidate.gpu.name} and offload "
        f"~{offloaded_mib / 1024.0:.1f} GiB of weights to host RAM "
        "(--cpu-moe / --n-gpu-layers split) plus "
        f"{workload.kv_cache_ram_gb:.1f} GiB KV cache; host has {host.ram_free_gb:.1f} GiB free "
        f"of {host.ram_total_gb:.1f} GiB."
    )
    if not host.has_avx512:
        note += (
            " Host CPU lacks AVX-512 (Zen2-class): CPU MoE/prompt processing is "
            "memory-bandwidth-bound and slow; keep prompt batches small."
        )
    return note


def _best_offload(
    topology: Topology, candidates: Sequence[_Candidate], workload: Workload
) -> tuple[_Candidate | None, str]:
    best: _Candidate | None = None
    best_utility = 0.0
    for candidate in sorted(candidates, key=lambda cand: cand.gpu.uuid):
        capability = capability_for(candidate.gpu.compute_cap, candidate.gpu.vendor)
        if capability is not None and capability.unified_memory:
            # Host RAM and GPU memory are the same physical pool; offloading
            # to host RAM would not add capacity.
            continue
        offloaded_mib = max(workload.vram_required_mib - candidate.usable_mib, 0)
        ram_needed_gb = offloaded_mib / 1024.0 + workload.kv_cache_ram_gb
        if topology.host.ram_free_gb < ram_needed_gb:
            continue
        utility = _offload_utility(candidate, topology)
        if best is None or utility > best_utility:
            best = candidate
            best_utility = utility
    if best is None:
        return None, ""
    return best, _offload_note(topology, best, workload)


def _build_advice(
    *,
    topology: Topology,
    workload: Workload,
    hard_rejections: Mapping[str, list[str]],
    candidates: Sequence[_Candidate],
    required_mib: int,
    active_lease_count: int,
) -> str:
    del topology  # reserved for future topology-aware advice; keeps signature explicit
    sentences: list[str] = []
    all_reasons = [reason for reasons in hard_rejections.values() for reason in reasons]
    joined = " | ".join(all_reasons).lower()
    if workload.requires_dtypes and any(
        f"does not support {dtype}" in reason
        for reason in all_reasons
        for dtype in workload.requires_dtypes
    ):
        if "fp8" in workload.requires_dtypes and any(
            "does not support fp8" in reason for reason in all_reasons
        ):
            sentences.append(
                "Workload requires fp8, which needs Ada (sm_89) or newer; "
                "re-quantize to fp16/bf16 or INT8 and retry."
            )
        if "bf16" in workload.requires_dtypes and any(
            "does not support bf16" in reason for reason in all_reasons
        ):
            sentences.append(
                "Workload requires bf16, which needs Ampere (sm_80) or newer; "
                "use fp16 or INT8 weights on this rig."
            )
    if "cannot run flashattention" in joined:
        sentences.append(
            "FlashAttention requires sm_80+ GPUs; disable requires_flash_attn "
            "or target an Ampere-or-newer card."
        )
    if "unknown compute capability" in joined:
        sentences.append(
            "At least one GPU has an unknown compute capability; add an explicit "
            "capability-table entry before scheduling on it."
        )
    if any("temperature" in reason.lower() for reason in all_reasons):
        sentences.append(
            "A GPU is over its thermal ceiling; wait for it to cool or lower the "
            "workload's thermal demand (no cooldown files were written by this rejection)."
        )
    if active_lease_count and (
        any("no usable vram" in reason.lower() for reason in all_reasons)
        or any(cand.usable_mib < required_mib for cand in candidates)
    ):
        sentences.append(
            "Active leases reserve VRAM on some GPUs; wait for those leases to "
            "finish or expire, or lower vram_required_mib."
        )
    largest_usable = max((cand.usable_mib for cand in candidates), default=0)
    if candidates and largest_usable < required_mib:
        sentences.append(
            f"Largest eligible GPU has {largest_usable} MiB usable but the workload needs "
            f"{required_mib} MiB: reduce vram_required_mib (smaller quant/context), "
            "enable allow_multi_gpu, or enable allow_cpu_offload (if host RAM suffices)."
        )
    if not candidates and not sentences:
        sentences.append(
            "No GPU passed hard eligibility; inspect per-GPU reasons in rejected_candidates."
        )
    if not sentences:
        sentences.append("Lower vram_required_mib or free GPU memory and retry.")
    return " ".join(sentences)


def plan_placement(
    topology: Topology,
    workload: Workload,
    active_leases: Sequence[Lease | Mapping[str, Any]] = (),
    *,
    horizon_min: float = DEFAULT_HORIZON_MIN,
    cooldown_uuids: Sequence[str] = (),
) -> PlacementReceipt:
    """Compute a deterministic placement receipt for one workload.

    ``cooldown_uuids`` are devices inside a post-failure cooldown window; they
    are rejected with an explicit reason. Pure function: cooldowns are passed
    in, never read or written here.
    """
    reserved = reserved_by_uuid(active_leases)
    cooldowns = set(cooldown_uuids)
    candidates: list[_Candidate] = []
    candidates_by_uuid: dict[str, _Candidate] = {}
    hard_rejections: dict[str, list[str]] = {}
    for gpu in sorted(topology.gpus, key=lambda item: item.uuid):
        candidate, reasons = _evaluate_gpu(
            gpu,
            workload,
            reserved.get(gpu.uuid, 0),
            horizon_min,
            in_cooldown=gpu.uuid in cooldowns,
        )
        if candidate is None:
            hard_rejections[gpu.uuid] = reasons
        else:
            candidates.append(candidate)
            candidates_by_uuid[gpu.uuid] = candidate

    required = workload.vram_required_mib
    single_options = [cand for cand in candidates if cand.usable_mib >= required]
    if single_options:
        chosen = _pick_best(single_options)
        selected: tuple[str, ...] = (chosen.gpu.uuid,)
        return PlacementReceipt(
            ok=True,
            mode="single_gpu",
            workload_id=workload.id,
            selected_uuids=selected,
            cuda_visible_devices=chosen.gpu.uuid,
            layer_split_ratios=(),
            estimated_peak_vram_mib=required,
            thermal_margin_c=_thermal_margin(topology, selected, horizon_min),
            score_breakdown=(_gpu_entry(chosen),),
            rejected_candidates=_build_rejected(
                topology=topology,
                selected_uuids=selected,
                candidates=candidates_by_uuid,
                hard_rejections=hard_rejections,
                required_mib=required,
                mode="single_gpu",
                selected_score=chosen.score,
            ),
        )

    split_option: _SplitOption | None = None
    if workload.allow_multi_gpu and len(candidates) >= 2:
        split_option = _best_split(topology, candidates, required)
    offload_option: _Candidate | None = None
    offload_note = ""
    if workload.allow_cpu_offload and candidates:
        offload_option, offload_note = _best_offload(topology, candidates, workload)

    offload_utility: float | None = None
    if offload_option is not None:
        offload_utility = _offload_utility(offload_option, topology)
    use_split = split_option is not None and (
        offload_utility is None or split_option.utility >= offload_utility
    )

    if use_split and split_option is not None:
        selected = split_option.uuids
        breakdown: tuple[dict[str, Any], ...] = (
            *(_gpu_entry(cand) for cand in split_option.candidates),
            {
                "option": "multi_gpu_split",
                "p2p_penalty": _round(-split_option.p2p_penalty),
                "utility": _round(split_option.utility),
            },
        )
        return PlacementReceipt(
            ok=True,
            mode="multi_gpu_split",
            workload_id=workload.id,
            selected_uuids=selected,
            cuda_visible_devices=",".join(selected),
            layer_split_ratios=split_option.ratios,
            estimated_peak_vram_mib=required,
            thermal_margin_c=_thermal_margin(topology, selected, horizon_min),
            score_breakdown=breakdown,
            rejected_candidates=_build_rejected(
                topology=topology,
                selected_uuids=selected,
                candidates=candidates_by_uuid,
                hard_rejections=hard_rejections,
                required_mib=required,
                mode="multi_gpu_split",
            ),
        )

    if offload_option is not None and offload_utility is not None:
        selected = (offload_option.gpu.uuid,)
        breakdown = (
            _gpu_entry(offload_option),
            {
                "option": "gpu_plus_ram_offload",
                "offload_penalty": _round(-OFFLOAD_PENALTY),
                "avx512_penalty": 0.0 if topology.host.has_avx512 else -NO_AVX512_PENALTY,
                "utility": _round(offload_utility),
            },
        )
        return PlacementReceipt(
            ok=True,
            mode="gpu_plus_ram_offload",
            workload_id=workload.id,
            selected_uuids=selected,
            cuda_visible_devices=offload_option.gpu.uuid,
            layer_split_ratios=(),
            estimated_peak_vram_mib=min(required, offload_option.usable_mib),
            thermal_margin_c=_thermal_margin(topology, selected, horizon_min),
            cpu_offload_recommended=True,
            cpu_offload_note=offload_note,
            score_breakdown=breakdown,
            rejected_candidates=_build_rejected(
                topology=topology,
                selected_uuids=selected,
                candidates=candidates_by_uuid,
                hard_rejections=hard_rejections,
                required_mib=required,
                mode="gpu_plus_ram_offload",
            ),
        )

    return PlacementReceipt(
        ok=False,
        mode="rejected",
        workload_id=workload.id,
        rejected_candidates=_build_rejected(
            topology=topology,
            selected_uuids=(),
            candidates=candidates_by_uuid,
            hard_rejections=hard_rejections,
            required_mib=required,
            mode="rejected",
        ),
        advice=_build_advice(
            topology=topology,
            workload=workload,
            hard_rejections=hard_rejections,
            candidates=candidates,
            required_mib=required,
            active_lease_count=len(active_leases),
        ),
    )
