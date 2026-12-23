"""llama.cpp command generation from a placement receipt.

Pure function of (receipt, workload, topology): emits exact argv lists and a
shell-quoted command line for ``llama-server`` / ``llama-cli``, with hard
refusal for unsupported precision requests and explicit warnings for risky
configurations (no-AVX-512 CPU offload, long-prompt MTP regression, no-P2P
layer splits, unified memory).
"""

from __future__ import annotations

import shlex
from dataclasses import dataclass
from typing import Any

from .capabilities import capability_for, check_compatibility
from .models import GPUDevice, PlacementReceipt, Topology, Workload
from .scheduler import DEFAULT_HORIZON_MIN

BINARIES = ("llama-server", "llama-cli")


@dataclass(frozen=True, slots=True)
class CommandPlan:
    ok: bool
    mode: str
    profile: str
    mtp_enabled: bool
    argv: tuple[str, ...]
    shell_line: str
    warnings: tuple[str, ...]
    refusal_reasons: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "mode": self.mode,
            "profile": self.profile,
            "mtp_enabled": self.mtp_enabled,
            "argv": list(self.argv),
            "shell_line": self.shell_line,
            "warnings": list(self.warnings),
            "refusal_reasons": list(self.refusal_reasons),
        }


def _resolve_prompt_profile(workload: Workload) -> str:
    profile = workload.prompt_profile
    if profile in ("short", "long", "none"):
        return profile
    tags = {tag.strip().lower() for tag in workload.tags}
    if tags & {"agent", "long-prompt", "long-prompt-agent"} or workload.ctx_size >= 32768:
        return "long"
    if tags & {"coding", "mtp", "short-prompt", "speculative"}:
        return "short"
    return "none"


def _weighted_ratios(weights: list[float]) -> tuple[str, ...]:
    total = sum(weights)
    if total <= 0:
        weights = [1.0 for _ in weights]
        total = float(len(weights))
    parts = [round(weight / total, 3) for weight in weights[:-1]]
    remainder = round(1.0 - sum(parts), 3)
    parts.append(max(remainder, 0.0))
    return tuple(f"{part:.3f}" for part in parts)


def _tensor_split_weights(gpus: list[GPUDevice], horizon_min: float) -> list[float]:
    """Thermal/headroom-weighted split: usable VRAM x projected thermal headroom."""
    weights: list[float] = []
    for gpu in gpus:
        usable = max(gpu.vram_free_mib - gpu.reserve_mib, 1)
        projected = gpu.temp_c + gpu.temp_slope_c_per_min * horizon_min
        headroom = max(gpu.temp_limit_c - projected, 1.0)
        weights.append(float(usable) * headroom)
    return weights


def generate_command(
    receipt: PlacementReceipt,
    workload: Workload,
    topology: Topology,
    *,
    binary: str = "llama-server",
    model_path: str | None = None,
    host: str = "127.0.0.1",
    port: int = 8080,
    horizon_min: float = DEFAULT_HORIZON_MIN,
) -> CommandPlan:
    """Build a llama.cpp command for a placement receipt.

    Returns ``ok=False`` with ``refusal_reasons`` when the workload cannot run
    safely (rejected placement, unsupported precision/feature, or offload not
    allowed). Never raises for rejection cases; invalid CLI-level arguments
    (unknown binary/port) raise ``ValueError``.
    """
    if binary not in BINARIES:
        raise ValueError(f"binary must be one of {BINARIES}, got {binary!r}")
    if not (1 <= port <= 65535):
        raise ValueError(f"port must be 1..65535, got {port}")
    profile = _resolve_prompt_profile(workload)

    def refuse(reasons: list[str]) -> CommandPlan:
        deduped = list(dict.fromkeys(reason for reason in reasons if reason))
        if not deduped:
            deduped = [receipt.advice or "placement rejected"]
        return CommandPlan(
            ok=False,
            mode=binary,
            profile=profile,
            mtp_enabled=False,
            argv=(),
            shell_line="",
            warnings=(),
            refusal_reasons=tuple(deduped),
        )

    if not receipt.ok or not receipt.selected_uuids:
        reasons = [
            str(reason)
            for entry in receipt.rejected_candidates
            for reason in entry.get("reasons", [])
        ]
        if not reasons and receipt.advice:
            reasons = [receipt.advice]
        return refuse(reasons)

    selected: list[GPUDevice] = []
    refusal: list[str] = []
    for uuid in receipt.selected_uuids:
        gpu = topology.gpu(uuid)
        if gpu is None:
            refusal.append(f"selected GPU {uuid!r} is not present in the topology")
            continue
        selected.append(gpu)
        compatible, compat_reasons = check_compatibility(gpu, workload)
        if not compatible:
            refusal.extend(compat_reasons)
    our_offload = receipt.mode == "gpu_plus_ram_offload"
    if our_offload and not workload.allow_cpu_offload:
        refusal.append("placement requires CPU offload but workload.allow_cpu_offload is false")
    if refusal:
        return refuse(refusal)

    warnings: list[str] = []
    argv: list[str] = [binary, "-m", model_path or workload.model_path]
    if binary == "llama-server":
        argv += ["--host", host, "--port", str(port)]
    argv += ["--ctx-size", str(workload.ctx_size)]
    argv += ["--n-gpu-layers", "999"]

    if len(selected) > 1:
        pairs = [
            topology.p2p(selected[i].uuid, selected[j].uuid)
            for i in range(len(selected))
            for j in range(i + 1, len(selected))
        ]
        split_mode = "row" if all(link == "nvlink" for link in pairs) else "layer"
        argv += ["--split-mode", split_mode]
        ratios = _weighted_ratios(_tensor_split_weights(selected, horizon_min))
        argv += ["--tensor-split", ",".join(ratios)]
        if split_mode == "layer" and any(link != "nvlink" for link in pairs):
            warnings.append("Selected GPUs have no NVLink P2P link; layer split over PCIe is slow.")

    if our_offload:
        if workload.kind == "moe_hybrid" or workload.n_cpu_moe > 0:
            if workload.n_cpu_moe > 0:
                argv += ["--n-cpu-moe", str(workload.n_cpu_moe)]
            else:
                argv += ["--cpu-moe"]
        if not topology.host.has_avx512:
            warnings.append(
                "Host CPU lacks AVX-512 (Zen2-class): CPU MoE/prompt processing is "
                "memory-bandwidth-bound; expect lower TG t/s."
            )

    argv += ["--cache-type-k", workload.cache_type_k, "--cache-type-v", workload.cache_type_v]

    if workload.requires_flash_attn:
        argv += ["--flash-attn"]

    mtp_enabled = False
    if profile == "short":
        argv += ["--spec-type", "draft-mtp"]
        mtp_enabled = True
    elif profile == "long":
        warnings.append(
            "MTP/speculative decoding disabled for long-prompt agent profiles "
            "(prompt-processing / PP regression); enable only for short prompts."
        )

    offload_gb = 0.0
    if our_offload:
        offload_gb = max(workload.vram_required_mib - receipt.estimated_peak_vram_mib, 0) / 1024.0
    remaining_ram_gb = topology.host.ram_free_gb - workload.kv_cache_ram_gb - offload_gb
    cache_ram_emitted = False
    if remaining_ram_gb >= 6.0:
        cache_ram_mib = min(int((remaining_ram_gb - 4.0) * 1024), 16384)
        if cache_ram_mib >= 1024:
            argv += ["--cache-ram", str(cache_ram_mib)]
            cache_ram_emitted = True
    if not cache_ram_emitted:
        warnings.append(
            "--cache-ram omitted: host RAM is too tight after KV cache/offload reserves."
        )

    unified = False
    for gpu in selected:
        capability = capability_for(gpu.compute_cap, gpu.vendor)
        if capability is not None and capability.unified_memory:
            unified = True
            break
    if unified:
        warnings.append(
            "Unified memory: GPU VRAM is shared with host RAM; do not count host RAM "
            "and VRAM as additive capacity."
        )

    argv_tuple = tuple(argv)
    return CommandPlan(
        ok=True,
        mode=binary,
        profile=profile,
        mtp_enabled=mtp_enabled,
        argv=argv_tuple,
        shell_line=shlex.join(argv_tuple),
        warnings=tuple(warnings),
        refusal_reasons=(),
    )
