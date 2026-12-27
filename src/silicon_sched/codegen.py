"""Command generation from a placement receipt.

Pure functions of (receipt, workload, topology): emit exact argv lists and
shell-quoted command lines for:

* ``llama-server`` / ``llama-cli`` (engine ``llama``)
* ``sd-cli`` (engine ``sdcli``) for stable-diffusion.cpp image workloads

Hard refusal for unsupported precision / features / unpermitted offload and
explicit warnings for risky configurations (no-AVX-512 CPU offload,
long-prompt MTP regression, no-P2P layer splits, unified memory, unsupported
FlashAttention preference).
"""

from __future__ import annotations

import shlex
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from .capabilities import build_visibility_env, capability_for, check_compatibility
from .models import GPUDevice, PlacementReceipt, Topology, Workload
from .scheduler import DEFAULT_HORIZON_MIN

BINARIES = ("llama-server", "llama-cli")
ENGINES = ("llama", "sdcli", "vllm")
SD_DTYPE_AVOID = ("fp8", "bf16")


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
    engine: str = "llama"
    environment: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "engine": self.engine,
            "mode": self.mode,
            "profile": self.profile,
            "mtp_enabled": self.mtp_enabled,
            "argv": list(self.argv),
            "environment": dict(self.environment),
            "shell_line": self.shell_line,
            "warnings": list(self.warnings),
            "refusal_reasons": list(self.refusal_reasons),
        }


def _shell_line(environment: Mapping[str, str], argv: Sequence[str]) -> str:
    """Shell line with explicit device-visibility env prefix, in argv device order."""
    prefix = " ".join(f"{key}={shlex.quote(value)}" for key, value in environment.items())
    line = shlex.join(argv)
    return f"{prefix} {line}" if prefix else line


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
        projected = gpu.temp_c + (gpu.temp_slope_c_per_min or 0.0) * horizon_min
        headroom = max(gpu.temp_limit_c - projected, 1.0)
        weights.append(float(usable) * headroom)
    return weights


def _receipt_refusal_reasons(receipt: PlacementReceipt) -> list[str]:
    reasons = [
        str(reason) for entry in receipt.rejected_candidates for reason in entry.get("reasons", [])
    ]
    if not reasons and receipt.advice:
        reasons = [receipt.advice]
    return reasons


def _selected_devices(
    receipt: PlacementReceipt,
    workload: Workload,
    topology: Topology,
) -> tuple[list[GPUDevice], list[str]]:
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
    return selected, refusal


def _dedupe(reasons: list[str], fallback: str) -> tuple[str, ...]:
    deduped = list(dict.fromkeys(reason for reason in reasons if reason))
    if not deduped:
        deduped = [fallback]
    return tuple(deduped)


_BOOL_FLAGS = frozenset({"--cpu-moe", "--jinja"})
_FLAG_ALIASES: dict[str, tuple[str, ...]] = {"-m": ("--model",), "--model": ("-m",)}
_REQUIRED_LLAMA_FLAGS = ("-m", "--ctx-size", "--n-gpu-layers")
_REQUIRED_SDCLI_FLAGS = ("-m", "--width", "--height", "--steps", "--cfg-scale", "-o")
_REQUIRED_VLLM_FLAGS = ("--host", "--port", "--max-model-len", "--gpu-memory-utilization")


def _flag_groups(tokens: Sequence[str]) -> list[tuple[str | None, tuple[str, ...]]]:
    groups: list[tuple[str | None, tuple[str, ...]]] = []
    index = 0
    while index < len(tokens):
        token = tokens[index]
        if token.startswith("-") and token != "-":
            flag = token.split("=", 1)[0]
            if "=" in token or flag in _BOOL_FLAGS:
                groups.append((flag, (token,)))
                index += 1
                continue
            if index + 1 < len(tokens) and not tokens[index + 1].startswith("-"):
                groups.append((flag, (token, tokens[index + 1])))
                index += 2
            else:
                groups.append((flag, (token,)))
                index += 1
            continue
        groups.append((None, (token,)))
        index += 1
    return groups


def _flag_supported(flag: str, supported: frozenset[str]) -> bool:
    if flag in supported:
        return True
    return any(alias in supported for alias in _FLAG_ALIASES.get(flag, ()))


def _apply_supported_flags(
    argv: Sequence[str],
    supported_flags: frozenset[str],
    required_flags: Sequence[str],
) -> tuple[list[str], list[str], list[str]]:
    """Drop flags the engine binary does not advertise; report missing required flags."""
    kept: list[str] = []
    dropped: list[str] = []
    missing: list[str] = []
    for flag, tokens in _flag_groups(argv):
        if flag is None:
            kept.extend(tokens)
            continue
        if _flag_supported(flag, supported_flags):
            kept.extend(tokens)
            continue
        if flag in required_flags:
            missing.append(flag)
        else:
            dropped.append(flag)
    return kept, dropped, missing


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
    engine: str = "llama",
    allow_mixed_vendor: bool = False,
    supported_flags: frozenset[str] | None = None,
) -> CommandPlan:
    """Build an engine command for a placement receipt.

    ``engine="llama"`` emits ``llama-server``/``llama-cli`` argv;
    ``engine="sdcli"`` emits ``sd-cli`` flags for image workloads. Returns
    ``ok=False`` with ``refusal_reasons`` when the workload cannot run safely
    (rejected placement, unsupported precision/feature, unpermitted offload).
    ``supported_flags`` (from a probed engine binary) filters out flags the
    binary does not advertise and refuses when a required flag is missing.
    Invalid CLI-level arguments raise ``ValueError``.
    """
    if engine not in ENGINES:
        raise ValueError(f"engine must be one of {ENGINES}, got {engine!r}")
    if engine == "sdcli":
        return _generate_sdcli_command(
            receipt,
            workload,
            topology,
            model_path=model_path,
            allow_mixed_vendor=allow_mixed_vendor,
            supported_flags=supported_flags,
        )
    if engine == "vllm":
        return _generate_vllm_command(
            receipt,
            workload,
            topology,
            model_path=model_path,
            host=host,
            port=port,
            allow_mixed_vendor=allow_mixed_vendor,
            supported_flags=supported_flags,
        )
    if binary not in BINARIES:
        raise ValueError(f"binary must be one of {BINARIES}, got {binary!r}")
    if not (1 <= port <= 65535):
        raise ValueError(f"port must be 1..65535, got {port}")
    profile = _resolve_prompt_profile(workload)

    def refuse(reasons: list[str]) -> CommandPlan:
        return CommandPlan(
            ok=False,
            mode=binary,
            profile=profile,
            mtp_enabled=False,
            argv=(),
            shell_line="",
            warnings=(),
            refusal_reasons=_dedupe(reasons, receipt.advice or "placement rejected"),
            engine="llama",
        )

    if not receipt.ok or not receipt.selected_uuids:
        return refuse(_receipt_refusal_reasons(receipt))

    selected, refusal = _selected_devices(receipt, workload, topology)
    our_offload = receipt.mode == "gpu_plus_ram_offload"
    if our_offload and not workload.allow_cpu_offload:
        refusal.append("placement requires CPU offload but workload.allow_cpu_offload is false")
    try:
        visibility_env, vis_warnings = build_visibility_env(
            selected, allow_mixed_vendor=allow_mixed_vendor
        )
    except ValueError as exc:
        refusal.append(str(exc))
        visibility_env, vis_warnings = {}, []
    if refusal:
        return refuse(refusal)

    warnings: list[str] = list(vis_warnings)
    argv: list[str] = [binary, "-m", model_path or workload.model_path]
    if binary == "llama-server":
        argv += ["--host", host, "--port", str(port)]
        if workload.enable_jinja:
            argv += ["--jinja"]
        if workload.chat_template_file:
            argv += ["--chat-template-file", workload.chat_template_file]
    argv += ["--ctx-size", str(workload.ctx_size)]
    if workload.ubatch_size > 0:
        argv += ["--ubatch-size", str(workload.ubatch_size)]
    if workload.ctx_size_draft > 0:
        argv += ["--ctx-size-draft", str(workload.ctx_size_draft)]
    if workload.spec_type:
        argv += ["--spec-type", workload.spec_type]
    if workload.moe_cache_mib > 0:
        argv += ["--moe-cache-mib", str(workload.moe_cache_mib)]
        if len(selected) == 1 and workload.moe_cache_mib < 12000:
            warnings.append(
                f"Small single-GPU --moe-cache-mib ({workload.moe_cache_mib} MiB) can thrash "
                "PCIe on large MoE models; prefer static --n-cpu-moe on one GPU or a larger "
                "multi-GPU cache budget."
            )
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

    flash_supported: list[bool] = []
    for gpu in selected:
        capability = capability_for(gpu.compute_cap, gpu.vendor)
        flash_supported.append(capability is not None and capability.flash_attn)
    all_flash_supported = bool(selected) and all(flash_supported)
    flash_enabled = False
    if workload.requires_flash_attn:
        argv += ["--flash-attn", "on"]
        flash_enabled = True
    elif workload.prefer_flash_attn:
        if all_flash_supported:
            argv += ["--flash-attn", "on"]
            flash_enabled = True
        else:
            unsupported = [
                gpu.name
                for gpu, supported in zip(selected, flash_supported, strict=True)
                if not supported
            ]
            warnings.append(
                "FlashAttention requested (prefer_flash_attn) but not supported by "
                f"{', '.join(unsupported)}; --flash-attn omitted — q8_0 KV cache keeps "
                "long-context VRAM lower."
            )

    if (flash_enabled or workload.prefer_flash_attn) and (
        workload.cache_type_k != "f16" or workload.cache_type_v != "f16"
    ):
        volta_gpus = [
            gpu.name
            for gpu in selected
            if gpu.vendor == "nvidia" and gpu.compute_cap == "7.0"
        ]
        if volta_gpus:
            warnings.append(
                f"Volta GPU ({', '.join(volta_gpus)}) dequantizes quantized KV cache "
                f"({workload.cache_type_k}/{workload.cache_type_v}) to f16 on every "
                "FlashAttention call; consider f16 KV cache when VRAM permits."
            )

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

    if supported_flags is not None:
        argv, dropped, missing = _apply_supported_flags(
            argv, supported_flags, _REQUIRED_LLAMA_FLAGS
        )
        if missing:
            return refuse(
                ["engine binary lacks required flag(s): " + ", ".join(sorted(set(missing)))]
            )
        if dropped:
            warnings.append(
                "omitted flags not advertised by the engine binary: "
                + ", ".join(sorted(set(dropped)))
            )

    argv_tuple = tuple(argv)
    return CommandPlan(
        ok=True,
        mode=binary,
        profile=profile,
        mtp_enabled=mtp_enabled,
        argv=argv_tuple,
        shell_line=_shell_line(visibility_env, argv_tuple),
        warnings=tuple(warnings),
        refusal_reasons=(),
        engine="llama",
        environment=dict(visibility_env),
    )


def _generate_sdcli_command(
    receipt: PlacementReceipt,
    workload: Workload,
    topology: Topology,
    *,
    model_path: str | None = None,
    allow_mixed_vendor: bool = False,
    supported_flags: frozenset[str] | None = None,
) -> CommandPlan:
    """Emit ``sd-cli`` flags (stable-diffusion.cpp) for image workloads."""
    profile = _resolve_prompt_profile(workload)

    def refuse(reasons: list[str]) -> CommandPlan:
        return CommandPlan(
            ok=False,
            mode="sd-cli",
            profile=profile,
            mtp_enabled=False,
            argv=(),
            shell_line="",
            warnings=(),
            refusal_reasons=_dedupe(reasons, receipt.advice or "placement rejected"),
            engine="sdcli",
        )

    if not receipt.ok or not receipt.selected_uuids:
        return refuse(_receipt_refusal_reasons(receipt))
    if workload.kind != "image":
        return refuse(
            [
                f"sdcli engine supports image workloads only (kind='image'), got kind={workload.kind!r}"
            ]
        )
    if receipt.mode == "gpu_plus_ram_offload":
        return refuse(["sdcli engine does not support GPU+RAM offload placements"])

    selected, refusal = _selected_devices(receipt, workload, topology)
    warnings: list[str] = []
    for gpu in selected:
        capability = capability_for(gpu.compute_cap, gpu.vendor)
        for dtype in workload.requires_dtypes:
            if dtype in SD_DTYPE_AVOID and (capability is None or dtype not in capability.dtypes):
                refusal.append(
                    f"sd-cli: avoid {dtype} on {gpu.name} "
                    f"({gpu.vendor} {gpu.compute_cap}); use fp16 or quantized weights"
                )
        if (
            gpu.vendor == "nvidia"
            and capability is not None
            and capability.compute_cap in ("6.1", "7.0", "7.5")
        ):
            warnings.append(
                "sd-cli: Pascal/Volta selected — use fp16 or quantized weights; "
                "avoid fp8/bf16 (not natively supported on this silicon)."
            )
    try:
        visibility_env, vis_warnings = build_visibility_env(
            selected, allow_mixed_vendor=allow_mixed_vendor
        )
    except ValueError as exc:
        refusal.append(str(exc))
        visibility_env, vis_warnings = {}, []
    warnings.extend(vis_warnings)
    if refusal:
        return refuse(refusal)

    argv: list[str] = [
        "sd-cli",
        "-m",
        model_path or workload.model_path,
        "--width",
        str(workload.image_width),
        "--height",
        str(workload.image_height),
        "--steps",
        str(workload.image_steps),
        "--cfg-scale",
        f"{workload.image_cfg_scale:g}",
        "-o",
        workload.image_output,
    ]
    if supported_flags is not None:
        argv, dropped, missing = _apply_supported_flags(
            argv, supported_flags, _REQUIRED_SDCLI_FLAGS
        )
        if missing:
            return refuse(
                ["engine binary lacks required flag(s): " + ", ".join(sorted(set(missing)))]
            )
        if dropped:
            warnings.append(
                "omitted flags not advertised by the engine binary: "
                + ", ".join(sorted(set(dropped)))
            )
    argv_tuple = tuple(argv)
    return CommandPlan(
        ok=True,
        mode="sd-cli",
        profile=profile,
        mtp_enabled=False,
        argv=argv_tuple,
        shell_line=_shell_line(visibility_env, argv_tuple),
        warnings=tuple(warnings),
        refusal_reasons=(),
        engine="sdcli",
        environment=dict(visibility_env),
    )


def _generate_vllm_command(
    receipt: PlacementReceipt,
    workload: Workload,
    topology: Topology,
    *,
    model_path: str | None = None,
    host: str = "127.0.0.1",
    port: int = 8080,
    allow_mixed_vendor: bool = False,
    supported_flags: frozenset[str] | None = None,
) -> CommandPlan:
    """Emit a single-GPU ``vllm serve`` command (v0.8 adapter)."""
    profile = _resolve_prompt_profile(workload)

    def refuse(reasons: list[str]) -> CommandPlan:
        return CommandPlan(
            ok=False,
            mode="vllm",
            profile=profile,
            mtp_enabled=False,
            argv=(),
            shell_line="",
            warnings=(),
            refusal_reasons=_dedupe(reasons, receipt.advice or "placement rejected"),
            engine="vllm",
        )

    if not (1 <= port <= 65535):
        raise ValueError(f"port must be 1..65535, got {port}")
    if workload.kind == "image":
        return refuse(["vllm engine supports llm/moe_hybrid workloads only, got kind='image'"])
    if not receipt.ok or not receipt.selected_uuids:
        return refuse(_receipt_refusal_reasons(receipt))
    if receipt.mode == "gpu_plus_ram_offload":
        return refuse(["vllm adapter does not support GPU+RAM offload placements"])
    selected, refusal = _selected_devices(receipt, workload, topology)
    if len(selected) != 1:
        refusal.append(
            f"vllm adapter supports single-GPU placements only in v0.8 "
            f"(placement selects {len(selected)} GPU(s)); use llama for splits"
        )
        return refuse(refusal)
    try:
        visibility_env, vis_warnings = build_visibility_env(
            selected, allow_mixed_vendor=allow_mixed_vendor
        )
    except ValueError as exc:
        return refuse([str(exc)])
    if refusal:
        return refuse(refusal)
    gpu = selected[0]
    total_mib = max(gpu.vram_total_mib, 1)
    utilization = (workload.vram_required_mib + gpu.reserve_mib) / total_mib
    utilization = min(0.95, max(utilization, 0.05))
    warnings = list(vis_warnings)
    warnings.append(
        "vllm --gpu-memory-utilization is derived from (vram_required + reserve) / "
        "gpu_total and capped at 0.95; verify against measured peaks after calibration."
    )
    if utilization >= 0.95:
        warnings.append(
            "vllm --gpu-memory-utilization hit the 0.95 cap; the placement may not "
            "leave enough headroom for KV cache growth."
        )
    argv: list[str] = [
        "vllm",
        "serve",
        model_path or workload.model_path,
        "--host",
        host,
        "--port",
        str(port),
        "--max-model-len",
        str(workload.ctx_size),
        "--gpu-memory-utilization",
        f"{utilization:.2f}",
    ]
    if supported_flags is not None:
        argv, dropped, missing = _apply_supported_flags(argv, supported_flags, _REQUIRED_VLLM_FLAGS)
        if missing:
            return refuse(
                ["engine binary lacks required flag(s): " + ", ".join(sorted(set(missing)))]
            )
        if dropped:
            warnings.append(
                "omitted flags not advertised by the engine binary: "
                + ", ".join(sorted(set(dropped)))
            )
    argv_tuple = tuple(argv)
    return CommandPlan(
        ok=True,
        mode="vllm",
        profile=profile,
        mtp_enabled=False,
        argv=argv_tuple,
        shell_line=_shell_line(visibility_env, argv_tuple),
        warnings=tuple(warnings),
        refusal_reasons=(),
        engine="vllm",
        environment=dict(visibility_env),
    )
