"""Multi-vendor silicon capability matrix and hardware reference tables.

Compatibility is a hard, fail-closed guard: an unsupported dtype or feature
is never silently accepted, and an unknown vendor / architecture / compute
capability is rejected rather than assumed capable.

The per-vendor tables are conservative *baselines* for scheduling decisions,
not benchmark claims. They are intentionally explicit: a new architecture
requires a new table entry and a test.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from .models import GPUDevice, Workload, normalize_arch, normalize_compute_cap

DEFAULT_TEMP_LIMIT_C = 85.0
#: V100 SXM2 HBM2 bandwidth: used to normalise the bandwidth score to 1.0.
REFERENCE_BANDWIDTH_GBS = 900.0

#: Coarse bandwidth tiers used by non-NVIDIA probes when no exact figure is
#: available from the vendor tool. Documented proxy, not a measurement.
BANDWIDTH_TIER_GBS: dict[str, float] = {
    "entry": 60.0,
    "moderate": 120.0,
    "high": 450.0,
    "very_high": 1500.0,
    "unknown": 0.0,
}


@dataclass(frozen=True, slots=True)
class SiliconCapability:
    compute_cap: str
    arch: str
    tensor_cores: bool
    dtypes: frozenset[str]
    flash_attn: bool
    notes: str = ""
    vendor: str = "nvidia"
    bandwidth_tier: str = "unknown"
    unified_memory: bool = False


_NV_PASCAL = frozenset({"fp32", "fp16", "int8_dp4a"})
_NV_VOLTA = frozenset({"fp32", "fp16", "int8_dp4a"})
_NV_TURING = frozenset({"fp32", "fp16", "int8_dp4a", "int8_tensor"})
_NV_AMPERE = frozenset({"fp32", "fp16", "bf16", "tf32", "int8_dp4a", "int8_tensor"})
_NV_ADA_HOPPER = _NV_AMPERE | {"fp8"}

#: Documented NVIDIA capability table. Anything missing fails closed.
NVIDIA_TABLE: dict[str, SiliconCapability] = {
    "6.1": SiliconCapability(
        compute_cap="6.1",
        arch="Pascal (GP10x: Tesla P40, GTX 1080 Ti)",
        tensor_cores=False,
        dtypes=_NV_PASCAL,
        flash_attn=False,
        notes="No Tensor Cores; FP16 is 1/64-rate; BF16/FP8 unsupported; INT8 via DP4A.",
        vendor="nvidia",
        bandwidth_tier="moderate",
    ),
    "7.0": SiliconCapability(
        compute_cap="7.0",
        arch="Volta (V100)",
        tensor_cores=True,
        dtypes=_NV_VOLTA,
        flash_attn=False,
        notes="HBM2; FP16 Tensor Cores; BF16/FP8 unsupported; FlashAttention needs sm_80+.",
        vendor="nvidia",
        bandwidth_tier="high",
    ),
    "7.5": SiliconCapability(
        compute_cap="7.5",
        arch="Turing (T4, RTX 20xx)",
        tensor_cores=True,
        dtypes=_NV_TURING,
        flash_attn=False,
        notes="FP16/INT8 Tensor Cores; BF16/FP8 unsupported; FlashAttention needs sm_80+.",
        vendor="nvidia",
        bandwidth_tier="high",
    ),
    "8.0": SiliconCapability(
        compute_cap="8.0",
        arch="Ampere datacenter (A100)",
        tensor_cores=True,
        dtypes=_NV_AMPERE,
        flash_attn=True,
        notes="BF16/FP16/TF32 Tensor Cores; no native FP8.",
        vendor="nvidia",
        bandwidth_tier="very_high",
    ),
    "8.6": SiliconCapability(
        compute_cap="8.6",
        arch="Ampere consumer (RTX 30xx, A10)",
        tensor_cores=True,
        dtypes=_NV_AMPERE,
        flash_attn=True,
        notes="BF16/FP16 Tensor Cores; no native FP8; FlashAttention supported.",
        vendor="nvidia",
        bandwidth_tier="high",
    ),
    "8.7": SiliconCapability(
        compute_cap="8.7",
        arch="Ampere Jetson (Orin)",
        tensor_cores=True,
        dtypes=_NV_AMPERE,
        flash_attn=True,
        notes="BF16/FP16 Tensor Cores; no native FP8.",
        vendor="nvidia",
        bandwidth_tier="moderate",
    ),
    "8.9": SiliconCapability(
        compute_cap="8.9",
        arch="Ada Lovelace (RTX 40xx, L40S)",
        tensor_cores=True,
        dtypes=_NV_ADA_HOPPER,
        flash_attn=True,
        notes="Native FP8 + BF16 Tensor Cores; FlashAttention supported.",
        vendor="nvidia",
        bandwidth_tier="very_high",
    ),
    "9.0": SiliconCapability(
        compute_cap="9.0",
        arch="Hopper (H100/H200)",
        tensor_cores=True,
        dtypes=_NV_ADA_HOPPER,
        flash_attn=True,
        notes="Native FP8 + BF16 Tensor Cores; FlashAttention supported.",
        vendor="nvidia",
        bandwidth_tier="very_high",
    ),
    "10.0": SiliconCapability(
        compute_cap="10.0",
        arch="Blackwell datacenter (B100/B200, sm_100)",
        tensor_cores=True,
        dtypes=_NV_ADA_HOPPER,
        flash_attn=True,
        notes="FP8/BF16 capability baseline mirrors Hopper; FP4 not modelled.",
        vendor="nvidia",
        bandwidth_tier="very_high",
    ),
    "12.0": SiliconCapability(
        compute_cap="12.0",
        arch="Blackwell consumer (RTX 50xx, sm_120)",
        tensor_cores=True,
        dtypes=_NV_ADA_HOPPER,
        flash_attn=True,
        notes="FP8/BF16 capability baseline mirrors Hopper; FP4 not modelled.",
        vendor="nvidia",
        bandwidth_tier="high",
    ),
}

_AMD_CDNA2 = frozenset({"fp32", "fp16", "bf16", "int8_tensor"})
_AMD_CDNA3 = _AMD_CDNA2 | {"fp8"}
_AMD_RDNA3 = frozenset({"fp32", "fp16", "bf16", "int8_tensor"})
_AMD_RDNA4 = _AMD_RDNA3 | {"fp8"}

AMD_TABLE: dict[str, SiliconCapability] = {
    "cdna2": SiliconCapability(
        compute_cap="cdna2",
        arch="AMD CDNA 2 (MI200 / gfx90a)",
        tensor_cores=True,
        dtypes=_AMD_CDNA2,
        flash_attn=True,
        notes="ROCm; HBM2e class; FP16/BF16 matrix cores; no native FP8; ROCm FlashAttention.",
        vendor="amd",
        bandwidth_tier="very_high",
    ),
    "cdna3": SiliconCapability(
        compute_cap="cdna3",
        arch="AMD CDNA 3 (MI300 / gfx942)",
        tensor_cores=True,
        dtypes=_AMD_CDNA3,
        flash_attn=True,
        notes="ROCm; HBM3 class; native FP8 + BF16 matrix cores; ROCm FlashAttention.",
        vendor="amd",
        bandwidth_tier="very_high",
    ),
    "rdna3": SiliconCapability(
        compute_cap="rdna3",
        arch="AMD RDNA 3 (RX 7000 / gfx1100)",
        tensor_cores=True,
        dtypes=_AMD_RDNA3,
        flash_attn=True,
        notes="ROCm; GDDR6 class; WMMA FP16/BF16/INT8; no native FP8 baseline.",
        vendor="amd",
        bandwidth_tier="high",
    ),
    "rdna4": SiliconCapability(
        compute_cap="rdna4",
        arch="AMD RDNA 4 (RX 9000 / gfx1200)",
        tensor_cores=True,
        dtypes=_AMD_RDNA4,
        flash_attn=True,
        notes="ROCm; GDDR6 class; WMMA FP16/BF16/INT8 with FP8 baseline; verify ROCm version.",
        vendor="amd",
        bandwidth_tier="high",
    ),
}

_INTEL_ALCHEMIST = frozenset({"fp32", "fp16", "bf16", "int8_tensor"})
_INTEL_BATTLEMAGE = frozenset({"fp32", "fp16", "bf16", "int8_tensor"})

INTEL_TABLE: dict[str, SiliconCapability] = {
    "alchemist": SiliconCapability(
        compute_cap="alchemist",
        arch="Intel Arc Alchemist (Xe-HPG)",
        tensor_cores=True,
        dtypes=_INTEL_ALCHEMIST,
        flash_attn=False,
        notes="XMX matrix engines; FP16/BF16/INT8; SYCL/oneAPI (IPEX-LLM, llama.cpp SYCL); "
        "no native FP8 baseline; no FlashAttention baseline.",
        vendor="intel",
        bandwidth_tier="high",
    ),
    "battlemage": SiliconCapability(
        compute_cap="battlemage",
        arch="Intel Arc Battlemage (Xe2)",
        tensor_cores=True,
        dtypes=_INTEL_BATTLEMAGE,
        flash_attn=False,
        notes="Xe2 XMX matrix engines; FP16/BF16/INT8; SYCL/oneAPI; "
        "no native FP8 baseline; no FlashAttention baseline.",
        vendor="intel",
        bandwidth_tier="high",
    ),
}

_APPLE_BASE = frozenset({"fp32", "fp16"})
_APPLE_BF16 = _APPLE_BASE | {"bf16"}


def _apple_cap(chip: str, arch: str, dtypes: frozenset[str], tier: str) -> SiliconCapability:
    return SiliconCapability(
        compute_cap=chip,
        arch=arch,
        tensor_cores=False,
        dtypes=dtypes,
        flash_attn=False,
        notes="Unified memory shared with host RAM (not additive with RAM offload); "
        "Metal backend; no CUDA; FlashAttention/Metal kernels are backend-dependent "
        "and not assumed.",
        vendor="apple",
        bandwidth_tier=tier,
        unified_memory=True,
    )


APPLE_TABLE: dict[str, SiliconCapability] = {
    "m1": _apple_cap("m1", "Apple Silicon M1 (Metal)", _APPLE_BASE, "moderate"),
    "m2": _apple_cap("m2", "Apple Silicon M2 (Metal)", _APPLE_BF16, "moderate"),
    "m3": _apple_cap("m3", "Apple Silicon M3 (Metal)", _APPLE_BF16, "high"),
    "m4": _apple_cap("m4", "Apple Silicon M4 (Metal)", _APPLE_BF16, "high"),
}

#: Backwards-compatible alias for the NVIDIA table.
CAPABILITY_TABLE: dict[str, SiliconCapability] = NVIDIA_TABLE

ARCH_TABLES: dict[str, dict[str, SiliconCapability]] = {
    "nvidia": NVIDIA_TABLE,
    "amd": AMD_TABLE,
    "intel": INTEL_TABLE,
    "apple": APPLE_TABLE,
}

#: Aliases / product-name rules for non-NVIDIA architectures (first match wins).
_ARCH_RULES: dict[str, tuple[tuple[str, tuple[str, ...]], ...]] = {
    "amd": (
        ("cdna3", ("cdna3", "cdna 3", "mi300", "mi325", "gfx942", "gfx940", "gfx941")),
        ("cdna2", ("cdna2", "cdna 2", "mi250", "mi210", "mi200", "gfx90a")),
        ("rdna4", ("rdna4", "rdna 4", "rx 9070", "rx 9060", "9070", "9060", "gfx1200", "gfx1201")),
        (
            "rdna3",
            (
                "rdna3",
                "rdna 3",
                "rx 7900",
                "rx 7800",
                "rx 7700",
                "rx 7600",
                "7900",
                "7800",
                "7700",
                "7600",
                "gfx1100",
                "gfx1101",
                "gfx1102",
                "gfx1103",
            ),
        ),
    ),
    "intel": (
        ("battlemage", ("battlemage", "xe2", "xe 2", "arc b", "b580", "b570", "b770")),
        ("alchemist", ("alchemist", "xe-hpg", "xe hpg", "arc a", "a770", "a750", "a580", "a380")),
    ),
    "apple": (
        ("m4", ("m4",)),
        ("m3", ("m3",)),
        ("m2", ("m2",)),
        ("m1", ("m1",)),
    ),
}

_DTYPE_ADVICE: dict[str, str] = {
    "fp8": "native FP8 requires NVIDIA Ada (sm_89)+, AMD CDNA 3/RDNA 4+, or an FP8-capable "
    "baseline; re-quantize to fp16/bf16 or INT8",
    "bf16": "native BF16 requires NVIDIA Ampere (sm_80)+, AMD CDNA 2+/RDNA 3+, Intel Arc, "
    "or Apple M2+ Metal; use fp16 or INT8 instead",
    "tf32": "TF32 requires NVIDIA Ampere (sm_80) or newer; use fp16 instead",
    "int8_tensor": "INT8 Tensor Cores require Turing (sm_75)+ or an equivalent matrix-unit "
    "architecture; use int8_dp4a on Pascal/Volta",
    "fp16": "FP16 requires compute capability 6.1 (Pascal) or newer on NVIDIA, or a "
    "vendor architecture with FP16 support",
}


def _resolve_arch_key(vendor: str, arch: str) -> str:
    text = normalize_arch(arch)
    rules = _ARCH_RULES.get(vendor)
    if rules is None:
        return text
    for key, needles in rules:
        if text == key or any(needle in text for needle in needles):
            return key
    return text


def capability_for(arch: str, vendor: str = "nvidia") -> SiliconCapability | None:
    """Look up the capability record for a vendor/architecture, or ``None``.

    ``arch`` is a compute capability (``"8.6"`` / ``"sm_86"``) for NVIDIA or an
    architecture tag / product name (``"cdna3"``, ``"RX 7900 XTX"``,
    ``"battlemage"``, ``"Apple M2 Pro"``) for other vendors.
    """
    vendor_key = vendor.strip().lower() or "nvidia"
    if vendor_key == "nvidia":
        try:
            return NVIDIA_TABLE.get(normalize_compute_cap(arch))
        except ValueError:
            return None
    table = ARCH_TABLES.get(vendor_key)
    if table is None:
        return None
    return table.get(_resolve_arch_key(vendor_key, arch))


def supported_dtypes(compute_cap: str, vendor: str = "nvidia") -> frozenset[str]:
    """Return the supported dtype set; unknown vendor/architecture yields empty."""
    cap = capability_for(compute_cap, vendor)
    return frozenset() if cap is None else cap.dtypes


def infer_arch_from_name(vendor: str, name: str) -> str:
    """Infer a canonical architecture key from a product name (may be ``unknown``)."""
    vendor_key = vendor.strip().lower()
    if vendor_key == "nvidia":
        return "unknown"
    return _resolve_arch_key(vendor_key, name)


def check_compatibility(gpu: GPUDevice, workload: Workload) -> tuple[bool, list[str]]:
    """Hard compatibility filter for one GPU against one workload.

    Returns ``(compatible, reasons)``. ``reasons`` is never empty when the GPU
    is incompatible and always explains exactly which dtype or feature failed.
    """
    reasons: list[str] = []
    cap = capability_for(gpu.compute_cap, gpu.vendor)
    if cap is None:
        if gpu.vendor == "nvidia":
            return False, [
                f"unknown compute capability sm_{gpu.compute_cap} for {gpu.name}; "
                "refusing to assume dtype or feature support"
            ]
        return False, [
            f"unknown {gpu.vendor} architecture {gpu.compute_cap!r} for {gpu.name}; "
            "refusing to assume dtype or feature support"
        ]
    for dtype in workload.requires_dtypes:
        if dtype not in cap.dtypes:
            advice = _DTYPE_ADVICE.get(dtype, "not supported by this architecture")
            reasons.append(
                f"{gpu.name} ({gpu.vendor} {cap.compute_cap}) does not support {dtype}; {advice}"
            )
    if workload.requires_flash_attn and not cap.flash_attn:
        reasons.append(
            f"{gpu.name} ({gpu.vendor} {cap.compute_cap}) cannot run FlashAttention "
            "(requires an architecture with a verified FlashAttention baseline)"
        )
    return (not reasons), reasons


@dataclass(frozen=True, slots=True)
class GPUReference:
    mem_type: str
    bandwidth_gbs: float
    temp_limit_c: float
    known: bool = True


#: Public datasheet figures (approximate) used to enrich live NVIDIA probes and
#: to drive the bandwidth / memory-class scores. Unknown cards get safe zeros.
_REFERENCE_ROWS: tuple[tuple[tuple[str, ...], GPUReference], ...] = (
    (("v100",), GPUReference("hbm2", 900.0, 90.0)),
    (("p40",), GPUReference("gddr5", 346.0, 86.0)),
    (("p100",), GPUReference("hbm2", 732.0, 85.0)),
    (("titan v",), GPUReference("hbm2", 652.0, 90.0)),
    (("rtx 3060",), GPUReference("gddr6", 360.0, 93.0)),
    (("rtx 3090",), GPUReference("gddr6x", 936.0, 93.0)),
    (("rtx 4090",), GPUReference("gddr6x", 1008.0, 89.0)),
    (("1080 ti",), GPUReference("gddr5x", 484.0, 84.0)),
    (("a100",), GPUReference("hbm2e", 1555.0, 90.0)),
    (("h100",), GPUReference("hbm3", 3350.0, 90.0)),
    (("l40s",), GPUReference("gddr6", 864.0, 90.0)),
    (("t4",), GPUReference("gddr6", 320.0, 90.0)),
)


def reference_gpu_spec(name: str) -> GPUReference:
    """Best-effort datasheet spec lookup by NVIDIA GPU name (safe fallback)."""
    lowered = name.lower()
    for needles, ref in _REFERENCE_ROWS:
        if any(needle in lowered for needle in needles):
            return ref
    return GPUReference("unknown", 0.0, DEFAULT_TEMP_LIMIT_C, known=False)


def tier_bandwidth_gbs(tier: str) -> float:
    """Proxy bandwidth for a coarse tier (documented, not a measurement)."""
    return BANDWIDTH_TIER_GBS.get(tier, 0.0)


def capability_warnings_for_gpus(gpus: Sequence[GPUDevice]) -> list[str]:
    """Explicit warnings for GPUs whose specs are unknown or estimated."""
    warnings: list[str] = []
    for gpu in gpus:
        if gpu.vendor == "nvidia" and not reference_gpu_spec(gpu.name).known:
            warnings.append(
                f"unknown_capability: no reference spec for {gpu.name!r}; "
                "bandwidth and temperature-limit scoring use conservative defaults"
            )
        if gpu.memory_model == "unified_estimated":
            warnings.append(
                f"{gpu.name}: unified memory is a conservative 75% headroom estimate "
                "(memory_model=unified_estimated), not observed free memory"
            )
    return warnings


#: Environment variables each vendor's runtime reads to restrict visible devices.
VENDOR_VISIBILITY_ENV: dict[str, tuple[str, ...]] = {
    "nvidia": ("CUDA_VISIBLE_DEVICES",),
    "amd": ("HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES"),
    "intel": ("ZE_AFFINITY_MASK",),
    "apple": (),
}


def build_visibility_env(
    gpus: Sequence[GPUDevice], *, allow_mixed_vendor: bool = False
) -> tuple[dict[str, str], list[str]]:
    """Build vendor device-visibility environment for the selected GPUs (in order).

    Returns ``(env, warnings)``. Raises ``ValueError`` for a mixed-vendor
    selection unless explicitly allowed: a single GPU can be masked by its
    vendor's env var, but a heterogeneous placement cannot be expressed by one
    generic mask and would silently expose unrelated devices.
    """
    if not gpus:
        raise ValueError("no GPUs selected for device visibility")
    vendors = sorted({gpu.vendor for gpu in gpus})
    if len(vendors) > 1 and not allow_mixed_vendor:
        raise ValueError(
            "mixed-vendor placement refused (no single device-masking env var exists for "
            f"vendors {', '.join(vendors)}); place on one vendor or pass allow_mixed_vendor=True"
        )
    env: dict[str, str] = {}
    warnings: list[str] = []
    for vendor in vendors:
        group = [gpu for gpu in gpus if gpu.vendor == vendor]
        ids = ",".join(gpu.uuid for gpu in group)
        if vendor == "nvidia":
            env["CUDA_VISIBLE_DEVICES"] = ids
        elif vendor == "amd":
            env["HIP_VISIBLE_DEVICES"] = ids
            env["ROCR_VISIBLE_DEVICES"] = ids
        elif vendor == "intel":
            env["ZE_AFFINITY_MASK"] = ids
        else:
            warnings.append(
                f"no OS-level device-masking env var for vendor {vendor!r}; "
                "device selection is advisory only on this platform"
            )
    return env, warnings
