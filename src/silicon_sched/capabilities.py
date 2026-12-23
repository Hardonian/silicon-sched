"""Exact NVIDIA compute-capability matrix and a hardware reference table.

Compatibility is a hard, fail-closed guard: an unsupported dtype or feature
is never silently accepted, and an unknown compute capability is rejected
rather than assumed capable.
"""

from __future__ import annotations

from dataclasses import dataclass

from .models import GPUDevice, Workload, normalize_compute_cap

DEFAULT_TEMP_LIMIT_C = 85.0
#: V100 SXM2 HBM2 bandwidth: used to normalise the bandwidth score to 1.0.
REFERENCE_BANDWIDTH_GBS = 900.0


@dataclass(frozen=True, slots=True)
class SiliconCapability:
    compute_cap: str
    arch: str
    tensor_cores: bool
    dtypes: frozenset[str]
    flash_attn: bool
    notes: str = ""


_PASCAL = frozenset({"fp32", "fp16", "int8_dp4a"})
_VOLTA = frozenset({"fp32", "fp16", "int8_dp4a"})
_TURING = frozenset({"fp32", "fp16", "int8_dp4a", "int8_tensor"})
_AMPERE = frozenset({"fp32", "fp16", "bf16", "tf32", "int8_dp4a", "int8_tensor"})
_ADA_HOPPER = _AMPERE | {"fp8"}

#: Documented capability table. New architectures must be added explicitly;
#: anything missing from this table fails closed.
CAPABILITY_TABLE: dict[str, SiliconCapability] = {
    "6.1": SiliconCapability(
        compute_cap="6.1",
        arch="Pascal (GP10x: Tesla P40, GTX 1080 Ti)",
        tensor_cores=False,
        dtypes=_PASCAL,
        flash_attn=False,
        notes="No Tensor Cores; FP16 is 1/64-rate; BF16/FP8 unsupported; INT8 via DP4A.",
    ),
    "7.0": SiliconCapability(
        compute_cap="7.0",
        arch="Volta (V100)",
        tensor_cores=True,
        dtypes=_VOLTA,
        flash_attn=False,
        notes="HBM2; FP16 Tensor Cores; BF16/FP8 unsupported; FlashAttention needs sm_80+.",
    ),
    "7.5": SiliconCapability(
        compute_cap="7.5",
        arch="Turing (T4, RTX 20xx)",
        tensor_cores=True,
        dtypes=_TURING,
        flash_attn=False,
        notes="FP16/INT8 Tensor Cores; BF16/FP8 unsupported; FlashAttention needs sm_80+.",
    ),
    "8.0": SiliconCapability(
        compute_cap="8.0",
        arch="Ampere datacenter (A100)",
        tensor_cores=True,
        dtypes=_AMPERE,
        flash_attn=True,
        notes="BF16/FP16/TF32 Tensor Cores; no native FP8.",
    ),
    "8.6": SiliconCapability(
        compute_cap="8.6",
        arch="Ampere consumer (RTX 30xx, A10)",
        tensor_cores=True,
        dtypes=_AMPERE,
        flash_attn=True,
        notes="BF16/FP16 Tensor Cores; no native FP8; FlashAttention supported.",
    ),
    "8.7": SiliconCapability(
        compute_cap="8.7",
        arch="Ampere Jetson (Orin)",
        tensor_cores=True,
        dtypes=_AMPERE,
        flash_attn=True,
        notes="BF16/FP16 Tensor Cores; no native FP8.",
    ),
    "8.9": SiliconCapability(
        compute_cap="8.9",
        arch="Ada Lovelace (RTX 40xx, L40S)",
        tensor_cores=True,
        dtypes=_ADA_HOPPER,
        flash_attn=True,
        notes="Native FP8 + BF16 Tensor Cores; FlashAttention supported.",
    ),
    "9.0": SiliconCapability(
        compute_cap="9.0",
        arch="Hopper (H100/H200)",
        tensor_cores=True,
        dtypes=_ADA_HOPPER,
        flash_attn=True,
        notes="Native FP8 + BF16 Tensor Cores; FlashAttention supported.",
    ),
    "10.0": SiliconCapability(
        compute_cap="10.0",
        arch="Blackwell datacenter (B100/B200)",
        tensor_cores=True,
        dtypes=_ADA_HOPPER,
        flash_attn=True,
        notes="FP8/BF16 capability set modelled equal to Hopper; FP4 not modelled.",
    ),
    "12.0": SiliconCapability(
        compute_cap="12.0",
        arch="Blackwell consumer (RTX 50xx)",
        tensor_cores=True,
        dtypes=_ADA_HOPPER,
        flash_attn=True,
        notes="FP8/BF16 capability set modelled equal to Hopper; FP4 not modelled.",
    ),
}

_DTYPE_ADVICE: dict[str, str] = {
    "fp8": "native FP8 requires Ada (sm_89) or newer; re-quantize to fp16/bf16 or INT8",
    "bf16": "native BF16 requires Ampere (sm_80) or newer; use fp16 or INT8 instead",
    "tf32": "TF32 requires Ampere (sm_80) or newer; use fp16 instead",
    "int8_tensor": "INT8 Tensor Cores require Turing (sm_75) or newer; use int8_dp4a instead",
    "fp16": "FP16 requires compute capability 6.1 (Pascal) or newer",
}


def capability_for(compute_cap: str) -> SiliconCapability | None:
    """Look up the capability record for a compute capability, or ``None``."""
    return CAPABILITY_TABLE.get(normalize_compute_cap(compute_cap))


def supported_dtypes(compute_cap: str) -> frozenset[str]:
    """Return the supported dtype set; unknown compute capabilities yield an empty set."""
    cap = capability_for(compute_cap)
    return frozenset() if cap is None else cap.dtypes


def check_compatibility(gpu: GPUDevice, workload: Workload) -> tuple[bool, list[str]]:
    """Hard compatibility filter for one GPU against one workload.

    Returns ``(compatible, reasons)``. ``reasons`` is never empty when the GPU
    is incompatible and always explains exactly which dtype or feature failed.
    """
    reasons: list[str] = []
    cap = capability_for(gpu.compute_cap)
    if cap is None:
        return False, [
            f"unknown compute capability sm_{gpu.compute_cap} for {gpu.name}; "
            "refusing to assume dtype or feature support"
        ]
    for dtype in workload.requires_dtypes:
        if dtype not in cap.dtypes:
            advice = _DTYPE_ADVICE.get(dtype, "not supported by this architecture")
            reasons.append(f"{gpu.name} (sm_{cap.compute_cap}) does not support {dtype}; {advice}")
    if workload.requires_flash_attn and not cap.flash_attn:
        reasons.append(
            f"{gpu.name} (sm_{cap.compute_cap}) cannot run FlashAttention "
            "(requires sm_80+ Ampere or newer)"
        )
    return (not reasons), reasons


@dataclass(frozen=True, slots=True)
class GPUReference:
    mem_type: str
    bandwidth_gbs: float
    temp_limit_c: float


#: Public datasheet figures (approximate) used to enrich live probes and to
#: drive the bandwidth / memory-class scores. Unknown cards get safe zeros.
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
    """Best-effort datasheet spec lookup by GPU name (safe fallback)."""
    lowered = name.lower()
    for needles, ref in _REFERENCE_ROWS:
        if any(needle in lowered for needle in needles):
            return ref
    return GPUReference("unknown", 0.0, DEFAULT_TEMP_LIMIT_C)
