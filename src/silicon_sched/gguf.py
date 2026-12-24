"""Stdlib GGUF header/metadata parser and model-aware VRAM budgeting (v0.7).

Reads only the GGUF header, metadata and tensor-info table (never tensor
data), derives weight size from ggml tensor types, and computes a VRAM budget
from architecture: weights + KV cache (ctx × KV heads × head dim × cache type)
+ a compute buffer + a conservative per-process context overhead allowance.

Everything is derived, never guessed from the filename: required metadata keys
are checked and unknown tensor types fail closed.
"""

from __future__ import annotations

import hashlib
import math
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO

from .models import KV_CACHE_TYPES, Workload

GGUF_MAGIC = b"GGUF"
SUPPORTED_VERSIONS = (2, 3)
MIB = 1024 * 1024

#: GGML tensor type -> (name, approximate bits per weight).
GGML_TYPES: dict[int, tuple[str, float]] = {
    0: ("F32", 32.0),
    1: ("F16", 16.0),
    2: ("Q4_0", 4.5),
    3: ("Q4_1", 5.0),
    6: ("Q5_0", 5.5),
    7: ("Q5_1", 6.0),
    8: ("Q8_0", 8.5),
    9: ("Q8_1", 9.0),
    10: ("Q2_K", 2.625),
    11: ("Q3_K", 3.4375),
    12: ("Q4_K", 4.5),
    13: ("Q5_K", 5.5),
    14: ("Q6_K", 6.5625),
    15: ("Q8_K", 8.5),
    16: ("IQ2_XXS", 2.0625),
    17: ("IQ2_XS", 2.3125),
    18: ("IQ3_XXS", 3.0625),
    19: ("IQ1_S", 1.5625),
    20: ("IQ4_NL", 4.5),
    21: ("IQ3_S", 3.4375),
    22: ("IQ2_S", 2.5),
    23: ("IQ4_XS", 4.25),
    24: ("I8", 8.0),
    25: ("I16", 16.0),
    26: ("I32", 32.0),
    27: ("I64", 64.0),
    28: ("F64", 64.0),
    29: ("IQ1_M", 1.75),
    30: ("BF16", 16.0),
}

#: KV cache element bits by cache type (matches models.KV_CACHE_TYPES).
KV_CACHE_BITS: dict[str, float] = {
    "f32": 32.0,
    "f16": 16.0,
    "bf16": 16.0,
    "q8_0": 8.5,
    "q4_0": 4.5,
    "q4_1": 5.0,
    "q5_0": 5.5,
    "q5_1": 6.0,
}

#: Conservative per-process CUDA context allowance (MiB); not a measured
#: per-driver table. Override with --context-overhead-mib or calibration.
BASE_CONTEXT_OVERHEAD_MIB = 384
EXTRA_GPU_CONTEXT_OVERHEAD_MIB = 256

_METADATA_SCALARS: dict[int, tuple[str, int]] = {
    0: ("<B", 1),
    1: ("<b", 1),
    2: ("<H", 2),
    3: ("<h", 2),
    4: ("<I", 4),
    5: ("<i", 4),
    6: ("<f", 4),
    7: ("<?", 1),
    10: ("<Q", 8),
    11: ("<q", 8),
    12: ("<d", 8),
}
_MAX_METADATA = 1_000_000
_MAX_TENSORS = 1_000_000
_MAX_STRING_BYTES = 16 * 1024 * 1024
_MAX_ARRAY_ITEMS = 2_000_000
_MAX_DIMS = 8


class GgufError(ValueError):
    """Invalid, truncated or unsupported GGUF file."""


@dataclass(frozen=True, slots=True)
class GgufInfo:
    path: Path
    sha256: str
    size_bytes: int
    version: int
    architecture: str
    name: str
    quantization: str
    file_type: int | None
    tensor_count: int
    metadata_count: int
    layers: int
    context_length: int
    embedding_length: int
    head_count: int
    head_count_kv: int
    head_dim: int
    expert_count: int
    expert_used_count: int
    weights_bytes: int
    weights_mib: int
    notes: tuple[str, ...] = ()

    @property
    def file(self) -> str:
        return self.path.name

    def to_dict(self) -> dict[str, Any]:
        return {
            "file": self.file,
            "sha256": self.sha256,
            "size_bytes": self.size_bytes,
            "version": self.version,
            "architecture": self.architecture,
            "name": self.name,
            "quantization": self.quantization,
            "file_type": self.file_type,
            "tensor_count": self.tensor_count,
            "metadata_count": self.metadata_count,
            "layers": self.layers,
            "context_length": self.context_length,
            "embedding_length": self.embedding_length,
            "head_count": self.head_count,
            "head_count_kv": self.head_count_kv,
            "head_dim": self.head_dim,
            "expert_count": self.expert_count,
            "expert_used_count": self.expert_used_count,
            "weights_bytes": self.weights_bytes,
            "weights_mib": self.weights_mib,
            "notes": list(self.notes),
        }


@dataclass(frozen=True, slots=True)
class GgufBudget:
    ctx_size: int
    cache_type_k: str
    cache_type_v: str
    weights_mib: int
    kv_cache_mib: int
    compute_buffer_mib: int
    context_overhead_mib: int
    total_mib: int
    note: str = (
        "weights from GGUF tensor types; KV = layers * kv_heads * head_dim * ctx * "
        "(k_bits + v_bits) / 8; compute buffer = max(256 MiB, 5%); context overhead "
        "is a conservative allowance, not a measured per-driver value."
    )

    def to_dict(self) -> dict[str, Any]:
        return {
            "ctx_size": self.ctx_size,
            "cache_type_k": self.cache_type_k,
            "cache_type_v": self.cache_type_v,
            "weights_mib": self.weights_mib,
            "kv_cache_mib": self.kv_cache_mib,
            "compute_buffer_mib": self.compute_buffer_mib,
            "context_overhead_mib": self.context_overhead_mib,
            "total_mib": self.total_mib,
            "note": self.note,
        }


def _read_exact(handle: BinaryIO, size: int) -> bytes:
    if size < 0:
        raise GgufError("negative read size")
    data = handle.read(size)
    if len(data) != size:
        raise GgufError("truncated GGUF file")
    return data


def _read_u32(handle: BinaryIO) -> int:
    return int(struct.unpack("<I", _read_exact(handle, 4))[0])


def _read_u64(handle: BinaryIO) -> int:
    return int(struct.unpack("<Q", _read_exact(handle, 8))[0])


def _read_string(handle: BinaryIO) -> str:
    length = _read_u64(handle)
    if length > _MAX_STRING_BYTES:
        raise GgufError(f"GGUF string too large: {length} bytes")
    return _read_exact(handle, length).decode("utf-8", errors="replace")


def _read_value(handle: BinaryIO, value_type: int, depth: int = 0) -> Any:
    if value_type == 8:
        return _read_string(handle)
    if value_type == 9:
        if depth > 4:
            raise GgufError("GGUF array nesting too deep")
        element_type = _read_u32(handle)
        count = _read_u64(handle)
        if count > _MAX_ARRAY_ITEMS:
            raise GgufError(f"GGUF array too large: {count} items")
        return [_read_value(handle, element_type, depth + 1) for _ in range(count)]
    scalar = _METADATA_SCALARS.get(value_type)
    if scalar is None:
        raise GgufError(f"unsupported GGUF metadata value type {value_type}")
    fmt, width = scalar
    return struct.unpack(fmt, _read_exact(handle, width))[0]


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _meta_int(meta: dict[str, Any], key: str, default: int | None) -> int:
    value = meta.get(key)
    if value is None:
        if default is None:
            raise GgufError(f"missing required GGUF metadata key: {key}")
        return default
    if isinstance(value, bool) or not isinstance(value, int):
        raise GgufError(f"GGUF metadata key {key} must be an integer")
    return value


def parse_gguf(path: str | Path) -> GgufInfo:
    """Parse a GGUF v2/v3 header, metadata table and tensor-info table."""
    file_path = Path(path)
    if not file_path.is_file():
        raise GgufError(f"GGUF file not found: {file_path}")
    size_bytes = file_path.stat().st_size
    notes: list[str] = []
    with file_path.open("rb") as handle:
        magic = _read_exact(handle, 4)
        if magic != GGUF_MAGIC:
            raise GgufError("not a GGUF file (bad magic)")
        version = _read_u32(handle)
        if version not in SUPPORTED_VERSIONS:
            raise GgufError(
                f"unsupported GGUF version {version}; supported versions: "
                + ", ".join(str(v) for v in SUPPORTED_VERSIONS)
            )
        tensor_count = _read_u64(handle)
        metadata_count = _read_u64(handle)
        if tensor_count > _MAX_TENSORS:
            raise GgufError(f"implausible GGUF tensor count: {tensor_count}")
        if metadata_count > _MAX_METADATA:
            raise GgufError(f"implausible GGUF metadata count: {metadata_count}")
        meta: dict[str, Any] = {}
        for _ in range(metadata_count):
            key = _read_string(handle)
            value_type = _read_u32(handle)
            meta[key] = _read_value(handle, value_type)
        type_elements: dict[int, int] = {}
        for _ in range(tensor_count):
            _name = _read_string(handle)
            n_dims = _read_u32(handle)
            if n_dims > _MAX_DIMS:
                raise GgufError(f"implausible GGUF tensor rank: {n_dims}")
            dims = tuple(_read_u64(handle) for _ in range(n_dims))
            tensor_type = _read_u32(handle)
            _offset = _read_u64(handle)
            if tensor_type not in GGML_TYPES:
                raise GgufError(f"unsupported ggml tensor type id {tensor_type}")
            numel = 1
            for dim in dims:
                numel *= max(int(dim), 1)
            type_elements[tensor_type] = type_elements.get(tensor_type, 0) + numel

    if not type_elements:
        raise GgufError("GGUF file has no tensors")
    weights_bytes = 0
    for tensor_type, elements in type_elements.items():
        _qname, bits = GGML_TYPES[tensor_type]
        weights_bytes += math.ceil(elements * bits / 8.0)
    dominant_type = max(type_elements, key=lambda key: type_elements[key])
    quantization = GGML_TYPES[dominant_type][0]

    arch_value = meta.get("general.architecture")
    if not isinstance(arch_value, str) or not arch_value.strip():
        raise GgufError("missing required GGUF metadata key: general.architecture")
    architecture = arch_value.strip().lower()
    name_value = meta.get("general.name")
    name = (
        name_value.strip() if isinstance(name_value, str) and name_value.strip() else file_path.stem
    )
    file_type_raw = meta.get("general.file_type")
    file_type: int | None = (
        int(file_type_raw)
        if isinstance(file_type_raw, int) and not isinstance(file_type_raw, bool)
        else None
    )

    layers = _meta_int(meta, f"{architecture}.block_count", None)
    if layers <= 0:
        raise GgufError(f"GGUF {architecture}.block_count must be > 0")
    embedding = _meta_int(meta, f"{architecture}.embedding_length", None)
    if embedding <= 0:
        raise GgufError(f"GGUF {architecture}.embedding_length must be > 0")
    head_count = _meta_int(meta, f"{architecture}.attention.head_count", None)
    if head_count <= 0:
        raise GgufError(f"GGUF {architecture}.attention.head_count must be > 0")
    context_length = _meta_int(meta, f"{architecture}.context_length", 4096)
    if context_length <= 0:
        raise GgufError(f"GGUF {architecture}.context_length must be > 0")
    if f"{architecture}.context_length" not in meta:
        notes.append("context_length missing; assumed 4096")
    head_count_kv = _meta_int(meta, f"{architecture}.attention.head_count_kv", head_count)
    if head_count_kv <= 0:
        raise GgufError(f"GGUF {architecture}.attention.head_count_kv must be > 0")
    if head_count_kv > head_count:
        raise GgufError(f"GGUF head_count_kv ({head_count_kv}) exceeds head_count ({head_count})")
    key_length = meta.get(f"{architecture}.attention.key_length")
    if key_length is not None:
        if isinstance(key_length, bool) or not isinstance(key_length, int) or key_length <= 0:
            raise GgufError(f"GGUF {architecture}.attention.key_length must be a positive int")
        head_dim = int(key_length)
    else:
        if embedding % head_count != 0:
            raise GgufError(
                f"GGUF embedding_length {embedding} is not divisible by head_count {head_count} "
                "and no attention.key_length is present"
            )
        head_dim = embedding // head_count
    expert_count = _meta_int(meta, f"{architecture}.expert_count", 0)
    expert_used_count = _meta_int(meta, f"{architecture}.expert_used_count", 0)
    if expert_count < 0 or expert_used_count < 0:
        raise GgufError("GGUF expert counts must be >= 0")

    return GgufInfo(
        path=file_path,
        sha256=_sha256_file(file_path),
        size_bytes=size_bytes,
        version=version,
        architecture=architecture,
        name=name,
        quantization=quantization,
        file_type=file_type,
        tensor_count=int(tensor_count),
        metadata_count=int(metadata_count),
        layers=layers,
        context_length=context_length,
        embedding_length=embedding,
        head_count=head_count,
        head_count_kv=head_count_kv,
        head_dim=head_dim,
        expert_count=expert_count,
        expert_used_count=expert_used_count,
        weights_bytes=weights_bytes,
        weights_mib=math.ceil(weights_bytes / MIB),
        notes=tuple(notes),
    )


def context_overhead_mib(visible_gpus: int = 1) -> int:
    """Conservative per-process context overhead allowance (not measured)."""
    extra = max(int(visible_gpus) - 1, 0)
    return BASE_CONTEXT_OVERHEAD_MIB + EXTRA_GPU_CONTEXT_OVERHEAD_MIB * extra


_default_context_overhead = context_overhead_mib


def budget_model(
    info: GgufInfo,
    *,
    ctx: int | None = None,
    cache_type_k: str = "f16",
    cache_type_v: str = "f16",
    compute_buffer_mib: int | None = None,
    context_overhead_mib: int | None = None,
    visible_gpus: int = 1,
) -> GgufBudget:
    """Derive a VRAM budget from parsed GGUF architecture metadata."""
    if cache_type_k not in KV_CACHE_TYPES or cache_type_k not in KV_CACHE_BITS:
        raise GgufError(f"unknown KV cache type: {cache_type_k!r}")
    if cache_type_v not in KV_CACHE_TYPES or cache_type_v not in KV_CACHE_BITS:
        raise GgufError(f"unknown KV cache type: {cache_type_v!r}")
    ctx_size = int(ctx if ctx is not None else info.context_length)
    if ctx_size <= 0:
        raise GgufError("ctx must be > 0")
    if visible_gpus < 1:
        raise GgufError("visible_gpus must be >= 1")
    kv_bits = KV_CACHE_BITS[cache_type_k] + KV_CACHE_BITS[cache_type_v]
    kv_bytes = math.ceil(
        info.layers * info.head_count_kv * info.head_dim * ctx_size * kv_bits / 8.0
    )
    kv_mib = math.ceil(kv_bytes / MIB)
    weights_mib = info.weights_mib
    if compute_buffer_mib is None:
        compute_mib = max(256, math.ceil((weights_mib + kv_mib) * 0.05))
    else:
        if compute_buffer_mib < 0:
            raise GgufError("compute_buffer_mib must be >= 0")
        compute_mib = int(compute_buffer_mib)
    if context_overhead_mib is None:
        overhead_mib = _default_context_overhead(visible_gpus)
    else:
        if context_overhead_mib < 0:
            raise GgufError("context_overhead_mib must be >= 0")
        overhead_mib = int(context_overhead_mib)
    total_mib = weights_mib + kv_mib + compute_mib + overhead_mib
    return GgufBudget(
        ctx_size=ctx_size,
        cache_type_k=cache_type_k,
        cache_type_v=cache_type_v,
        weights_mib=weights_mib,
        kv_cache_mib=kv_mib,
        compute_buffer_mib=compute_mib,
        context_overhead_mib=overhead_mib,
        total_mib=total_mib,
    )


def workload_from_gguf(
    info: GgufInfo,
    budget: GgufBudget,
    *,
    workload_id: str | None = None,
    model_path: str | None = None,
    allow_cpu_offload: bool = False,
) -> Workload:
    """Build a Workload whose VRAM requirement comes from the GGUF budget."""
    kind = "moe_hybrid" if info.expert_count > 0 else "llm"
    workload_name = workload_id or f"gguf:{info.path.stem}"
    tags = ["gguf", info.architecture, info.quantization]
    if kind == "moe_hybrid":
        tags.append("moe")
    return Workload(
        id=workload_name,
        vram_required_mib=budget.total_mib,
        kind=kind,
        allow_cpu_offload=bool(allow_cpu_offload and kind == "moe_hybrid"),
        ctx_size=budget.ctx_size,
        model_path=model_path or str(info.path),
        prompt_profile="long" if budget.ctx_size >= 32768 else "auto",
        cache_type_k=budget.cache_type_k,
        cache_type_v=budget.cache_type_v,
        kv_cache_vram_mib=budget.kv_cache_mib,
        compute_buffer_mib=budget.compute_buffer_mib,
        tags=tuple(tags),
    )
