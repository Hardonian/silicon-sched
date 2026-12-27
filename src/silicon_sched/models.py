"""Typed, JSON-serializable data models for silicon-sched.

Every model validates its inputs and rejects unknown fields so typos and
unsupported values fail loudly instead of silently changing scheduler
behaviour.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, fields
from typing import Any

KINDS = ("llm", "image", "embedding", "moe_hybrid")
PRIORITIES = ("interactive", "image_burst", "background", "benchmark")
PRIORITY_RANK = {"interactive": 0, "image_burst": 1, "background": 2, "benchmark": 3}
KNOWN_DTYPES = frozenset({"fp32", "fp16", "bf16", "fp8", "tf32", "int8_dp4a", "int8_tensor"})
P2P_LINKS = frozenset({"nvlink", "pcie", "no_p2p"})
MODES = ("single_gpu", "multi_gpu_split", "gpu_plus_ram_offload", "rejected")
VENDORS = ("nvidia", "amd", "intel", "apple")
PROMPT_PROFILES = ("auto", "short", "long", "none")
KV_CACHE_TYPES = ("f16", "bf16", "f32", "q8_0", "q4_0", "q4_1", "q5_0", "q5_1")


def normalize_arch(value: object) -> str:
    """Normalise a non-NVIDIA architecture tag (e.g. ``gfx1100``, ``Apple M2``)."""
    if not isinstance(value, str):
        raise ValueError("architecture must be a string")
    text = " ".join(value.strip().lower().split())
    if not text:
        raise ValueError("architecture must not be empty")
    return text


def normalize_compute_cap(value: object) -> str:
    """Normalise ``sm_86`` / ``8.6`` / ``8`` to ``"8.6"`` / ``"8.0"``."""
    text = str(value).strip().lower()
    if text.startswith("sm_"):
        text = text[3:]
    elif text.startswith("sm"):
        text = text[2:]
    if not text:
        raise ValueError("compute_cap must not be empty")
    if text.isdigit():
        # "8" -> "8.0"; "86" -> "8.6"; "100" -> "10.0" (sm_XX convention)
        if len(text) == 1:
            return f"{int(text)}.0"
        return f"{int(text[:-1])}.{int(text[-1])}"
    parts = text.split(".")
    if len(parts) == 2:
        major, minor = parts
    else:
        raise ValueError(f"compute_cap must look like '8.6' or 'sm_86', got {value!r}")
    if not (major.isdigit() and minor.isdigit()):
        raise ValueError(f"compute_cap must look like '8.6' or 'sm_86', got {value!r}")
    return f"{int(major)}.{int(minor)}"


def _names(cls: type[object]) -> set[str]:
    return {f.name for f in fields(cls)}  # type: ignore[arg-type]


def _reject_unknown(data: Mapping[str, Any], cls_name: str, allowed: set[str]) -> None:
    unknown = sorted(set(data) - allowed)
    if unknown:
        raise ValueError(f"{cls_name}: unknown field(s): {', '.join(unknown)}")


def _req(data: Mapping[str, Any], key: str, cls_name: str) -> Any:
    if key not in data:
        raise ValueError(f"{cls_name}: missing required field {key!r}")
    return data[key]


def _as_str(value: Any, key: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"field {key!r} must be a string, got {type(value).__name__}")
    return value


def _as_int(value: Any, key: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"field {key!r} must be a number, got {value!r}")
    return int(value)


def _as_float(value: Any, key: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"field {key!r} must be a number, got {value!r}")
    return float(value)


def _as_bool(value: Any, key: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"field {key!r} must be a boolean, got {value!r}")
    return value


def _as_str_tuple(value: Any, key: str) -> tuple[str, ...]:
    if not isinstance(value, list | tuple):
        raise ValueError(f"field {key!r} must be a list of strings")
    items: list[str] = []
    for item in value:
        if not isinstance(item, str):
            raise ValueError(f"field {key!r} must contain only strings")
        items.append(item)
    return tuple(items)


def _pair_key(a: str, b: str) -> str:
    return f"{a}|{b}" if a <= b else f"{b}|{a}"


@dataclass(frozen=True, slots=True)
class GPUDevice:
    uuid: str
    pci_bus_id: str
    name: str
    compute_cap: str
    vram_total_mib: int
    vram_free_mib: int
    reserve_mib: int = 512
    temp_c: float = 40.0
    temp_limit_c: float = 85.0
    #: ``None`` means "not measured" (single-shot probe); only a supervised run
    #: or an explicitly authored topology may supply a real slope.
    temp_slope_c_per_min: float | None = None
    power_w: float = 0.0
    power_limit_w: float = 0.0
    bandwidth_gbs: float = 0.0
    mem_type: str = "unknown"
    display_attached: bool = False
    throttle_reasons: str = "0x0"
    vendor: str = "nvidia"
    memory_model: str = "dedicated"

    def __post_init__(self) -> None:
        if not self.uuid.strip():
            raise ValueError("GPUDevice: uuid must not be empty")
        vendor = self.vendor.strip().lower() or "nvidia"
        object.__setattr__(self, "vendor", vendor)
        if vendor == "nvidia":
            object.__setattr__(self, "compute_cap", normalize_compute_cap(self.compute_cap))
        else:
            object.__setattr__(self, "compute_cap", normalize_arch(self.compute_cap))
        object.__setattr__(self, "mem_type", self.mem_type.strip().lower() or "unknown")
        if self.vram_total_mib <= 0:
            raise ValueError("GPUDevice: vram_total_mib must be > 0")
        if self.vram_free_mib < 0:
            raise ValueError("GPUDevice: vram_free_mib must be >= 0")
        if self.vram_free_mib > self.vram_total_mib:
            raise ValueError("GPUDevice: vram_free_mib cannot exceed vram_total_mib")
        if self.reserve_mib < 0:
            raise ValueError("GPUDevice: reserve_mib must be >= 0")
        if self.temp_limit_c <= 0:
            raise ValueError("GPUDevice: temp_limit_c must be > 0")
        if self.temp_slope_c_per_min is not None and self.temp_slope_c_per_min < 0:
            raise ValueError("GPUDevice: temp_slope_c_per_min must be >= 0")
        memory_model = self.memory_model.strip().lower() or "dedicated"
        object.__setattr__(self, "memory_model", memory_model)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> GPUDevice:
        name = "GPUDevice"
        _reject_unknown(data, name, _names(cls))
        raw_cc = _req(data, "compute_cap", name)
        if isinstance(raw_cc, str):
            compute_cap = raw_cc
        elif isinstance(raw_cc, (int, float)) and not isinstance(raw_cc, bool):
            compute_cap = str(raw_cc)
        else:
            raise ValueError("field 'compute_cap' must be a string or number")
        raw_slope = data.get("temp_slope_c_per_min")
        slope = None if raw_slope is None else _as_float(raw_slope, "temp_slope_c_per_min")
        gpu = cls(
            uuid=_as_str(_req(data, "uuid", name), "uuid"),
            pci_bus_id=_as_str(_req(data, "pci_bus_id", name), "pci_bus_id"),
            name=_as_str(_req(data, "name", name), "name"),
            compute_cap=compute_cap,
            vram_total_mib=_as_int(_req(data, "vram_total_mib", name), "vram_total_mib"),
            vram_free_mib=_as_int(_req(data, "vram_free_mib", name), "vram_free_mib"),
            reserve_mib=_as_int(data.get("reserve_mib", 512), "reserve_mib"),
            temp_c=_as_float(data.get("temp_c", 40.0), "temp_c"),
            temp_limit_c=_as_float(data.get("temp_limit_c", 85.0), "temp_limit_c"),
            temp_slope_c_per_min=slope,
            power_w=_as_float(data.get("power_w", 0.0), "power_w"),
            power_limit_w=_as_float(data.get("power_limit_w", 0.0), "power_limit_w"),
            bandwidth_gbs=_as_float(data.get("bandwidth_gbs", 0.0), "bandwidth_gbs"),
            mem_type=_as_str(data.get("mem_type", "unknown"), "mem_type"),
            display_attached=_as_bool(data.get("display_attached", False), "display_attached"),
            throttle_reasons=_as_str(data.get("throttle_reasons", "0x0"), "throttle_reasons"),
            vendor=_as_str(data.get("vendor", "nvidia"), "vendor"),
            memory_model=_as_str(data.get("memory_model", "dedicated"), "memory_model"),
        )
        return gpu

    def to_dict(self) -> dict[str, Any]:
        return {
            "uuid": self.uuid,
            "pci_bus_id": self.pci_bus_id,
            "name": self.name,
            "vendor": self.vendor,
            "compute_cap": self.compute_cap,
            "vram_total_mib": self.vram_total_mib,
            "vram_free_mib": self.vram_free_mib,
            "reserve_mib": self.reserve_mib,
            "temp_c": self.temp_c,
            "temp_limit_c": self.temp_limit_c,
            "temp_slope_c_per_min": self.temp_slope_c_per_min,
            "power_w": self.power_w,
            "power_limit_w": self.power_limit_w,
            "bandwidth_gbs": self.bandwidth_gbs,
            "mem_type": self.mem_type,
            "display_attached": self.display_attached,
            "throttle_reasons": self.throttle_reasons,
            "memory_model": self.memory_model,
        }


@dataclass(frozen=True, slots=True)
class HostCPU:
    arch: str = "x86_64"
    physical_cores: int = 1
    logical_cores: int = 1
    numa_nodes: int = 1
    has_avx512: bool = False
    ram_total_gb: float = 0.0
    ram_free_gb: float = 0.0
    ram_bandwidth_gbs: float = 0.0

    def __post_init__(self) -> None:
        if self.physical_cores <= 0 or self.logical_cores <= 0:
            raise ValueError("HostCPU: core counts must be > 0")
        if self.numa_nodes <= 0:
            raise ValueError("HostCPU: numa_nodes must be > 0")
        if self.ram_total_gb < 0 or self.ram_free_gb < 0:
            raise ValueError("HostCPU: RAM sizes must be >= 0")
        if self.ram_free_gb > self.ram_total_gb:
            raise ValueError("HostCPU: ram_free_gb cannot exceed ram_total_gb")

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> HostCPU:
        name = "HostCPU"
        _reject_unknown(data, name, _names(cls))
        return cls(
            arch=_as_str(data.get("arch", "x86_64"), "arch"),
            physical_cores=_as_int(data.get("physical_cores", 1), "physical_cores"),
            logical_cores=_as_int(data.get("logical_cores", 1), "logical_cores"),
            numa_nodes=_as_int(data.get("numa_nodes", 1), "numa_nodes"),
            has_avx512=_as_bool(data.get("has_avx512", False), "has_avx512"),
            ram_total_gb=_as_float(data.get("ram_total_gb", 0.0), "ram_total_gb"),
            ram_free_gb=_as_float(data.get("ram_free_gb", 0.0), "ram_free_gb"),
            ram_bandwidth_gbs=_as_float(data.get("ram_bandwidth_gbs", 0.0), "ram_bandwidth_gbs"),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "arch": self.arch,
            "physical_cores": self.physical_cores,
            "logical_cores": self.logical_cores,
            "numa_nodes": self.numa_nodes,
            "has_avx512": self.has_avx512,
            "ram_total_gb": self.ram_total_gb,
            "ram_free_gb": self.ram_free_gb,
            "ram_bandwidth_gbs": self.ram_bandwidth_gbs,
        }


@dataclass(frozen=True, slots=True)
class Topology:
    gpus: tuple[GPUDevice, ...]
    host: HostCPU
    p2p_matrix: Mapping[str, str] = field(default_factory=dict)
    timestamp: str = ""

    def __post_init__(self) -> None:
        normalized: dict[str, str] = {}
        for key, link in self.p2p_matrix.items():
            if link not in P2P_LINKS:
                raise ValueError(f"Topology: invalid p2p link {link!r} for pair {key!r}")
            parts = key.split("|")
            if len(parts) != 2 or not parts[0] or not parts[1]:
                raise ValueError(f"Topology: p2p key must look like 'uuidA|uuidB', got {key!r}")
            normalized[_pair_key(parts[0], parts[1])] = link
        object.__setattr__(self, "p2p_matrix", normalized)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Topology:
        name = "Topology"
        _reject_unknown(data, name, _names(cls))
        raw_gpus = _req(data, "gpus", name)
        if not isinstance(raw_gpus, list | tuple):
            raise ValueError("Topology: gpus must be a list")
        gpus = tuple(GPUDevice.from_dict(entry) for entry in raw_gpus)
        raw_host = _req(data, "host", name)
        if not isinstance(raw_host, Mapping):
            raise ValueError("Topology: host must be an object")
        raw_matrix = data.get("p2p_matrix", {})
        if not isinstance(raw_matrix, Mapping):
            raise ValueError("Topology: p2p_matrix must be an object")
        matrix: dict[str, str] = {}
        for key, link in raw_matrix.items():
            matrix[_as_str(key, "p2p_matrix key")] = _as_str(link, "p2p_matrix value")
        timestamp = data.get("timestamp", "")
        if not isinstance(timestamp, str):
            raise ValueError("Topology: timestamp must be a string")
        return cls(
            gpus=gpus, host=HostCPU.from_dict(raw_host), p2p_matrix=matrix, timestamp=timestamp
        )

    def gpu(self, uuid: str) -> GPUDevice | None:
        for gpu in self.gpus:
            if gpu.uuid == uuid:
                return gpu
        return None

    def p2p(self, a: str, b: str) -> str:
        """Return the declared link between two GPU UUIDs (default: ``no_p2p``)."""
        if a == b:
            return "nvlink"
        return self.p2p_matrix.get(_pair_key(a, b), "no_p2p")

    def to_dict(self) -> dict[str, Any]:
        return {
            "gpus": [gpu.to_dict() for gpu in self.gpus],
            "host": self.host.to_dict(),
            "p2p_matrix": dict(self.p2p_matrix),
            "timestamp": self.timestamp,
        }


@dataclass(frozen=True, slots=True)
class Workload:
    id: str
    vram_required_mib: int
    kind: str = "llm"
    priority: str = "background"
    requires_dtypes: tuple[str, ...] = ()
    requires_flash_attn: bool = False
    allow_multi_gpu: bool = True
    allow_cpu_offload: bool = False
    preferred_mem_class: str = ""
    max_temp_c: float = 83.0
    kv_cache_ram_gb: float = 0.0
    ttl_s: int = 3600
    tags: tuple[str, ...] = ()
    ctx_size: int = 4096
    model_path: str = "models/model.gguf"
    prompt_profile: str = "auto"
    cache_type_k: str = "f16"
    cache_type_v: str = "f16"
    n_cpu_moe: int = 0
    ubatch_size: int = 0
    enable_jinja: bool = False
    chat_template_file: str = ""
    spec_type: str = ""
    ctx_size_draft: int = 0
    moe_cache_mib: int = 0
    prefer_flash_attn: bool = False
    kv_cache_vram_mib: int = 0
    compute_buffer_mib: int = 0
    image_width: int = 1024
    image_height: int = 1024
    image_steps: int = 25
    image_cfg_scale: float = 6.5
    image_output: str = "output.png"

    def __post_init__(self) -> None:
        if not self.id.strip():
            raise ValueError("Workload: id must not be empty")
        if self.kind not in KINDS:
            raise ValueError(f"Workload: unknown kind {self.kind!r}; expected one of {KINDS}")
        if self.priority not in PRIORITIES:
            raise ValueError(
                f"Workload: unknown priority {self.priority!r}; expected one of {PRIORITIES}"
            )
        if self.vram_required_mib <= 0:
            raise ValueError("Workload: vram_required_mib must be > 0")
        if self.ttl_s <= 0:
            raise ValueError("Workload: ttl_s must be > 0")
        if self.max_temp_c <= 0:
            raise ValueError("Workload: max_temp_c must be > 0")
        if self.kv_cache_ram_gb < 0:
            raise ValueError("Workload: kv_cache_ram_gb must be >= 0")
        cleaned = tuple(d.strip().lower() for d in self.requires_dtypes)
        unknown = sorted(set(cleaned) - KNOWN_DTYPES)
        if unknown:
            raise ValueError(f"Workload: unknown dtype(s): {', '.join(unknown)}")
        object.__setattr__(self, "requires_dtypes", cleaned)
        object.__setattr__(self, "tags", tuple(self.tags))
        mem_class = self.preferred_mem_class.strip().lower()
        if mem_class not in ("", "hbm", "gddr", "unified"):
            raise ValueError(
                f"Workload: preferred_mem_class must be '', 'hbm', 'gddr' or 'unified', "
                f"got {mem_class!r}"
            )
        object.__setattr__(self, "preferred_mem_class", mem_class)
        if self.ctx_size <= 0:
            raise ValueError("Workload: ctx_size must be > 0")
        if self.n_cpu_moe < 0:
            raise ValueError("Workload: n_cpu_moe must be >= 0")
        if self.ubatch_size < 0:
            raise ValueError("Workload: ubatch_size must be >= 0")
        if self.ctx_size_draft < 0:
            raise ValueError("Workload: ctx_size_draft must be >= 0")
        if self.moe_cache_mib < 0:
            raise ValueError("Workload: moe_cache_mib must be >= 0")
        if self.kv_cache_vram_mib < 0:
            raise ValueError("Workload: kv_cache_vram_mib must be >= 0")
        if self.compute_buffer_mib < 0:
            raise ValueError("Workload: compute_buffer_mib must be >= 0")
        if self.image_width <= 0 or self.image_height <= 0:
            raise ValueError("Workload: image_width and image_height must be > 0")
        if self.image_steps <= 0:
            raise ValueError("Workload: image_steps must be > 0")
        if self.image_cfg_scale <= 0:
            raise ValueError("Workload: image_cfg_scale must be > 0")
        if not self.image_output.strip():
            raise ValueError("Workload: image_output must not be empty")
        if not self.model_path.strip():
            raise ValueError("Workload: model_path must not be empty")
        profile = self.prompt_profile.strip().lower()
        if profile not in PROMPT_PROFILES:
            raise ValueError(
                f"Workload: unknown prompt_profile {self.prompt_profile!r}; "
                f"expected one of {PROMPT_PROFILES}"
            )
        object.__setattr__(self, "prompt_profile", profile)
        cache_k = self.cache_type_k.strip().lower()
        cache_v = self.cache_type_v.strip().lower()
        for cache_name, cache_value in (("cache_type_k", cache_k), ("cache_type_v", cache_v)):
            if cache_value not in KV_CACHE_TYPES:
                raise ValueError(
                    f"Workload: unknown {cache_name} {cache_value!r}; expected one of {KV_CACHE_TYPES}"
                )
        object.__setattr__(self, "cache_type_k", cache_k)
        object.__setattr__(self, "cache_type_v", cache_v)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Workload:
        name = "Workload"
        _reject_unknown(data, name, _names(cls))
        dtypes = data.get("requires_dtypes", [])
        tags = data.get("tags", [])
        return cls(
            id=_as_str(_req(data, "id", name), "id"),
            vram_required_mib=_as_int(_req(data, "vram_required_mib", name), "vram_required_mib"),
            kind=_as_str(data.get("kind", "llm"), "kind"),
            priority=_as_str(data.get("priority", "background"), "priority"),
            requires_dtypes=_as_str_tuple(dtypes, "requires_dtypes"),
            requires_flash_attn=_as_bool(
                data.get("requires_flash_attn", False), "requires_flash_attn"
            ),
            allow_multi_gpu=_as_bool(data.get("allow_multi_gpu", True), "allow_multi_gpu"),
            allow_cpu_offload=_as_bool(data.get("allow_cpu_offload", False), "allow_cpu_offload"),
            preferred_mem_class=_as_str(data.get("preferred_mem_class", ""), "preferred_mem_class"),
            max_temp_c=_as_float(data.get("max_temp_c", 83.0), "max_temp_c"),
            kv_cache_ram_gb=_as_float(data.get("kv_cache_ram_gb", 0.0), "kv_cache_ram_gb"),
            ttl_s=_as_int(data.get("ttl_s", 3600), "ttl_s"),
            tags=_as_str_tuple(tags, "tags"),
            ctx_size=_as_int(data.get("ctx_size", 4096), "ctx_size"),
            model_path=_as_str(data.get("model_path", "models/model.gguf"), "model_path"),
            prompt_profile=_as_str(data.get("prompt_profile", "auto"), "prompt_profile"),
            cache_type_k=_as_str(data.get("cache_type_k", "f16"), "cache_type_k"),
            cache_type_v=_as_str(data.get("cache_type_v", "f16"), "cache_type_v"),
            n_cpu_moe=_as_int(data.get("n_cpu_moe", 0), "n_cpu_moe"),
            ubatch_size=_as_int(data.get("ubatch_size", 0), "ubatch_size"),
            enable_jinja=_as_bool(data.get("enable_jinja", False), "enable_jinja"),
            chat_template_file=_as_str(data.get("chat_template_file", ""), "chat_template_file"),
            spec_type=_as_str(data.get("spec_type", ""), "spec_type"),
            ctx_size_draft=_as_int(data.get("ctx_size_draft", 0), "ctx_size_draft"),
            moe_cache_mib=_as_int(data.get("moe_cache_mib", 0), "moe_cache_mib"),
            prefer_flash_attn=_as_bool(data.get("prefer_flash_attn", False), "prefer_flash_attn"),
            kv_cache_vram_mib=_as_int(data.get("kv_cache_vram_mib", 0), "kv_cache_vram_mib"),
            compute_buffer_mib=_as_int(data.get("compute_buffer_mib", 0), "compute_buffer_mib"),
            image_width=_as_int(data.get("image_width", 1024), "image_width"),
            image_height=_as_int(data.get("image_height", 1024), "image_height"),
            image_steps=_as_int(data.get("image_steps", 25), "image_steps"),
            image_cfg_scale=_as_float(data.get("image_cfg_scale", 6.5), "image_cfg_scale"),
            image_output=_as_str(data.get("image_output", "output.png"), "image_output"),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "kind": self.kind,
            "priority": self.priority,
            "vram_required_mib": self.vram_required_mib,
            "requires_dtypes": list(self.requires_dtypes),
            "requires_flash_attn": self.requires_flash_attn,
            "allow_multi_gpu": self.allow_multi_gpu,
            "allow_cpu_offload": self.allow_cpu_offload,
            "preferred_mem_class": self.preferred_mem_class,
            "max_temp_c": self.max_temp_c,
            "kv_cache_ram_gb": self.kv_cache_ram_gb,
            "ttl_s": self.ttl_s,
            "tags": list(self.tags),
            "ctx_size": self.ctx_size,
            "model_path": self.model_path,
            "prompt_profile": self.prompt_profile,
            "cache_type_k": self.cache_type_k,
            "cache_type_v": self.cache_type_v,
            "n_cpu_moe": self.n_cpu_moe,
            "ubatch_size": self.ubatch_size,
            "enable_jinja": self.enable_jinja,
            "chat_template_file": self.chat_template_file,
            "spec_type": self.spec_type,
            "ctx_size_draft": self.ctx_size_draft,
            "moe_cache_mib": self.moe_cache_mib,
            "prefer_flash_attn": self.prefer_flash_attn,
            "kv_cache_vram_mib": self.kv_cache_vram_mib,
            "compute_buffer_mib": self.compute_buffer_mib,
            "image_width": self.image_width,
            "image_height": self.image_height,
            "image_steps": self.image_steps,
            "image_cfg_scale": self.image_cfg_scale,
            "image_output": self.image_output,
        }


@dataclass(frozen=True, slots=True)
class PlacementReceipt:
    ok: bool
    mode: str
    workload_id: str
    selected_uuids: tuple[str, ...] = ()
    cuda_visible_devices: str = ""
    layer_split_ratios: tuple[float, ...] = ()
    estimated_peak_vram_mib: int = 0
    thermal_margin_c: float = 0.0
    cpu_offload_recommended: bool = False
    cpu_offload_note: str = ""
    score_breakdown: tuple[dict[str, Any], ...] = ()
    rejected_candidates: tuple[dict[str, Any], ...] = ()
    advice: str = ""

    def __post_init__(self) -> None:
        if self.mode not in MODES:
            raise ValueError(f"PlacementReceipt: unknown mode {self.mode!r}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "mode": self.mode,
            "workload_id": self.workload_id,
            "selected_uuids": list(self.selected_uuids),
            "cuda_visible_devices": self.cuda_visible_devices,
            "layer_split_ratios": list(self.layer_split_ratios),
            "estimated_peak_vram_mib": self.estimated_peak_vram_mib,
            "thermal_margin_c": self.thermal_margin_c,
            "cpu_offload_recommended": self.cpu_offload_recommended,
            "cpu_offload_note": self.cpu_offload_note,
            "score_breakdown": [dict(entry) for entry in self.score_breakdown],
            "rejected_candidates": [dict(entry) for entry in self.rejected_candidates],
            "advice": self.advice,
        }


@dataclass(frozen=True, slots=True)
class Lease:
    lease_id: str
    workload_id: str
    priority: str
    uuid_allocations: dict[str, int]
    pid: int
    started_at: float
    ttl_s: int
    command_hash: str = ""
    command_preview: str = ""
    boot_id: str = ""
    pid_starttime: int = 0
    expires_at_mono: float | None = None
    fencing_epoch: int = 0
    containment: dict[str, Any] | None = None

    def __post_init__(self) -> None:
        if not self.lease_id.strip():
            raise ValueError("Lease: lease_id must not be empty")
        if self.priority not in PRIORITIES:
            raise ValueError(f"Lease: unknown priority {self.priority!r}")
        if not self.uuid_allocations:
            raise ValueError("Lease: uuid_allocations must not be empty")
        if any(v <= 0 for v in self.uuid_allocations.values()):
            raise ValueError("Lease: uuid_allocations values must be > 0")
        if self.pid <= 0:
            raise ValueError("Lease: pid must be > 0")
        if self.ttl_s <= 0:
            raise ValueError("Lease: ttl_s must be > 0")
        if self.pid_starttime < 0:
            raise ValueError("Lease: pid_starttime must be >= 0")
        if self.fencing_epoch < 0:
            raise ValueError("Lease: fencing_epoch must be >= 0")
        if self.containment is not None and not isinstance(self.containment, dict):
            raise ValueError("Lease: containment must be an object or null")

    @property
    def uuids(self) -> tuple[str, ...]:
        return tuple(self.uuid_allocations)

    @property
    def total_reserved_mib(self) -> int:
        return sum(self.uuid_allocations.values())

    @property
    def expires_at(self) -> float:
        """Wall-clock display expiry (NTP jumps can move it; not authoritative)."""
        return self.started_at + float(self.ttl_s)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Lease:
        name = "Lease"
        raw = dict(data)
        legacy_command = raw.pop("command", None)
        if legacy_command is not None and "command_hash" not in raw:
            from .canonical import sanitize_command_text, sha256_hex

            command_text = str(legacy_command)
            raw["command_hash"] = sha256_hex(command_text)
            raw["command_preview"] = sanitize_command_text(command_text)[:200]
        _reject_unknown(raw, name, _names(cls))
        raw_alloc = _req(raw, "uuid_allocations", name)
        if not isinstance(raw_alloc, Mapping):
            raise ValueError("Lease: uuid_allocations must be an object")
        allocations: dict[str, int] = {}
        for key, value in raw_alloc.items():
            allocations[_as_str(key, "uuid_allocations key")] = _as_int(
                value, "uuid_allocations value"
            )
        raw_mono = raw.get("expires_at_mono")
        raw_containment = raw.get("containment")
        containment: dict[str, Any] | None = None
        if raw_containment is not None:
            if not isinstance(raw_containment, Mapping):
                raise ValueError("Lease: containment must be an object or null")
            containment = {
                _as_str(key, "containment key"): value for key, value in raw_containment.items()
            }
        return cls(
            lease_id=_as_str(_req(raw, "lease_id", name), "lease_id"),
            workload_id=_as_str(_req(raw, "workload_id", name), "workload_id"),
            priority=_as_str(_req(raw, "priority", name), "priority"),
            uuid_allocations=allocations,
            pid=_as_int(_req(raw, "pid", name), "pid"),
            started_at=_as_float(_req(raw, "started_at", name), "started_at"),
            ttl_s=_as_int(_req(raw, "ttl_s", name), "ttl_s"),
            command_hash=_as_str(raw.get("command_hash", ""), "command_hash"),
            command_preview=_as_str(raw.get("command_preview", ""), "command_preview"),
            boot_id=_as_str(raw.get("boot_id", ""), "boot_id"),
            pid_starttime=_as_int(raw.get("pid_starttime", 0), "pid_starttime"),
            expires_at_mono=None if raw_mono is None else _as_float(raw_mono, "expires_at_mono"),
            fencing_epoch=_as_int(raw.get("fencing_epoch", 0), "fencing_epoch"),
            containment=containment,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "lease_id": self.lease_id,
            "workload_id": self.workload_id,
            "priority": self.priority,
            "uuid_allocations": dict(self.uuid_allocations),
            "pid": self.pid,
            "started_at": self.started_at,
            "ttl_s": self.ttl_s,
            "command_hash": self.command_hash,
            "command_preview": self.command_preview,
            "boot_id": self.boot_id,
            "pid_starttime": self.pid_starttime,
            "expires_at_mono": self.expires_at_mono,
            "fencing_epoch": self.fencing_epoch,
            "containment": dict(self.containment) if self.containment is not None else None,
        }


@dataclass(frozen=True, slots=True)
class AdmissionDenied:
    workload_id: str
    priority: str
    reasons: tuple[str, ...] = ()
    rejected_candidates: tuple[dict[str, Any], ...] = ()
    advice: str = ""
    active_lease_ids: tuple[str, ...] = ()
    ok: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "workload_id": self.workload_id,
            "priority": self.priority,
            "reasons": list(self.reasons),
            "rejected_candidates": [dict(entry) for entry in self.rejected_candidates],
            "advice": self.advice,
            "active_lease_ids": list(self.active_lease_ids),
        }
