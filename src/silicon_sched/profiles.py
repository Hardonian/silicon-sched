"""Built-in workload presets for common local AI rig workloads."""

from __future__ import annotations

from typing import Any

from .models import Workload

#: Built-in presets. Values are conservative scheduling envelopes, not model
#: recommendations: adjust vram_required_mib / ctx_size for your quant.
PRESETS: dict[str, dict[str, Any]] = {
    "agent-64k": {
        "id": "agent-64k",
        "kind": "llm",
        "priority": "interactive",
        "vram_required_mib": 13000,
        "requires_dtypes": ["fp16"],
        "allow_multi_gpu": True,
        "allow_cpu_offload": False,
        "preferred_mem_class": "hbm",
        "max_temp_c": 82.0,
        "kv_cache_ram_gb": 8.0,
        "ttl_s": 3600,
        "tags": ["agent", "long-prompt"],
        "ctx_size": 65536,
        "model_path": "models/agent-64k.gguf",
        "prompt_profile": "long",
        "cache_type_k": "q8_0",
        "cache_type_v": "q8_0",
        "prefer_flash_attn": True,
    },
    "coding-fast-mtp": {
        "id": "coding-fast-mtp",
        "kind": "llm",
        "priority": "interactive",
        "vram_required_mib": 8000,
        "requires_dtypes": ["fp16"],
        "allow_multi_gpu": True,
        "allow_cpu_offload": False,
        "max_temp_c": 80.0,
        "kv_cache_ram_gb": 4.0,
        "ttl_s": 1800,
        "tags": ["coding", "mtp", "short-prompt"],
        "ctx_size": 16384,
        "model_path": "models/coding-fast.gguf",
        "prompt_profile": "short",
        "cache_type_k": "q8_0",
        "cache_type_v": "q8_0",
    },
    "image-gguf-safe": {
        "id": "image-gguf-safe",
        "kind": "image",
        "priority": "image_burst",
        "vram_required_mib": 9000,
        "requires_dtypes": ["fp16"],
        "allow_multi_gpu": False,
        "allow_cpu_offload": False,
        "max_temp_c": 80.0,
        "kv_cache_ram_gb": 0.0,
        "ttl_s": 900,
        "tags": ["image", "gguf"],
        "ctx_size": 4096,
        "model_path": "models/image-gguf.gguf",
        "prompt_profile": "none",
        "cache_type_k": "f16",
        "cache_type_v": "f16",
        "image_width": 1024,
        "image_height": 1024,
        "image_steps": 25,
        "image_cfg_scale": 6.5,
        "image_output": "output.png",
    },
    "moe-ram-offload": {
        "id": "moe-ram-offload",
        "kind": "moe_hybrid",
        "priority": "background",
        "vram_required_mib": 90000,
        "requires_dtypes": ["fp16"],
        "allow_multi_gpu": True,
        "allow_cpu_offload": True,
        "max_temp_c": 80.0,
        "kv_cache_ram_gb": 8.0,
        "ttl_s": 7200,
        "tags": ["moe", "ram-offload"],
        "ctx_size": 32768,
        "model_path": "models/moe.gguf",
        "prompt_profile": "none",
        "cache_type_k": "q8_0",
        "cache_type_v": "q8_0",
        "n_cpu_moe": 24,
    },
    "moe-hbm-64k": {
        "id": "moe-hbm-64k",
        "kind": "moe_hybrid",
        "priority": "interactive",
        "vram_required_mib": 38000,
        "requires_dtypes": ["fp16"],
        "allow_multi_gpu": False,
        "allow_cpu_offload": True,
        "preferred_mem_class": "hbm",
        "max_temp_c": 81.0,
        "kv_cache_ram_gb": 8.0,
        "ttl_s": 3600,
        "tags": ["agent", "long-prompt", "moe"],
        "ctx_size": 65536,
        "model_path": "models/moe-64k.gguf",
        "prompt_profile": "long",
        "cache_type_k": "f16",
        "cache_type_v": "f16",
        "n_cpu_moe": 32,
        "ubatch_size": 2048,
        "ctx_size_draft": 8192,
        "spec_type": "mtp:n_max=1,p_min=0.0",
        "enable_jinja": True,
        "prefer_flash_attn": True,
    },
}

PRESET_NAMES: tuple[str, ...] = tuple(PRESETS)


def preset_names() -> tuple[str, ...]:
    """Return the available preset names in stable order."""
    return PRESET_NAMES


def get_preset(name: str) -> Workload:
    """Return a validated :class:`Workload` for a built-in preset name."""
    key = name.strip()
    if key not in PRESETS:
        raise ValueError(f"unknown preset {name!r}; available presets: {', '.join(PRESET_NAMES)}")
    return Workload.from_dict(PRESETS[key])
