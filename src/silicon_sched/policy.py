"""Deterministic proof-carrying policy kernel (S19).

Declarative TOML policy loader with strict schema validation and zero side
effects. Evaluation is a pure function: identical inputs produce identical
violation ordering and ``policy_hash`` values. All denial paths are
fail-closed and never touch lease or cooldown files.
"""

from __future__ import annotations

import ipaddress
import os
import re
import tomllib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from .canonical import canonical_json, sanitize_string, sha256_hex, stable_alias
from .capabilities import capability_for
from .models import PlacementReceipt, Topology, Workload
from .scheduler import DEFAULT_HORIZON_MIN

POLICY_VERSION = 1
PRIVACY_TIERS = ("local_only", "standard")
LOOPBACK_HOSTS = frozenset({"127.0.0.1", "::1", "localhost", "[::1]"})
_URL_RE = re.compile(r"^[A-Za-z][A-Za-z0-9+.-]*://")
_REMOTE_SCHEMES = frozenset({"http", "https", "ws", "wss", "grpc", "hf", "s3", "gs", "ssh"})
_HOST_FLAGS = frozenset(
    {
        "--host",
        "--hostname",
        "--endpoint",
        "--base-url",
        "--api-base",
        "--server",
        "--remote",
        "--url",
    }
)
_TOP_LEVEL_KEYS = frozenset(
    {
        "version",
        "privacy_tier",
        "deny_by_default",
        "max_temp_c",
        "max_projected_temp_c",
        "allowed_precisions",
        "denied_precisions",
        "allowed_model_roots",
        "allow_host_ram_offload",
        "max_host_ram_offload_gib",
        "require_flash_attn_for_ctx_over",
    }
)
_REQUIRED_KEYS = ("version", "privacy_tier")


class PolicyError(ValueError):
    """Invalid or unreadable policy document (config/input error, exit 4)."""


@dataclass(frozen=True, slots=True)
class Policy:
    privacy_tier: str = "standard"
    deny_by_default: bool = False
    max_temp_c: float | None = None
    max_projected_temp_c: float | None = None
    allowed_precisions: tuple[str, ...] = ()
    denied_precisions: tuple[str, ...] = ()
    allowed_model_roots: tuple[str, ...] = ()
    allow_host_ram_offload: bool = False
    max_host_ram_offload_gib: float | None = None
    require_flash_attn_for_ctx_over: int | None = None
    version: int = POLICY_VERSION

    def to_document(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "privacy_tier": self.privacy_tier,
            "deny_by_default": self.deny_by_default,
            "max_temp_c": self.max_temp_c,
            "max_projected_temp_c": self.max_projected_temp_c,
            "allowed_precisions": list(self.allowed_precisions),
            "denied_precisions": list(self.denied_precisions),
            "allowed_model_roots": list(self.allowed_model_roots),
            "allow_host_ram_offload": self.allow_host_ram_offload,
            "max_host_ram_offload_gib": self.max_host_ram_offload_gib,
            "require_flash_attn_for_ctx_over": self.require_flash_attn_for_ctx_over,
        }

    def policy_hash(self) -> str:
        return sha256_hex(canonical_json(self.to_document()))


@dataclass(frozen=True, slots=True)
class RuleViolation:
    rule: str
    message: str
    device_alias: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {"rule": self.rule, "message": self.message, "device_alias": self.device_alias}


@dataclass(frozen=True, slots=True)
class PolicyDecision:
    allowed: bool
    violations: tuple[RuleViolation, ...]
    policy_hash: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "allowed": self.allowed,
            "violations": [violation.to_dict() for violation in self.violations],
            "policy_hash": self.policy_hash,
        }


def _expect_bool(data: Mapping[str, Any], key: str) -> bool:
    value = data[key]
    if not isinstance(value, bool):
        raise PolicyError(f"policy: {key} must be a boolean")
    return value


def _expect_number(data: Mapping[str, Any], key: str, *, integer: bool = False) -> float | int:
    value = data[key]
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise PolicyError(f"policy: {key} must be a positive number")
    if value <= 0:
        raise PolicyError(f"policy: {key} must be > 0")
    if integer:
        if not isinstance(value, int):
            raise PolicyError(f"policy: {key} must be an integer")
        return value
    return float(value)


def _expect_string_list(data: Mapping[str, Any], key: str) -> tuple[str, ...]:
    value = data[key]
    if not isinstance(value, list) or not value:
        raise PolicyError(f"policy: {key} must be a non-empty list of strings")
    items: list[str] = []
    for entry in value:
        if not isinstance(entry, str) or not entry.strip():
            raise PolicyError(f"policy: {key} entries must be non-empty strings")
        items.append(entry.strip())
    return tuple(sorted(items))


def _normalize_root(root: str) -> str:
    if "\x00" in root:
        raise PolicyError("policy: allowed_model_roots entries must not contain NUL")
    candidate = Path(root)
    if any(part == ".." for part in candidate.parts):
        raise PolicyError(
            f"policy: allowed_model_roots must not contain traversal components: {root!r}"
        )
    normalized = os.path.normpath(root)
    if normalized in ("", "."):
        return normalized or "."
    return normalized


def load_policy(path: str | Path) -> Policy:
    """Load and strictly validate a TOML policy file (pure, no side effects)."""
    policy_path = Path(path)
    try:
        raw = policy_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise PolicyError(f"cannot read policy file: {exc}") from exc
    try:
        data = tomllib.loads(raw)
    except tomllib.TOMLDecodeError as exc:
        raise PolicyError(f"invalid TOML policy: {exc}") from exc
    if not isinstance(data, dict):
        raise PolicyError("policy document must be a TOML table")
    unknown = sorted(set(data) - _TOP_LEVEL_KEYS)
    if unknown:
        raise PolicyError(f"policy: unknown key(s): {', '.join(unknown)}")
    for key in _REQUIRED_KEYS:
        if key not in data:
            raise PolicyError(f"policy: missing required field {key!r}")
    version = data["version"]
    if isinstance(version, bool) or not isinstance(version, int) or version != POLICY_VERSION:
        raise PolicyError(f"policy: version must be {POLICY_VERSION}")
    privacy_tier = data["privacy_tier"]
    if not isinstance(privacy_tier, str) or privacy_tier not in PRIVACY_TIERS:
        raise PolicyError(
            f"policy: privacy_tier must be one of {PRIVACY_TIERS}, got {privacy_tier!r}"
        )

    deny_by_default = _expect_bool(data, "deny_by_default") if "deny_by_default" in data else False
    max_temp_c = float(_expect_number(data, "max_temp_c")) if "max_temp_c" in data else None
    max_projected_temp_c = (
        float(_expect_number(data, "max_projected_temp_c"))
        if "max_projected_temp_c" in data
        else None
    )
    allowed_precisions = (
        tuple(item.lower() for item in _expect_string_list(data, "allowed_precisions"))
        if "allowed_precisions" in data
        else ()
    )
    denied_precisions = (
        tuple(item.lower() for item in _expect_string_list(data, "denied_precisions"))
        if "denied_precisions" in data
        else ()
    )
    overlap = sorted(set(allowed_precisions) & set(denied_precisions))
    if overlap:
        raise PolicyError(f"policy: precision(s) both allowed and denied: {', '.join(overlap)}")
    allowed_model_roots: tuple[str, ...] = ()
    if "allowed_model_roots" in data:
        allowed_model_roots = tuple(
            sorted(
                _normalize_root(item) for item in _expect_string_list(data, "allowed_model_roots")
            )
        )
    allow_host_ram_offload = (
        _expect_bool(data, "allow_host_ram_offload") if "allow_host_ram_offload" in data else False
    )
    max_host_ram_offload_gib = (
        float(_expect_number(data, "max_host_ram_offload_gib"))
        if "max_host_ram_offload_gib" in data
        else None
    )
    require_flash_attn_for_ctx_over: int | None = None
    if "require_flash_attn_for_ctx_over" in data:
        raw_threshold = _expect_number(data, "require_flash_attn_for_ctx_over", integer=True)
        require_flash_attn_for_ctx_over = int(raw_threshold)

    return Policy(
        privacy_tier=privacy_tier,
        deny_by_default=deny_by_default,
        max_temp_c=max_temp_c,
        max_projected_temp_c=max_projected_temp_c,
        allowed_precisions=allowed_precisions,
        denied_precisions=denied_precisions,
        allowed_model_roots=allowed_model_roots,
        allow_host_ram_offload=allow_host_ram_offload,
        max_host_ram_offload_gib=max_host_ram_offload_gib,
        require_flash_attn_for_ctx_over=require_flash_attn_for_ctx_over,
        version=POLICY_VERSION,
    )


def host_is_loopback(host: str) -> bool:
    candidate = host.strip().lower().strip("[]")
    if candidate in ("localhost", "127.0.0.1", "::1"):
        return True
    try:
        return ipaddress.ip_address(candidate).is_loopback
    except ValueError:
        return False


def _url_host(token: str) -> str | None:
    try:
        parsed = urlparse(token)
    except ValueError:
        return None
    return parsed.hostname


def _looks_like_url(token: str) -> bool:
    return bool(_URL_RE.match(token))


def _remote_url_ref(token: str) -> str | None:
    if "://" not in token:
        return None
    scheme = token.split("://", 1)[0].lower()
    if scheme not in _REMOTE_SCHEMES:
        return None
    host = _url_host(token)
    if host is None or not host_is_loopback(host):
        return token
    return None


def find_remote_references(argv: Sequence[str]) -> list[str]:
    """Return sorted remote URLs / non-loopback hosts found in an argv list."""
    refs: list[str] = []
    tokens = list(argv)
    index = 0
    while index < len(tokens):
        token = tokens[index]
        flag = token.split("=", 1)[0] if "=" in token else token
        value: str | None = None
        if flag in _HOST_FLAGS and token == flag and index + 1 < len(tokens):
            value = tokens[index + 1]
            index += 2
        elif flag in _HOST_FLAGS and "=" in token:
            value = token.split("=", 1)[1]
            index += 1
        else:
            index += 1
        if value is not None:
            if _looks_like_url(value):
                url_ref = _remote_url_ref(value)
                if url_ref is not None:
                    refs.append(url_ref)
            elif not host_is_loopback(value):
                refs.append(f"{flag} {value}")
            continue
        url_ref = _remote_url_ref(token)
        if url_ref is not None:
            refs.append(url_ref)
            continue
        stripped = token.strip("[]")
        try:
            address = ipaddress.ip_address(stripped)
        except ValueError:
            continue
        if not address.is_loopback:
            refs.append(token)
    return sorted(set(refs))


def check_model_path(model_path: str, roots: Sequence[str], base_dir: Path) -> tuple[bool, str]:
    """Strict normalized path prefix check (blocks traversal + escaping symlinks)."""
    if not model_path.strip():
        return False, "model path is empty"
    if "\x00" in model_path:
        return False, "model path contains NUL"
    if _looks_like_url(model_path.strip()):
        return False, f"remote model URL is refused: {sanitize_string(model_path)}"
    raw = Path(model_path)
    if any(part == ".." for part in raw.parts):
        return False, f"model path contains traversal component '..': {sanitize_string(model_path)}"
    candidate = raw if raw.is_absolute() else base_dir / raw
    try:
        resolved = candidate.resolve(strict=False)
    except OSError as exc:
        return False, f"model path cannot be resolved: {sanitize_string(str(exc))}"
    for root in roots:
        root_path = Path(root)
        root_abs = root_path if root_path.is_absolute() else base_dir / root_path
        try:
            root_resolved = root_abs.resolve(strict=False)
        except OSError:
            continue
        if resolved == root_resolved or resolved.is_relative_to(root_resolved):
            return True, ""
    return (
        False,
        f"model path is outside allowed_model_roots: {sanitize_string(model_path)}",
    )


def evaluate_policy(
    policy: Policy,
    topology: Topology,
    workload: Workload,
    receipt: PlacementReceipt | None = None,
    *,
    engine: str = "llama",
    model_path: str | None = None,
    endpoint_host: str | None = None,
    argv: Sequence[str] = (),
    base_dir: Path | None = None,
) -> PolicyDecision:
    """Evaluate all policy rules against a placement + optional emitted command."""
    base = base_dir if base_dir is not None else Path.cwd()
    violations: list[RuleViolation] = []
    effective_model_path = model_path if model_path is not None else workload.model_path

    selected = []
    if receipt is not None and receipt.ok:
        for uuid in receipt.selected_uuids:
            gpu = topology.gpu(uuid)
            if gpu is not None:
                selected.append(gpu)
    selected.sort(key=lambda gpu: gpu.uuid)

    if policy.privacy_tier == "local_only":
        if endpoint_host is not None and not host_is_loopback(endpoint_host):
            violations.append(
                RuleViolation(
                    "privacy_tier",
                    "privacy_tier=local_only refuses non-loopback endpoint host "
                    f"{sanitize_string(endpoint_host)!r}",
                    None,
                )
            )
        if _looks_like_url(effective_model_path.strip()):
            violations.append(
                RuleViolation(
                    "privacy_tier",
                    "privacy_tier=local_only refuses remote model URL "
                    f"{sanitize_string(effective_model_path)}",
                    None,
                )
            )
        for reference in find_remote_references(argv):
            violations.append(
                RuleViolation(
                    "privacy_tier",
                    "privacy_tier=local_only refuses remote endpoint/reference "
                    f"{sanitize_string(reference)}",
                    None,
                )
            )

    if policy.allowed_model_roots:
        path_ok, reason = check_model_path(effective_model_path, policy.allowed_model_roots, base)
        if not path_ok:
            violations.append(RuleViolation("allowed_model_roots", sanitize_string(reason), None))

    requested_precisions = sorted({dtype.strip().lower() for dtype in workload.requires_dtypes})
    for dtype in requested_precisions:
        if dtype in policy.denied_precisions:
            violations.append(
                RuleViolation("denied_precisions", f"precision {dtype!r} is denied by policy", None)
            )
        if policy.allowed_precisions and dtype not in policy.allowed_precisions:
            violations.append(
                RuleViolation(
                    "allowed_precisions",
                    f"precision {dtype!r} is not in allowed_precisions",
                    None,
                )
            )

    for gpu in selected:
        alias = stable_alias(gpu.uuid)
        if policy.max_temp_c is not None and gpu.temp_c >= policy.max_temp_c:
            violations.append(
                RuleViolation(
                    "max_temp_c",
                    f"GPU {alias} temperature {gpu.temp_c:.1f} C is at or above policy "
                    f"max_temp_c {policy.max_temp_c:.1f} C",
                    alias,
                )
            )
        if policy.max_projected_temp_c is not None:
            projected = gpu.temp_c + gpu.temp_slope_c_per_min * DEFAULT_HORIZON_MIN
            if projected >= policy.max_projected_temp_c:
                violations.append(
                    RuleViolation(
                        "max_projected_temp_c",
                        f"GPU {alias} projected temperature {projected:.1f} C is at or above "
                        f"policy max_projected_temp_c {policy.max_projected_temp_c:.1f} C",
                        alias,
                    )
                )

    if (
        policy.require_flash_attn_for_ctx_over is not None
        and workload.ctx_size > policy.require_flash_attn_for_ctx_over
    ):
        threshold = policy.require_flash_attn_for_ctx_over
        for gpu in selected:
            capability = capability_for(gpu.compute_cap, gpu.vendor)
            if capability is None or not capability.flash_attn:
                alias = stable_alias(gpu.uuid)
                violations.append(
                    RuleViolation(
                        "require_flash_attn_for_ctx_over",
                        f"ctx_size {workload.ctx_size} exceeds policy threshold {threshold} "
                        f"but GPU {alias} ({gpu.name}) lacks FlashAttention",
                        alias,
                    )
                )

    if receipt is not None and (
        receipt.mode == "gpu_plus_ram_offload" or receipt.cpu_offload_recommended
    ):
        if not policy.allow_host_ram_offload:
            violations.append(
                RuleViolation(
                    "allow_host_ram_offload",
                    "host RAM offload is denied by policy (allow_host_ram_offload = false)",
                    None,
                )
            )
        elif policy.max_host_ram_offload_gib is not None:
            offload_gb = (
                max(workload.vram_required_mib - receipt.estimated_peak_vram_mib, 0) / 1024.0
                + workload.kv_cache_ram_gb
            )
            if offload_gb > policy.max_host_ram_offload_gib:
                violations.append(
                    RuleViolation(
                        "max_host_ram_offload_gib",
                        f"host RAM offload requirement {offload_gb:.2f} GiB exceeds policy "
                        f"max_host_ram_offload_gib {policy.max_host_ram_offload_gib:.2f} GiB",
                        None,
                    )
                )

    if policy.deny_by_default:
        if not policy.allowed_precisions:
            violations.append(
                RuleViolation(
                    "deny_by_default",
                    "deny_by_default requires explicit allowed_precisions",
                    None,
                )
            )
        if not policy.allowed_model_roots:
            violations.append(
                RuleViolation(
                    "deny_by_default",
                    "deny_by_default requires explicit allowed_model_roots",
                    None,
                )
            )
        if policy.privacy_tier != "local_only":
            violations.append(
                RuleViolation(
                    "deny_by_default",
                    'deny_by_default requires privacy_tier = "local_only"',
                    None,
                )
            )

    ordered = tuple(
        sorted(violations, key=lambda item: (item.rule, item.device_alias or "", item.message))
    )
    return PolicyDecision(
        allowed=not ordered,
        violations=ordered,
        policy_hash=policy.policy_hash(),
    )
