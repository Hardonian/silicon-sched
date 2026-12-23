"""Canonical JSON, deterministic hashing, and privacy redaction helpers."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping, Sequence
from typing import Any

HOME_PATH_RE = re.compile(r"/(?:home|Users)/[^/\s\"']+")
RAW_GPU_UUID_RE = re.compile(
    r"GPU-[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}"
)
_ALIAS_RE = re.compile(r"^dev-[0-9a-f]{8}$")


def canonical_json(value: Any) -> str:
    """Canonical JSON: sorted keys, compact separators, ASCII only."""
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    )


def sha256_hex(data: bytes | str) -> str:
    if isinstance(data, str):
        data = data.encode("utf-8")
    return hashlib.sha256(data).hexdigest()


def stable_alias(identifier: str) -> str:
    """Stable synthetic alias; existing ``dev-<8hex>`` aliases pass through."""
    if _ALIAS_RE.match(identifier):
        return identifier
    return f"dev-{sha256_hex(identifier)[:8]}"


def redact_home_paths(text: str) -> str:
    return HOME_PATH_RE.sub("<home>", text)


def sanitize_string(text: str) -> str:
    """Redact absolute home paths and raw GPU UUIDs from a string."""
    redacted = redact_home_paths(text)
    return RAW_GPU_UUID_RE.sub(lambda m: stable_alias(m.group(0)), redacted)


def sanitize_data(value: Any) -> Any:
    """Recursively sanitize strings inside JSON-like data."""
    if isinstance(value, str):
        return sanitize_string(value)
    if isinstance(value, Mapping):
        return {str(key): sanitize_data(item) for key, item in value.items()}
    if isinstance(value, tuple | list):
        return [sanitize_data(item) for item in value]
    return value


def sanitize_argv(argv: Sequence[str]) -> list[str]:
    return [sanitize_string(str(token)) for token in argv]
