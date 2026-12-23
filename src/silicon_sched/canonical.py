"""Canonical JSON, deterministic hashing, and privacy redaction helpers."""

from __future__ import annotations

import hashlib
import json
import re
import shlex
from collections.abc import Mapping, Sequence
from typing import Any

HOME_PATH_RE = re.compile(r"/(?:home|Users)/[^/\s\"']+")
RAW_GPU_UUID_RE = re.compile(
    r"GPU-[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}"
)
_ALIAS_RE = re.compile(r"^dev-[0-9a-f]{8}$")

#: Flags whose *value* is a credential or private prompt text.
_SECRET_FLAGS = frozenset(
    {
        "--api-key",
        "--apikey",
        "--api_key",
        "--hf-token",
        "--hf_token",
        "--token",
        "--auth-token",
        "--access-token",
        "--password",
        "--pass",
        "--secret",
        "--client-secret",
        "--authorization",
        "--bearer",
        "--proxy-authorization",
    }
)
_PROMPT_FLAGS = frozenset({"-p", "--prompt", "--negative-prompt", "--system-prompt"})
_URL_USERINFO_RE = re.compile(r"([A-Za-z][A-Za-z0-9+.-]*://)([^/@\s]+)@")
_BEARER_RE = re.compile(r"(?i)\b(bearer|basic)\s+([A-Za-z0-9._~+/=-]{8,})")
_SECRET_VALUE_RE = re.compile(
    r"(?<![A-Za-z0-9])(?:sk|pk|rk|ghp|gho|ghs|glpat|xox[baprs]|AKIA|AIza|hf)[_-][A-Za-z0-9_-]{8,}"
)
_AUTH_HEADER_PREFIXES = ("authorization:", "proxy-authorization:")
REDACTED = "<redacted>"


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


def _redact_url_userinfo(text: str) -> str:
    return _URL_USERINFO_RE.sub(r"\1<redacted>@", text)


def sanitize_string(text: str) -> str:
    """Redact home paths, raw GPU UUIDs, URL credentials, bearer tokens, secret values."""
    redacted = redact_home_paths(text)
    redacted = RAW_GPU_UUID_RE.sub(lambda m: stable_alias(m.group(0)), redacted)
    redacted = _redact_url_userinfo(redacted)
    redacted = _BEARER_RE.sub(lambda m: f"{m.group(1)} {REDACTED}", redacted)
    redacted = _SECRET_VALUE_RE.sub(REDACTED, redacted)
    return redacted


def sanitize_data(value: Any) -> Any:
    """Recursively sanitize strings inside JSON-like data."""
    if isinstance(value, str):
        return sanitize_string(value)
    if isinstance(value, Mapping):
        return {str(key): sanitize_data(item) for key, item in value.items()}
    if isinstance(value, tuple | list):
        return [sanitize_data(item) for item in value]
    return value


def _is_secret_flag(flag: str) -> bool:
    return flag.strip().lower() in _SECRET_FLAGS


def _is_prompt_flag(flag: str) -> bool:
    return flag.strip().lower() in _PROMPT_FLAGS


def sanitize_argv(argv: Sequence[str]) -> list[str]:
    """Redact credentials and prompt text from an argv list.

    Handles ``--flag value``, ``--flag=value``, ``Authorization: ...`` tokens and
    bare secret-shaped values. Deterministic and idempotent.
    """
    tokens = [str(token) for token in argv]
    out: list[str] = []
    index = 0
    while index < len(tokens):
        token = tokens[index]
        if token.startswith("-") and "=" in token:
            flag, _, value = token.partition("=")
            if _is_secret_flag(flag) or _is_prompt_flag(flag):
                out.append(f"{flag}={REDACTED}")
            else:
                out.append(sanitize_string(f"{flag}={value}"))
            index += 1
            continue
        if token.startswith("-") and (_is_secret_flag(token) or _is_prompt_flag(token)):
            out.append(token)
            if index + 1 < len(tokens):
                out.append(REDACTED)
                index += 2
            else:
                index += 1
            continue
        lowered = token.strip().lower()
        if any(lowered.startswith(prefix) for prefix in _AUTH_HEADER_PREFIXES):
            header, _, _ = token.partition(":")
            out.append(f"{header.strip()}: {REDACTED}")
            index += 1
            continue
        out.append(sanitize_string(token))
        index += 1
    return out


def sanitize_command_text(text: str) -> str:
    """Best-effort sanitized one-line preview of a command string."""
    if not text.strip():
        return ""
    try:
        argv = shlex.split(text)
    except ValueError:
        return sanitize_string(text)
    return sanitize_string(" ".join(sanitize_argv(argv)))
