"""Secret / private-info scan (S6 gate): repo must contain no real host data."""

from __future__ import annotations

import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

PATTERNS: dict[str, re.Pattern[str]] = {
    # Real NVIDIA GPU UUIDs look like GPU-<8 hex>-<4 hex>-<4 hex>-...; our
    # synthetic IDs use words (GPU-synth-...) so this only catches real ones.
    "gpu_uuid": re.compile(r"GPU-[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}"),
    "email": re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"),
    "ipv4": re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b"),
    "token": re.compile(r"(?:ghp_|gho_|ghs_|sk-|xox[baprs]-)[A-Za-z0-9_-]{8,}"),
    "private_key": re.compile("-----BEGIN " + r"[A-Z ]*PRIVATE KEY-----"),
}
ALLOWED_IPS = {"127.0.0.1", "0.0.0.0"}
SKIP_DIRS = {
    ".git",
    ".venv",
    "venv",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    "htmlcov",
    "build",
    "dist",
    ".state",
}
SCANNER_FILES = {"test_privacy.py", "privacy_scan.sh"}
TEXT_SUFFIXES = {
    "",
    ".py",
    ".md",
    ".json",
    ".toml",
    ".yml",
    ".yaml",
    ".cff",
    ".sh",
    ".txt",
    ".cfg",
    ".ini",
}


def _iter_repo_files() -> list[Path]:
    files: list[Path] = []
    for path in sorted(REPO_ROOT.rglob("*")):
        if not path.is_file():
            continue
        relative = path.relative_to(REPO_ROOT)
        if any(part in SKIP_DIRS for part in relative.parts):
            continue
        if path.name in SCANNER_FILES:
            continue
        if path.suffix not in TEXT_SUFFIXES:
            continue
        if path.stat().st_size > 400_000:
            continue
        files.append(path)
    return files


def test_no_real_gpu_uuids_emails_tokens_or_private_hosts() -> None:
    violations: list[str] = []
    for path in _iter_repo_files():
        try:
            text = path.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        relative = path.relative_to(REPO_ROOT)
        for name, pattern in PATTERNS.items():
            for match in pattern.finditer(text):
                value = match.group(0)
                if name == "ipv4" and value in ALLOWED_IPS:
                    continue
                violations.append(f"{relative}: [{name}] {value}")
    assert violations == [], "privacy/secret violations:\n" + "\n".join(violations)
