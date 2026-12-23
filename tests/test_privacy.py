"""Repo-wide privacy / secret scan: no real host data in code, tests, docs, fixtures."""

from __future__ import annotations

import re
import socket
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

PATTERNS: dict[str, re.Pattern[str]] = {
    # Real NVIDIA GPU UUIDs look like GPU-<8 hex>-<4 hex>-<4 hex>-...; our
    # synthetic IDs use words (GPU-synth-...) so this only catches real ones.
    "gpu_uuid": re.compile(r"GPU-[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}"),
    # PCI BDF addresses like 0000:01:00.0; fixtures use synth-pci-NNNN.
    "pci_bdf": re.compile(r"\b[0-9a-fA-F]{4}:[0-9a-fA-F]{2}:[0-9a-fA-F]{2}\.[0-7]\b"),
    "abs_home_path": re.compile(r"/(?:home|Users)/[A-Za-z0-9._-]+"),
    "email": re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"),
    "ipv4": re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b"),
    "token": re.compile(r"(?:ghp_|gho_|ghs_|github_pat_|sk-|xox[baprs]-|glpat-)[A-Za-z0-9_-]{8,}"),
    "aws_access_key": re.compile(r"AKIA[0-9A-Z]{16}"),
    "google_api_key": re.compile(r"AIza[0-9A-Za-z_-]{35}"),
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
    ".service",
    ".timer",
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


def _hostname_needles() -> list[str]:
    hostname = socket.gethostname().strip().lower()
    if len(hostname) < 4 or hostname in {"localhost", "localhost.localdomain"}:
        return []
    return [hostname]


def test_no_private_host_data_in_repo() -> None:
    violations: list[str] = []
    hostnames = _hostname_needles()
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
        if hostnames:
            lowered = text.lower()
            for hostname in hostnames:
                if hostname in lowered:
                    violations.append(f"{relative}: [hostname] {hostname}")
    assert violations == [], "privacy/secret violations:\n" + "\n".join(violations)
