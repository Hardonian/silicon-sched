#!/usr/bin/env bash
# Privacy / secret scan for the repository (S13 gate).
# Fails on real GPU UUIDs, PCI BDFs, absolute home paths, emails, token/API-key
# prefixes, private keys, non-loopback IPv4 addresses, or the local hostname.
set -Eeuo pipefail

cd "$(dirname "$0")/.."

fail=0

grep_repo() {
  grep -ERInI \
    --exclude-dir=.git \
    --exclude-dir=.venv \
    --exclude-dir=__pycache__ \
    --exclude-dir=.pytest_cache \
    --exclude-dir=.mypy_cache \
    --exclude-dir=.ruff_cache \
    --exclude-dir=htmlcov \
    --exclude='test_privacy.py' \
    --exclude='privacy_scan.sh' \
    -E "$1" . || true
}

check() {
  local label="$1" pattern="$2"
  local hits
  hits="$(grep_repo "$pattern")"
  if [ -n "$hits" ]; then
    echo "PRIVACY FAIL (${label}):"
    printf '%s\n' "$hits" | head -20
    fail=1
  else
    echo "ok: ${label} clean"
  fi
}

check "gpu_uuid" 'GPU-[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}'
check "pci_bdf" '\b[0-9a-fA-F]{4}:[0-9a-fA-F]{2}:[0-9a-fA-F]{2}\.[0-7]\b'
check "abs_home_path" '/(home|Users)/[A-Za-z0-9._-]+'
check "email" '[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}'
check "token" '(ghp_|gho_|ghs_|github_pat_|sk-|xox[baprs]-|glpat-)[A-Za-z0-9_-]{8,}'
check "aws_access_key" 'AKIA[0-9A-Z]{16}'
check "google_api_key" 'AIza[0-9A-Za-z_-]{35}'
check "private_key" 'BEGIN [A-Z ]*PRIVATE KEY'

ip_hits="$(grep_repo '\b([0-9]{1,3}\.){3}[0-9]{1,3}\b' | grep -Ev '(127\.0\.0\.1|0\.0\.0\.0)' || true)"
if [ -n "$ip_hits" ]; then
  echo "PRIVACY FAIL (non-loopback ipv4):"
  printf '%s\n' "$ip_hits" | head -20
  fail=1
else
  echo "ok: non-loopback ipv4 clean"
fi

host="$(hostname 2>/dev/null | tr '[:upper:]' '[:lower:]' || true)"
if [ "${#host}" -ge 4 ] && [ "$host" != "localhost" ]; then
  host_hits="$(grep_repo "$host" || true)"
  if [ -n "$host_hits" ]; then
    echo "PRIVACY FAIL (hostname):"
    printf '%s\n' "$host_hits" | head -20
    fail=1
  else
    echo "ok: hostname clean"
  fi
fi

exit "$fail"
