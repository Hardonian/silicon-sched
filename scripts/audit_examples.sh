#!/usr/bin/env bash
# Audit bundled examples and core read-only commands (v1.0 release gate).
# Uses a temp state dir; never touches host state or repository state.
set -Eeuo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO_ROOT"

if [ -x "$REPO_ROOT/.venv/bin/silicon-sched" ]; then
  BIN="$REPO_ROOT/.venv/bin/silicon-sched"
elif command -v silicon-sched >/dev/null 2>&1; then
  BIN="$(command -v silicon-sched)"
else
  echo "FAIL: silicon-sched CLI not found (install the package or .venv)" >&2
  exit 1
fi

WORK="$(mktemp -d "${TMPDIR:-/tmp}/silicon-sched-examples.XXXXXX")"
cleanup() { rm -rf "$WORK"; }
trap cleanup EXIT

TOPOLOGY="examples/frankenstein_3gpu_no_p2p.json"
STORE="$WORK/leases.json"
fail=0

check() {
  local label="$1"; shift
  local rc=0
  "$@" >"$WORK/out.txt" 2>"$WORK/err.txt" || rc=$?
  if [ "$rc" -ne 0 ] && [ "$rc" -ne 2 ]; then
    echo "FAIL: $label exited $rc" >&2
    cat "$WORK/err.txt" >&2 || true
    fail=1
  else
    echo "ok: $label (exit $rc)"
  fi
}

for workload in examples/workloads/*.json; do
  check "plan $(basename "$workload")" \
    "$BIN" plan "$workload" --topology "$TOPOLOGY" --store "$STORE" --json
done

check "config example" \
  "$BIN" plan agent-64k --config examples/config.toml --topology "$TOPOLOGY" \
  --store "$WORK/config-leases.json" --json

check "explain example" \
  "$BIN" explain examples/workloads/llm-64k.json --topology "$TOPOLOGY" --store "$STORE" --json

check "emit-cmd example" \
  "$BIN" emit-cmd examples/workloads/llm-64k.json --topology "$TOPOLOGY" --store "$STORE" --model models/example.gguf --json

check "demo" "$BIN" demo --json
check "metrics" "$BIN" metrics --store "$STORE" --format json
check "queue status" "$BIN" queue status --store "$STORE" --json
check "doctor" "$BIN" doctor --store "$STORE" --json

if [ "$fail" -ne 0 ]; then
  echo "EXAMPLES AUDIT FAIL" >&2
  exit 1
fi
echo "EXAMPLES AUDIT PASS"
