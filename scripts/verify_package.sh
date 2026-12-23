#!/usr/bin/env bash
# Build wheel + sdist, write SHA256SUMS, install the wheel into a fresh temp
# venv, and smoke-test `silicon-sched --help`, `--version`, and `demo`.
# Uses an ephemeral work directory (never touches host state or repo dist/).
set -Eeuo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO_ROOT"

WORK="${SILICON_SCHED_PKG_WORKDIR:-$(mktemp -d "${TMPDIR:-/tmp}/silicon-sched-pkg.XXXXXX")}"
cleanup() {
  if [ -z "${SILICON_SCHED_PKG_WORKDIR:-}" ]; then
    rm -rf "$WORK"
  fi
}
trap cleanup EXIT

DIST="$WORK/dist"
VENV="$WORK/venv"
CWD="$WORK/cwd"
mkdir -p "$DIST" "$CWD"

if command -v uv >/dev/null 2>&1; then
  uv build --out-dir "$DIST"
else
  python3 -m build --outdir "$DIST"
fi

(cd "$DIST" && sha256sum * > SHA256SUMS.txt && cat SHA256SUMS.txt)
WHEEL="$(ls "$DIST"/silicon_sched-*.whl | head -n 1)"
SDIST="$(ls "$DIST"/silicon_sched-*.tar.gz | head -n 1)"
test -f "$WHEEL" && test -f "$SDIST"

if command -v uv >/dev/null 2>&1; then
  uv venv --python python3 "$VENV" >/dev/null
  uv pip install --python "$VENV/bin/python" "$WHEEL" >/dev/null
else
  python3 -m venv "$VENV"
  "$VENV/bin/python" -m pip install "$WHEEL" >/dev/null
fi

(
  cd "$CWD"
  "$VENV/bin/silicon-sched" --help >/dev/null
  echo "smoke: --help ok"
  VERSION_OUT="$("$VENV/bin/silicon-sched" --version)"
  echo "smoke: ${VERSION_OUT}"
  DEMO_OUT="$("$VENV/bin/silicon-sched" demo)"
  printf '%s\n' "$DEMO_OUT" | tail -n 1 | grep -q "ALL SCENARIOS PASS"
  echo "smoke: demo ok"
  "$VENV/bin/python" - <<'PY'
from silicon_sched.demo import synthetic_topology
from silicon_sched.profiles import get_preset
from silicon_sched.receipts import build_receipt, write_receipt_file
from silicon_sched.scheduler import plan_placement

topology = synthetic_topology()
workload = get_preset("image-gguf-safe")
placement = plan_placement(topology, workload)
receipt = build_receipt(
    topology=topology,
    workload=workload,
    receipt=placement,
    engine="llama",
    timestamp_utc="2026-01-01T00:00:00Z",
    receipt_id="rcpt-smoke-0001",
)
write_receipt_file("smoke-receipt.json", receipt)
PY
  "$VENV/bin/silicon-sched" verify-receipt smoke-receipt.json --json \
    | grep -q '"ok": true'
  echo "smoke: verify-receipt ok"
)

echo "PACKAGE SMOKE PASS (wheel=$(basename "$WHEEL"), sdist=$(basename "$SDIST"))"
