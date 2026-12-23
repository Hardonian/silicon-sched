#!/usr/bin/env bash
# Minimal health check using the silicon-sched stable exit-code contract:
#   0 = OK / placeable
#   2 = admission rejected or hard guard refusal
#   3 = lease store busy / timeout
#   4 = config or input error
#   1 = other error
#
# Environment:
#   SILICON_SCHED_BIN         binary name/path (default: silicon-sched)
#   SILICON_SCHED_STORE       lease store path (default: user state dir)
#   SILICON_SCHED_EXTRA_ARGS  extra args, e.g. "--topology /path/rig.json"
#   SILICON_SCHED_PRESET      workload preset to probe (default: agent-64k)
set -Eeuo pipefail

BIN="${SILICON_SCHED_BIN:-silicon-sched}"
STORE="${SILICON_SCHED_STORE:-$HOME/.local/state/silicon-sched/leases.json}"
PRESET="${1:-${SILICON_SCHED_PRESET:-agent-64k}}"

read -r -a EXTRA_ARGS <<< "${SILICON_SCHED_EXTRA_ARGS:-}"

set +e
if [ "${#EXTRA_ARGS[@]}" -gt 0 ]; then
  out="$("$BIN" plan "$PRESET" --store "$STORE" "${EXTRA_ARGS[@]}" --json 2>&1)"
else
  out="$("$BIN" plan "$PRESET" --store "$STORE" --json 2>&1)"
fi
rc=$?
set -e

case "$rc" in
  0)
    echo "ok: ${PRESET} is placeable on the current topology"
    ;;
  2)
    echo "degraded: ${PRESET} rejected by admission / hard guard (exit 2)"
    printf '%s\n' "$out"
    exit 2
    ;;
  3)
    echo "busy: lease store lock timeout (exit 3)"
    printf '%s\n' "$out"
    exit 3
    ;;
  4)
    echo "config-error: bad config or input (exit 4)"
    printf '%s\n' "$out"
    exit 4
    ;;
  *)
    echo "error: unexpected silicon-sched failure (exit ${rc})"
    printf '%s\n' "$out"
    exit 1
    ;;
esac
