#!/usr/bin/env bash
# v1.0 release gate: full test/lint/type/privacy gates, package smoke, examples
# audit and placement latency budget. Run before tagging a release.
set -Eeuo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO_ROOT"

bash scripts/verify_all.sh
bash scripts/verify_package.sh
bash scripts/audit_examples.sh
python3 scripts/bench_plan.py --iterations 300 --budget-ms 50 --json

echo "RELEASE GATE PASS"
