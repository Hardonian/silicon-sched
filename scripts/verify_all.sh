#!/usr/bin/env bash
# Full local quality gate: lint, format check, typecheck, tests, privacy scan.
set -Eeuo pipefail

cd "$(dirname "$0")/.."

if [ -x .venv/bin/python ]; then
  PY=".venv/bin/python"
  RUN=".venv/bin"
else
  PY="python3"
  RUN=""
fi

step() {
  local name="$1"
  shift
  local start end
  start=$(date +%s)
  echo "== ${name} =="
  "$@"
  end=$(date +%s)
  echo "-- ${name}: PASS ($((end - start))s)"
}

step "ruff check" ${RUN}/ruff check .
step "ruff format --check" ${RUN}/ruff format --check .
step "mypy --strict" ${PY} -m mypy --strict src tests
step "pytest" ${PY} -m pytest -v --cov=silicon_sched --cov-report=term-missing --cov-fail-under=85
step "privacy scan" bash scripts/privacy_scan.sh

echo "ALL GATES PASS"
