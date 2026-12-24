#!/usr/bin/env python3
"""Measure deterministic placement latency (v1.0 p95 budget: < 50 ms).

Usage: python scripts/bench_plan.py [--iterations 500] [--budget-ms 50]

Uses the bundled synthetic 3-GPU example topology and the `llm-64k` example
workload; no live hardware or state is touched.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from silicon_sched.probe import load_topology, load_workload  # noqa: E402
from silicon_sched.scheduler import plan_placement  # noqa: E402


def _percentile(sorted_values: list[float], fraction: float) -> float:
    if not sorted_values:
        return 0.0
    index = min(len(sorted_values) - 1, max(0, round(fraction * (len(sorted_values) - 1))))
    return sorted_values[index]


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark plan_placement latency")
    parser.add_argument("--iterations", type=int, default=500)
    parser.add_argument("--budget-ms", type=float, default=50.0)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    if args.iterations < 1:
        parser.error("--iterations must be >= 1")
    topology_path = REPO_ROOT / "examples" / "frankenstein_3gpu_no_p2p.json"
    workload_path = REPO_ROOT / "examples" / "workloads" / "llm-64k.json"
    topology = load_topology(topology_path)
    workload = load_workload(workload_path)
    for _ in range(10):  # warm-up
        plan_placement(topology, workload, ())
    samples_ms: list[float] = []
    start = time.perf_counter()
    for _ in range(args.iterations):
        iteration_start = time.perf_counter()
        receipt = plan_placement(topology, workload, ())
        samples_ms.append((time.perf_counter() - iteration_start) * 1000.0)
        if not receipt.ok:
            print("benchmark workload unexpectedly rejected", file=sys.stderr)
            return 1
    total_s = time.perf_counter() - start
    samples_ms.sort()
    report = {
        "iterations": args.iterations,
        "total_s": round(total_s, 4),
        "min_ms": round(samples_ms[0], 4),
        "p50_ms": round(_percentile(samples_ms, 0.50), 4),
        "p95_ms": round(_percentile(samples_ms, 0.95), 4),
        "p99_ms": round(_percentile(samples_ms, 0.99), 4),
        "max_ms": round(samples_ms[-1], 4),
        "budget_ms": args.budget_ms,
        "within_budget": _percentile(samples_ms, 0.95) <= args.budget_ms,
        "cpu_count": os.cpu_count(),
    }
    if args.json:
        print(json.dumps(report, sort_keys=True))
    else:
        print(
            f"plan_placement x{report['iterations']}: p50={report['p50_ms']}ms "
            f"p95={report['p95_ms']}ms p99={report['p99_ms']}ms max={report['max_ms']}ms "
            f"(budget {args.budget_ms}ms: {'OK' if report['within_budget'] else 'FAIL'})"
        )
    return 0 if report["within_budget"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
