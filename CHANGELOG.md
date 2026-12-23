# Changelog

All notable changes to this project are documented here.

## [0.1.0] - 2026-12-23

Initial release.

### Added

- Typed, JSON-serializable models (`GPUDevice`, `HostCPU`, `Topology`,
  `Workload`, `PlacementReceipt`, `Lease`, `AdmissionDenied`) with strict
  validation and unknown-field rejection.
- Exact NVIDIA compute-capability matrix with fail-closed dtype/feature guards
  (FP8 requires Ada `sm_89`; BF16 requires Ampere `sm_80`; FlashAttention
  requires `sm_80`; unknown capabilities are rejected).
- Read-only hardware probe (`nvidia-smi` CSV query, `/proc/meminfo`, `lscpu`)
  with `shell=False`, strict 5-second timeouts, conservative `no_p2p` P2P
  detection, and a dependency-free safe YAML-subset loader alongside JSON.
- Deterministic physics-aware placement solver: hard eligibility filters,
  transparent weighted scoring (bandwidth, capacity headroom, Tensor Core
  bonus, display-attached penalty, thermal headroom/slope, memory-class
  affinity), P2P penalties for multi-GPU splits, GPU + host-RAM offload
  fallback with a no-AVX-512 advisory, exact per-GPU rejection reasons, and
  plain-English advice.
- Crash-proof priority lease manager: single JSON store guarded by
  `fcntl.flock`, atomic temp + `fsync` + `os.replace` writes, dead-PID and
  TTL reaping, lease renewal heartbeat, audit log, and `doctor` health
  checks with `--fix`. Enforces the Failed-Admission Cooldown Invariant.
- Supervised runner: lease acquisition, `CUDA_VISIBLE_DEVICES` injection in
  receipt order, injectable telemetry polling, thermal trip and reserve
  breach termination (`SIGTERM` → grace → `SIGKILL`), guaranteed lease release
  in `finally`.
- Loopback-only stdlib HTTP API (`GET /health`, `GET /status`, `POST /plan`)
  with explicit opt-in required for non-loopback binds and zero command
  execution paths.
- `silicon-sched` argparse CLI: `probe`, `plan`, `lease`, `run`, `doctor`,
  `serve`; stable exit codes (`0` OK, `2` denied/incompatible, `1` error) and
  no raw tracebacks in normal usage.
- Examples: synthetic `frankenstein_3gpu_no_p2p.json` topology (V100 + P40 +
  RTX 3060) and four demo workloads.
- Staged CI workflow (Python 3.10–3.13, pinned actions), grouped conservative
  Dependabot config, privacy scan script, and `scripts/verify_all.sh`.
