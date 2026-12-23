# Changelog

All notable changes to this project are documented here.

## [0.2.0] - 2026-12-23

### Added

- **Multi-vendor capability matrix** (S8): NVIDIA sm_61–sm_100 (Pascal
  through Blackwell), AMD CDNA 2/3 and RDNA 3/4 (matrix cores, BF16, FP8
  baselines, HBM/GDDR tiers), Intel Arc Alchemist/Battlemage (XMX, BF16/FP16,
  SYCL/oneAPI notes), Apple Silicon M1–M4 (unified memory caveat, Metal
  notes). `GPUDevice.vendor` + architecture resolution by tag or product name;
  unknown vendors/architectures fail closed.
- **Graceful multi-vendor probes**: optional `rocm-smi --json`, `xpu-smi
  discovery -j`, and Apple `sysctl` / `system_profiler` alongside
  `nvidia-smi`. Each probe returns `[]` when its tool is missing, times out,
  or fails; `probe_live()` aggregates vendors and only errors when none are
  found. `probe` masks device ids to `dev-<hash>` aliases by default
  (`--show-uuids` reveals raw ids).
- **llama.cpp command generator** (`codegen.py`, `emit-cmd`, `plan
  --emit-cmd`): exact argv + shell line, `--ctx-size`, `--n-gpu-layers`,
  `--split-mode layer|row`, thermal/headroom-weighted `--tensor-split`,
  `--cache-type-k/v`, `--flash-attn` guard, `--cache-ram` when host RAM allows,
  `--cpu-moe` / `--n-cpu-moe` for oversized MoE, MTP (`--spec-type
  draft-mtp`) only for short-prompt profiles with an explicit PP-regression
  warning for long-prompt agent profiles, no-AVX-512 throughput warning, and
  hard refusal (exit 2) for unsupported precision or unpermitted offload.
- **Workload profiles & strict TOML config** (S10): built-in presets
  `agent-64k`, `coding-fast-mtp`, `image-gguf-safe`, `moe-ram-offload`;
  `tomllib` config loader with strict schema validation for default preset /
  store / horizon / telemetry, per-device reserves, thermal ceiling overrides,
  and exclusions.
- **Stable JSON exit-code contract**: `0` ok, `2` admission rejected / hard
  guard, `3` lease busy (lock wait timeout) or run timeout, `4` config/input
  error, `1` other error; `--json` emits structured error objects on stderr.
- **Opt-in run telemetry & calibration** (S11): JSONL recorder using hashed
  `dev-<hash>` aliases and device classes only (never raw UUIDs, PCI ids,
  hostnames, prompts, or secrets), plus read-only `calibrate`/`stats`
  summarizing p50/p95 temps, peak VRAM, thermal slope, observed PP/TG tok/s,
  temperature drift, and suggested reserve/thermal adjustments.
- **Ops templates & demo** (S12): `silicon-sched demo` on embedded synthetic
  fixtures; `contrib/systemd/` reaper oneshot + timer (`Persistent=true`,
  ordering note); `contrib/health-check.sh` using the exit-code contract.
- Extended `Workload` fields (`ctx_size`, `model_path`, `prompt_profile`,
  `cache_type_k/v`, `n_cpu_moe`), unified-memory offload refusal, and
  synthetic (non-PCI-BDF) fixture identifiers.

### Changed

- Requires Python 3.11+ (was 3.10+); CI matrix now 3.11–3.13 with
  `mypy --strict`, coverage floor 85%, ruff check/format, privacy scan.
- CLI defaults to masked device identifiers in `probe` output; config
  defaults resolve `--store` / workload preset.
- Privacy scan now also flags PCI BDFs, absolute home paths, cloud API key
  prefixes, and the local hostname.

### Preserved

- Failed-Admission Cooldown Invariant, flock exclusivity, dead-PID/TTL lease
  reaping, runner SIGTERM→SIGKILL cleanup, loopback-only API, and all 0.1.x
  tests remain green.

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
