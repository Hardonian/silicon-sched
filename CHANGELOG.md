# Changelog

All notable changes to this project are documented here.

## [1.0.0] - 2026-12-23

### Added

- **`lease migrate [--json]`**: backs up legacy stores (`0600`,
  `<store>.v<from>.bak`; bare lists = v0) and atomically upgrades to store v2;
  idempotent, refuses conflicting backups/corrupt stores.
- **API Ed25519 verification**: `POST /v1/verify-receipt` accepts
  `{"receipts": [...], "public_key": "<hex>"}`; wrapper unknown fields/non-string
  keys return 400; HMAC bearer-token path unchanged.
- **Release provenance**: tag release workflow attests `dist/*` with
  `actions/attest-build-provenance` (pinned) in addition to SHA256SUMS.
- **Release gate/audits**: `scripts/verify_release.sh`,
  `scripts/audit_examples.sh`, `scripts/bench_plan.py` (p95 budget < 50 ms).
- **Docs**: `docs/MIGRATION.md` (compatibility contract, store migration,
  rollback, upgrade checklist), `docs/SUPPORT_MATRIX.md` (tested vs modeled
  platforms/GPUs/engines/containment).
- **Tests**: randomized placement/admission invariants, p95 latency check,
  lease migration/backups/conflicts, SIGKILL/SIGSTOP/wall-clock chaos,
  API Ed25519/token-gate, packaging/attestation checks.

### Changed

- Metrics snapshots are strictly count-only (queue `head` id removed; use
  `queue status`).
- `run --json` adds `process_tree_alive`; `GET /v1/leases` and `/status` drop
  `store`/`cooldown_file` paths (red-team live-probe finding).
- `scripts/audit_examples.sh` corrected stale `llm-64k` preset references to
  the bundled workload file.

## [0.9.0] - 2026-12-23

### Added

- **Ed25519 receipts (`ed25519.py`, `receipts.py`)**: pure-stdlib RFC 8032
  sign/verify, `keygen --out PATH` (0600 seed, public key printed),
  `SILICON_SCHED_RECEIPT_ED25519_KEY_FILE` signing in `ReceiptLog`, pinned
  `verify-receipt --public-key HEX` / `SILICON_SCHED_RECEIPT_PUBLIC_KEY`,
  ed25519 key env vars always stripped from child env.
- **Transparency anchors (`anchors.py`)**: `anchor create|verify|list` for
  signed `{seq, receipt_count, tail_hash}` records; prefix tail, truncation,
  rewrite and signature checks.
- **Metrics (`metrics.py`, API `/metrics`)**: count-only redacted snapshot,
  Prometheus text, OTLP/JSON builder, loopback-by-default `export-metrics`,
  `metrics --format prometheus|json|otlp`, `/metrics` endpoint.
- **Read-only stdio MCP server (`mcp.py`, `silicon-sched mcp`)**: JSON-RPC 2.0
  initialize/ping/tools list+call; tools `plan`, `emit_cmd`, `lease_status`,
  `queue_status`, `doctor`, `verify_receipt`, `metrics`.
- **Distribution**: `contrib/systemd/silicon-sched-serve.service` + README;
  `.github/workflows/publish.yml` manual trusted publishing + artifact
  attestations; `docs/PUBLISHING.md`.

### Changed

- Receipt signature object accepts `alg: "ed25519"` with embedded
  `public_key`; verification only authenticates with a pinned key.
- `tests/test_packaging.py` covers new modules and verifies pinned actions in
  `publish.yml`.

## [0.8.0] - 2026-12-23

### Added

- **Durable admission queue (`queue.py`)**: SQLite WAL, `0600`,
  priority-rank + FIFO ordering, head-only attempts with bounded exponential
  backoff, monotonic timeout expiry, owner identity/boot abandonment, cancel/
  complete, `queue status`/`queue cancel` CLI, and `run --queue
  [--queue-timeout S] [--queue-db PATH]`.
- **Lease-scoped ports (`ports.py`)**: `run --auto-port [--port-range
  START-END] [--port-store PATH]` with `{port}` substitution in argv and
  `--ready-url`, stale-owner reclamation, release-after-tree-cleanup, receipt
  `port` field.
- **Loopback HTTP readiness (`adapters.py`)**: `run --ready-url URL
  [--ready-timeout S]` → `stop_reason=readiness_failed` when not 2xx in time.
- **Policy v2 (`policy.py`)**: `allowed_model_sha256`,
  `allowed_binary_sha256`, `vllm` engine, fail-closed hashing.
- **Single-GPU vLLM adapter** (`emit-cmd --engine vllm`, `plan --emit-cmd
  --engine vllm`).
- **ComfyUI adapter (`comfyui.py`)**: `comfyui submit WORKFLOW.json` posts
  `/prompt` and polls `/history/<id>` (loopback only).

### Changed

- `run` accepts queue/port/readiness options; `run --json` includes `port` and
  `queue_entry_id`; exit mapping adds queue/readiness reasons.
- Receipts gain optional hashed `port`; `RUN` engine detection recognizes
  `vllm`; CLI catches queue/port/ComfyUI errors as input errors (exit 4).

## [0.7.0] - 2026-12-23

### Added

- **GGUF parser & model physics (`gguf.py`)**: GGUF v2/v3 header/metadata/
  tensor-info parsing (no tensor data reads, bounded counts/strings, fail
  closed), weights from ggml tensor types, KV cache from architecture, compute
  buffer and context-overhead allowance; `budget_model()` and
  `workload_from_gguf()`.
- **`plan --from-gguf` / `explain --from-gguf`** with `--ctx`,
  `--cache-type-k/v`, `--workload-id`, `--compute-buffer-mib`,
  `--context-overhead-mib`, `--allow-cpu-offload`, `--calibration`,
  `--no-calibration`; model/budget output in text and JSON.
- **Calibration state (`calibration.py`)**: `calibrate --telemetry PATH
  --commit [--calibration PATH]` merges observed per-workload peak VRAM into a
  0600 atomic state file; `plan --from-gguf` applies
  `max(derived, observed_peak × 1.10)` when a workload entry matches.
- **Engine capability probing (`engine_probe.py`)**: `emit-cmd --probe-engine`
  (`--version`/`--help` under a hard timeout, SHA-256 keyed cache, flag
  filtering, required-flag refusal) and `doctor --engines` (binary/version/
  SHA-256/cache report).

### Changed

- `codegen.generate_command(..., supported_flags=...)` filters unadvertised
  flags and refuses when required flags are missing.
- CLI catches `EngineProbeError` with the standard input-error contract (exit
  4) instead of a traceback.

## [0.6.0] - 2026-12-23

### Added

- **cgroup v2 containment (`containment.py`)**: `run --containment
  auto|systemd|cgroupfs|none`, `--memory-max-mib`, `--pids-max`,
  `--cpuset-cpus`. systemd backend = transient `--user` service unit
  (`--collect --wait --pipe`) with an env trampoline (0600 env file, cleared
  manager env, `execvpe`); cgroupfs backend = delegated child cgroup with
  `cgroup.kill`; `none` explicit/warned; explicit backends fail closed.
- **Fencing**: leases store their containment scope (`attach_containment`);
  stale leases with live scopes are retained as fences (`fence_holder_alive`),
  `reap()` keeps them, `doctor --fix` kills the scope then reaps.
- **pidfd signaling** for the direct child; PGID + scope liveness verified
  before lease release.
- **Receipt binding**: hashed optional `containment`, `binary` (`name`,
  `sha256`, `resolved`) and `wait_status` fields; `/v1/leases` strips the
  containment root.
- **`doctor --containment`** reports effective backend + reasons (text/JSON).

### Changed

- `run_supervised` accepts containment options; pre-spawn executable check
  returns `spawn_error` before opening a scope.
- Containment details surface in `run --json` payload.

## [0.5.1] - 2026-12-23

### Fixed

- `run --topology FILE` no longer probes live GPU telemetry by default.
  Previously the CLI always wired the live probe, so on a host without GPUs
  (CI) or with a failing probe the runner failed closed with `telemetry_lost`
  (exit 143) before `--max-seconds` timeout handling. File-topology runs now
  use lease + process-group supervision only and print a warning; pass
  `--live-telemetry` to probe the live host with fail-closed behaviour.
  Regression test covers both branches.

## [0.5.0] - 2026-12-23

### Security / correctness remediation (all v0.4.0 P0 findings)

- **Runner**: strict child-env allowlist (+ `--env-pass`, signing key never
  passed); new session + `PR_SET_PDEATHSIG`; process-group termination with
  PGID-survival verification before lease release; `lease_lost` on failed
  renewal; vendor visibility env (`CUDA`/`HIP`+`ROCR`/`ZE`) with mixed-vendor
  refusal; policy re-check immediately before spawn; `--topology FILE` runs
  skip live telemetry unless `--live-telemetry` is passed.
- **Policy**: every model/file path in argv validated against
  `allowed_model_roots`; `local_only` covers `--hf-repo`/`-hf`/`--hf-file`/
  `--model-url`/`--lora-url`/`host:port` and remote env vars;
  `deny_by_default` refuses empty dtypes; `allowed_engines` / `allowed_flags`;
  `allow_missing_dtypes`.
- **Leases**: `O_CLOEXEC` lockfile + inode verification, shared reader locks,
  `0600`-from-creation temp files, unreliable-FS refusal, `boot_id` + PID
  start-time identity, monotonic TTL, per-device `fencing_epoch`, CLI
  `lease acquire --pid|--hold`, bounded cooldowns actually read by admission.
- **Probe/runner physics**: `ProbeOutcome` errors vs no-GPU, hard-timeout
  watcher thread, fail-closed `telemetry_lost`, optional slope (`null` from
  single-shot probe), rolling slope trip, Apple 75% unified estimate
  (`memory_model=unified_estimated`), unknown-GPU warnings, reserve-breach
  budget + hysteresis.
- **Receipts**: renamed signed audit log; schema `1.1` with `seq`, `key_id`,
  `fencing_epoch`; `authenticated` field; `--require-signature`,
  `--expected-count`, `--expected-tail-hash`; true `O_APPEND` logs; expanded
  argv scrubbing; leases store `command_hash` + sanitized `command_preview`.
- **HTTP API**: socket timeout, 64 KiB body cap, JSON content-type, 429
  semaphore, `Host`/`Origin` validation, masked identifiers/commands,
  re-probing topology cache, bearer-token-gated HMAC verification, JSON
  request logs.
- **Codegen**: device-visibility env prefix in `shell_line`/`environment`,
  mixed-vendor refusal, port collision warning.
- **Honesty**: removed "proof-carrying", "crash-proof", "priority scheduler"
  and unconditional "thermal-slope-aware" claims; rewrote README, SECURITY,
  ARCHITECTURE, COMPARISON; added 25 adversarial regression tests.

## [0.4.0] - 2026-12-23

### Added

- **Policy kernel** (`policy.py`, `canonical.py`): declarative TOML loader via
  `tomllib` with strict schema/type validation; rules for `privacy_tier`
  (`local_only` refuses non-loopback endpoints/remote model URLs/remote argv
  references), `max_temp_c`, `max_projected_temp_c`, `allowed_precisions`,
  `denied_precisions`, `allowed_model_roots` (normalized prefix check blocking
  `..` traversal and escaping symlinks), `allow_host_ram_offload` + GiB cap,
  `require_flash_attn_for_ctx_over`, and `deny_by_default`. Deterministic
  `PolicyDecision` with sorted `RuleViolation` entries and `policy_hash`;
  denial maps to exit code `2`; invalid policy is exit `4`.
- **Proof-carrying receipts** (`receipts.py`): canonical schema `1.0` with
  `receipt_id`, `timestamp_utc`, `prev_receipt_hash`, `policy_hash` +
  `policy_decision`, masked `topology_hash` + replayable `topology_masked`,
  sanitized workload, `workload_preset`, `engine`, sanitized `emitted_argv`,
  `placement_summary` (aliases, score breakdown, VRAM budget, warnings),
  `lease_pre_hash`/`lease_post_hash`, `exit_code`, `duration_s`,
  `receipt_hash` (SHA-256 over canonical sorted-key JSON excluding
  `receipt_hash`/`signature`), optional HMAC-SHA256 `signature` from
  `SILICON_SCHED_RECEIPT_KEY`. Append-only JSONL `ReceiptLog` with `fcntl`
  lock, full-chain validation before append, atomic temp+fsync+replace writes,
  and `0600` creation mode; single-file writer too.
- **Offline verification & replay**: `verify-receipt <path>` (single JSON or
  JSONL) verifies hash, chain continuity and optional HMAC (exit 0/2);
  `replay <receipt.json> [--policy]` re-evaluates masked topology/workload
  against current scheduler/policy and prints deterministic drift diff with
  zero lease/cooldown mutation.
- **CLI/API wiring**: `--policy` and `--receipt-out` (`.json` single /
  `.jsonl` chain; auto-signs when the env key is set) on `plan`, `emit-cmd`,
  `run`; policy evaluated before lease admission/spawn; `serve --policy` with
  read-only `GET /v1/policy` and `POST /v1/verify-receipt`; `/v1/plan` applies
  policy and returns exit-equivalent status; `demo` adds a policy-blocked
  remote-endpoint step and a signed two-receipt chain check.
- Example policy `contrib/policies/local-strict.toml`.

### Changed

- `plan --json` with a policy reports overall `ok` plus `placement_ok`, and
  `--receipt-out` writes denied receipts with `policy_decision` and exit code.
- `emit-cmd --json` adds `command_ok`, policy decision/hash, and sets `ok`
  to the combined result.
- Version 0.4.0; README/CHANGELOG/SECURITY/ARCHITECTURE/CONTRIBUTING updated.

### Preserved

- Failed-Admission Cooldown Invariant (policy denial leaves cooldown and
  lease store untouched), flock exclusivity, dead-PID/TTL reap,
  SIGTERM→SIGKILL runner cleanup, loopback-only `serve` default, telemetry
  read-only summary, and all prior tests.

## [0.3.0] - 2026-12-23

### Added

- **`explain` command** (`explain.py`): per-device score components (bandwidth
  score + tier, capacity, tensor/HBM, display, thermal headroom/slope), P2P
  penalty on splits, predicted VRAM budget (weights + KV cache + compute
  buffer + reserve; heuristic or explicit workload overrides), exact rejection
  reasons per device, and advice. Human text and `--json`.
- **`simulate` command** (`simulate.py`): deterministic synthetic multi-job
  queue run through a real `LeaseManager` on an ephemeral store with a
  deterministic clock and lease ids. Proves thermal backoff rerouting, lease
  contention rejection, FP8 hard guard, MoE GPU+RAM offload with no-AVX-512
  advisory, and cooldown preservation through every rejected admission;
  transcripts record the thermal trajectory; `--json`.
- **`sd-cli` command engine**: `emit-cmd` / `plan --emit-cmd` accept
  `--engine {llama,sdcli}`. Image workloads emit
  `sd-cli -m <model> --width --height --steps --cfg-scale -o`; FP8/BF16
  requests are refused on Pascal/Volta with explicit `avoid` reasons and
  Pascal/Volta selections warn. `CommandPlan` gains an `engine` field.
- **Loopback `/v1/*` HTTP API**: `GET /healthz`, `GET /v1/topology`,
  `GET /v1/leases`, `GET`/`POST /v1/plan` (GET accepts `?preset=` or
  `?workload=<json>`; POST takes workload JSON) returning the placement
  receipt plus an exit-equivalent `exit_code` (0 ok, 2 rejected, 4 bad input,
  1 store error) with strict query/body validation and 400 responses. Legacy
  `/health`, `/status`, `/plan` remain compatible. Default `serve` port is now
  `11490`.
- **Release packaging**: `scripts/verify_package.sh` (wheel + sdist,
  SHA256SUMS, fresh-venv install smoke of `--help`/`--version`/`demo`),
  `.github/workflows/release.yml` (on `v*` tags: tag/version check, build,
  checksums, smoke install, pinned artifact upload; `contents: read`,
  concurrency, timeout, no PyPI publish), `docs/RELEASE_NOTES_v0.3.0.md`,
  packaging tests.
- **Multi-GPU fixture**: `examples/multi_gpu_hetero_no_p2p.json` (Ada 24G +
  P40 24G + RTX 3060 12G, no P2P, uneven VRAM/temps) and
  `examples/workloads/multi-gpu-split.json` (48 GiB → 3-way layer split with
  thermal/headroom-weighted tensor split).
- Optional workload fields `prefer_flash_attn`, `kv_cache_vram_mib`,
  `compute_buffer_mib`, `image_width/height/steps/cfg_scale/output`.

### Changed

- `agent-64k` preset now defaults to `q8_0` KV cache and sets
  `prefer_flash_attn=True`: `--flash-attn on` is emitted only when every
  selected GPU has a verified FlashAttention baseline, otherwise omitted with
  a warning; `requires_flash_attn` now emits `--flash-attn on` (explicit
  value).
- `image-gguf-safe` carries explicit `sd-cli` defaults (1024×1024, 25 steps,
  cfg 6.5, `output.png`).
- `probe` masking also replaces PCI addresses with `masked` in default
  output (previously only device ids were masked).
- README/CHANGELOG/CONTRIBUTING/SECURITY/ARCHITECTURE/COMPARISON updated for
  v0.3.0.

### Preserved

- Failed-Admission Cooldown Invariant, flock exclusivity, dead-PID/TTL lease
  reaping, runner SIGTERM→SIGKILL cleanup, loopback-only API guard,
  telemetry read-only summary, and all 0.1.x/0.2.x tests.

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
