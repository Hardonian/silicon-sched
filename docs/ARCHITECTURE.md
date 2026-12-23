# Architecture

**silicon-sched** is a capability-aware, thermal-slope-aware, crash-proof GPU
placement scheduler for mixed multi-GPU + big-RAM AI rigs (for example: a Tesla
V100 + Tesla P40 + RTX 3060 sharing one PCIe root complex, plus 256 GB of host
RAM).

It answers one question deterministically:

> Given the GPUs actually present right now (capabilities, free VRAM,
> temperature, thermal slope, P2P topology), the active leases, and a workload
> description, **which GPU(s) should this workload run on — or why must it not
> run anywhere?**

## Pipeline

```
Workload ──► Capability Filter ──► Physics Solver ──► Flock Lease Manager ──► Supervised Runner
              (hard guards)        (weights, no ML)     (atomic JSON store)     (telemetry poll,
                                                                                SIGTERM→SIGKILL)
```

| Module | Responsibility |
| --- | --- |
| `models.py` | Typed, JSON-serializable data models (`GPUDevice`, `HostCPU`, `Topology`, `Workload`, `PlacementReceipt`, `Lease`, `AdmissionDenied`). |
| `capabilities.py` | Exact NVIDIA compute-capability matrix (dtype + feature guards) and a reference hardware table for probe enrichment. |
| `mini_yaml.py` | Dependency-free, safe YAML-subset parser (used only when PyYAML is not available and the input is not JSON). |
| `probe.py` | Read-only hardware probe: `nvidia-smi` CSV query, `/proc/meminfo`, `lscpu`, conservative P2P detection, topology loader. |
| `scheduler.py` | Pure, deterministic placement solver: hard eligibility filters, transparent weighted scoring, single-GPU / multi-GPU split / RAM-offload fallback, per-GPU rejection reasons, plain-English advice. |
| `lease.py` | Crash-proof priority lease manager: single JSON store guarded by `fcntl.flock`, temp-file + `fsync` + `os.replace`, dead-PID and TTL reaping, lifecycle markers. |
| `runner.py` | Supervised process runner: lease acquisition, `CUDA_VISIBLE_DEVICES` injection, injectable telemetry polling, thermal/reserve trip termination, guaranteed release in `finally`. |
| `api.py` | Loopback-only stdlib `http.server` API: `GET /health`, `GET /status`, `POST /plan`. No endpoint executes commands. |
| `cli.py` | `silicon-sched` argparse CLI with stable exit codes. |

## Core invariants

These are the rules that must never be bent. Every one has a dedicated test.

### 1. Failed-Admission Cooldown Invariant (critical)

**A failed admission — for any reason, including VRAM-short, thermal-ceiling,
capability mismatch, or contention — MUST NEVER create, touch, extend, or
truncate any co-tenant cooldown file.**

- `LeaseManager.acquire()` reads and writes **only** the lease store (and its
  audit log, if configured). When placement fails it returns a structured
  `AdmissionDenied` receipt and nothing else.
- Lifecycle markers (the cooldown file, `cooldown.json` next to the store) are
  written **only** by an explicit healthy release/stop hook
  (`LeaseManager.release()`).
- Rationale: cooldown files exist to make *co-tenants* back off after a clean
  lifecycle event. Letting a failed admission touch them turns a transient
  "no room right now" into an escalating cooldown war, and lets a rejected
  caller extend a cooldown it does not own.
- Tested by `tests/test_lease.py::test_failed_admission_never_touches_cooldown`
  (file absent stays absent; pre-existing file keeps identical bytes and mtime).

### 2. Hard capability guards, fail closed

- A workload's `requires_dtypes` and `requires_flash_attn` are checked against
  an explicit compute-capability table before any scoring happens.
- An unsupported dtype is **never** silently accepted (FP8 on Pascal/Volta/
  Ampere is rejected with a reason; BF16 on Pascal/Volta is rejected; Flash
  Attention below `sm_80` is rejected).
- An unknown compute capability is rejected (`unknown compute capability ...
  refusing to assume dtype support`). New architectures require an explicit
  table entry.

### 3. Deterministic, transparent placement

- `plan_placement(topology, workload, active_leases)` is a pure function: same
  inputs produce byte-identical `PlacementReceipt` output, independent of GPU
  ordering in the topology (tie-break is score descending, then UUID ascending).
- Every score is a documented weighted sum with named components
  (`bandwidth`, `capacity`, `tensor`, `display`, `thermal_headroom`,
  `thermal_slope`, `mem_class`, option-level `p2p_penalty`). No ML, no hidden
  state.
- Every GPU that is not selected appears in `rejected_candidates` with exact
  machine-generated reasons.
- Hard filters run first: capability/feature compatibility, usable VRAM
  (`vram_free - active_lease_reserve - reserve_mib`), thermal ceiling
  (`temp_c >= max_temp_c`, or projected
  `temp_c + temp_slope_c_per_min * horizon_min >= temp_limit_c`).
- Mode preference: single GPU whenever any eligible GPU fits; otherwise a
  multi-GPU split (with P2P penalties: `nvlink` 0, `pcie` moderate, `no_p2p`
  strong) or a GPU + RAM offload fallback, whichever scores higher. Offload
  notes include a clear warning when the host lacks AVX-512.

### 4. Single-writer lease store

- One JSON file (default `~/.local/state/silicon-sched/leases.json`) is the
  source of truth. All read-modify-write cycles happen under an exclusive
  `fcntl.flock` on a sibling `.lock` file.
- Writes are atomic: serialise to a temp file in the same directory, `fsync`
  the file, `os.replace()` over the store, best-effort `fsync` of the
  directory.
- A lease is exclusive per GPU: on acquisition the selected GPUs are reserved
  for their full usable VRAM, so a second caller sees zero usable VRAM there
  and cannot double-allocate the same device. Proven by a multi-process and a
  multi-thread concurrency stress test.

### 5. Crash-proof reaping

- Leases record the owning PID, `started_at`, and `ttl_s`.
- Dead PIDs (`os.kill(pid, 0)` → `ProcessLookupError`) and expired TTLs
  (`now > started_at + ttl_s`) are reaped automatically on every mutating
  operation and on explicit `reap`.
- The runner heartbeats (`renew`) long-running leases so a live job never
  expires mid-run.
- `doctor` reports stale/dead leases, corrupt stores, held locks, orphan temp
  files, and can fix them (`--fix` quarantines corrupt stores, reaps stale
  leases, removes orphan temp files). `doctor` never touches the cooldown file.

### 6. Supervised runner guarantees

- `run_supervised()` acquires a lease, sets `CUDA_VISIBLE_DEVICES` to the
  selected GPU UUIDs **in receipt order**, polls telemetry through an
  injectable callback (mockable in tests; telemetry failures never crash the
  runner), and terminates the child on thermal trip or reserve breach using
  `SIGTERM` → grace period → `SIGKILL`.
- The lease is released in a `finally` block — always, including spawn errors
  and interrupted runs.
- `--dry-run` plans without acquiring a lease and without spawning anything.

### 7. Loopback-only HTTP API, zero command execution

- The API binds `127.0.0.1` by default; any non-loopback host is refused unless
  the caller passes an explicit `allow_non_loopback=True` /
  `--allow-non-loopback` flag.
- `POST /plan` accepts a workload JSON document and returns a
  `PlacementReceipt`. Unknown fields (including anything like `command`) are
  rejected with `400`. There is no code path from HTTP input to process spawn.

### 8. Read-only probe

- `probe_live()` runs `nvidia-smi` with an argument list (`shell=False`), a
  strict 5-second timeout, and no side effects. Missing `nvidia-smi` raises a
  clean `ProbeError`, never a traceback.
- P2P detection is conservative: every pair defaults to `no_p2p` unless a
  topology file explicitly declares otherwise. P2P is never assumed.

## Lease lifecycle

```
                 acquire (flock)
   caller ────────────────────────► LeaseManager
            │                            │
            │◄── AdmissionDenied ────────┤  (no cooldown write, ever)
            │◄── Lease ──────────────────┤  (atomic store write)
            ▼
   runner (telemetry loop, heartbeat renew)
            │
            ▼  finally: release(reason=...)
   LeaseManager ──► store write (lease removed)
                └─► cooldown.json lifecycle marker (explicit release only)
```

## Exit codes (CLI)

| Code | Meaning |
| --- | --- |
| `0` | OK (placement accepted, command exited 0, store healthy). |
| `2` | Admission denied or workload incompatible (plan rejected, lease denied, child exit 2). |
| `1` | Error (bad input, missing `nvidia-smi`, corrupt store, doctor found issues, spawn failure). |

## Threat model (short)

- The scheduler is a local, single-host coordination tool. It is not a security
  boundary between mutually hostile users: lease store files are created with
  owner-only permissions where the OS allows, and the API is loopback-only by
  default, but any local user who can write the store can tamper with it.
- The HTTP API accepts no shell strings, no file paths, and no commands.
- The probe executes only `nvidia-smi`, `rocm-smi`, `xpu-smi`, `sysctl`,
`system_profiler`, and `lscpu` by absolute argument list.

## v0.2 extensions

### Multi-vendor capability guard

- `capabilities.py` holds per-vendor baseline tables (`nvidia`, `amd`, `intel`,
  `apple`). `capability_for(arch, vendor)` resolves NVIDIA compute
  capabilities (`"8.6"`, `"sm_86"`, `"10.0"`) and non-NVIDIA architecture tags
  or product names (`cdna3`, `gfx1100`, `RX 7900 XTX`, `battlemage`,
  `Apple M2 Pro`). Unknown vendor/architecture returns `None`, which
  `check_compatibility` turns into a hard rejection.
- Vendor probes in `probe.py` are optional and graceful: each returns `[]`
  when its tool is missing, times out, or fails. `probe_live()` aggregates all
  vendors and raises only when none report a GPU.
- Apple Silicon devices are marked `unified_memory=True`; the solver refuses
  to recommend host-RAM offload for them because VRAM and RAM are the same
  physical pool.

### Command generation (`codegen.py`)

- `generate_command(receipt, workload, topology)` is pure and re-validates
  compatibility for every selected GPU. A rejected receipt, unsupported dtype,
  unsupported FlashAttention, or offload without `allow_cpu_offload` returns a
  refusal (`ok=False`, non-zero CLI exit) — no best-effort command is ever
  emitted.
- Output argv: `llama-server|llama-cli`, model path, loopback host/port (server
  only), `--ctx-size`, `--n-gpu-layers 999`, split mode + headroom-weighted
  tensor split for multi-GPU, MoE/CPU offload flags, KV cache types,
  `--flash-attn` only when required and supported, `--spec-type draft-mtp` only
  for short-prompt profiles, and `--cache-ram` only when host RAM allows after
  KV cache and offload reserves.
- Warnings are explicit: long-prompt MTP/PP regression, no-P2P layer split,
  no-AVX-512 CPU offload, tight-RAM cache-ram omission, unified memory.

### Config & profiles

- `profiles.py` defines validated built-in presets. `config.py` parses TOML
  with `tomllib` into immutable dataclasses with strict key/type validation;
  `apply_config(topology, config)` is a pure transform returning a new
  topology with device reserves raised, thermal limits lowered, and excluded
  devices removed (including their P2P pairs).

### Telemetry & calibration

- `telemetry.py` records opt-in JSONL with hashed `dev-<hash>` aliases and
  device classes; never raw identifiers. `summarize_telemetry` computes
  deterministic nearest-rank p50/p95/max, temperature drift, reserve
  suggestions, and reports `config_edited=false` / `cooldown_touched=false`.
- The runner tracks peak VRAM, peak temperature, and thermal slope from the
  same injected telemetry callback used for trips; telemetry failures never
  fail a run.

### CLI exit-code contract

| Code | Meaning |
| --- | --- |
| `0` | OK |
| `1` | Other error (doctor issues, unexpected runtime error) |
| `2` | Admission rejected / hard-guard refusal |
| `3` | Lease store busy (lock timeout) or supervised run timeout |
| `4` | Config / input error |

Handled errors with `--json` emit `{"ok": false, "exit_code": n, "error": ...}`
on stderr. `LeaseManager.acquire(..., wait_timeout_s=...)` raises
`LeaseBusyError` when the store lock cannot be taken in time (exit 3); failed
admission still never touches the cooldown file.

## v0.3 extensions

### Command generation (`codegen.py`)

- `CommandPlan` gains `engine` (`"llama"` or `"sdcli"`). `engine="sdcli"`
  emits `sd-cli -m <model> --width W --height H --steps N --cfg-scale C -o O`
  for `kind="image"` workloads only; non-image workloads, GPU+RAM offload
  placements, and FP8/BF16 requests on silicon lacking them are refused with
  explicit reasons. Pascal/Volta selections carry an avoid-fp8/bf16 warning.
- FlashAttention: `requires_flash_attn=True` emits `--flash-attn on`;
  `prefer_flash_attn=True` (used by `agent-64k`) emits `--flash-attn on` only
  when every selected GPU has a verified FlashAttention baseline, otherwise
  omits it with a warning. `agent-64k` defaults to q8_0 KV cache.

### Explainability (`explain.py`)

- `build_explanation(topology, workload, active_leases, horizon_min=...)` calls
  `plan_placement` for the receipt and `scheduler.evaluate_device(...)` for
  each GPU so scores/reasons match the solver exactly. Output includes per-GPU
  status/eligibility/score/components/bandwidth tier/thermal projection/
  rejection reasons, P2P penalty, VRAM budget and advice.
- `compute_vram_budget` = weights + KV cache + compute buffer + reserve;
  heuristic (5% compute buffer, 20% KV cache for LLM/MoE, 0 for image) unless
  `workload.compute_buffer_mib` / `kv_cache_vram_mib` are set.

### Simulation (`simulate.py`)

- `run_simulation()` builds synthetic topology fixtures, writes an ephemeral
  lease store in a temporary directory with a deterministic clock and lease id
  factory, and steps: image warmup (healthy release), long agent-64k (heats
  V100), thermal-backoff agent-64k (V100 rejected by ceiling; reroutes to
  P40), image hold (heats P40), contention agent-64k rejection, FP8 hard-guard
  rejection, MoE GPU+RAM offload on the remaining GPU, cleanup releases.
  Every rejected step snapshots cooldown bytes/mtime_ns/inode before/after
  and asserts equality. Output is byte-for-byte deterministic across runs and
  never includes the ephemeral store path.

### HTTP v1 endpoints (`api.py`)

- `GET /healthz`, `/v1/topology`, `/v1/leases`, `/v1/plan`.
- `POST /v1/plan`. Plan responses include receipt fields plus `exit_code`
  (0 admitted, 2 rejected); malformed input → HTTP 400 with `exit_code: 4`;
  store errors → 500 `exit_code: 1`; unknown routes → 404 `exit_code: 4`.
- GET `/v1/plan` accepts exactly one of `?preset=<built-in name>` or
  `?workload=<JSON>`; unknown/repeated parameters are rejected. All endpoints
  are read-only and loopback-only unless `--allow-non-loopback`.

### Packaging & release

- `scripts/verify_package.sh` builds wheel + sdist, writes `SHA256SUMS.txt`,
  installs the wheel to a fresh temp venv, and smoke-tests `--help`,
  `--version`, `demo`.
- `.github/workflows/release.yml` triggers on `v*` tags, verifies tag ==
  `v{__version__}`, builds, checksums, runs the install smoke test, and
  uploads artifacts with pinned actions, `contents: read`, concurrency, and a
  15-minute timeout.

## v0.4 extensions

### Policy kernel (`canonical.py`, `policy.py`)

- `load_policy(path)` parses TOML via `tomllib`; requires `version = 1` and
  explicit `privacy_tier`; rejects unknown keys, bad types, non-positive
  limits, empty/overlapping precision lists, traversal in roots, and non-int
  thresholds (`PolicyError` → CLI exit 4).
- `evaluate_policy(policy, topology, workload, receipt, engine=...,
  model_path=..., endpoint_host=..., argv=..., base_dir=...)` returns
  `PolicyDecision(allowed, violations, policy_hash)`. Violations sorted by
  `(rule, device_alias, message)`. Rules: `privacy_tier`, `allowed_model_roots`,
  `denied_precisions` / `allowed_precisions`, `max_temp_c`,
  `max_projected_temp_c`, `require_flash_attn_for_ctx_over`,
  `allow_host_ram_offload` / `max_host_ram_offload_gib`, `deny_by_default`.
- `check_model_path` rejects URLs, NUL, `..` components, and resolves symlinks
  with `Path.resolve(strict=False)` before the `is_relative_to(root)` prefix
  check. `find_remote_references(argv)` flags host flags (`--host`, `--base-url`,
  ...) and remote URL schemes with non-loopback hosts.
- `policy_hash = sha256(canonical_json(policy.to_document()))` — independent
  of TOML key order.

### Receipts (`receipts.py`)

- `build_receipt(...)` builds the canonical schema `1.0` document, masks
  topology (`dev-<hash>` aliases, `pci_bus_id="masked"`), sanitizes workload
  and argv (home paths → `<home>`, raw GPU UUIDs → aliases), embeds placement
  summary + VRAM budget, and computes `receipt_hash` over canonical JSON
  excluding `receipt_hash` and `signature`.
- `sign_receipt` / `compute_signature`: HMAC-SHA256 over canonical receipt
  excluding `signature`; key from explicit argument or
  `SILICON_SCHED_RECEIPT_KEY`; never serialized.
- `write_receipt_file` (single JSON, 0600, atomic) and `ReceiptLog` (JSONL,
  `fcntl` lock file, full-chain validation before append, atomic replace).
- `verify_receipts` / `verify_receipt_file` return `VerifyResult` with hash,
  chain, and signature errors; empty logs fail with "no receipts found".
- `lease_state_hash(store_path)` = opaque SHA-256 of the store file bytes (or
  empty bytes when missing) used for `lease_pre_hash`/`lease_post_hash`.

### Replay (`replay.py`)

- `replay_receipt(receipt, policy=None, base_dir=None)` verifies the receipt
  hash, reconstructs the masked topology (`Topology.from_dict`) and workload,
  recomputes placement via `plan_placement` (empty active leases), rebuilds
  placement summary, optionally re-evaluates a current policy, regenerates
  llama/sd-cli argv when the recorded argv is recognizable, and emits sorted
  `drift` entries `{field, recorded, current}`. Pure/offline; reports
  `lease_mutations=false`, `cooldown_mutations=false`.

### HTTP & CLI wiring

- `serve` accepts `--policy`; `make_server(..., policy=...)`; `GET /v1/policy`
  returns active policy document/hash or `policy: null` + no-policy hash;
  `POST /v1/verify-receipt` verifies body receipts with env key; `/v1/plan`
  applies policy (policy denial sets `ok=false`, `placement_ok=true`,
  `exit_code=2`).
- `plan`/`emit-cmd`/`run` accept `--policy` and `--receipt-out`; `run`
  evaluates policy before lease acquisition/spawn; receipts record
  `lease_pre_hash`/`lease_post_hash` around supervised runs.
- `demo` adds `policy-remote-endpoint-denied` (local_only denies remote URL +
  non-loopback host) and `receipt-chain-verified` (ephemeral key signed
  2-receipt chain).
