# Architecture

**silicon-sched** is a capability-aware GPU placement planner and lease-managed
supervised launcher for a single host with a mixed multi-GPU + big-RAM rig
(for example: a Tesla V100 + Tesla P40 + RTX 3060 sharing one PCIe root
complex, plus 256 GB of host RAM). It is userspace coordination for a
cooperative local user, not a sandbox, queue daemon, or multi-host scheduler.

It answers one question deterministically:

> Given the GPUs present right now (capabilities, free VRAM, temperature,
> optional thermal slope, P2P topology), the active leases/cooldowns, and a
> workload description, **which GPU(s) should this workload run on — or why
> must it not run anywhere?**

## Pipeline

```
Workload ──► Capability Filter ──► Placement Solver ──► Lease Manager ──► Supervised Runner
              (hard guards)        (weights, no ML)     (flock + atomic     (allowlisted env, new session,
                                                          JSON, identity,     killpg, fail-closed telemetry,
                                                          monotonic TTL)      slope trip, lease loss)
                                          │
                                          ├──► emit-cmd ──► llama-server / llama-cli / sd-cli
                                          ├──► explain  ──► per-device scores + VRAM budget
                                          └──► serve    ──► hardened loopback /v1/* API
```

| Module | Responsibility |
| --- | --- |
| `models.py` | Typed JSON models (`GPUDevice` with optional slope and `memory_model`, `HostCPU`, `Topology`, `Workload`, `PlacementReceipt`, `Lease` with identity/fencing/monotonic expiry, `AdmissionDenied`). |
| `capabilities.py` | NVIDIA compute-capability matrix (dtype/feature guards), conservative AMD/Intel/Apple baseline tables, reference-spec table with `known` flag, vendor visibility env helper (`build_visibility_env`). |
| `mini_yaml.py` | Dependency-free YAML-subset parser for `.yml` topologies/workloads. |
| `probe.py` | Read-only probes under a hard join deadline (`ProbeOutcome` separates "no GPU" from "probe failed" and carries warnings); conservative P2P (`no_p2p` unless declared); Apple unified memory estimated at 75% (`memory_model=unified_estimated`). |
| `scheduler.py` | Pure deterministic placement: hard filters (capability, cooldown, VRAM, instant/projected ceiling), weighted scoring, single / multi-GPU split / RAM-offload fallback, exact per-GPU reasons. |
| `lease.py` | File-backed lease store: `flock` with inode verification, shared reader locks, atomic `0600` writes, boot-id + PID start-time identity, monotonic TTL, fencing epochs, bounded cooldown markers that admission actually reads. |
| `runner.py` | Supervised process runner: lease, allowlisted env, device-visibility vars, new session + PDEATHSIG, cgroup containment scope, pidfd/process-group kill with PGID + scope verification, fail-closed telemetry, slope trip, lease-loss handling. |
| `containment.py` | cgroup v2 containment: capability detection (`systemd --user` / delegated `cgroupfs` / `none`), transient service-unit argv with env trampoline, cgroupfs scope lifecycle (`cgroup.kill`), scope refs, stale-scope liveness and termination. |
| `gguf.py` | GGUF v2/v3 header/metadata/tensor-info parser (no tensor data, bounded reads, fail closed), ggml type bits-per-weight, model-aware VRAM budget (weights + KV + compute + context overhead), `Workload` derivation. |
| `calibration.py` | Local observed-peak calibration state (versioned 0600 atomic JSON): merge peaks per workload, apply `max(derived, observed × 1.10)` to GGUF plans. |
| `engine_probe.py` | Engine binary probing (`--version`/`--help`, hard timeout), advertised-flag parsing, SHA-256 keyed capability cache, doctor report. |
| `queue.py` | Durable SQLite WAL admission queue: priority-rank + FIFO ordering, head-only attempts, bounded exponential backoff, owner identity/boot/monotonic expiry pruning, cancel/complete, status. |
| `ports.py` | Lease-scoped loopback TCP port reservations: flock-protected 0600 JSON store, stale-owner reclamation, bind probe, status/release. |
| `adapters.py` | Loopback HTTP readiness probe (`wait_for_ready`, `is_http_ready`) and llama health URL helper. |
| `comfyui.py` | Loopback ComfyUI client: `POST /prompt`, `GET /history/<id>`, completion/error polling; no auth/upload/websocket. |
| `ed25519.py` | Pure-stdlib RFC 8032 Ed25519: key derivation, sign, strict verify, 0600 seed file helpers; pinned to RFC test vectors. |
| `anchors.py` | Append-only transparency anchors for receipt logs: signed `{seq, receipt_count, tail_hash}` records, prefix-tail/truncation/signature verification, off-host copy guidance. |
| `metrics.py` | Count-only redacted snapshot collection, Prometheus text renderer, OTLP/JSON builder and loopback-by-default OTLP HTTP exporter. |
| `mcp.py` | Read-only stdio MCP server: JSON-RPC 2.0 framing, initialize/ping/tools list+call, seven read-only tools (plan/emit_cmd/lease_status/queue_status/doctor/verify_receipt/metrics). |
| `receipts.py` | Tamper-evident signed audit log: schema 1.1, hash chain, `seq`, `key_id`, `fencing_epoch`, HMAC-SHA256 or Ed25519, `O_APPEND` log, verification with `authenticated`, truncation anchors. |
| `policy.py` | Deterministic TOML policy gate (pre-exec lint): `local_only` (argv + repo flags + env), `allowed_model_roots` for every model path in argv, precision/thermal/offload rules, `deny_by_default` + `allowed_engines` + `allowed_flags`. |
| `api.py` | Hardened loopback-only `http.server`: timeouts, body limit, content-type, concurrency semaphore, `Host`/`Origin` validation, masking, re-probing topology cache, JSON request logs. |
| `cli.py` | argparse CLI with stable exit codes and policy re-check immediately before spawn. |

## Core invariants

### 1. Failed-Admission Cooldown Invariant

**A failed admission — VRAM-short, thermal-ceiling, capability, cooldown,
contention, lock timeout — never creates, touches, extends, or truncates the
cooldown file.**

- `acquire()` *reads* cooldown markers (read-only) and passes active cooled-down
  UUIDs to `plan_placement`; when placement fails it returns `AdmissionDenied`
  and writes nothing except the optional audit log.
- Cooldown markers are written only by an explicit `release()`. Unhealthy
  releases with reasons in `{thermal_trip, reserve_breach, telemetry_lost,
  lease_lost, process_tree_survived}` set `cooldown_until = now + 120 s` for the
  released devices; healthy releases store `cooldown_until: null`.
- Retention is bounded to the last 200 markers. `acquire` rejects devices whose
  `cooldown_until` is in the future with an explicit reason.
- Tested by `tests/test_lease.py::test_failed_admission_never_touches_cooldown`
  and `tests/test_redteam_regressions.py::test_cooldown_blocks_admission_and_failed_admission_is_side_effect_free`.

### 2. Hard capability guards, fail closed

- `requires_dtypes` and `requires_flash_attn` are checked before scoring.
  FP8 requires Ada `sm_89`+ (or AMD CDNA3/RDNA4 baseline); BF16 requires Ampere
  `sm_80`+ (or AMD/Intel/Apple baselines); FlashAttention below `sm_80` is
  refused; unknown compute capability/architecture is rejected, never assumed.
- Unknown NVIDIA *names* (reference table miss) are warned via
  `capability_warnings_for_gpus` / `ProbeOutcome.warnings` and scored with
  conservative defaults; AMD/Intel/Apple tables are unverified baselines.

### 3. Deterministic, transparent placement

- `plan_placement(topology, workload, active_leases, *, horizon_min=...,
  cooldown_uuids=...)` is pure; identical inputs produce identical receipts
  regardless of GPU order (tie-break: score desc, UUID asc).
- Hard filters: compatibility, cooldown, usable VRAM
  (`vram_free - active_lease_reserve - reserve_mib`), `temp_c >= max_temp_c`,
  projected `temp_c + slope × horizon >= temp_limit_c` (unknown slope counts as
  0 only for projection and is never claimed as measured).
- Mode preference: single GPU if any fits; otherwise multi-GPU split (P2P
  penalties `nvlink` 0 / `pcie` 15 / `no_p2p` 40) or GPU+RAM offload, whichever
  scores higher. Priority is recorded for audit only; there is no queue,
  wait list, or preemption.

### 4. Lease store correctness

- One JSON file (default `~/.local/state/silicon-sched/leases.json`), version 2
  (`leases`, `fencing_epochs`), guarded by `fcntl.flock` on a sibling `.lock`
  file opened `O_CLOEXEC`. After locking, the inode of the open fd is compared
  with the path; a vanished or replaced lock file is retried, never silently
  accepted.
- Writes: `0600` temp file created with `O_CREAT|O_EXCL`, `fsync`,
  `os.replace`, directory `fsync`. Readers (`status`, `active_leases`,
  `active_cooldown_uuids`, `cooldown_until`) take a shared lock.
- Unreliable filesystems (NFS/FUSE class, detected from
  `/proc/self/mountinfo` longest-prefix match) are refused unless
  `allow_unreliable_fs=True`.
- A lease is exclusive per GPU: acquisition reserves the full usable VRAM and
  increments that device's `fencing_epoch`; the lease carries the max epoch
  across its devices and receipts record it.
- Identity: `pid`, `boot_id`, and `/proc/<pid>/stat` start time; TTL stores
  `expires_at_mono` (monotonic, same-boot) plus wall `started_at`/`ttl_s` for
  display. Stale reasons: `dead_pid`, `pid_reused`, `boot_mismatch`,
  `ttl_expired` (legacy leases without identity fall back to wall-clock TTL).
- CLI `lease acquire` requires `--pid <owner>` or `--hold` (blocks, then
  releases on SIGINT/SIGTERM); a short-lived CLI process is never recorded
  silently as the owner.

### 5. Supervised runner

- Child environment: allowlist (`PATH`, `HOME`, `TMPDIR`, `LANG`, `LC_ALL`,
  `TERM`, `USER`, `LOGNAME`) + explicit `--env-pass` + device-visibility vars.
  `SILICON_SCHED_RECEIPT_KEY` is never passed, even via `--env-pass`.
- `start_new_session=True`, `PR_SET_PDEATHSIG` on Linux; termination signals
  the process group (`SIGTERM` → grace → `SIGKILL`) and verifies the PGID has
  no survivors before releasing the lease. A surviving group keeps the lease
  and yields `process_tree_survived` (`released=False`).
- Failure handling: `telemetry_lost` after 3 consecutive telemetry failures;
  when the CLI is given `--topology FILE`, live telemetry is disabled by default
  (lease + process-group supervision only) unless `--live-telemetry` is passed,
  so a file topology never silently binds supervision to unrelated live GPUs;
  `lease_lost` when `renew()` returns False; `thermal_trip` at the instant
  ceiling; `thermal_slope` when a rolling 60 s least-squares slope projects to
  the ceiling within 2 minutes; `reserve_breach` when whole-GPU used memory
  exceeds `allocated + reserve + 1 GiB` hysteresis; `timeout` via monotonic
  `max_seconds`; `policy_denied` / `mixed_vendor_refused` before spawn.
- `--dry-run` plans without acquiring a lease or spawning.

### 5b. Containment and fencing (v0.6)

- **Backends:** `auto` prefers `systemd --user` transient service units
  (`systemd-run --unit=... --collect --wait --pipe --quiet` with
  `MemoryMax`/`TasksMax`/`AllowedCPUs`), falls back to a delegated writable
  cgroup v2 subtree (`cgroupfs`), then `none` with a warning. Explicit
  `systemd`/`cgroupfs` fail closed (`containment_failed`, exit 1) instead of
  silently downgrading.
- **systemd service env:** the unit runs `sys.executable -I -c <trampoline>
  <env-file> <cmd...>`. The trampoline reads the `0600` JSON env file, deletes
  it, clears the service manager's environment and `execvpe`s the command, so
  the child env is exactly the allowlist (and secret values never appear in
  argv). The systemd-run client gets only `XDG_RUNTIME_DIR` /
  `DBUS_SESSION_BUS_ADDRESS` from the host env.
- **cgroupfs scope:** creates `silicon-sched-<hex>` under the detected
  delegated root, enables `memory`/`pids`/`cpuset` controllers when allowed
  (warns when not), writes the requested limits, moves the child in right
  after spawn (small race, documented), and terminates with `cgroup.kill` plus
  signal fallback.
- **Termination:** `_terminate` signals the scope (SIGTERM), then the process
  group and pidfd, waits the grace period, then kills the scope (`cgroup.kill`
  or `systemctl kill`/`stop`) and the process group; it returns clean only when
  the child is reaped, the PGID has no live processes and the scope has no
  live processes (zombies excluded).
- **Fencing:** after spawn, the runner records `{"backend", "target", "root"?}`
  on the lease via `LeaseManager.attach_containment`. On stale-lease handling,
  a lease whose containment ref still has live processes is retained as a
  fence: `acquire` refuses with `fence_holder_alive:<uuid>` (advice: run
  `doctor --fix`), `reap()` keeps it, `doctor` reports it, and
  `doctor --fix` calls `kill_ref()` (cgroup.kill / systemctl stop) before
  reaping. Stale leases without a live scope are reaped as before.
- **Receipts:** optional `containment` (backend/target/enforced/attached/limits/
  warnings), `binary` (`name`, `sha256`, `resolved`; home paths never stored)
  and `wait_status` (`returncode`, `kind`, `signal`) fields are hashed into the
  receipt. The HTTP `/v1/leases` view strips the containment `root` path.
- **Doctor:** `doctor --containment` reports `effective` backend plus
  availability/reason for `systemd --user` and `cgroupfs`.
- **Non-goals unchanged:** no seccomp, namespaces, filesystem/network
  confinement, rlimits, device cgroup or NUMA pinning.

### 6. Device visibility and multi-vendor

- `build_visibility_env` maps selected GPUs (in receipt order) to
  `CUDA_VISIBLE_DEVICES`, `HIP_VISIBLE_DEVICES`+`ROCR_VISIBLE_DEVICES`, or
  `ZE_AFFINITY_MASK`. Mixed-vendor placements raise unless
  `allow_mixed_vendor=True`; Apple has no env mask and returns a warning.
- `emit-cmd` includes the env prefix in `shell_line` and exposes
  `environment` in JSON.

### 7. Probe reliability

- `probe_live_outcome()` skips tools that are not installed, reports errors
  for tools that are present but fail/time out, and returns `topology=None`
  with errors when nothing is detected. `probe_live()` keeps the legacy
  raise-only-when-nothing-detected contract.
- `_run_with_hard_timeout` runs each tool in a daemon thread and joins with a
  hard deadline (timeout + 0.5 s), so a D-state child cannot wedge the caller.
- Single-shot probes leave `temp_slope_c_per_min` as `null`; supervised runs
  measure it.

### 8. Hardened HTTP API

- Loopback bind by default; `Host` allowlist (`127.0.0.1`, `localhost`, `::1`)
  and cross-origin `Origin` rejection; 5 s socket timeout; 64 KiB body cap;
  `application/json` required for POST; 32-request semaphore (429).
- All endpoints mask identifiers: topology through `masked_topology_record`,
  leases through alias-mapped `uuid_allocations` and masked `fencing_epochs`
  with `command_preview` removed, plan payloads with aliased `selected_uuids`
  and device UUIDs.
- Topology is re-probed on a short TTL cache (`topology_ttl_s`, default 10 s)
  with `probed_at`; `/healthz` reports `ok=false`/`degraded=true` and
  `probe_error` if the last probe failed.
- `POST /v1/verify-receipt` verifies structure/hash/chain only unless
  `SILICON_SCHED_API_TOKEN` is configured and a matching bearer token is sent;
  then HMAC verification uses `SILICON_SCHED_RECEIPT_KEY`.
- Requests are logged as single-line JSON to stderr (method, path, status,
  duration); clients never receive exception text or traces.

### 9. Policy gate

- Pure `evaluate_policy(policy, topology, workload, receipt, *, engine,
  model_path, endpoint_host, argv, base_dir, env)`.
- `local_only`: non-loopback endpoint host, remote model URL, argv host flags,
  URL schemes, `--hf-repo`/`-hf`/`--hf-file`/`--model-url`/`--lora-url`, bare
  non-loopback `host:port`, and remote env vars (`HF_ENDPOINT`,
  `HTTP(S)_PROXY`, `ALL_PROXY`, `OPENAI_BASE_URL`, `ANTHROPIC_BASE_URL`, ...).
- `allowed_model_roots`: `os.path.realpath()` prefix check for the workload
  path and every `-m`/`--model`/`--lora`/`--mmproj`/`--draft-model`/`--vae`/
  `--control-net` value in argv; rejects `..`, NUL, URLs. Evaluation-time only:
  the engine reopens paths itself (residual TOCTOU).
- `deny_by_default`: refuses missing/empty `requires_dtypes` unless
  `allow_missing_dtypes=true`, plus the config-completeness checks.
- `allowed_engines` / `allowed_flags` are enforced whenever configured.
- CLI evaluates policy at plan time and again in a `pre_spawn` callback
  immediately before `Popen`.

### 10. Audit receipts and logs

- Schema `1.1`: `seq`, `fencing_epoch`, `key_id`, hash chain
  (`prev_receipt_hash`), masked topology, scrubbed argv, placement summary,
  policy decision, lease pre/post hashes, `receipt_hash` (SHA-256 of canonical
  JSON excluding `receipt_hash`/`signature`). `sign_receipt` sets `key_id`,
  recomputes the hash, then attaches HMAC-SHA256.
- `ReceiptLog.append` validates hash/chain/seq of the existing log under
  `flock`, assigns the next `seq`, and appends with `O_APPEND` + `fsync`
  (`0600` on creation). Single files use atomic replace.
- `verify_receipts` accepts 1.0 and 1.1, validates hash/chain/seq, optional
  HMAC, `require_signature`, `expected_count`, and `expected_tail_hash`;
  `VerifyResult` distinguishes `ok` from `authenticated`.
- Receipts are self-attested. Same-host HMAC is not proof against root or a
  compromised host; Ed25519 off-host signing is roadmap.

### 11. Model physics, calibration and engine capabilities (v0.7)

- **GGUF parsing** reads only the header, metadata table and tensor-info table
  (strings bounded to 16 MiB, counts capped, arrays capped, rank ≤ 8); it never
  reads tensor data and never executes model content. GGUF v2/v3 only;
  unknown metadata value types or ggml tensor types and missing required keys
  (`general.architecture`, `block_count`, `embedding_length`,
  `attention.head_count`) fail closed.
- **Weights** = sum over tensors of `ceil(numel × bpw / 8)` using the ggml type
  table. **KV cache** = `ceil(layers × kv_heads × head_dim × ctx × (k_bits +
  v_bits) / 8)`. **Compute buffer** = `max(256 MiB, ceil(5% × (weights + KV)))`
  unless overridden. **Context overhead** = `384 + 256 × (visible_gpus − 1)`
  MiB, explicitly a conservative allowance, not a measured per-driver value.
  `head_dim` comes from `attention.key_length` or `embedding_length /
  head_count` (must divide exactly).
- **`workload_from_gguf`** maps the budget into the existing `Workload` model
  (`vram_required_mib = total`, `kv_cache_vram_mib`, `compute_buffer_mib`,
  ctx/cache types, `moe_hybrid` when `expert_count > 0`, `allow_cpu_offload`
  only when explicitly requested for MoE). `plan`/`explain --from-gguf` run
  the normal scheduler + policy path unchanged.
- **Calibration state** (`calibration.json`) is versioned (`1`), per-workload
  `{observed_peak_vram_mib, samples}`, merged by max peak + summed samples and
  written atomically (`0600` temp, fsync, replace). `plan --from-gguf` applies
  `max(derived, ceil(peak × 1.10))`; corrupt state fails closed.
- **Engine probing** hashes the resolved binary (SHA-256), runs `--version` and
  `--help` with a hard timeout, extracts long/short flag tokens from help text,
  caches `{name, version, flags, probed_at}` under the SHA-256 key (`0600`
  atomic cache), and returns the flags to `codegen.generate_command`. The
  codegen filter groups flag/value pairs, aliases `-m`/`--model`, drops
  unadvertised optional flags with a warning, and refuses when a required
  flag is missing. `doctor --engines` only runs `--version` and reports cache
  state.

### 12. Queue, ports, readiness and adapters (v0.8)

- **Queue (`queue.py`):** SQLite WAL, `0600` DB, `BEGIN IMMEDIATE` writes and
  `busy_timeout`. Rows hold workload JSON, priority, owner PID + boot-id +
  start-time, state (`queued`/`granted`/terminal), wall created time, timeout +
  monotonic deadline, attempts, `not_before_mono`, lease id, reason. Ordering is
  `CASE priority` rank then `seq`; `attempt()` first prunes (expired when the
  monotonic deadline passed or boot changed; abandoned when owner PID identity
  is gone), then only returns an admission result for the head owned by the
  calling process and past its backoff. A denied head increments attempts and
  sets `not_before_mono = mono + min(base × 2ⁿ⁻¹, max)`; successful admission
  marks `granted` with the lease and the runner marks `completed`/`failed`
  when the supervised run ends. Runner integration only enqueues after an
  initial `AdmissionDenied` and waits with a bounded sleep loop; `BaseException`
  cancels the entry. No preemption.
- **Ports (`ports.py`):** flock-protected JSON (`ports.json`, 0600 atomic
  write) keyed by port string → `{owner, lease_id, pid, boot_id, pid_starttime,
  allocated_at}`. Stale entries are reclaimed on allocate/status; the first
  port in range that is absent and passes a `127.0.0.1` bind probe is reserved.
  Runner integration allocates after the lease is held, substitutes `{port}` in
  argv and `--ready-url`, and releases the reservation only when the process
  tree/scope is verified gone (a surviving tree keeps it reserved).
- **Readiness (`adapters.py`):** loopback http(s) validation, `http_status`
  (HTTPError codes returned, connection errors → None), `is_http_ready` (2xx).
  The runner checks it each supervision loop iteration until ready; if the
  deadline passes first it stops with `readiness_failed` (exit 143) and the
  normal terminate/release path runs.
- **Policy v2:** `allowed_model_sha256` hashes the effective model path plus
  every model-file flag in argv; `allowed_binary_sha256` hashes argv[0] resolved
  via PATH or relative to `base_dir`; both fail closed on missing/unreadable
  files. `VALID_ENGINES` includes `vllm`.
- **vLLM adapter:** `codegen._generate_vllm_command` requires a single selected
  GPU, no RAM-offload receipt and a non-image workload; emits `vllm serve`
  with host/port/max-model-len and derived `gpu-memory-utilization`;
  `--probe-engine` rejects vllm (serve flags are not probed).
- **ComfyUI adapter:** `comfyui.py` validates loopback http(s), posts
  `{prompt, client_id}` to `/prompt`, requires a non-empty `prompt_id`, polls
  `/history/<id>` until `status.completed`/outputs or `status_str=error`, with
  timeout handling. CLI `comfyui submit` wires load → submit → optional wait.
- **HTTP API:** unchanged in v0.8 (no new endpoints); redaction tests remain
  the gate for any future endpoint.

### 13. Provenance, metrics and MCP ecosystem (v0.9)

- **Ed25519 (`ed25519.py`):** extended-coordinate twisted Edwards arithmetic
  over GF(2²⁵⁵−19), SHA-512 per RFC 8032, canonical scalar check (`S < L`),
  strict point decompression. `sign_receipt(..., ed25519_seed=...)` hashes the
  receipt without `signature`, sets `key_id` to the public-key fingerprint,
  recomputes `receipt_hash`, and attaches
  `signature={alg:"ed25519", value, key_id, public_key}`. Verification accepts
  Ed25519 only with a pinned public key that matches the embedded key; HMAC
  receipts remain unchanged. `ReceiptLog` prefers an Ed25519 seed env file over
  an HMAC key; bad key permissions fail closed. Receipt schema `1.1` is
  unchanged (signature object is excluded from `receipt_hash`).
- **Anchors (`anchors.py`):** anchors JSONL (`0600`, flock, `O_APPEND` +
  fsync) with `schema_version=1`, ascending `seq`, `receipt_count`, `tail_hash`,
  optional Ed25519 signature. `create_anchor` checks the log chain, refuses
  truncation/rewrite relative to the newest anchor, and rejects empty logs.
  `verify_anchors` checks the log chain, each anchor's prefix tail, monotonic
  counts, truncation (`receipts < newest receipt_count`), unanchored trailing
  receipts, and signatures against a pinned key.
- **Metrics (`metrics.py`, `/metrics`):** snapshot gathers `LeaseManager.status`
  + `doctor(fix=False)`, optional existing queue DB (`QueueManager.status`) and
  port store (`PortManager.status`), policy hash and optional cached
  containment backend. Prometheus 0.0.4 text with escaped labels; OTLP JSON
  `resourceMetrics` gauges with stringified int64s. `/metrics` is read-only,
  `Host`/`Origin`-checked, and returns `MetricsError` as a sanitized 500.
  `export-metrics` POSTs OTLP JSON; loopback-only unless `--allow-non-loopback`.
- **MCP (`mcp.py`):** newline-delimited JSON-RPC 2.0 on stdin/stdout.
  `initialize` negotiates one of `2025-06-18`, `2025-03-26`, `2024-11-05`
  (defaults to latest), advertises `tools.listChanged=false`; notifications get
  no response; `tools/call` returns MCP content blocks with JSON text and
  `isError` for tool errors; unknown tool/method/invalid params return JSON-RPC
  errors. Tools are stateless read-only wrappers around `plan_placement`,
  `generate_command`, lease/queue status, doctor, `verify_receipts` and
  `collect_metrics`; workload/topology are inline JSON objects (no paths), and
  policy is loaded once from `--policy`.
- **Distribution:** `contrib/systemd/silicon-sched-serve.service` is an
  optional hardened user unit; `.github/workflows/publish.yml` is manual
  (`workflow_dispatch`, boolean `publish` default false), verifies the dispatch
  ref is a matching `v*` tag, builds/smoke-tests, attests `dist/*` with
  `actions/attest-build-provenance`, and publishes through the `pypi`
  environment with OIDC `pypa/gh-action-pypi-publish`. All actions are pinned
  to full commit SHAs.

### 14. v1.0 production hardening

- **Compatibility contract:** `docs/MIGRATION.md` fixes the 1.x interface and
  state-format versions; `docs/SUPPORT_MATRIX.md` separates supported/tested
  Linux single-host behavior from modeled/untested vendor matrices.
- **Lease migration:** `LeaseManager.migrate()` runs under the exclusive store
  lock, parses the raw document to distinguish legacy bare lists (v0), v1 and
  v2, validates every lease/fence via the normal reader, writes a `0600`
  backup (`<store>.v<from>.bak`) atomically, refuses a conflicting existing
  backup, and atomically rewrites the current schema. Re-running on v2 is a
  no-op; corrupt or unsupported-version stores raise `LeaseStoreError`.
- **API verify-receipt:** wrapper `{"receipts": [...], "public_key": "<hex>"}`
  routes to `verify_receipts(public_key=...)`; unknown wrapper keys and
  non-string keys are input errors (400). Without token/key, signatures are
  stripped as before.
- **Release gate:** `scripts/verify_release.sh` = `verify_all.sh` +
  `verify_package.sh` + `audit_examples.sh` + `bench_plan.py`. The release
  workflow attests `dist/*` with GitHub artifact attestations (pinned v4.2.2).
- **Tests:** `test_release_v1.py` adds randomized placement/admission
  invariants, 300-iteration p95 plan latency check (< 50 ms), lease migration
  (v0/v1/v2, backups, conflicts, corruption), SIGKILL/SIGSTOP/wall-clock-jump
  chaos checks, API Ed25519 verification/token-gate tests, and packaging checks
  for docs/scripts/workflow attestation.

## Exit codes (CLI)

| Code | Meaning |
| --- | --- |
| `0` | OK |
| `2` | Admission rejected, hard-guard refusal, policy denial, or tampered receipt |
| `3` | Lease store busy (lock timeout) or supervised run timeout |
| `4` | Config / input error (bad args, workload, config, missing tool) |
| `1` | Other error (doctor found issues, unexpected runtime error) |
| `143` | Supervised child terminated by the supervisor (thermal/reserve/telemetry/lease loss) |
