# silicon-sched

**Capability-aware GPU placement planner and lease-managed supervised launcher
for single-host mixed multi-GPU + big-RAM AI rigs.**

Tell it what a workload needs (VRAM, dtypes, FlashAttention, multi-GPU, RAM
offload). Tell it what your GPUs actually are (vendor, architecture, free VRAM,
temperature, optional thermal slope, P2P links). Get a deterministic placement
plan — or exact per-GPU reasons why nothing fits — plus a ready-to-run
`llama-server` / `llama-cli` / `sd-cli` command with explicit device-visibility
environment, an explainability report, and an optional signed audit receipt.

It is **not** an inference engine, a queue daemon, or a security sandbox. It is
a single-host userspace planner and supervised `run` wrapper built for the kind
of machine people actually own: for example a V100 + P40 + RTX 3060 sharing one
PCIe root complex, with 256 GB of host RAM.

```
Workload ──► Capability Filter ──► Placement Solver ──► Lease Manager ──► Supervised Runner
              (hard guards,        (transparent         (flock + atomic     (allowlisted env,
               fail closed)         weights, no ML)      JSON, identity,     new session + killpg,
                                                          monotonic TTL)      fail-closed telemetry)
                                          │
                                          ├──► emit-cmd ──► llama-server / llama-cli / sd-cli
                                          ├──► explain  ──► per-device scores + VRAM budget
                                          └──► serve    ──► hardened loopback /v1/* API
```

## What's new in 1.0.0 (production single-host)

v1.0 declares the single-host control plane production-ready and closes the
remaining operational/compatibility gaps.

- **Compatibility and migration contract:** [`docs/MIGRATION.md`](docs/MIGRATION.md)
  documents the 1.x stability promise (CLI, exit codes, loopback API, policy
  schema 1, receipt schema 1.0/1.1, versioned state formats), upgrade and
  rollback steps, and the new `silicon-sched lease migrate [--json]` command:
  backs up a legacy store (`<store>.v<from>.bak`, `0600`; bare lists use v0),
  upgrades it atomically to store version 2, refuses conflicting backups or
  corrupt stores, and is idempotent on current stores.
- **Support matrix:** [`docs/SUPPORT_MATRIX.md`](docs/SUPPORT_MATRIX.md) states
  tested vs modeled scope: Linux single-host supported; NVIDIA sm_60–sm_120
  modeled/validated reference caps; AMD/Intel/Apple matrix/probe only and
  explicitly labeled as not hardware-validated; containment, engine and
  adapter support table.
- **API Ed25519 verification:** `POST /v1/verify-receipt` accepts
  `{"receipts": [...], "public_key": "<64-hex>"}` to verify Ed25519 receipts
  without a bearer token (public key is caller-pinned; no HMAC oracle).
  Unknown wrapper fields and non-string keys return 400; bearer-token HMAC
  behavior is unchanged.
- **Release provenance:** the tag release workflow now creates GitHub artifact
  attestations (`actions/attest-build-provenance`) for `dist/*` in addition to
  `SHA256SUMS.txt`.
- **Release gate + audits:** `scripts/verify_release.sh` chains
  `verify_all.sh`, `verify_package.sh`, `scripts/audit_examples.sh` and
  `scripts/bench_plan.py --budget-ms 50`. `audit_examples.sh` exercises every
  bundled workload/config and core read-only commands (the audit caught and
  fixed stale example workload references in the initial gate).
  `bench_plan.py` measures deterministic placement latency (p95 budget < 50 ms;
  reference run p95 ≈ 0.04 ms).
- **Invariants and chaos tests:** randomized placement/admission property
  checks (determinism, selected-capacity bounds, lease allocations within
  usable VRAM), SIGKILL owner reaping, SIGSTOP owner still holds the lease,
  and wall-clock jump vs monotonic TTL expiry.
- **Docs/examples audit:** README/CLI reference refreshed; examples audit is
  part of the release gate; metrics snapshots are strictly count-only (queue
  head id removed from the metrics snapshot; use `queue status`).

```bash
# Release gate (tests, package smoke, examples audit, p95 plan latency)
bash scripts/verify_release.sh

# Upgrade a legacy lease store explicitly (backup + atomic rewrite)
silicon-sched lease migrate --json
```

## What's new in 0.9.0 (provenance & ecosystem)

v0.9 makes receipts portable and verifiable beyond the host, exposes redacted
metrics and a read-only agent interface, and documents distribution
provenance.

- **Ed25519 receipts (pure stdlib, RFC 8032):** `keygen --out key.seed` writes
  a 0600 seed and prints only the public key. Set
  `SILICON_SCHED_RECEIPT_ED25519_KEY_FILE` when appending receipt logs (or pass
  `ed25519_seed` in Python) to sign each receipt with Ed25519; the signature
  embeds the public key and `key_id`, and signs the canonical receipt without
  its signature. `verify-receipt --public-key HEX` (or
  `SILICON_SCHED_RECEIPT_PUBLIC_KEY`) verifies only when the receipt's embedded
  key matches the pinned key; Ed25519 receipts without a pinned key are
  reported invalid/unauthenticated. HMAC-SHA256 remains supported. All receipt
  key env vars are stripped from supervised child environments.
- **Transparency anchors:** `anchor create --log receipts.jsonl [--key-file
  key.seed]` appends a signed record `{seq, receipt_count, tail_hash}` to
  `receipts.jsonl.anchors.jsonl`; `anchor verify --log ... --public-key HEX
  --require-signature` checks each anchor's prefix tail, rejects logs shorter
  than the newest anchor (tail truncation), refuses to anchor a broken/rewritten
  log, and reports unanchored trailing receipts. `anchor list` shows anchors.
  Copy the anchors file off-host for independent truncation evidence.
- **Metrics:** count-only, redacted snapshot (leases active/stale/total,
  cooldown markers, queue counts by state, reserved ports, policy hash,
  optional containment backend) via `metrics --format prometheus|json|otlp`,
  the new loopback `GET /metrics` Prometheus endpoint, and
  `export-metrics --endpoint URL` (OTLP/HTTP JSON; loopback only unless
  `--allow-non-loopback`). No workload ids, hostnames, paths or GPU
  identifiers are exported.
- **Read-only stdio MCP server:** `silicon-sched mcp` speaks newline-delimited
  JSON-RPC 2.0 (`initialize`, `ping`, `tools/list`, `tools/call`) with seven
  read-only tools: `plan`, `emit_cmd`, `lease_status`, `queue_status`,
  `doctor`, `verify_receipt`, `metrics`. No tool executes commands, mutates
  leases or accepts file paths (workload/topology are JSON objects). Stdout is
  protocol-only; tool failures return `isError: true`.
- **Distribution:** `contrib/systemd/silicon-sched-serve.service` + README for
  an optional user unit, and `.github/workflows/publish.yml` (manual dispatch,
  default no-publish) that rebuilds + smoke-tests distributions, creates GitHub
  artifact attestations (`actions/attest-build-provenance`), and publishes to
  PyPI via OIDC trusted publishing only when `publish=true` in the `pypi`
  environment. See [`docs/PUBLISHING.md`](docs/PUBLISHING.md).

```bash
# Ed25519 key, signed receipts, pinned verification
silicon-sched keygen --out ~/.config/silicon-sched/receipt.key
SILICON_SCHED_RECEIPT_ED25519_KEY_FILE=~/.config/silicon-sched/receipt.key \
  silicon-sched run agent-64k --topology rig.json --receipt-out receipts.jsonl -- ...
silicon-sched verify-receipt receipts.jsonl --public-key <64-hex> --require-signature

# Anchors (copy the anchors file off-host)
silicon-sched anchor create --log receipts.jsonl --key-file receipt.key
silicon-sched anchor verify --log receipts.jsonl --public-key <64-hex> --require-signature

# Metrics + loopback API endpoint
silicon-sched metrics --format prometheus
curl -s http://127.0.0.1:11490/metrics
silicon-sched export-metrics --endpoint http://127.0.0.1:4318/v1/metrics

# Read-only MCP server over stdio
silicon-sched mcp --store ~/.local/state/silicon-sched/leases.json
```

## What's new in 0.8.0 (queue, policy v2, serving adapters)

v0.8 turns the planner into a single-host admission point and adds thin local
serving adapters.

- **Durable admission queue:** `run --queue [--queue-timeout S] [--queue-db PATH]`
  enqueues a durable SQLite (WAL) entry when admission is denied and waits.
  Ordering is deterministic: priority rank (`interactive` → `image_burst` →
  `background` → `benchmark`) then FIFO sequence; only the head may attempt
  admission, so later jobs cannot jump ahead. Denied heads back off
  exponentially (0.2 s × 2ⁿ, capped at 5 s) while staying head. Entries are
  marked `abandoned` when the owner PID dies/boot changes, `expired` after
  `--queue-timeout` (monotonic clock), and `cancelled` via
  `silicon-sched queue cancel <id>`. No preemption: running leases are never
  broken. `silicon-sched queue status [--json]` shows head/counts/entries.
- **Lease-scoped port allocation:** `run --auto-port --port-range START-END`
  reserves the first free/bindable loopback port in a flock-protected store
  keyed by lease id + owner PID, substitutes `{port}` in argv and
  `--ready-url`, and releases the reservation only after the process tree is
  verified gone. Stale reservations (dead/reused PID, boot change) are
  reclaimed; `--port-range` defaults to `8080-8189`.
- **Readiness checks:** `run --ready-url http://127.0.0.1:{port}/health
  --ready-timeout S` polls a loopback HTTP endpoint until 2xx; if it never
  becomes ready the job is terminated with `stop_reason=readiness_failed`
  (exit 143, lease released). Any non-2xx/connection error means not ready.
- **Policy v2:** optional `allowed_model_sha256` (SHA-256 of the declared model
  and every model/file path in argv) and `allowed_binary_sha256` (SHA-256 of
  argv[0]'s engine binary); both fail closed when a file cannot be hashed.
  `allowed_engines` now also accepts `vllm`. Policy decisions stay embedded in
  receipts with `policy_hash`.
- **Single-GPU vLLM adapter:** `emit-cmd --engine vllm` emits `vllm serve
  <model> --host --port --max-model-len --gpu-memory-utilization` with the
  selected GPU's visibility env; multi-GPU splits, RAM offload and image
  workloads are refused. `--gpu-memory-utilization` is derived from
  `(vram_required + reserve) / gpu_total` capped at 0.95 and warns it is a
  budget estimate. `--probe-engine` does not probe vLLM serve flags.
- **ComfyUI adapter:** `silicon-sched comfyui submit WORKFLOW.json [--url
  http://127.0.0.1:8188] [--wait/--no-wait] [--timeout S] [--json]` posts an
  API-format workflow to `/prompt`, reads `prompt_id`, and polls
  `/history/<id>` until completion (or reports `status_str=error`). Loopback
  only; no auth, upload or websocket.
- **HTTP API frozen as-is** (no new endpoints) with the existing redaction
  review and tests.

```bash
# Queue a second job behind a running one (priority rank then FIFO)
silicon-sched run image-gguf-safe --topology rig.json --queue --queue-timeout 600 -- \
  llama-server -m models/image.gguf --port 8081

# Allocate a lease-scoped port, wait for llama-server health, and queue if busy
silicon-sched run agent-64k --topology rig.json --queue --auto-port \
  --port-range 8080-8089 --ready-url 'http://127.0.0.1:{port}/health' -- \
  llama-server -m models/agent-64k.gguf --host 127.0.0.1 --port {port}

silicon-sched queue status --json

# Single-GPU vLLM command
silicon-sched emit-cmd agent-64k --engine vllm --model models/agent-64k.gguf --port 8000

# Submit a ComfyUI workflow and wait for outputs
silicon-sched comfyui submit workflow.json --url http://127.0.0.1:8188 --json
```

## What's new in 0.7.0 (model physics)

v0.7 derives VRAM demand from the model itself instead of a guessed number.

- **GGUF parser (`gguf.py`):** reads only the GGUF v2/v3 header, metadata and
  tensor-info table (never tensor data), extracts architecture/layers/heads/KV
  heads/head dim/context/MoE counts, maps ggml tensor types to bits-per-weight
  and computes weights from tensor dimensions. Missing required keys and
  unknown tensor types fail closed.
- **Model-aware budget:** `weights + KV cache (layers × KV heads × head dim ×
  ctx × K/V cache type bits / 8) + compute buffer (max 256 MiB, 5%) +
  conservative context overhead (384 MiB, +256 MiB per extra visible GPU)`.
  Overrides: `--ctx`, `--cache-type-k/v`, `--compute-buffer-mib`,
  `--context-overhead-mib`.
- **`plan --from-gguf PATH` / `explain --from-gguf PATH`:** derive a workload
  from the model, show `model:` / `budget:` lines, and include `model` +
  `vram_budget` in JSON. `--model` still controls `--emit-cmd`'s path.
- **Calibration state:** `calibrate --telemetry PATH --commit` merges observed
  per-workload peak VRAM into `~/.local/state/silicon-sched/calibration.json`
  (0600, atomic; checked-in presets are never rewritten). `plan --from-gguf`
  raises its requirement to `max(derived, observed_peak × 1.10)` when a
  calibration entry matches the workload id (`gguf:<stem>` or `--workload-id`);
  disable with `--no-calibration`.
- **Engine capability probing:** `emit-cmd --probe-engine` runs
  `<binary> --version` / `--help` under a hard timeout, parses advertised
  flags, caches them by binary SHA-256, and emits only advertised flags
  (omitting unsupported optional flags with a warning; refusing if a required
  flag is missing). `doctor --engines` reports detected
  `llama-server`/`llama-cli`/`sd-cli` binaries, versions, SHA-256 and cache
  state.

```bash
# Derive the workload from the GGUF header, then place it
silicon-sched plan --from-gguf models/agent-64k.gguf \
  --topology examples/frankenstein_3gpu_no_p2p.json --json

# Probe the installed engine once; only flags it advertises are emitted
silicon-sched emit-cmd agent-64k --probe-engine --model models/agent-64k.gguf

# Record observed peaks from run telemetry and use them in future plans
silicon-sched calibrate --telemetry .state/telemetry.jsonl --commit
silicon-sched plan --from-gguf models/agent-64k.gguf --workload-id gguf:agent-64k
```

## What's new in 0.6.0 (containment & identity)

v0.6 makes a lease release mean the resource is actually free.

- **cgroup v2 containment for `run`:** `--containment auto|systemd|cgroupfs|none`
  (default `auto`). `systemd` creates a transient `--user` service unit
  (`systemd-run --unit=... --collect --wait --pipe`) with optional
  `--memory-max-mib`, `--pids-max`, `--cpuset-cpus` limits; systemd owns the
  cgroup and kills every process in it. `cgroupfs` creates a child cgroup under
  a delegated writable cgroup v2 subtree and uses `cgroup.kill`; `none` is
  explicit and warned.
- **Exact child environment under systemd:** the service runs a tiny Python
  trampoline that reads a `0600` env file, deletes it, clears the user
  manager's environment, and `execvpe`s the command with exactly the
  allowlisted env. Secret values never appear in argv.
- **Fencing across crashes:** the lease records its containment scope
  (`backend`, `target`). A stale lease whose scope still has live processes is
  kept as a fence: admission is denied with `fence_holder_alive`, `reap()`
  leaves it in place, and `doctor --fix` terminates the scope (`cgroup.kill` /
  `systemctl stop`) before reaping. A surviving job can no longer be
  double-booked after TTL or `kill -9`.
- **pidfd termination:** children are signalled through a pidfd when Linux
  provides one, avoiding PID-reuse kills; process-group and cgroup sweeps are
  verified before the lease is released.
- **Receipt binding:** `run --receipt-out` now records `containment`
  (backend/target/enforced/limits), `binary` (`name`, `sha256`, `resolved`) and
  `wait_status` (`returncode`, `kind`, `signal`).
- **`doctor --containment`:** reports `systemd --user`, `cgroupfs`, or `none`
  with the reason for each, without changing host state.

```bash
# Contain a job: 8 GiB RAM ceiling, 128 tasks, CPUs 0-7, full cgroup kill-all
silicon-sched run agent-64k --containment auto \
  --memory-max-mib 8192 --pids-max 128 --cpuset-cpus 0-7 -- \
  llama-server -m models/agent-64k.gguf --host 127.0.0.1 --port 8081

silicon-sched doctor --containment
```

## What's new in 0.5.0 (security and honesty remediation)

> **0.5.1 patch:** `run --topology FILE` now skips live telemetry by default
> (lease + process-group supervision only) and opts in with `--live-telemetry`.
> See [`docs/RELEASE_NOTES_v0.5.1.md`](docs/RELEASE_NOTES_v0.5.1.md).

v0.5.0 fixes every P0 finding from an external red-team review of v0.4.0. The
claims that could not be made true in single-host userspace Python were renamed
and scoped down instead of re-worded.

| Area | Change |
| --- | --- |
| Runner containment | Child env is an allowlist (`PATH`, `HOME`, `TMPDIR`, `LANG`, `LC_ALL`, `TERM`, `USER`, `LOGNAME`, plus explicit `--env-pass KEY`). Signing keys, `HF_TOKEN`, `OPENAI_*`, `ANTHROPIC_*`, `AWS_*`, `LD_PRELOAD`, `LD_LIBRARY_PATH` are stripped (the receipt key can never be passed). Children spawn in a new session with `PR_SET_PDEATHSIG`; termination targets the whole process group and verifies the PGID is gone before releasing the lease. Failed `renew()` terminates the job (`lease_lost`). |
| Device visibility | Runner and `emit-cmd` set `CUDA_VISIBLE_DEVICES`, `HIP_VISIBLE_DEVICES`+`ROCR_VISIBLE_DEVICES`, or `ZE_AFFINITY_MASK` in receipt order; the generated shell line carries the env prefix. Mixed-vendor placements are refused unless explicitly allowed; Apple has no masking env var and says so. |
| Secret scrubbing | `--api-key`, `--hf-token`, `--token`, `Authorization:`, `Bearer`, URL `user:pass@`, `-p`/`--prompt` and known secret shapes are redacted from argv/receipts. Lease stores never persist raw commands: only `command_hash` + sanitized `command_preview` (legacy `command` fields migrate on read). |
| Policy enforcement | `allowed_model_roots` validates every model/file path in the final argv (`-m`, `--model`, `--lora`, `--mmproj`, `--draft-model`, `--vae`, `--control-net`, `=` and space forms), not just the workload path. `local_only` also catches `--hf-repo`, `-hf`, `--hf-file`, `--model-url`, `--lora-url` and remote env vars (`HF_ENDPOINT`, proxies, `OPENAI_BASE_URL`, ...). `deny_by_default` refuses empty `requires_dtypes` (unless `allow_missing_dtypes`), disallowed engines (`allowed_engines`, including `vllm`) and unlisted flags (`allowed_flags`). Policy v2 adds `allowed_model_sha256` and `allowed_binary_sha256` (fail-closed hashing of model paths and argv[0]). Policy is re-evaluated immediately before spawn. |
| Lease store correctness | Lock file opened `O_CLOEXEC` with inode verification (replaced/vanished lock file is retried, never silently accepted). Temp files created `0600` from creation. Readers take a shared lock. NFS/FUSE-class filesystems are refused unless explicitly allowed. Leases record `boot_id` + `/proc/<pid>/stat` start time; TTL uses monotonic expiry for the same boot, so wall-clock jumps neither expire nor extend leases. CLI `lease acquire` now requires `--pid` or `--hold` (the dying CLI PID is never recorded silently). |
| Cooldown is real and bounded | Markers carry `cooldown_until` for unhealthy thermal/reserve/telemetry/lease-loss releases; `acquire` reads active cooldowns and rejects cooled-down devices. Retention is capped at the last 200 markers. The Failed-Admission Cooldown Invariant still holds: a rejected admission does not touch cooldown bytes/mtime/size/inode. |
| Fencing | Per-device `fencing_epoch` is stored in the lease store, attached to leases and recorded in receipts. |
| Telemetry fail-closed | Probe failures/timeouts are distinct from "no GPUs" (`ProbeOutcome`). `nvidia-smi` (and other probes) run in a daemon watcher thread with a hard join deadline, so a D-state hang cannot wedge the runner. After 3 consecutive telemetry failures the runner stops with `telemetry_lost`. |
| Real thermal slope | Single-shot probe reports slope as `null` (not a fake `0.0`). Supervised runs compute a rolling least-squares slope and trip on projected temperature (`thermal_slope`). |
| Apple and unknown GPUs | Apple unified memory is reported as a conservative 75% estimate (`memory_model=unified_estimated`); unknown NVIDIA names emit `unknown_capability` warnings instead of silently scoring `bandwidth=0`. |
| Audit receipts (renamed) | "Proof-carrying" is gone. Schema `1.1` adds monotonic `seq`, `key_id` fingerprint, `fencing_epoch`. `verify-receipt` reports `authenticated` separately from `ok`; `--require-signature` fails closed on unsigned receipts; `--expected-count` and `--expected-tail-hash` detect tail truncation. Logs use true `O_APPEND` under `flock`. |
| Hardened HTTP server | 5 s socket timeout, 64 KiB body limit, `application/json` required on POST, semaphore returning 429 when saturated, strict `Host` allowlist and `Origin` rejection (DNS-rebinding), masked UUIDs/PCI/commands on every endpoint, 10 s re-probing topology cache with `probed_at`, structured JSON request logs to stderr, and no unauthenticated HMAC verification oracle. |

See [`docs/RELEASE_NOTES_v0.5.0.md`](docs/RELEASE_NOTES_v0.5.0.md) for the
finding-by-finding table.

## How it compares (honestly)

| | silicon-sched | `systemd-run --scope` + env vars | llama-swap | Ollama | vLLM | GPUStack | Slurm (GRES) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Legacy mixed-arch capability guards + exact refusal reasons | **yes** (NVIDIA table solid; AMD/Intel/Apple baseline) | no | no | no | runtime error | partial | no |
| Deterministic explainable placement | **yes** | no | no | heuristic | no | partial | no |
| Queue, priority ordering, preemption, fair share | **no** | no | no | no | no | no | **yes** |
| Kernel-level isolation (cgroups/device controller/namespaces) | **no** | yes (`DeviceAllow=`, cgroups, `AllowedCPUs=`) | no | no | no | yes (containers) | **yes** |
| Lease/crash ownership with fencing | userspace file + epoch (advisory only) | systemd scope | N/A | N/A | N/A | DB scheduler | controller |
| Metrics/logs/health | minimal JSON request logs + opt-in telemetry | journal + systemd | proxy logs | metrics | rich | rich | rich |
| Multi-host | **no** | no | no | no | no | yes | yes |

Where it wins: a machine with a mix of old and new NVIDIA cards where a wrong
dtype/feature choice fails late and expensively, and where you want a
deterministic "why not that card" answer plus a command that encodes it. Where
it loses badly: real scheduling (it has no queue daemon, no preemption, and
`priority` is recorded for audit only), isolation (no cgroups/seccomp/
namespaces — use `systemd-run --scope -p DeviceAllow=` or containers when you
need enforcement), and multi-host coordination. See
[`docs/COMPARISON.md`](docs/COMPARISON.md).

## Threat model and non-goals

Read [`SECURITY.md`](SECURITY.md) and the honest caveats below before treating
any output as a security control.

- **Userspace coordination, not a security boundary.** The lease store, policy
  kernel, and receipts assume a cooperative local user on one Linux host. A
  local user who can write the state directory can forge leases; root can do
  anything. Mutual exclusion relies on `flock` on a local filesystem; NFS/FUSE
  class filesystems are refused by default.
- **Policy is a pre-exec lint + gate, not a sandbox.** It validates argv/env at
  evaluation time and again immediately before spawn, but `llama-server` still
  reopens paths itself: a symlink swapped between check and open is a residual
  TOCTOU window (no kernel `openat2`/fd-passing to external binaries). A child
  that opens a network connection on its own is outside argv/env inspection.
- **Receipts are a tamper-evident signed audit log, not proof of execution.**
  They are self-attested by the host that ran the job. HMAC-SHA256 uses a
  shared environment key: it proves integrity against someone who lacks the
  key, not identity, provenance, or honesty against root or a compromised host.
  Ed25519 off-host signing is roadmap, not shipped. Tail truncation of a log is
  only detectable when you supply `--expected-count` / `--expected-tail-hash`.
- **No kernel isolation.** The runner uses an allowlisted environment, a new
  session, process-group kill, `PR_SET_PDEATHSIG`, and fail-closed supervision.
  It does not use cgroups v2, seccomp, namespaces, rlimits, or device
  controllers; a deliberately hostile child can escape process-group cleanup
  or ignore `CUDA_VISIBLE_DEVICES`.
- **Priority is metadata.** There is no queue, wait list, preemption, or
  fairness. `acquire` either admits immediately or returns structured reasons.

## 30-second quickstart (works on a laptop with zero GPUs)

```bash
git clone https://github.com/Hardonian/silicon-sched.git
cd silicon-sched
python3 -m venv .venv && . .venv/bin/activate
pip install -e ".[dev]"

# 0. Synthetic demo and deterministic simulation (no live hardware/state)
silicon-sched demo
silicon-sched simulate

# 1. Inspect a synthetic heterogeneous rig (device ids masked by default)
silicon-sched probe --mock examples/multi_gpu_hetero_no_p2p.json

# 2. Agent-64K command on the multi-GPU rig (env prefix included)
silicon-sched emit-cmd agent-64k \
  --topology examples/multi_gpu_hetero_no_p2p.json --store .state/leases.json

# 3. Three-GPU layer split with thermal/headroom-weighted tensor split
silicon-sched emit-cmd examples/workloads/multi-gpu-split.json \
  --topology examples/multi_gpu_hetero_no_p2p.json --store .state/leases.json

# 4. Explain a placement (scores, VRAM budget, rejection reasons)
silicon-sched explain image-gguf-safe \
  --topology examples/multi_gpu_hetero_no_p2p.json --store .state/leases.json

# 5. FP8 workload -> hard refusal with exact reasons (exit code 2)
silicon-sched plan examples/workloads/fp8-llm.json \
  --topology examples/frankenstein_3gpu_no_p2p.json --store .state/leases.json

# 6. Policy-gated plan + signed audit receipt, then verify offline
silicon-sched plan image-gguf-safe \
  --topology examples/frankenstein_3gpu_no_p2p.json --store .state/leases.json \
  --policy contrib/policies/local-strict.toml --receipt-out .state/receipt.json
silicon-sched verify-receipt .state/receipt.json --json
silicon-sched replay .state/receipt.json --policy contrib/policies/local-strict.toml
```

`emit-cmd` emits the device-visibility prefix, e.g.:

```text
CUDA_VISIBLE_DEVICES=GPU-synth-ada-24g llama-server -m models/agent-64k.gguf \
  --host 127.0.0.1 --port 8080 --ctx-size 65536 --n-gpu-layers 999 \
  --cache-type-k q8_0 --cache-type-v q8_0 --flash-attn on --cache-ram 16384
```

The `--tensor-split` order matches the order of the UUIDs in the emitted
`CUDA_VISIBLE_DEVICES` (or `HIP_VISIBLE_DEVICES`/`ZE_AFFINITY_MASK`). The
command is only a hint unless launched through `silicon-sched run`, which
contains the process tree and supervises it.

## Using it on a real rig

```bash
# Read-only probe across vendors (nvidia-smi, rocm-smi, xpu-smi, Apple sysctl).
# Device ids are masked to synthetic dev-<hash> aliases; add --show-uuids to reveal.
silicon-sched probe

# Plan against live hardware and the default lease store
silicon-sched plan agent-64k --json
silicon-sched explain agent-64k --json

# Generate a command for the placement (model/host/port are overridable)
silicon-sched emit-cmd agent-64k --model models/agent-64k.gguf --host 127.0.0.1 --port 8081
silicon-sched emit-cmd image-gguf-safe --engine sdcli --model models/sd.gguf

# Run any command under a lease: allowlisted env, device visibility env,
# process-group supervision, fail-closed telemetry and thermal-slope trip
# (when live telemetry supplies slope samples; single-shot probes report null).
# Telemetry is opt-in. Use --env-pass KEY to pass one host variable explicitly.
silicon-sched run agent-64k --telemetry .state/telemetry.jsonl -- \
  llama-server -m models/agent-64k.gguf --host 127.0.0.1 --port 8081

# With --topology FILE, live GPU telemetry is disabled by default (the file may
# describe hardware that is not this host): lease + process-group supervision
# only. Add --live-telemetry to probe the live host and fail closed on failure.
silicon-sched run agent-64k --topology my-rig.json --live-telemetry -- \
  llama-server -m models/agent-64k.gguf --host 127.0.0.1 --port 8081

# Calibrate from collected telemetry (read-only: never edits config or cooldown)
silicon-sched calibrate --telemetry .state/telemetry.jsonl

# Leases: --hold keeps a lease alive until SIGINT/SIGTERM; --pid names the owner
silicon-sched lease acquire agent-64k --hold
silicon-sched lease acquire agent-64k --pid "$JOB_PID"
silicon-sched lease status
silicon-sched lease reap
silicon-sched doctor --fix

# Hardened loopback HTTP API (read-only). Set SILICON_SCHED_API_TOKEN to require
# a bearer token for HMAC verification via POST /v1/verify-receipt.
silicon-sched serve --host 127.0.0.1 --port 11490 --policy contrib/policies/local-strict.toml
curl -s 127.0.0.1:11490/healthz
curl -s 127.0.0.1:11490/v1/topology
curl -s 127.0.0.1:11490/v1/leases
curl -s '127.0.0.1:11490/v1/plan?preset=agent-64k'
curl -s -X POST 127.0.0.1:11490/v1/plan \
  -H 'Content-Type: application/json' -d @examples/workloads/image-gguf.json
```

For CI, dry-runs, and "what-if I buy a second P40" planning, pass
`--topology my-rig.json` (or YAML) and skip live probing entirely.

### HTTP endpoints

| Endpoint | Method | Purpose |
| --- | --- | --- |
| `/health`, `/healthz` | GET | `ok`, `degraded`, `probe_error`, `probed_at`, version |
| `/v1/topology` | GET | Masked topology (aliases, `pci_bus_id="masked"`) + probe metadata |
| `/v1/leases` | GET | Masked lease snapshot (read-only, no reaping, no raw commands) |
| `/v1/plan` | GET (`?preset=` or `?workload=<json>`) / POST (workload JSON) | Dry-run placement + `exit_code`; never mutates leases/cooldown |
| `/v1/policy` | GET | Active policy document + `policy_hash` |
| `/metrics` | GET | Prometheus text metrics (count-only, redacted) |
| `/v1/verify-receipt` | POST (receipt JSON, list, `{"receipts": [...]}`, or `{"receipts": [...], "public_key": "<hex>"}`) | Structural hash/chain verification; HMAC only with a bearer token; Ed25519 authenticated when the caller pins `public_key` |
| `/status`, `/plan` | GET / POST | Legacy v0.2 endpoints (masked, read-only) |

Hardening: 5 s socket timeout, 64 KiB body cap, `Content-Type:
application/json` required on POST, 32-request concurrency semaphore (429),
`Host` allowlist and `Origin` rejection, no raw exception text to clients.
Non-loopback binds are refused unless `--allow-non-loopback` is passed.

## Policy files

A TOML policy (`--policy`) is validated strictly and evaluated as a pure
function; violations are deterministically ordered and hashed. Example
(`contrib/policies/local-strict.toml`):

```toml
version = 1
privacy_tier = "local_only"          # refuses remote hosts, URLs, --hf-repo, remote env vars
deny_by_default = true
allowed_precisions = ["fp16", "int8_dp4a"]
denied_precisions = ["fp8", "bf16"]
allowed_model_roots = ["models"]     # checks workload path + every -m/--lora/... in argv
allow_missing_dtypes = false         # deny_by_default refuses empty requires_dtypes
allowed_engines = ["llama", "vllm"]
allowed_flags = ["-m", "--host", "--port", "--ctx-size", "--n-gpu-layers"]
# Policy v2 (optional): pin model and engine binary SHA-256 digests
# allowed_model_sha256 = ["<64-char sha256>"]
# allowed_binary_sha256 = ["<64-char sha256>"]
max_temp_c = 80.0
max_projected_temp_c = 84.0
allow_host_ram_offload = true
max_host_ram_offload_gib = 96.0
require_flash_attn_for_ctx_over = 32768
```

What it enforces: `local_only` scans `--host`, URLs, repo flags and the named
environment variables; `allowed_model_roots` uses `os.path.realpath()` and
rejects `..` and escaping symlinks for every model path in argv and the
workload; precision denylists/allowlists; thermal ceilings on selected GPUs;
FlashAttention threshold; RAM-offload allow/cap. What it does not do: stop a
process from opening a network socket, follow symlinks safely after the check
(userspace TOCTOU), or replace OS isolation. A denial exits `2` and never
touches lease or cooldown files.

## Audit receipts (signed, tamper-evident)

`--receipt-out receipt.json` writes canonical JSON (`0600`, atomic replace);
`--receipt-out receipts.jsonl` appends to a hash-chained log with `O_APPEND`
under `flock`. Receipts contain masked topology (`dev-<hash>` aliases, PCI
hidden), scrubbed argv, placement summary, policy decision, lease pre/post
hashes, `seq`, `fencing_epoch`, and `key_id` (a short fingerprint derived from
the HMAC key, never the key). Set `SILICON_SCHED_RECEIPT_KEY` to attach an
HMAC-SHA256 `signature`; the supervised child never receives that environment
variable.

```json
{
  "schema_version": "1.1",
  "seq": 1,
  "fencing_epoch": 1,
  "receipt_id": "rcpt-ea0bd093d2524d23",
  "timestamp_utc": "2026-12-23T18:51:04Z",
  "prev_receipt_hash": null,
  "key_id": null,
  "policy_hash": "9ebaa9ca67ded4268f2dd3b954fdf374da98ebdb6078b88a5d40e558973e9860",
  "policy_decision": {"allowed": true, "violations": [], "policy_hash": "9ebaa9ca..."},
  "topology_hash": "48804b3a0cbfeea22cc86891b9b32d0a006d1bcde19c81ffc3511470ba85082f",
  "workload_preset": "image-gguf-safe",
  "engine": "llama",
  "emitted_argv": [],
  "placement_summary": {"mode": "single_gpu", "selected_aliases": ["dev-5171d057"]},
  "lease_pre_hash": null,
  "lease_post_hash": null,
  "exit_code": 0,
  "duration_s": 0.0,
  "receipt_hash": "d7e1debe78b0d67aba5e4ad7bc1666a51209a3906b06fb7623c09c7e80a149b0"
}
```

```text
$ silicon-sched verify-receipt receipt.json --json
{"authenticated": false, "errors": [], "ok": true, "receipts_checked": 1,
 "signatures_verified": 0, "unsigned_receipts": 1, "last_hash": "d7e1…"}

$ silicon-sched verify-receipt receipts.jsonl --require-signature \
    --expected-count 12 --expected-tail-hash <externally recorded sha256>
```

`ok: true` with `authenticated: false` means the hash chain is intact but no
signature was verified. `--require-signature` turns unsigned receipts into a
failure (exit 2). `--expected-count` and `--expected-tail-hash` are the only
way to detect tail truncation; store them somewhere the host cannot rewrite.
`replay` re-runs the recorded masked topology/workload through the current
scheduler and optional policy and prints a drift diff with zero lease or
cooldown mutation.

## CLI reference

| Command | Purpose |
| --- | --- |
| `silicon-sched probe [--mock FILE] [--json] [--show-uuids]` | Read-only multi-vendor probe or topology load; reports probe errors/warnings separately |
| `silicon-sched plan [WORKLOAD] [--from-gguf PATH] [--ctx N] [--cache-type-k T] [--cache-type-v T] [--workload-id ID] [--calibration PATH] [--no-calibration] [--compute-buffer-mib N] [--context-overhead-mib N] [--allow-cpu-offload] [--topology FILE] [--store PATH] [--explain] [--json] [--emit-cmd] [--engine llama\|sdcli\|vllm] [--policy FILE] [--receipt-out PATH]` | Deterministic placement, optional GGUF-derived budget/calibration, policy gate and audit receipt |
| `silicon-sched explain [WORKLOAD] [--from-gguf PATH] [--ctx N] [--cache-type-k T] [--cache-type-v T] [--workload-id ID] [--calibration PATH] [--no-calibration] [--compute-buffer-mib N] [--context-overhead-mib N] [--allow-cpu-offload] [--topology FILE] [--store PATH] [--json]` | Per-device score breakdown, VRAM budget, exact rejection reasons, advice |
| `silicon-sched emit-cmd [WORKLOAD] [--engine llama\|sdcli\|vllm] [--binary llama-server\|llama-cli] [--probe-engine] [--engine-cache PATH] [--model PATH] [--host H] [--port N] [--allow-mixed-vendor] [--policy FILE] [--receipt-out PATH] [--json]` | Generate an engine command with device-visibility prefix; `--engine vllm` is single-GPU only; `--probe-engine` filters to flags advertised by the probed binary (exit 2 on refusal/policy denial) |
| `silicon-sched run [WORKLOAD] [--topology FILE] [--live-telemetry] [--containment auto\|systemd\|cgroupfs\|none] [--memory-max-mib N] [--pids-max N] [--cpuset-cpus CPUS] [--queue] [--queue-timeout S] [--queue-db PATH] [--auto-port] [--port-range START-END] [--port-store PATH] [--ready-url URL] [--ready-timeout S] [--dry-run] [--telemetry PATH] [--env-pass KEY] [--allow-mixed-vendor] [--policy FILE] [--receipt-out PATH] -- <cmd...>` | Supervised run: lease, durable queueing, cgroup containment, lease-scoped `{port}` allocation, loopback HTTP readiness, process-group cleanup, fail-closed telemetry, receipt |
| `silicon-sched queue status [--db PATH] [--json]` / `queue cancel <ID>` | Inspect head/counts/entries or cancel a still-queued entry (durable SQLite WAL queue) |
| `silicon-sched comfyui submit WORKFLOW.json [--url URL] [--timeout S] [--poll-interval S] [--no-wait] [--json]` | Loopback ComfyUI adapter: `POST /prompt` + poll `/history/<id>` (no upload/auth/websocket) |
| `silicon-sched lease acquire [WORKLOAD] (--pid PID \| --hold) [--timeout S]` | Acquire a lease for an existing owner PID, or block holding it until SIGINT/SIGTERM |
| `silicon-sched lease status\|release\|reap` | Lease store inspection/maintenance |
| `silicon-sched lease migrate [--store PATH] [--json]` | Back up (`<store>.v<from>.bak`, 0600) and atomically upgrade a legacy lease store (v0/v1) to the current schema; idempotent |
| `silicon-sched verify-receipt <PATH> [--require-signature] [--public-key HEX] [--expected-count N] [--expected-tail-hash SHA256] [--json]` | Verify hash, chain, seq, optional HMAC/Ed25519 signature and truncation anchors (exit 0/2) |
| `silicon-sched keygen --out PATH [--json]` | Generate a 0600 Ed25519 receipt/anchor signing seed file; prints only the public key |
| `silicon-sched anchor create --log PATH [--anchors PATH] [--key-file PATH] [--json]` / `anchor verify --log PATH [--public-key HEX] [--require-signature] [--json]` / `anchor list --anchors PATH [--json]` | Append-only transparency anchors of receipt log tails; verify prefix tails, truncation and signatures |
| `silicon-sched metrics [--format prometheus\|json\|otlp] [--store PATH] [--queue-db PATH] [--port-store PATH] [--policy FILE] [--containment]` / `export-metrics --endpoint URL [--allow-non-loopback]` | Redacted count-only metrics in Prometheus text, JSON snapshot or OTLP JSON; optional OTLP/HTTP JSON push |
| `silicon-sched mcp [--store PATH] [--queue-db PATH] [--policy FILE]` | Read-only stdio MCP server (JSON-RPC 2.0) with plan/emit_cmd/lease_status/queue_status/doctor/verify_receipt/metrics tools |
| `silicon-sched replay <RECEIPT.json> [--policy FILE] [--json]` | Offline replay + deterministic drift diff |
| `silicon-sched doctor [--store PATH] [--fix] [--containment] [--engines] [--engine-cache PATH] [--json]` | Store health: stale/reused/boot-mismatched leases, live fences, corruption, orphan temps, lock filesystem; `--containment` reports enforcement backends; `--engines` reports detected engine binaries + flag-cache state |
| `silicon-sched calibrate\|stats --telemetry PATH [--window N] [--commit] [--calibration PATH] [--json]` | Telemetry summary and reserve/thermal suggestions; `--commit` merges observed workload peaks into the local calibration state (0600, atomic) |
| `silicon-sched demo [--json]`, `simulate [--json]` | Synthetic scenarios (no live hardware/state) |
| `silicon-sched serve [--host 127.0.0.1] [--port 11490] [--policy FILE] [--allow-non-loopback]` | Hardened loopback HTTP API |

### Exit-code contract (for shell wrappers)

| Code | Meaning |
| --- | --- |
| `0` | OK |
| `2` | Admission rejected, hard-guard refusal, or policy denial |
| `3` | Lease store busy (lock timeout) or supervised run timeout |
| `4` | Config / input error (bad args, workload, config, missing tool) |
| `1` | Other error (doctor found issues, simulation proof failed, unexpected runtime error) |

With `--json`, handled errors are emitted on stderr as
`{"ok": false, "exit_code": <n>, "error": "<message>"}`.

### Built-in workload profiles

| Preset | Kind | Envelope | Notes |
| --- | --- | --- | --- |
| `agent-64k` | llm | 13000 MiB, ctx 65536, fp16, `preferred_mem_class=hbm` | q8_0 KV cache; `prefer_flash_attn` → `--flash-attn on` when supported, omitted with warning otherwise; long-prompt MTP off with PP warning |
| `coding-fast-mtp` | llm | 8000 MiB, ctx 16384, fp16, q8_0 KV | short-prompt profile: `--spec-type draft-mtp` enabled |
| `image-gguf-safe` | image | 9000 MiB, single GPU, fp16 | capacity headroom favors large-VRAM cards; carries `sd-cli` defaults (1024×1024, 25 steps, cfg 6.5) |
| `moe-ram-offload` | moe_hybrid | 90000 MiB, `allow_cpu_offload=true`, `n_cpu_moe=24` | oversized MoE → GPU+RAM offload + AVX-512 warning |

Workloads may also be JSON/YAML files or inline JSON objects. Unknown fields
are rejected loudly. Optional fields `prefer_flash_attn`, `kv_cache_vram_mib`,
`compute_buffer_mib`, `image_width/height/steps/cfg_scale/output` tune command
emission and the explanation budget.

### TOML config

```toml
[defaults]
preset = "agent-64k"              # used when no workload argument is given
store = ".state/leases.json"      # default lease store path
horizon_min = 10.0                # thermal projection horizon
# telemetry = ".state/telemetry.jsonl"

[devices."GPU-synth-v100-16g"]    # keyed by topology device uuid
reserve_mib = 2048
max_temp_c = 70.0

[devices."GPU-synth-rtx3060-12g"]
excluded = true
```

Unknown keys, unknown presets, unknown device uuids, and bad types are config
errors (exit 4). See [`examples/config.toml`](examples/config.toml).

## Telemetry & calibration (opt-in, non-mutating)

- `silicon-sched run ... --telemetry PATH` appends JSONL records with
  timestamp, workload id, device class, hashed alias, peak VRAM/temperature,
  peak thermal slope and optional observed PP/TG tok/s.
- Never recorded: raw UUIDs, PCI addresses, hostnames, prompts, model paths,
  or secrets.
- `calibrate` / `stats` only reads the JSONL and prints p50/p95 summaries and
  suggestions. It never edits configs or touches cooldown files.

## Known limitations (v0.5.x)

- **No queue, preemption or fairness.** `priority` is stored for audit only.
  Use Slurm/GPUStack/Ray when you need a real scheduler.
- **Containment is cgroup-only.** `run` can place a job in a cgroup v2 scope
  (`systemd --user` transient service or a delegated cgroupfs subtree) and kill
  every process in it, with optional `MemoryMax`/`TasksMax`/`AllowedCPUs`.
  This is not a full sandbox: there is no seccomp, user/mount/network/PID
  namespace, filesystem confinement, rlimits, NUMA pinning, device cgroup, or
  power cap. `cgroupfs` attachment happens immediately after spawn (tiny race
  before the child is moved), requires write delegation from systemd, and
  records resource-limit warnings if controllers cannot be enabled. `auto`
  falls back to the first available backend and warns; check
  `doctor --containment`.
- **Queue is local and non-preemptive.** SQLite WAL queue is single-host and
  requires a local filesystem (no NFS/network FS); it never preempts a running
  lease. Priority is rank + FIFO sequence only, with bounded exponential
  backoff for the head; `--queue-timeout` uses the monotonic clock per boot.
  Queue entries are marked abandoned when the owner PID dies or the boot
  changes; they are not persisted across a reboot as runnable work.
- **Port and readiness helpers are loopback userspace.** `--auto-port` reserves
  from a 0600 flock-protected JSON store keyed by lease/PID and probes a
  `127.0.0.1` bind immediately before returning (small TOCTOU window before
  the child binds); reservations are released only after the process tree is
  gone. `--ready-url` accepts loopback http(s) only and treats non-2xx/timeouts
  as not ready. The HTTP API remains frozen as-is (no new endpoints in v0.8).
- **Adapters are thin.** vLLM is single-GPU only (`vllm serve`; no tensor
  parallel, no offload) and derives `--gpu-memory-utilization` from the
  budget. ComfyUI adapter is loopback-only with no auth, upload or websocket;
  it submits API-format workflow JSON and polls `/history/<id>`.
- **Policy hash checks are TOCTOU like path checks.** `allowed_model_sha256` /
  `allowed_binary_sha256` hash files in Python before exec; the engine reopens
  them itself. When the policy sets them, unreadable/missing files fail closed;
  the binary hash is enforced whenever argv is present (emit/pre-spawn), not at
  argv-less plan time.
- **Port checks are only in `run --auto-port`.** `emit-cmd` emits the requested
  `--port` without checking whether another process or lease is using it; use
  `run --auto-port --port-range ...` for lease-scoped allocation and
  `--ready-url` to confirm the server came up.
- **Provenance scope.** Ed25519 is a pure-stdlib RFC 8032 implementation that is
  not constant-time; it is intended for explicit offline/local signing and
  public verification, not as a general crypto library. Ed25519 verification
  counts as authenticated only with a pinned public key (embedded keys are
  checked for substitution but never trusted alone). If the seed file is
  present on the host while it is compromised, signatures made there are not
  trustworthy; keep the seed off-host and sign explicitly. Anchors are local
  append-only files: they detect truncation/rewrites only if a copy is kept
  off-host or externally timestamped. Metrics export counts only; MCP is
  read-only over stdio without authentication (local process trust) and does
  not expose execution or file paths. The publish workflow never auto-publishes
  (manual dispatch, `publish=false` by default) and requires PyPI trusted
  publisher setup.
- **Model budgets are derived estimates, not measurements.** `--from-gguf`
  parses GGUF v2/v3 headers and computes weights from tensor type
  bits-per-weight approximations (e.g. Q4_K ≈ 4.5 bpw) plus KV cache, a 5%
  compute buffer and a conservative context-overhead allowance. It does not
  model backend allocator fragmentation, graph/cuda-graph buffers, vision
  towers/MMProj, or per-driver context overhead; measure with telemetry and use
  `calibrate --commit` (keyed by workload id) to raise budgets from observed
  peaks. GGUF v1, unknown ggml tensor types and missing required metadata fail
  closed. Engine probing executes the engine binary with `--version/--help`
  (opt-in `--probe-engine` / `doctor --engines`); flag parsing is textual and
  best-effort across engine versions.
- **Single-shot probes cannot measure a thermal slope.** `probe` reports
  `temp_slope_c_per_min: null`. Slope-aware projection only exists inside a
  supervised run (rolling least-squares over the last 60 s, 2-minute horizon).
  A `run --topology FILE` uses the file as the hardware model and does not
  probe live telemetry unless `--live-telemetry` is passed, so file-topology
  runs get lease + process-group supervision but no thermal/reserve trips.
- **Hardware tables are conservative baselines, not benchmarks.** AMD/Intel
  tables and `rocm-smi`/`xpu-smi` parsers are untested against every vendor
  release. Unknown NVIDIA names warn and score with conservative defaults.
  Apple unified memory is a 75% estimate (`memory_model=unified_estimated`).
- **`llama.cpp` / `sd-cli` flag churn.** No binary version probing yet:
  `--flash-attn on`, `--cache-ram`, `--spec-type draft-mtp`, `--n-cpu-moe`,
  `--split-mode`, `--tensor-split` are emitted for recent builds. Check
  `llama-server --help` / `sd-cli --help` on your pinned versions. `sd-cli`
  flags follow current stable-diffusion.cpp and are untested here against a
  real binary.
- **`--tensor-split` is a layer proportion**, computed from usable VRAM ×
  headroom, not from layer shapes; P2P is either `nvlink`, `pcie`, or
  `no_p2p` (a single coarse penalty that does not model PCIe width/generation).
- **Policy TOCTOU.** Model path checks run in Python before `exec`; the engine
  reopens paths itself. `local_only` is an argv/env linter, not a network
  firewall.
- **Receipts are self-attested.** Same-host HMAC proves integrity against a
  party without the key; root or a compromised host can forge or delete the
  log. No Ed25519/off-host signing, no external anchor.
- **Lease store assumptions.** Local filesystem with working `flock`;
  NFS/FUSE-class mounts are refused unless `allow_unreliable_fs=True`. PID
  identity (`boot_id` + start time) and monotonic TTL are Linux-specific;
  other platforms fall back to PID existence and wall-clock TTL. A lease is
  advisory: a surviving process can still use the GPU after its lease is
  reaped (no hardware fencing).
- **HTTP server is single-host stdlib.** Fine on loopback for a cooperative
  user; do not expose it without `--allow-non-loopback` plus your own proxy/auth.
- **Cgroup/power/runtime gaps** mean "reserve breach" uses the admitted budget
  plus a 1 GiB hysteresis on whole-GPU used memory; a noisy co-tenant can
  still cause a false trip.

## Development

```bash
pip install -e ".[dev]"
bash scripts/verify_all.sh       # ruff check, ruff format --check, mypy --strict, pytest (coverage >= 85%), privacy scan
bash scripts/verify_package.sh   # build wheel + sdist, SHA256SUMS, fresh-venv install smoke
```

Zero runtime dependencies — Python 3.11+ standard library only. JSON and a safe
YAML subset are parsed in-tree (`mini_yaml.py` is still used for `.yml`
topologies).

## License & citation

MIT — see [`LICENSE`](LICENSE). Citation metadata is in
[`CITATION.cff`](CITATION.cff). Security policy: [`SECURITY.md`](SECURITY.md).
Contributions: [`CONTRIBUTING.md`](CONTRIBUTING.md). Release notes:
[`docs/RELEASE_NOTES_v1.1.0.md`](docs/RELEASE_NOTES_v1.1.0.md) (current),
[`docs/RELEASE_NOTES_v1.0.0.md`](docs/RELEASE_NOTES_v1.0.0.md),
[`docs/RELEASE_NOTES_v0.9.0.md`](docs/RELEASE_NOTES_v0.9.0.md),
[`docs/RELEASE_NOTES_v0.8.0.md`](docs/RELEASE_NOTES_v0.8.0.md),
[`docs/RELEASE_NOTES_v0.7.0.md`](docs/RELEASE_NOTES_v0.7.0.md),
[`docs/RELEASE_NOTES_v0.6.0.md`](docs/RELEASE_NOTES_v0.6.0.md),
[`docs/RELEASE_NOTES_v0.5.1.md`](docs/RELEASE_NOTES_v0.5.1.md) and
[`docs/RELEASE_NOTES_v0.5.0.md`](docs/RELEASE_NOTES_v0.5.0.md).
Field benchmarks: [`docs/mixed-gpu-zen2-moe-tuning.md`](docs/mixed-gpu-zen2-moe-tuning.md)
(turnkey scripts & systemd kit: [hardonia.store/p/mixed-gpu-local-llm-production-kit](https://hardonia.store/p/mixed-gpu-local-llm-production-kit)).
Compatibility/migration: [`docs/MIGRATION.md`](docs/MIGRATION.md).
Support matrix: [`docs/SUPPORT_MATRIX.md`](docs/SUPPORT_MATRIX.md).
Publishing/provenance: [`docs/PUBLISHING.md`](docs/PUBLISHING.md). Roadmap:
[`docs/ROADMAP.md`](docs/ROADMAP.md).
