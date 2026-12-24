# silicon-sched v0.8.0 — Release Notes

**v0.8.0 is the queue, policy v2, and serving-adapter release.** Jobs that
cannot be admitted can wait durably in a deterministic local queue; supervised
jobs can allocate a lease-scoped port and wait for a loopback health endpoint;
policy can pin model and engine-binary SHA-256; and emit-cmd/CLI gain
single-GPU vLLM and loopback ComfyUI adapters.

## What changed

### Durable admission queue (`queue.py`, `run --queue`, `queue` CLI)

- SQLite WAL queue (`queue.db`, `0600`, `busy_timeout`, `BEGIN IMMEDIATE`),
  one row per admission request: workload JSON, priority, owner PID + boot-id +
  start-time, state, monotonic deadline, attempts, backoff, lease id, reason.
- Deterministic ordering: priority rank (`interactive` → `image_burst` →
  `background` → `benchmark`) then FIFO `seq`. Only the head entry (owned by
  the calling process) may attempt admission, so later jobs cannot jump ahead.
- Denied heads stay head and back off exponentially (`0.2s × 2^(n-1)`, capped
  at 5s). `--queue-timeout` expires entries on the monotonic clock; dead/reused
  owner PIDs, boot changes and explicit `queue cancel <id>` move entries to
  terminal states (`abandoned`/`expired`/`cancelled`). No preemption.
- `run --queue [--queue-timeout S] [--queue-db PATH]`: on initial admission
  denial the runner submits an entry, waits (bounded sleep), retries as head,
  and marks the entry `completed`/`failed` when the supervised run ends.
- `queue status [--db PATH] [--json]` and `queue cancel <id> [--reason R]`.

### Lease-scoped port allocation (`ports.py`, `run --auto-port`)

- `run --auto-port [--port-range START-END] [--port-store PATH]`: reserves the
  first free/bindable loopback port from a flock-protected `0600` JSON store
  keyed by lease id + owner PID, substitutes `{port}` in argv and `--ready-url`,
  and releases the reservation only after the process tree/scope is verified
  gone. Stale reservations (dead/reused PID, boot change) are reclaimed.
- `port` is recorded in `RunResult`, `run --json` and optional receipts.

### Loopback HTTP readiness (`adapters.py`, `run --ready-url`)

- `run --ready-url http://127.0.0.1:{port}/health --ready-timeout S`: polls the
  loopback http(s) endpoint each supervision cycle; any 2xx means ready. If the
  deadline passes first the job is terminated with `stop_reason=readiness_failed`
  (exit 143, lease released). Non-loopback URLs are rejected before admission.

### Policy v2 (`policy.py`)

- Optional `allowed_model_sha256` (declared model path + every model-file flag
  in argv) and `allowed_binary_sha256` (argv[0] engine binary resolved via PATH
  or `base_dir`), validated as 64-char lowercase hex and enforced fail-closed
  when a file is missing/unreadable. Binary hashes apply whenever argv exists
  (emit/pre-spawn), not at argv-less plan time.
- `allowed_engines` accepts `vllm`; `policy_hash` now covers the new fields
  (policies without them keep working; hashes change).

### Single-GPU vLLM adapter (`codegen`)

- `emit-cmd --engine vllm` / `plan --emit-cmd --engine vllm` emits `vllm serve
  <model> --host --port --max-model-len --gpu-memory-utilization` with the
  selected GPU visibility env. Multi-GPU splits, GPU+RAM offload and image
  workloads are refused; `--gpu-memory-utilization` is derived from
  `(vram_required + reserve) / gpu_total` (capped 0.95) with a warning.
  `--probe-engine` refuses vllm serve flags.

### ComfyUI adapter (`comfyui.py`, `comfyui submit`)

- Loopback-only `POST /prompt` with `{prompt, client_id}` → `prompt_id`, then
  `GET /history/<id>` polling until completion (`status.completed`/outputs) or
  `status_str=error`; timeout enforced. CLI `comfyui submit WORKFLOW.json
  [--url URL] [--timeout S] [--poll-interval S] [--no-wait] [--json]`.
- No auth, upload or websocket; non-loopback URLs refused.

### HTTP API

- Frozen as-is in v0.8: no new endpoints; existing redaction/concurrency/
  loopback tests remain the gate.

### Docs

- README v0.8 section, CLI reference and limitations; SECURITY queue/ports/
  readiness/policy-v2/adapter notes; ARCHITECTURE modules + §12; ROADMAP v0.8
  shipped (next: v0.9 provenance/observability/ecosystem); CHANGELOG.

## Verification

- Full suite: **393 tests pass**, coverage **86.74%** (gate >= 85%).
- New `tests/test_queue_ports_serving.py` (19 tests): queue priority/FIFO,
  backoff determinism, owner-only attempts, expiry/abandon/cancel, CLI status/
  cancel, runner queue serialization + timeout expiry, auto-port substitution
  and receipt, port allocation/release/stale reclamation/exhaustion/corrupt
  store, readiness helpers + runner readiness failure/success, policy v2 model
  and binary hash allowlists (allow/deny/missing/plan-time), vLLM single-GPU
  emit + multi-GPU/image refusal + CLI + probe refusal, ComfyUI client/CLI/
  error/timeout paths, and the three-concurrent-jobs-on-three-GPUs CLI test
  (distinct ports, overlapping run windows, clean lease/port state, valid
  receipts).
- `ruff check`, `ruff format --check`, `mypy --strict src tests`, privacy scan,
  wheel/sdist build + isolated-venv smoke test, live `probe`, `doctor
  --containment/--engines` pass; three-GPU CLI integration test passed locally.
- CI / Release / CodeQL / Dependency Graph green on the tagged commit.

## Residual limitations

- Queue is single-host, local-filesystem SQLite, non-preemptive; priority is
  rank + FIFO only; entries do not resume as runnable work after a reboot
  (abandoned/expired on next prune).
- Port allocation uses a userspace reservation + bind probe with a short TOCTOU
  window before the child binds; readiness is loopback http(s) only.
- vLLM adapter is single-GPU only and its `gpu-memory-utilization` is derived,
  not measured; ComfyUI adapter is loopback-only without auth/upload/websocket.
- Policy hash checks share the userspace TOCTOU of path checks.
- Still no off-host Ed25519 receipts (v0.9), observability exporters, MCP
  server, or seccomp/namespaces (out of scope).
