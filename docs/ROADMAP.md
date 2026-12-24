# silicon-sched roadmap

**North star:** the local GPU control plane for heterogeneous single-host AI
rigs — deterministic placement, kernel-enforced containment, model-aware
memory physics, engine-native supervision, and a verifiable audit trail.

**Not:** a cluster scheduler, a model server, a multi-tenant cloud platform, or
a security boundary against root.

Current state: v1.0.0 (production single-host control plane: placement planner
+ lease-managed supervised launcher with cgroup v2 containment, stale-scope
fencing, GGUF-derived VRAM budgets, calibration state, engine capability
probing, durable admission queue, lease-scoped port allocation, loopback
readiness checks, policy v2 hash allowlists, single-GPU vLLM / ComfyUI
adapters, pure-stdlib Ed25519 receipt signing, append-only transparency
anchors, Prometheus/OTLP metrics, a read-only stdio MCP server, explicit
store migration, a documented compatibility/support contract, randomized
invariant + chaos tests, a release gate with examples audit and p95 placement
latency budget, and release build-provenance attestations; stdlib runtime,
NVIDIA capability matrix, hardened loopback API, signed audit log).

Status: **v1.0.0 shipped** (production single-host). v2.0 fabric remains
exploratory with a default answer of "no"; see the kill criteria below.

## Strategy

**Wedge.** Mixed-architecture home labs and small private AI servers — a
Pascal P40, a Volta V100, an Ampere RTX 3060, and a lot of host RAM — where
Ollama heuristics and vLLM assumptions fail late and expensively, and where
Slurm / Kubernetes / GPUStack are too heavy to operate. Win this box class
before anything else.

**Moat.** Depth the generic tools do not have: capability/dtype refusals with
exact reasons, deterministic explainability, model-derived memory budgets,
containment that actually reaps process trees, engine-binary-aware codegen, and
receipts that are honest about what they prove. Moat compounds through
calibration data per rig and per engine build.

**Sequence.** Trust (containment, identity, provenance) → Truth (model physics,
telemetry, calibration) → Utility (queue, engine integration, serving polish)
→ Leverage (library, MCP, observability, distribution). No feature ships ahead
of a failing test that exercises the real failure mode.

**Principles.**
- One claim, one mechanism, one executable test. Claims that cannot be made
  true in single-host userspace are renamed or dropped.
- Stdlib-only core stays; optional extras (`[sign]`, `[metrics]`) must degrade
  cleanly to nothing.
- Kernel assistance (cgroup v2, pidfd, openat2) with honest fallbacks; never
  claim isolation the host cannot enforce.
- Determinism and explainability are part of the API contract.
- Every bet has a kill criterion.

## Release train

### v0.6 — Containment & identity (Q1 2027, 4–6 weeks)

Goal: a lease release means the resource is actually free.

- **cgroup v2 scope per job:** `systemd-run --user --scope` preferred
  (delegation-aware), direct cgroupfs fallback when delegated, `none` mode that
  says so. Enforce `MemoryMax`, `TasksMax`, `AllowedCPUs`, and device cgroup
  where the host permits.
- **pidfd + boot-id fencing:** acquisition checks that no prior cgroup/fence
  holder for the device is alive; fencing epoch written to leases and receipts.
  `kill -9` of the runner leaves zero processes in the job's scope.
- **Receipt binding:** record cgroup unit/path, binary SHA-256, `waitpid`
  status, process count at exit; scrub everything else.
- **Doctor:** `doctor --containment` reports which enforcement level is
  available and why.
- Exit tests: orphan grandchildren die; runner SIGKILL leaves no survivor;
  `SIGSTOP` + lease reap cannot double-book a fenced device.

### v0.7 — Model physics (Q1–Q2 2027, 4 weeks)

Goal: VRAM demand is derived, not typed in.

- **GGUF header parser (stdlib `struct`):** arch, `n_layer`, `n_head_kv`,
  `head_dim`, expert count/used, quant type, tensor size table; compute
  weights + KV (ctx × batch × cache type) + compute buffers; refuse when
  unparseable or when KV dims are guessed.
- **Calibration loop:** telemetry-observed peaks adjust per-model/runtime
  estimates in local state (`calibrate --commit`), never rewriting checked-in
  config silently.
- **Driver/context table:** measured CUDA context and overhead by
  (driver branch, arch, visible GPU count); query real `temperature.gpu.tlimit`
  and `power.limit`; simple thermal-capacitance projection from measured slope.
- **Engine probes:** `llama-server --help` / `--version` capability cache keyed
  by binary SHA-256; emit only verified flags; `sd-cli` probe behind an
  explicit `--engine-probe` guard; `doctor --engines` shows detected builds.
- Exit tests: predicted peak within ±10% for 5 real models on the V100/P40/3060
  rig; no unverified flag can be emitted for a probed binary.

### v0.8 — Queue, policy v2, serving (Q2 2027, 5 weeks)

Goal: more than one caller, more than one job, still deterministic.

- **Durable admission queue** (SQLite WAL in the state dir or append-only
  queue file): deterministic priority then FIFO, `wait` with timeout and
  cancellation, exponential backoff, no preemption in v0.8 (documented).
- **Policy v2:** engine allowlist from probed builds, model-root + optional
  model-hash allowlist, argv/env review, policy decision embedded in receipts;
  no claim of network isolation (that belongs to cgroup/BPF work).
- **Engine adapters:** llama-server readiness/health check, port allocation
  from a lease-scoped range, graceful unload; single-GPU vLLM adapter; ComfyUI
  `/prompt` + history adapter behind `--engine comfyui`. Adapters are thin and
  tested against pinned binaries.
- **API:** freeze HTTP as-is or move to unix-domain socket + bearer token;
  no new endpoints without tests and redaction review.
- Exit tests: three concurrent workloads queue and run on three GPUs without
  port collision; policy-bypass regression suite still green.

### v0.9 — Provenance, observability, ecosystem (Q3 2027, 4 weeks)

- **Ed25519 off-host signing** as optional extra (`cryptography` or libsodium
  binding): `keygen`, detached signature, verify with pinned public key;
  HMAC stays local-only; Sigstore/Rekor anchoring optional. Receipts gain
  monotonic checkpoints and a documented truncation model.
- **Observability:** optional Prometheus/OpenTelemetry exporter, structured
  JSON events, per-run metrics (wait time, peak VRAM, temp, tokens/s).
- **Agent-native surface:** stdio MCP server exposing plan/explain/leases/
  receipts/telemetry to Hermes and other agent runtimes; stable Python library
  API with typed JSON schemas.
- **Distribution:** PyPI trusted publishing, `uv tool`/`pipx` quickstart,
  systemd user units for `serve`/queue, reproducible wheels with SLSA
  provenance.
- Exit tests: offline verification with a pinned Ed25519 key and external
  checkpoint detects truncation; MCP client can plan, emit, run, and verify.

### v1.0 — Production single-host control plane (Q3–Q4 2027)

Gate everything: containment on by default, model-aware planning, queue,
engine probes, signing optional but honest, observability, migration policy
(store v3), property-based tests for placement invariants, chaos suite
(kill -9, SIGSTOP, clock jumps, OOM, D-state probes), p95 plan latency budget
(< 50 ms on the 3-GPU rig), documented support matrix (NVIDIA sm_60–sm_120;
AMD/Intel/Apple only where tested), security review v2, signed releases.

### v2.0 — Fabric (exploratory, 2028)

Only if real demand exists: read-only multi-node status/lease view and remote
receipt verification via NATS/SSH, plus exporters for Slurm/GPUStack/k8s
instead of competing with them. Default answer is no; the local rig remains
the product.

## Bleeding-edge bets and kill criteria

| Bet | Why it matters | Kill criterion |
| --- | --- | --- |
| cgroup v2 + pidfd fencing + openat2 fd-passing | The only real containment on a single host; unlocks honest "lease" and "sandbox-lite" claims | User-delegated cgroup v2 unavailable on target distros or breaks common setups → fallback `none`, do not ship partial claims |
| GGUF-native physics + per-rig calibration | Turns placement from a heuristic into a model; hardest for competitors to copy | Estimate error stays > 25% after 10 real runs → demote to advisory |
| Ed25519 off-host signing + transparency anchor | Makes receipts useful beyond the host that wrote them | Key management or dependency cost blocks normal CLI use → optional extra only |
| Engine capability probing by binary hash | Kills the "llama.cpp flag churn" adoption trap | Flag churn outpaces adapters over two minor releases → pin engine versions |
| eBPF / NVML per-process GPU memory | Real per-tenant accounting, not whole-GPU snapshots | Requires privileges users will not grant → NVML pmon via ctypes only |
| MCP / agent-native control plane | Distribution wedge for Hermes-style local AI labs | Latency or schema maintenance outweighs scripted CLI use → keep CLI |
| Formal placement invariants (property tests, optional Lean model) | Independent check of scheduler algebra | No bug class caught beyond property tests → keep offline only |
| Digital-twin scenario packs | Pre-purchase and migration "what fits" reports; also docs and demos | Users do not run it twice → delete from surface |

## Distribution and growth

- Make the first hour trivial: `uv tool install silicon-sched`, `probe`,
  `plan`, `emit-cmd`, `run`, `verify-receipt` — no server, no daemon.
- Publish a reproducible benchmark page with real V100/P40/3060 numbers:
  placement accuracy, containment behavior, flag-compatibility matrix.
- Integrations as credibility: llama.cpp/llama-server, llama-swap (plan a
  server instance), ComfyUI adapter, Ollama device pinning, systemd user units,
  a Hermes skill with the exact commands.
- Keep the comparison honest and current (`docs/COMPARISON.md`):
  `systemd-run --scope`, Slurm GRES, GPUStack, vLLM, llama-swap.
- Optional commercial layer (only after v1.0): paid policy/workflow packs and
  a "rig audit" report generator for small labs; never gate core safety.

## Risks and mitigations

- **Scope creep into scheduler/server** → stay single-host, queue is local and
  explicit; multi-host is v2 with a kill switch.
- **Engine and driver churn** → capability probes keyed by binary hash, pinned
  fixtures, adapter tests.
- **Unverified hardware claims** → experimental labels for AMD/Intel/Apple
  until tested on real hardware in CI or a lab runner.
- **Claim relapse** → every feature PR must update the claim → mechanism →
  test table; red-team review before each minor release.
- **Maintainer bandwidth** → small releases, 2–4 week windows, tests first;
  delete dead surface (`serve` if it stays unused, `demo`/`simulate` only as
  fixtures and docs).

## Metrics that decide the roadmap

- Orphan-process escapes after `run`: 0.
- Policy-bypass regression failures: 0.
- Placement accuracy: predicted vs observed peak VRAM within ±10%.
- False-refusal rate on real workloads: < 5%.
- Time from `probe` to a launched job on a fresh rig: < 5 minutes.
- Crash-recovery suite pass rate: 100%.
- External adoption signal: non-author installs/issues using the CLI without
  the author's rig assumptions.

## Next 90 days

1. **v0.6 containment sprint** — cgroup scope + pidfd fencing + receipt
   binding; chaos tests first.
2. **GGUF parser + budget model** — ship read-only `plan --from-gguf`, then
   calibrate on the 3-GPU rig's five models.
3. **Engine probe cache + llama-server health/port** — remove the last
   "guessed flags" and fixed-port traps.
4. Publish v0.6 and v0.7 with a real benchmark artifact; re-run the red-team
   checklist before each tag.
