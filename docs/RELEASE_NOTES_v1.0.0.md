# silicon-sched v1.0.0 — Release Notes

**v1.0.0 is the production single-host control-plane release.** It declares and
documents the 1.x compatibility/migration contract, states an honest support
matrix, closes the remaining operational gaps (lease store migration, API
Ed25519 verification, release provenance attestations, examples audit, p95
latency budget, randomized invariant + chaos tests), and gates everything
through `scripts/verify_release.sh`.

## What changed

### Compatibility and migration

- `docs/MIGRATION.md`: 1.x stability promise (CLI/exit codes, loopback API,
  policy schema 1, receipt schema 1.0/1.1, state format versions), upgrade and
  rollback procedure, v0.9→v1.0 change list.
- `silicon-sched lease migrate [--store PATH] [--json]`: under the exclusive
  store lock, validates leases/fences, writes a `0600` backup
  (`<store>.v<from>.bak`; legacy bare lists = v0), atomically rewrites store
  v2; idempotent on v2, refuses conflicting backups and corrupt/unsupported
  stores.
- `docs/SUPPORT_MATRIX.md`: Linux single-host supported; NVIDIA sm_60–sm_120
  matrix with reference mixed-arch scenarios; AMD/Intel/Apple explicitly marked
  matrix/probe-only and not hardware-validated; containment/engine/adapter
  tables.

### API and observability

- `POST /v1/verify-receipt` accepts
  `{"receipts": [...], "public_key": "<64-hex>"}` for pinned Ed25519
  verification without a bearer token (public data, no HMAC oracle). Unknown
  wrapper fields and non-string keys → 400; HMAC bearer-token path unchanged.
- Metrics snapshots are strictly count-only: queue `head` id removed from
  `/metrics` / `metrics` snapshot (use `queue status`).
- `run --json` includes `process_tree_alive` so callers can assert cleanup
  explicitly.
- `GET /v1/leases` / `/status` no longer expose the lease-store or cooldown
  filesystem paths (found by the v1.0 red-team live probe; masked snapshots
  now drop `store`/`cooldown_file`).

### Release engineering

- Tag release workflow now creates GitHub artifact attestations
  (`actions/attest-build-provenance` v4.2.2, commit-pinned) for `dist/*`
  alongside `SHA256SUMS.txt`; permissions `id-token: write`,
  `attestations: write` scoped to the build job.
- `scripts/verify_release.sh` = `verify_all.sh` + `verify_package.sh` +
  `audit_examples.sh` + `bench_plan.py --budget-ms 50`.
- `scripts/audit_examples.sh` exercises every bundled workload/config plus
  `explain`, `emit-cmd`, `demo`, `metrics`, `queue status`, `doctor`. The audit
  caught stale `llm-64k` preset references in the initial gate (fixed to the
  bundled workload path).
- `scripts/bench_plan.py`: deterministic `plan_placement` latency benchmark.
  Reference run on the development host: p95 ≈ 0.04 ms against the < 50 ms
  budget.

### Tests

- `tests/test_release_v1.py`: 40-case randomized placement/admission invariants
  (determinism, mode/selection rules, capacity bounds, lease allocations within
  usable VRAM, release cleanup); 300-iteration p95 latency budget; lease
  migration v1/bare-list/CLI/conflict/corruption/backup-mode tests; chaos
  checks for SIGKILL owner reaping, SIGSTOP owner still holding the lease, and
  wall-clock jump vs monotonic TTL expiry; API Ed25519 verification, wrapper
  validation and bearer-token gate; docs/scripts/workflow packaging checks.

## Verification

- Full suite: **421 tests pass**, coverage **86.70%** (gate >= 85%).
- `tests/test_release_v1.py` (14 tests):
- `ruff check`, `ruff format --check`, `mypy --strict src tests`, privacy scan,
  wheel/sdist build + isolated-venv smoke, examples audit, placement latency
  budget, live second-pass probes (process-tree cleanup, env/secret hygiene,
  policy edge cases, lease concurrency/inode/O_CLOEXEC/renew-failure/cooldown
  retention, telemetry hang fail-closed, receipts, HTTP hardening, codegen
  shell line/multi-GPU) pass.
- CI / Release / CodeQL / Dependency Graph green on the tagged commit.
- Release workflow creates build-provenance attestations for `dist/*`.

## Residual structural limits (honest)

- Single-host only; stdlib Python cannot provide kernel-level sandboxing
  (seccomp/namespaces), hard real-time guarantees, or protection against a
  compromised host/root while signing keys are present on it.
- Ed25519 is a pure-stdlib, non-constant-time RFC 8032 implementation for
  explicit signing/public verification; pin public keys and keep seeds off-host.
- Anchors are local append-only files; truncation evidence requires an off-host
  copy or external timestamp.
- Containment is cgroup v2 based (`systemd --user` scope or cgroupfs) with the
  documented post-spawn attach window; `none` remains an explicit opt-out.
- AMD/Intel/Apple hardware support is capability-matrix/probe only and not
  validated on physical hardware in this release.
- Telemetry probe timeouts/hangs fail closed as `telemetry_lost`; D-state
  kernel hangs can only be bounded by the probe timeout and lease/thermal
  supervision, not cured from userspace.
- PyPI publishing requires one-time trusted-publisher/environment setup and is
  manual (`publish.yml`, `publish=false` default).
