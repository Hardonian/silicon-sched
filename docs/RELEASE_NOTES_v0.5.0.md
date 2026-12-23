# silicon-sched v0.5.0 — Release Notes

**v0.5.0 is a security and honesty remediation release.** Every P0 finding from
the external red-team review of v0.4.0 is either fixed in code with an executed
regression test or explicitly scoped down and renamed. The headline claims
"proof-carrying receipts", "crash-proof", "priority scheduler", and
"thermal-slope-aware" (for single-shot probes) were removed or narrowed to what
single-host userspace Python can actually guarantee.

## P0 remediation table

| Finding | Status | What changed |
| --- | --- | --- |
| P0-1 "Thermal-slope-aware" was false on live probes | **Fixed** | Single-shot `probe` reports `temp_slope_c_per_min: null` (never a fake `0.0`). Supervised runs compute a rolling 60 s least-squares slope and trip on projected temperature (`thermal_slope`). |
| P0-2 Supervision failed open on probe failure | **Fixed** | `ProbeOutcome` separates "no GPU" from "probe failed". Tools run in a daemon watcher thread with a hard join deadline; runner fails closed with `telemetry_lost` after 3 consecutive failures. `run --topology FILE` skips live telemetry by default (lease + process-group only) and opts in with `--live-telemetry`, so modeled topologies don't depend on the host's probe state. |
| P0-3 Receipt signing key inherited by child | **Fixed** | Child env is an allowlist; `SILICON_SCHED_RECEIPT_KEY` is never passed (even via `--env-pass`). |
| P0-4 "Proof-carrying" self-attestation, unsigned verify, tail truncation | **Fixed / scoped** | Renamed to signed audit log; `verify-receipt` reports `authenticated` separately from `ok`; `--require-signature` fails closed on unsigned receipts; schema 1.1 adds `seq`, `key_id`, `fencing_epoch`; `--expected-count`/`--expected-tail-hash` detect tail truncation; logs use true `O_APPEND`. Ed25519 off-host signing remains roadmap. |
| P0-5 `allowed_model_roots` ignored argv; `local_only` gaps; TOCTOU | **Fixed / scoped** | Every model/file path in argv is validated; `local_only` catches `--hf-repo`, `-hf`, `--hf-file`, `--model-url`, `--lora-url`, `host:port` and remote env vars; policy re-evaluated immediately before spawn. Userspace TOCTOU documented as a residual limitation (no `openat2` fd-passing). |
| P0-6 `deny_by_default` was a config lint | **Fixed** | Refuses empty `requires_dtypes` unless `allow_missing_dtypes`, disallowed engines (`allowed_engines`), and flags outside `allowed_flags`. |
| P0-7 Orphan grandchildren survived lease release; no fencing | **Fixed** | New session + `PR_SET_PDEATHSIG`, process-group SIGTERM→grace→SIGKILL, PGID survival verification before release (survivors keep the lease, `process_tree_survived`), `renew()` failure terminates (`lease_lost`). Per-device fencing epoch added. Kernel cgroups remain out of scope. |
| P0-8 Lease CLI dying PID, PID reuse, wall-clock TTL, lock fd | **Fixed** | `lease acquire` requires `--pid` or `--hold`; leases record `boot_id` + `/proc/<pid>/stat` starttime; TTL uses monotonic expiry on the same boot; lock file opened `O_CLOEXEC` with inode verification; readers take shared locks; NFS/FUSE-class filesystems refused by default. |
| P0-9 Cooldown invariant was vacuous | **Fixed** | Unhealthy releases set `cooldown_until`; `acquire()` reads active cooldowns and rejects cooled-down devices; retention capped at 200 markers; rejected admissions still never touch cooldown bytes/mtime/size/inode. |
| P0-10 API leaked raw UUIDs/PCI/commands, no Host/Origin checks | **Fixed** | Every endpoint masks identifiers and drops raw commands; strict `Host` allowlist and `Origin` rejection; 5 s timeout; 64 KiB body cap; JSON content-type required; 429 semaphore; JSON request logs; re-probing topology cache; no unauthenticated HMAC oracle. |
| P0-11 "Priority scheduler" overclaim | **Scoped down** | Docs, CLI help, and class docstrings now state priority is audit metadata only; there is no queue, wait list, or preemption. |
| P0-12 Multi-vendor containment missing | **Fixed** | `CUDA_VISIBLE_DEVICES`, `HIP_VISIBLE_DEVICES`+`ROCR_VISIBLE_DEVICES`, `ZE_AFFINITY_MASK` emitted by runner and `emit-cmd` (shell line carries the prefix); mixed-vendor refused unless explicit; Apple has no env mask and warns. |
| P0-13 Secrets leaked into receipts and lease store | **Fixed** | Expanded argv scrubber (API keys, tokens, Authorization/Bearer, URL credentials, prompts, secret shapes); leases store `command_hash` + sanitized `command_preview` only; legacy `command` migrates on read. |
| P0-14 "Crash-proof" claims and unstated filesystem failure modes | **Fixed / scoped** | "Crash-proof" removed from metadata/docs; local-filesystem `flock` assumptions stated; unreliable filesystems refused; lease is documented as advisory, not hardware fencing. |

## Tests and verification

- 336 pytest tests pass (25 new adversarial regressions in
  `tests/test_redteam_regressions.py`), coverage 89.03% (gate ≥ 85%).
- `ruff check`, `ruff format --check`, `mypy --strict src tests`, privacy scan,
  wheel/sdist build and isolated-venv smoke test all pass.
- New regression tests execute real subprocesses, real sockets, and real files
  for: env-key stripping, orphan grandchild cleanup, policy re-check before
  spawn, CLI `--hold`, `O_CLOEXEC` lock fd, monotonic TTL under a wall-clock
  jump, boot mismatch / PID reuse, cooldown admission + invariant, policy argv
  path checks, `local_only` repo/env flags, `deny_by_default`, unsigned receipt
  semantics, tail truncation anchors, secret redaction, hanging-probe timeout,
  `telemetry_lost`, slope trip, DNS-rebinding `Host`/`Origin` rejection,
  content-type/body-limit/429 handling, bearer-token HMAC verification, masked
  API payloads, and multi-GPU visibility prefixes.

## Residual limitations (honest)

- Receipts are self-attested; HMAC-SHA256 is same-host with a shared key. No
  Ed25519 off-host signing, no transparency log or external anchor.
- Userspace TOCTOU: model path checks happen before `exec`; the engine reopens
  the file itself.
- No kernel isolation: no cgroups v2, seccomp, namespaces, rlimits, NUMA/CPU
  affinity, power caps, or model unload; leases are advisory.
- Single host, no queue/preemption/fairness, no GGUF parsing (heuristic VRAM
  budget), no llama.cpp/sd-cli binary version probing, AMD/Intel/Apple tables
  are conservative unverified baselines.
- Truncation detection requires externally stored `--expected-count` /
  `--expected-tail-hash`; a log without anchors is only head/mid-tamper evident.
