# silicon-sched v0.6.0 — Release Notes

**v0.6.0 is the containment & identity release.** A lease release now means the
process tree is actually gone: jobs run inside cgroup v2 scopes, stale leases
with live scopes fence their devices, and receipts bind the containment scope,
binary hash and wait status.

## What changed

### cgroup v2 containment (`--containment`)

- `run` gains `--containment auto|systemd|cgroupfs|none` (default `auto`) plus
  `--memory-max-mib`, `--pids-max`, `--cpuset-cpus`.
- **systemd backend:** transient `--user` service unit
  (`systemd-run --unit=... --collect --wait --pipe --quiet`) with optional
  `MemoryMax`, `TasksMax`, `AllowedCPUs`; systemd owns the cgroup and kills
  every process in it. Exit codes and stdio are forwarded (`--wait --pipe`).
- **Environment trampoline:** the service runs `python -I -c <trampoline>
  <env-file> <cmd...>`; the trampoline reads the `0600` env file, deletes it,
  clears the user manager's environment and `execvpe`s the command with exactly
  the allowlisted child env. The systemd-run client gets only
  `XDG_RUNTIME_DIR` / `DBUS_SESSION_BUS_ADDRESS`; secret values never appear in
  argv.
- **cgroupfs backend:** creates `silicon-sched-<hex>` under a delegated
  writable cgroup v2 subtree, enables `memory`/`pids`/`cpuset` controllers when
  permitted (warns otherwise), writes limits, attaches the child immediately
  after spawn, and kills with `cgroup.kill` plus signal fallback.
- **`none` is explicit and warned.** `auto` falls back systemd → cgroupfs →
  none with a warning; explicit `systemd`/`cgroupfs` fail closed
  (`containment_failed`, exit 1, lease released).
- Executables are validated before spawn (`spawn_error`, exit 1) so a missing
  binary never leaves a scope or lease behind.

### Fencing and identity

- Leases record their containment reference; `LeaseManager.attach_containment`
  persists it after spawn.
- Stale leases whose containment scope still has live processes are **retained
  as fences**: `acquire()` returns `AdmissionDenied` with
  `fence_holder_alive:<uuid>` and advice to run `doctor --fix`; `reap()` keeps
  them; `doctor` reports `fence_holder_alive`; `doctor --fix` terminates the
  scope (`kill_ref`: `cgroup.kill` / `systemctl stop`) before reaping.
- `run` uses a pidfd (`os.pidfd_open` + `signal.pidfd_send_signal` on Linux)
  to signal the child without PID-reuse risk, and verifies PGID + scope
  liveness before releasing the lease.

### Receipts and API

- `run --receipt-out` records optional hashed fields: `containment`
  (backend/target/enforced/attached/limits/warnings), `binary` (`name`,
  `sha256`, `resolved`) and `wait_status` (`returncode`, `kind`, `signal`).
- `/v1/leases` strips the containment `root` path; the API payload for `run`
  includes `containment`, `binary` and `wait_status`.

### Doctor

- `doctor --containment` reports `effective` backend plus availability and
  reason for `systemd --user` and `cgroupfs`, in text and JSON, without
  changing host state.

## Verification

- Full suite: 350 tests pass, coverage 89.02% (gate >= 85%).
- New `tests/test_containment.py` covers capability detection, systemd argv
  construction/env trampoline, fake-cgroupfs lifecycle, real systemd execution
  with grandchild kill + env allowlist + timeout kill-all, stale-scope fencing
  through `acquire`/`reap`/`doctor --fix`, receipt binding, CLI and API
  redaction.
- `ruff check`, `ruff format --check`, `mypy --strict src tests`, privacy scan,
  wheel/sdist build + isolated-venv smoke test, live `probe` and
  `doctor --containment` pass.
- On the 3-GPU host: `effective` = `systemd`; a `run` job with a background
  grandchild leaves zero survivors; a stale lease with a live containment scope
  blocks admission with `fence_holder_alive` until `doctor --fix`.

## Residual limitations (unchanged or new)

- Containment is cgroup-based only: no seccomp, user/mount/network/PID
  namespaces, filesystem confinement, rlimits, NUMA pinning, power caps or
  device cgroup.
- `cgroupfs` attaches the child immediately after spawn (tiny race) and needs
  delegation from systemd; resource-controller setup may warn on restricted
  subtrees.
- `systemd` mode requires a reachable `systemd --user` manager.
- Receipts are still self-attested (same-host HMAC); Ed25519/off-host signing
  remains roadmap. No GGUF introspection, queue/preemption, or engine version
  probing yet (v0.7/v0.8).
