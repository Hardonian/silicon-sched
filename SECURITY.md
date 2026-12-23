# Security Policy

## Supported versions

| Version | Supported |
| --- | --- |
| `0.1.x` | Yes (current) |

## Reporting a vulnerability

Please **do not** open a public issue for security problems. Use GitHub's
private vulnerability reporting ("Report a vulnerability" in the Security tab
of the repository) so a fix can ship before details are public.

Include: affected version, a minimal reproducer, and the impact you observed.
You can expect an acknowledgement within a few days.

## Scope and threat model

silicon-sched is a **local, single-host coordination utility**. It is not a
security boundary between mutually hostile local users and it is not designed
for exposure to untrusted networks.

Security-relevant properties that are in scope and tested:

- **Loopback-only HTTP API.** `silicon-sched serve` binds `127.0.0.1` by
  default and refuses any non-loopback host unless `--allow-non-loopback` /
  `allow_non_loopback=True` is passed explicitly.
- **No command execution over HTTP.** `POST /plan` accepts only a workload JSON
  document; unknown fields (including anything resembling a command) are
  rejected with `400`, and there is no code path from HTTP input to process
  spawn.
- **No shell interpolation.** The probe invokes `nvidia-smi`, `rocm-smi`,
  `xpu-smi`, `sysctl`, `system_profiler`, and `lscpu` by argument list with
  `shell=False` and a 5-second timeout. The supervised runner and generated
  commands spawn by argument list, never through a shell.
- **Device identifiers are masked by default.** `silicon-sched probe` replaces
  raw device ids with synthetic `dev-<hash>` aliases; raw ids require
  `--show-uuids`.
- **Telemetry is opt-in and privacy-preserving.** The JSONL recorder stores
  only timestamps, workload ids, device classes, hashed aliases, and numeric
  metrics — never raw UUIDs, PCI ids, hostnames, prompts, model paths, or
  secrets. `calibrate` is read-only and never edits configs or cooldown files.
- **Config files are data, not code.** TOML is parsed with `tomllib` and a
  strict schema; unknown keys and unknown device uuids are rejected.
- **Read-only HTTP planning endpoints.** `/v1/plan` (GET query params or POST
  JSON) and `/v1/leases` only read the store; they never write leases, reap,
  or touch the cooldown file. Query parameters are allow-listed (`preset`,
  `workload`) and no endpoint reads arbitrary filesystem paths.
- **Tag release workflow is injection-safe.** `.github/workflows/release.yml`
  passes `github.ref_name` via `env:` (never interpolated into a shell/Python
  program), pins every action to a 40-character commit SHA, and declares
  `permissions: contents: read`. No publishing secrets are used.
- **Receipts contain no raw identifiers or secrets.** Receipts record devices
  as `dev-<8hex>` aliases, mask PCI addresses, redact home paths to `<home>`,
  and never include prompts, model contents, or signing keys. HMAC signing
  keys are read only from `SILICON_SCHED_RECEIPT_KEY`.
- **Receipt logs use atomic, owner-only writes.** Single-file and JSONL log
  writers use temp file + `fsync` + `os.replace`, `0600` permissions,
  `fcntl.flock` on a lock file, and validate the existing hash chain before
  appending (a tampered log is refused).
- **Policy paths are checked, not trusted.** `allowed_model_roots` rejects
  URL schemes, NUL bytes, `..` traversal components, and symlinks resolving
  outside the allowed roots. It is an evaluation-time check, not a process
  sandbox; use OS-level isolation for hostile workloads.
- **Verify/replay are offline.** `verify-receipt`, `replay`, `GET /v1/policy`
  and `POST /v1/verify-receipt` do not read arbitrary filesystem paths from
  requests, do not mutate lease/cooldown state, and do not contact the
  network.
- **Bounded request bodies.** The HTTP API reads at most 1 MiB per request.
- **Owner-only state files.** Lease store, cooldown file, and lock file are
  written with mode `0600` on POSIX systems, and store writes are atomic
  (temp file + `fsync` + `os.replace`).
- **No telemetry.** silicon-sched makes no network calls of its own and
  collects no analytics.

Out of scope:

- A local user who can write the lease store can forge or delete leases.
  Protect the state directory with normal filesystem permissions.
- The HTTP API has no authentication. Do not bind it to a non-loopback
  interface on an untrusted network; the explicit flag exists for trusted
  setups only.
- Denial of service by a local user filling the state directory or holding the
  lock file indefinitely.
- GPUs and drivers themselves.

## Hardening recommendations

- Keep the default loopback bind; use an SSH tunnel or a local reverse proxy
  with authentication if you need remote access.
- Point `--store` (or `SILICON_SCHED_STATE_DIR`) at a directory only your
  account can write.
- Run `silicon-sched doctor` periodically (or before maintenance) to catch
  stale leases and orphan temp files.
