# Security Policy

## Supported versions

| Version | Supported |
| --- | --- |
| `0.5.x` | Yes (current) |
| `0.4.x` and older | No |

## Reporting a vulnerability

Please **do not** open a public issue for security problems. Use GitHub's
private vulnerability reporting ("Report a vulnerability" in the Security tab
of the repository) so a fix can ship before details are public.

Include: affected version, a minimal reproducer, and the impact you observed.
You can expect an acknowledgement within a few days.

## Scope and threat model

silicon-sched is a **single-host, local, userspace coordination utility**. It is
not a security boundary between mutually hostile local users, not a sandbox,
and not designed for exposure to untrusted networks.

What v0.5.x actually enforces (each covered by tests):

- **Child environment allowlist.** `run` spawns with only `PATH`, `HOME`,
  `TMPDIR`, `LANG`, `LC_ALL`, `TERM`, `USER`, `LOGNAME` from the parent, plus
  explicit `--env-pass KEY` entries and the device-visibility variables. The
  receipt signing key can never be passed. `HF_TOKEN`, `HF_ENDPOINT`,
  `OPENAI_*`, `ANTHROPIC_*`, `AWS_*`, `LD_PRELOAD`, `LD_LIBRARY_PATH` are
  stripped unless explicitly opted in; remote endpoint/proxy variables are
  stripped when `privacy_tier = "local_only"`.
- **Process-group and cgroup containment.** Children start in a new session,
  request `PR_SET_PDEATHSIG` on Linux, and are terminated as a process group
  (`SIGTERM -> grace -> SIGKILL`). With `--containment auto` (default) or
  `systemd`, the job runs in a transient `systemd --user` service unit
  (`MemoryMax`/`TasksMax`/`AllowedCPUs` optional); with `cgroupfs`, in a child
  cgroup under a delegated writable cgroup v2 subtree using `cgroup.kill`.
  systemd services receive the allowlisted environment through a Python
  trampoline that reads a `0600` env file, deletes it, clears the user
  manager's environment and `execvpe`s the command. The lease is released only
  after the process group and containment scope have no live processes; a
  surviving tree keeps the lease and reports `process_tree_survived`. A failed
  lease renewal terminates the job. Stale leases whose containment scope is
  still alive stay in the store as fences (`fence_holder_alive`) and block
  admission until `doctor --fix` kills the scope.
- **Fail-closed supervision.** Probe failures and timeouts are distinct from
  "no GPU". `nvidia-smi` and other probes run under a hard join deadline in a
  watcher thread so a D-state hang cannot wedge the runner. Three consecutive
  telemetry failures stop the job with `telemetry_lost`. `run --topology FILE`
  does not probe live telemetry unless `--live-telemetry` is passed (lease +
  process-group supervision only), so a modeled topology is never silently
  bound to unrelated live GPUs.
- **Model parsing and engine probing.** `--from-gguf` reads only GGUF v2/v3
  header/metadata/tensor-info tables with bounded counts, strings and array
  lengths; malformed or unknown files fail closed and model bytes are never
  executed. `emit-cmd --probe-engine` and `doctor --engines` execute the
  user's engine binary with `--version`/`--help` under a hard 3 s timeout;
  capability caches and calibration state are `0600` atomic JSON and corrupt
  state fails closed (cache is treated as disposable and rewritten).
- **Queue, ports and readiness.** The admission queue is a `0600` SQLite WAL
  database (local filesystem; `busy_timeout`, `BEGIN IMMEDIATE` transactions);
  ordering is priority rank then FIFO sequence and only the head may attempt.
  Port reservations are a `0600` flock-protected JSON store keyed by lease/PID
  with stale-owner reclamation; the pre-return bind probe is userspace (TOCTOU
  window documented). `--ready-url` is loopback http(s)-only. Queue entries and
  port reservations are coordination state, not security boundaries.
- **ComfyUI adapter.** Loopback-only `POST /prompt` + `GET /history/<id>`
  client (stdlib urllib); no authentication, upload, websocket or non-loopback
  access. Workflows are submitted as given; server-side execution is the
  ComfyUI instance's responsibility.
- **Policy v2 hashes.** `allowed_model_sha256` / `allowed_binary_sha256` hash
  local files (SHA-256, streaming) before evaluation; unreadable/missing files
  fail closed when configured. Same userspace TOCTOU as path checks.
- **Ed25519 receipts, keys and anchors.** `keygen` writes a `0600` seed file and
  prints only the public key; `load_seed_file` rejects group/world-readable
  keys. Receipt/anchor signatures use pure-stdlib RFC 8032 Ed25519; verification
  reports authenticated only when the embedded public key matches a pinned
  `--public-key`/`SILICON_SCHED_RECEIPT_PUBLIC_KEY` (embedded keys are never
  trusted alone). Receipt key env vars (`SILICON_SCHED_RECEIPT_KEY`,
  `SILICON_SCHED_RECEIPT_ED25519_KEY_FILE`,
  `SILICON_SCHED_RECEIPT_PUBLIC_KEY`) are always stripped from child
  environments. Anchors (`anchors.py`) are `0600` append-only JSONL records
  `{seq, receipt_count, tail_hash}` under flock; `create` refuses broken/
  truncated logs and `verify` rejects logs shorter than the newest anchor.
- **Metrics and MCP.** `/metrics`, `metrics` and `export-metrics` expose only
  counts, versions, policy hash and containment backend (no workload ids,
  paths, hostnames or GPU identifiers); OTLP export requires loopback unless
  `--allow-non-loopback`. The stdio MCP server is read-only (no execution, no
  lease mutation, no file path arguments); stdout carries protocol JSON only.
- **Lease API redaction.** `GET /v1/leases` and `/status` mask GPU ids,
  fencing epochs, containment roots and command previews, and drop lease-store/
  cooldown filesystem paths (`store`, `cooldown_file`) — never exposed over
  HTTP. (Found and fixed by the v1.0 live-probe audit.)
- **Receipt verification API.** `POST /v1/verify-receipt` without a bearer token
  and without `public_key` strips signatures and performs structural verification
  only (no HMAC oracle). Supplying `public_key` verifies Ed25519 receipts only
  against that caller-pinned key; malformed keys fail verification, and wrapper
  objects with unknown fields or non-string keys are rejected (400). HMAC
  verification still requires the bearer token and the host key.
- **Secret scrubbing.** `--api-key`, `--hf-token`, `--token`, `--password`,
  `Authorization:` headers, `Bearer`/`Basic` tokens, URL `user:pass@`
  credentials, `-p`/`--prompt` values and known secret shapes are redacted from
  receipts and argv previews. Lease stores persist only `command_hash` and a
  sanitized `command_preview`; legacy `command` fields are migrated on read.
- **Policy gate (pre-exec lint).** `allowed_model_roots` checks the workload
  path and every model/file path in the argv (`-m`, `--model`, `--lora`,
  `--mmproj`, `--draft-model`, `--vae`, `--control-net`, ...) using
  `os.path.realpath()` and rejects `..` and escaping symlinks. `local_only`
  rejects non-loopback endpoints, remote URLs, `--hf-repo`/`-hf`/`--hf-file`/
  `--model-url`/`--lora-url`, and remote env vars. `deny_by_default` refuses
  empty `requires_dtypes` unless `allow_missing_dtypes = true`, disallowed
  engines, and flags outside `allowed_flags`. Policy is re-evaluated
  immediately before spawn.
- **Receipt integrity, not proof.** Receipts are a hash-chained, optionally
  HMAC-SHA256 signed (key from `SILICON_SCHED_RECEIPT_KEY`, never written)
  audit log with monotonic `seq`, `key_id` fingerprint, and `fencing_epoch`.
  Verification reports `authenticated` separately from `ok`;
  `--require-signature` fails closed on unsigned receipts;
  `--expected-count`/`--expected-tail-hash` detect tail truncation. Logs use
  `O_APPEND` under `flock` with `0600` files.
- **Loopback-only hardened HTTP API.** Default bind `127.0.0.1`, non-loopback
  refused without `--allow-non-loopback`. 5 s socket timeout, 64 KiB body cap,
  `Content-Type: application/json` required on POST, concurrency semaphore
  returning 429, strict `Host` allowlist and `Origin` rejection (DNS-rebinding),
  masked device identifiers and lease commands on every endpoint, 10 s
  re-probing topology cache with `probed_at`, structured JSON request logs, and
  no unauthenticated HMAC verification oracle (`POST /v1/verify-receipt` checks
  signatures only when `SILICON_SCHED_API_TOKEN` is configured and the request
  carries the bearer token).
- **No shell interpolation.** Probe tools and supervised commands are invoked
  by argument list with `shell=False`; generated commands are `shlex`-quoted.
- **Lease store hardening.** Lock file opened `O_CLOEXEC` with inode
  verification; temp files created `0600`; readers take a shared lock; leases
  record boot id + `/proc/<pid>/stat` start time and use monotonic TTL on the
  same boot; NFS/FUSE-class filesystems are refused unless
  `allow_unreliable_fs=True`.
- **No telemetry.** silicon-sched makes no network calls of its own and
  collects no analytics.

Explicit non-goals / out of scope:

- **Host compromise or root.** A local user who can write the state directory
  can forge leases; root can do anything, including forging receipts and
  reading the signing key from the environment.
- **Hostile child processes.** Containment is cgroup-based only: no seccomp
  filters, user/mount/network/PID namespaces, filesystem confinement, rlimits,
  NUMA pinning, power caps, or device cgroup. A deliberately hostile child can
  still ignore `CUDA_VISIBLE_DEVICES` or open its own network connections, and
  a hostile child that outruns the post-spawn `cgroupfs` attach (before it is
  moved into the scope) is not contained by that scope. `systemd` mode requires
  a reachable `systemd --user` manager; without it `auto` degrades to
  `cgroupfs` or `none` and warns.
- **Provenance is not a transparency service.** Ed25519 is a pure-stdlib,
  non-constant-time implementation intended for explicit signing and public
  verification, not a general crypto library; if the seed is on a compromised
  host, signatures made there are untrustworthy. Anchors only detect truncation/
  rewrites when a copy is kept off-host or externally timestamped. The MCP
  stdio server relies on local process trust (no auth layer) and is read-only;
  metrics are counts only. `publish.yml` is manual (`publish=false` default)
  and requires PyPI trusted-publisher + `pypi` environment setup. Release
  workflows create GitHub build-provenance attestations for `dist/*` alongside
  `SHA256SUMS.txt`; verify them with `gh attestation verify <file> -R
  Hardonian/silicon-sched`.
- **Admission/port coordination is userspace.** The SQLite queue, port store
  and readiness probe coordinate cooperating jobs on one host; they do not
  prevent a non-participating process from binding a port or starting GPU work.
  ComfyUI/vLLM adapters do not add sandboxing; the HTTP API remains frozen and
  loopback-only.
- **Userspace TOCTOU.** Model path checks happen before `exec`; the engine
  reopens paths itself. There is no `openat2`/fd-passing to external binaries.
- **Receipt provenance.** Same-host HMAC proves integrity to a holder of the
  key; it is not execution proof, identity, or non-repudiation. Ed25519
  off-host signing and external anchoring are roadmap, not shipped.
- **Denial of service** by a local user holding the lock or filling the state
  directory.
- **GPU drivers and hardware.**

## Hardening recommendations

- Keep the default loopback bind; use an SSH tunnel or an authenticated local
  reverse proxy for remote access.
- Point `--store` (or `SILICON_SCHED_STATE_DIR`) at a directory only your
  account can write; run `silicon-sched doctor` periodically.
- Run untrusted workloads under `systemd-run --scope` or in a container with
  `DeviceAllow=`/device cgroup restrictions.
- Store `--expected-count`/`--expected-tail-hash` anchors somewhere the host
  cannot rewrite if you rely on truncation detection.
