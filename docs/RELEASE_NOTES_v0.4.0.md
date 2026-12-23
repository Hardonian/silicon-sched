# silicon-sched v0.4.0 — Release Notes

Released: 2026-12-23

## Highlights

- **Proof-Carrying Policy Gate**: a deterministic TOML policy kernel
  (`--policy FILE`) that fails closed and exits `2` on denial. Supported rules:
  - `privacy_tier = "local_only"` — refuses cloud/non-loopback endpoints,
    remote model URLs, and remote URL/host references inside emitted argv.
  - `max_temp_c` / `max_projected_temp_c` — selected-GPU thermal ceilings.
  - `allowed_precisions` / `denied_precisions` — requested dtype allow/deny
    lists (with conflict validation).
  - `allowed_model_roots` — strict normalized prefix check that blocks `..`
    traversal and symlinks escaping an allowed root.
  - `allow_host_ram_offload` + `max_host_ram_offload_gib`.
  - `require_flash_attn_for_ctx_over` — requires FlashAttention on selected
    GPUs when `ctx_size` exceeds the threshold.
  - `deny_by_default` — locked-down mode requiring explicit allowlists and
    `local_only`.
  Violations are sorted deterministically (`rule`, `device_alias`, `message`),
  and the policy document hash (`policy_hash`) is recorded in every decision.
- **Replayable, tamper-evident receipts**: canonical JSON schema `1.0`
  (`receipt_id`, `timestamp_utc`, `prev_receipt_hash`, `policy_hash`,
  `policy_decision`, masked `topology_hash` + `topology_masked`, sanitized
  `workload`, `workload_preset`, `engine`, sanitized `emitted_argv`,
  `placement_summary` with selected aliases, score breakdown, VRAM budget and
  warnings, `lease_pre_hash` / `lease_post_hash`, `exit_code`, `duration_s`,
  `receipt_hash`, optional HMAC-SHA256 `signature`).
  - Devices are recorded as `dev-<8hex>` aliases with masked PCI; no raw GPU
    UUIDs, PCI BDFs, hostnames, license/home paths, prompts, or keys.
  - `SILICON_SCHED_RECEIPT_KEY` (env only) enables HMAC signing; the key is
    never written to receipts or printed.
  - Append-only JSONL `ReceiptLog` with `fcntl` lock, full existing-chain
    validation before append, atomic temp+fsync+replace writes, and `0600`
    permissions; single-file `.json` writer too.
- **Offline verification & replay**:
  - `silicon-sched verify-receipt <path>` verifies canonical SHA-256, chain
    continuity across JSONL logs, and optional HMAC (exit `0` valid, `2`
    tampered/mismatch, `4` missing input).
  - `silicon-sched replay <receipt.json> [--policy FILE]` re-evaluates the
    recorded masked topology + workload against current scheduler/policy and
    prints a deterministic drift diff; exit `0` no drift, `2` drift or
    tampered receipt. Never touches lease stores or cooldown files.
- **CLI / API wiring**:
  - `--policy` and `--receipt-out` on `plan`, `emit-cmd`, and `run`
    (`.json` single receipt, `.jsonl` hash-chained log).
  - Policy is evaluated before lease acquisition/spawn in `run`; denial exits
    `2` and leaves lease store + cooldown bytes/mtime/size/inode untouched.
  - `plan --json` reports overall `ok`, `placement_ok`, `policy_decision` and
    `policy_hash`; denied requests still write a receipt when requested.
  - `serve --policy` adds read-only `GET /v1/policy` and
    `POST /v1/verify-receipt` (receipt object, receipts list, or
    `{"receipts": [...]}`); `/v1/plan` applies the policy and returns
    exit-equivalent status. Loopback-only default preserved.
  - `demo` adds `policy-remote-endpoint-denied` and
    `receipt-chain-verified` scenarios (now 6 synthetic PASS steps).
- Example strict policy: `contrib/policies/local-strict.toml`.

## New CLI surface

- `verify-receipt <path> [--json]`
- `replay <receipt.json> [--policy FILE] [--json]`
- `plan|emit-cmd|run`: `--policy FILE`, `--receipt-out PATH`
- `serve`: `--policy FILE`
- New HTTP endpoints: `GET /v1/policy`, `POST /v1/verify-receipt`
- Exit codes unchanged: 0 ok, 2 admission/policy denial or receipt
  tamper/drift, 3 lease busy/run timeout, 4 config/input error, 1 other.

## Invariants preserved

- Failed-Admission Cooldown Invariant — policy denial leaves cooldown bytes,
  mtime, size, and inode untouched (covered by policy, run, API, and replay
  tests).
- Flock exclusivity, atomic JSON writes, dead-PID/TTL reaping.
- Runner `SIGTERM → grace → SIGKILL` cleanup and lease release in `finally`.
- Loopback-only `serve` binding guard; non-loopback refused unless
  `--allow-non-loopback`.
- Telemetry opt-in/alias-only and `calibrate` read-only.
- Privacy defaults: masked probe ids/PCI, synthetic repo fixtures, and no
  raw identifiers/host paths/keys in receipts or signing material.

## Verification snapshot

- `pytest` — all tests pass, coverage ≥ 85%.
- `ruff check .`, `ruff format --check .`, `mypy --strict src tests` clean.
- Privacy scan (GPU UUIDs, PCI BDFs, home paths, emails, tokens/API keys,
  private keys, non-loopback IPs, hostname) clean.
- Package smoke test: wheel + sdist build, checksums, fresh-venv install,
  `--help`, `--version`, `demo`, receipt generation + `verify-receipt` pass.
- Live masked `probe`, `demo`, `simulate` pass.

## Upgrade notes

- No runtime dependencies added; Python 3.11+ stdlib only (`tomllib`,
  `hashlib`, `hmac`, `fcntl`, `json`).
- Receipts store masked topology (`dev-<hash>` aliases) and sanitized model
  paths; replay cannot observe raw device identity or host-specific absolute
  paths by design.
- HMAC signatures verify integrity against a shared env key, not identity.
  Provide `SILICON_SCHED_RECEIPT_KEY` at write and verification time to
  require signature checks.
- Replay evaluates placements with an empty active-lease set; concurrent lease
  state is not embedded in receipts (only opaque pre/post hashes).
- Policy `max_temp_c` / `max_projected_temp_c` compare with `>=`; the Flash
  Attention threshold applies only when `ctx_size > threshold`.
