# Compatibility and migration (v1.0)

v1.0.0 marks the single-host control plane as production-ready. This document
is the contract for what stays stable in 1.x, how data formats are versioned,
and how to migrate from 0.x state.

## Stability promise (1.x)

- **CLI:** existing commands, their documented exit codes (`0/1/2/3/4/143`),
  and existing flags remain compatible. New flags/commands are additive.
  Removing or renaming a documented interface requires a deprecation note in a
  minor release and a major version bump.
- **Loopback HTTP API:** endpoints `/health`, `/healthz`, `/status`,
  `/v1/topology`, `/v1/leases`, `/v1/plan`, `/plan`, `/v1/policy`,
  `/v1/verify-receipt`, `/metrics` remain loopback-only with the same
  `Host`/`Origin`, body-cap and concurrency hardening. New endpoints are
  additive; response fields may gain new keys.
- **Policy files:** TOML `version = 1` remains the schema. Fields added in
  0.8 (`allowed_model_sha256`, `allowed_binary_sha256`, `vllm` in
  `allowed_engines`) are optional; existing files keep loading. Because
  `policy_hash` is computed over the full document, adding fields changed
  hashes for policies after 0.7; record the new hash instead of comparing
  across versions.
- **Receipts:** verifiers accept schema `1.0` and `1.1`. Schema `1.1` fields
  (`seq`, `key_id`, `fencing_epoch`) are additive. HMAC receipts remain valid;
  Ed25519 receipts carry `signature.alg = "ed25519"` and are authenticated only
  with a pinned public key. Do not mix HMAC- and Ed25519-signed receipts in one
  log if you want `--require-signature` verification with a single key: each
  scheme needs its own key material.
- **Static formats (versioned, fail closed on unknown versions):**
  - `leases.json` store: schema version `2` (readers accept legacy bare lists
    and version `1`; writers always write version `2`).
  - `cooldown.json`: version `1`.
  - `calibration.json`: version `1` (verified peaks; disposable but migration
    keeps it as-is).
  - `queue.db`: SQLite schema version `1` (local filesystem; entries are
    abandoned/expired across reboot).
  - `ports.json`: version `1` (reservations reclaimed when owner PID dies or
    boot changes).
  - `engine-capabilities.json`: keyed by binary SHA-256; safe to delete and
    regenerate (`emit-cmd --probe-engine`).
  - anchors JSONL: schema `1` (`seq`, `receipt_count`, `tail_hash`, optional
    Ed25519 signature).
  - config TOML: strict keys in `[defaults]` and `[devices.<id>]`; unknown keys
    are rejected (exit 4).

## Lease store migration

0.x stores may be bare JSON lists, version `1` documents, or version `2`
documents (written since containment/identity work). Migration is explicit and
reversible:

```bash
silicon-sched lease migrate --store /path/to/leases.json --json
# {"ok": true, "migrated": true, "from_version": 1, "to_version": 2,
#  "leases": 3, "backup": "leases.json.v1.bak"}
```

- The command takes the store lock, validates every lease record, writes a
  `0600` backup `<store>.v<from>.bak` (legacy bare lists use `v0`), then
  atomically rewrites the store as version `2` preserving leases and fencing
  epochs.
- Re-running on a version `2` store is a no-op (`migrated: false`).
- If a backup with the same name already exists with different content, or the
  store is corrupted, migration refuses (exit 4) without writing.
- Rollback: stop writers, copy `leases.json.v1.bak` over `leases.json`, verify
  with `silicon-sched lease status`.
- Running any other command against a legacy store is supported (readers
  accept it) and automatically writes version `2` on the next mutation; use
  `lease migrate` when you want the explicit backup first.

## Queue, ports and calibration

- Queue rows from a previous boot are marked `abandoned`/`expired` on the next
  prune; they are not resumed as runnable work. Safe to keep the DB; delete it
  only while no `run --queue` processes are active.
- Port reservations are coordination state, not security boundaries; stale
  owners are reclaimed automatically.
- Calibration state holds observed peak VRAM per workload id
  (`gguf:<stem>` or `--workload-id`); `plan --from-gguf` applies
  `max(derived, ceil(peak * 1.10))`. Corrupt state fails closed; remove the file
  to reset.

## v0.9 → v1.0 changes

- `POST /v1/verify-receipt` accepts the wrapper
  `{"receipts": [...], "public_key": "<64-hex>"}` for Ed25519 verification
  without a bearer token (public data, no HMAC oracle). Unknown wrapper fields
  are rejected with 400. A single receipt object or bare list keeps existing
  behavior.
- `GET /metrics` and `metrics` snapshots are count-only; the queue `head` id is
  no longer included in the metrics snapshot (use `queue status` for that).
- `lease migrate` and the release gate scripts are additive.
- GitHub Releases now include signed build provenance attestations
  (`actions/attest-build-provenance`) alongside `SHA256SUMS.txt`.

## Upgrade checklist

1. Back up state (`leases.json`, `cooldown.json`, `calibration.json`,
   `queue.db`, `ports.json`, receipt/anchor logs) with your normal host backup.
2. Install the new wheel/sdist; run `silicon-sched doctor` and
   `silicon-sched doctor --containment --engines`.
3. Run `silicon-sched lease migrate` if your store predates 0.6.
4. Re-run `verify-receipt` with your pinned key(s) and `anchor verify` against
   your off-host anchors copy.
5. Review `docs/SUPPORT_MATRIX.md` for hardware/engine claims that apply to
   your rig.
