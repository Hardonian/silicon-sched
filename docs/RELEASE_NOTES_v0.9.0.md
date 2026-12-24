# silicon-sched v0.9.0 — Release Notes

**v0.9.0 is the provenance & ecosystem release.** Receipts can be signed with
Ed25519 using a key kept off-host and verified with a pinned public key;
append-only anchors detect tail truncation and history rewrites; redacted
Prometheus/OTLP metrics and a read-only stdio MCP server expose the control
plane to local observability and agent tooling; and a manual trusted-publishing
workflow documents PyPI + SLSA-style build provenance.

## What changed

### Ed25519 receipts (pure stdlib, RFC 8032)

- `ed25519.py`: standalone Ed25519 sign/verify/public-key derivation over
  extended twisted Edwards coordinates with SHA-512, strict scalar/point
  validation, and 0600 seed-file helpers. Correctness pinned to RFC 8032 test
  vectors. Runtime dependencies remain empty.
- `sign_receipt(receipt, key=None, ed25519_seed=...)`: Ed25519 signs canonical
  receipt JSON without `signature`, sets `key_id` from the public key
  fingerprint, recomputes `receipt_hash`, and embeds
  `signature={alg:"ed25519", value, key_id, public_key}`. HMAC-SHA256 remains
  unchanged.
- `ReceiptLog` signs with Ed25519 when
  `SILICON_SCHED_RECEIPT_ED25519_KEY_FILE` names a 0600 seed file (precedence
  over HMAC); unreadable/loose keys fail closed. All receipt key env vars are
  always stripped from supervised child environments.
- `verify-receipt --public-key HEX` / `SILICON_SCHED_RECEIPT_PUBLIC_KEY`
  verifies Ed25519 receipts only when the embedded public key matches the
  pinned key; Ed25519 receipts without a pinned key are reported invalid/
  unauthenticated. `keygen --out PATH` creates a 0600 seed without overwriting
  and prints only the public key + key id.

### Transparency anchors (`anchors.py`, `anchor` CLI)

- `anchor create --log receipts.jsonl [--anchors PATH] [--key-file PATH]`
  appends a `{schema_version, seq, timestamp_utc, receipt_count, tail_hash}`
  record (optionally Ed25519-signed) under flock + `O_APPEND` + fsync (`0600`).
  It refuses empty/broken logs and logs truncated or rewritten relative to the
  newest anchor.
- `anchor verify --log ... [--public-key HEX] [--require-signature]` validates
  the receipt chain, each anchor's prefix tail, ascending counts, log
  truncation (`receipts < newest receipt_count`), unanchored trailing receipts,
  and signatures (pinned key required). `anchor list` prints/serializes anchors.

### Metrics (`metrics.py`, `/metrics`, `metrics`, `export-metrics`)

- `collect_metrics` gathers a count-only redacted snapshot: leases
  active/stale/total + cooldown markers, queue counts by state, reserved port
  count, policy hash and optional containment backend. No workload ids, paths,
  hostnames or GPU identifiers.
- `render_prometheus` emits Prometheus text 0.0.4 with escaped labels;
  `build_otlp_metrics` builds an OTLP/HTTP JSON `ExportMetricsServiceRequest`;
  `export_otlp` posts it (loopback-only unless `--allow-non-loopback`).
- CLI `metrics --format prometheus|json|otlp`; CLI `export-metrics --endpoint
  URL`; loopback API `GET /metrics` uses the same snapshot and existing
  Host/Origin/semaphore hardening (redaction test asserts paths/GPU names do not
  appear).

### Read-only stdio MCP server (`mcp.py`, `silicon-sched mcp`)

- Newline-delimited JSON-RPC 2.0 on stdin/stdout: `initialize` (protocol
  `2025-06-18`/`2025-03-26`/`2024-11-05`, tools capability),
  notifications without responses, `ping`, `tools/list`, `tools/call`.
- Seven read-only tools: `plan`, `emit_cmd`, `lease_status`, `queue_status`,
  `doctor`, `verify_receipt`, `metrics`. Workload/topology are inline JSON
  objects (no file paths); no tool executes commands or mutates leases. Tool
  errors return `isError: true`; unknown tools/methods/invalid params return
  JSON-RPC errors; stdout is protocol-only.

### Distribution and operations

- `contrib/systemd/silicon-sched-serve.service` + README (optional hardened
  user unit; not installed automatically).
- `.github/workflows/publish.yml`: manual `workflow_dispatch` with `publish`
  default `false`; verifies the dispatch ref is a matching `v*` tag, builds +
  smoke-tests distributions, attests `dist/*` with
  `actions/attest-build-provenance`, and publishes via OIDC trusted publishing
  (`pypa/gh-action-pypi-publish`) in the `pypi` environment only when
  requested. All actions are commit-SHA pinned and checked by tests.
- `docs/PUBLISHING.md` documents one-time PyPI trusted-publisher/environment
  setup and receipt/anchor provenance workflow.

### Docs

- README v0.9 section, CLI reference, `/metrics` endpoint, provenance scope
  limitations; SECURITY entries for Ed25519/keys/anchors/metrics/MCP/publish;
  ARCHITECTURE modules + §13; ROADMAP v0.9 shipped (next v1.0); CHANGELOG.

## Verification

- Full suite: **407 tests pass**, coverage >= 85% (gate enforced by
  `scripts/verify_all.sh`).
- New `tests/test_provenance_ecosystem.py` (14 tests): RFC 8032 vectors and
  seed-file permissions; Ed25519 receipt sign/verify/tamper/pinned-key
  behavior, ReceiptLog Ed25519 env signing and child-env stripping, CLI keygen
  + verify-receipt; anchor create/verify/list, truncation detection,
  unanchored tails, unsigned/wrong-key/malformed-key errors, broken-log
  refusal; metrics snapshot/Prometheus/OTLP, fake-collector export (200 + 500),
  non-loopback refusal, CLI formats, `/metrics` endpoint redaction + Host
  check; MCP protocol/error codes, all seven tools, policy application,
  stdio loop and subprocess CLI; systemd unit and publish-workflow pins.
- `ruff check`, `ruff format --check`, `mypy --strict src tests`, privacy scan,
  wheel/sdist + isolated-venv smoke, live smoke (`keygen`, Ed25519 receipt +
  pinned verify, signed anchor + verify, `metrics`, `mcp` handshake) pass.
- CI / Release / CodeQL / Dependency Graph green on the tagged commit.

## Residual limitations

- Ed25519 is a pure-stdlib, non-constant-time RFC 8032 implementation for
  explicit signing and public verification, not a general crypto library; a
  compromised host holding the seed can forge signatures made there. Keep the
  seed off-host.
- Anchors are local append-only files; truncation evidence requires keeping a
  copy off-host or externally timestamped.
- MCP server is read-only stdio with no auth layer (local process trust); it
  exposes no command execution or file paths and only read-only state.
- `publish.yml` is manual and does not fetch PyPI credentials; trusted
  publishing must be configured once on PyPI/GitHub. v0.9.0 GitHub release
  assets are built and uploaded by the release workflow as before.
