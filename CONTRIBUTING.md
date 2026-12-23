# Contributing to silicon-sched

Thanks for helping improve silicon-sched. This project is deliberately small,
stdlib-only, and strict about its invariants.

## Development setup

```bash
git clone https://github.com/Hardonian/silicon-sched.git
cd silicon-sched
python3 -m venv .venv
. .venv/bin/activate
pip install -e ".[dev]"
```

Requires Python 3.11+. There are no runtime dependencies.

## Running the gates

```bash
bash scripts/verify_all.sh
```

That runs, in order:

1. `ruff check .`
2. `ruff format --check .`
3. `mypy --strict src tests`
4. `pytest -v --cov=silicon_sched --cov-report=term-missing --cov-fail-under=85`
5. `bash scripts/privacy_scan.sh` (no real GPU UUIDs, PCI BDFs, absolute home
   paths, emails, tokens/API keys, private keys, non-loopback IPs, or local
   hostnames in the repo)

You can also run individual pieces:

```bash
pytest -v --cov=silicon_sched --cov-report=term-missing
ruff check . && ruff format --check .
mypy src tests
```

## Non-negotiable invariants

Before changing code, read [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md). In
particular:

1. **Failed-Admission Cooldown Invariant** — `LeaseManager.acquire()` on a
   failed placement must never create, touch, extend, or truncate the cooldown
   file. Only explicit `release()` writes lifecycle markers. The test
   `tests/test_lease.py::test_failed_admission_never_touches_cooldown` asserts
   file bytes, mtime, size, and inode.
2. **Hard capability guards fail closed.** Never add a dtype/feature to a GPU
   without an explicit capability-table entry and tests. Unknown compute
   capabilities must stay rejected.
3. **Deterministic placement.** No randomness, no wall-clock dependence, no
   GPU-order dependence in `plan_placement`; tie-break by score then UUID.
4. **Atomic, locked state.** Store mutations go through the flock-protected,
   temp-file + `fsync` + `os.replace` path.
5. **Read-only probe, no shells.** No `shell=True` anywhere. Probe timeouts
   stay at 5 seconds or less.
6. **Loopback by default.** The API must refuse non-loopback hosts without the
   explicit opt-in flag, and no HTTP route may execute commands.
7. **No private host data.** Examples, docs, and tests use synthetic GPU UUIDs
   (`GPU-synth-...`), synthetic device aliases (`dev-<hash>`), synthetic PCI ids
   (`synth-pci-NNNN` — never a real PCI BDF), and synthetic temperatures/VRAM.
   Never commit a real `nvidia-smi` capture, a real config, or a live lease
   store. Telemetry records may only contain hashed aliases and device classes.
8. **Command generation is a hard guard.** `emit-cmd` must refuse (exit 2)
   unsupported precision/features or unpermitted offload; argv is always a
   list (no shell strings), and the default bind is loopback.
9. **Config is strict, telemetry/calibration is non-mutating.** Unknown config
   keys / presets / device uuids fail with exit 4. `calibrate`/`stats` only
   reads telemetry and never edits configs or touches cooldown files.
10. **Stable exit codes.** 0 ok, 2 admission rejected / hard guard, 3 lease
    busy / timeout, 4 config/input error, 1 other error.
11. **Explain and simulate stay read-only and deterministic.** `explain` must
    reuse the solver's exact evaluation (no parallel scoring logic);
    `simulate` uses synthetic hardware and an ephemeral store only and must
    never touch host state or user lease/cooldown files.
12. **`/v1/*` endpoints are dry-run by construction.** Planning/status
    endpoints may read the store but must never write leases, reap, or touch
    the cooldown file; malformed input returns 400 with `exit_code: 4`.
13. **Engine hard guards.** `sd-cli` refuses non-image workloads and FP8/BF16
    on Pascal/Volta; `--flash-attn on` is emitted only when every selected GPU
    has a verified FlashAttention baseline (otherwise omitted with a warning).
14. **Release workflow safety.** Tag-triggered release builds pass
    `github.ref_name` through `env:` (never interpolated into shell/Python),
    pin actions to full commit SHAs, and require `contents: read`.
15. **Policy gates fail closed.** Policy parsing rejects unknown keys, bad
    types, missing required fields, and conflicting precision lists (exit 4).
    Evaluation ordering is deterministic; denial exits 2 and never writes lease
    or cooldown files. Extend rules only with tests for allow/deny + cooldown
    preservation.
16. **Receipts are privacy-safe and tamper-evident.** Receipts store masked
    topology aliases and sanitized argv/workload only; never raw GPU UUIDs,
    PCI BDFs, hostnames, home paths, prompts, or signing keys. Any receipt
    field change must go through `compute_receipt_hash` and chain tests; HMAC
    keys come only from `SILICON_SCHED_RECEIPT_KEY`.
17. **Replay is offline and read-only.** `replay` re-evaluates the recorded
    masked topology/workload under current logic and must not touch lease
    stores, cooldown files, or the network.

## Pull requests

- Keep changes focused; one behaviour change per PR.
- Add or update tests for every behaviour change, including failure paths.
- Update `docs/ARCHITECTURE.md` if an invariant or pipeline stage changes.
- Do not weaken lint, type, coverage, or privacy gates to get green.
- Do not add runtime dependencies without a strong justification; the stdlib
  constraint is a feature.
- CI must pass on all supported Python versions (3.10–3.13).

## Reporting bugs and proposing features

Open a GitHub issue with: what you ran, what you expected, what happened, and
the relevant receipt/log lines (redact real GPU UUIDs and hostnames). For
security issues, follow [`SECURITY.md`](SECURITY.md) instead.
