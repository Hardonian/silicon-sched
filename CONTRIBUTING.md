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

Requires Python 3.10+. There are no runtime dependencies.

## Running the gates

```bash
bash scripts/verify_all.sh
```

That runs, in order:

1. `ruff check .`
2. `ruff format --check .`
3. `mypy src tests` (strict)
4. `pytest -v`
5. `bash scripts/privacy_scan.sh` (no real GPU UUIDs, emails, tokens, keys, or
   non-loopback IPs in the repo)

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
   (`GPU-synth-...`) and synthetic temperatures/VRAM. Never commit a real
   `nvidia-smi` capture or a live lease store.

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
