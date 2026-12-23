# silicon-sched v0.5.1 — Release Notes

**Patch release.** No security findings changed; this fixes an environment-dependent supervision bug introduced by the v0.5.0 fail-closed telemetry work and gives the fix its own versioned cut.

## Fixed

- **`run --topology FILE` no longer probes live GPU telemetry by default.**
  In v0.5.0 the CLI always wired `default_telemetry`, even when a modeled
  topology was supplied with `--topology FILE`. On a host with no GPUs (CI) or
  a failing probe, the runner therefore hit `telemetry_lost` (exit 143) after
  three poll failures, before `--max-seconds` timeout handling could run. A
  file topology may also describe hardware that is not this host, so binding
  supervision to unrelated live GPUs was wrong.
  - File-topology runs now use lease + process-group supervision only and print
    a warning on stderr.
  - Pass `--live-telemetry` to opt back into live probing (and its fail-closed
    `telemetry_lost` behaviour) with `--topology FILE`.
  - Live-probe runs (no `--topology`) are unchanged.
- Added `test_cli_run_file_topology_telemetry_default_and_opt_in`, which
  verifies both the timeout path (exit 3, telemetry not called) and the
  `--live-telemetry` fail-closed path (exit 143, `stop_reason=telemetry_lost`).

## Upgrading

- If you ran `run --topology FILE` and expected thermal/reserve trips from
  live hardware telemetry, add `--live-telemetry`.
- Everything else in v0.5.0 is unchanged.

## Verification

- 337 pytest tests pass, coverage 89.02% (gate >= 85%).
- `ruff check`, `ruff format --check`, `mypy --strict src tests`, privacy scan,
  wheel/sdist build and isolated-venv smoke test pass.
- Release workflow and CI are green on the tagged commit.
