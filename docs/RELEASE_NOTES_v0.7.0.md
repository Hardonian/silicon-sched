# silicon-sched v0.7.0 — Release Notes

**v0.7.0 is the model-physics release.** VRAM demand is derived from the model
and placed against real capabilities instead of being typed in by hand; engine
capabilities are probed and cached by binary hash; observed peaks inform future
budgets through an explicit calibration state.

## What changed

### GGUF parser and budget (`gguf.py`)

- Parses GGUF v2/v3 header, metadata table and tensor-info table only — never
  tensor data. Strings/arrays are length-bounded, counts are capped, GGUF v1
  and unknown metadata/tensor types fail closed.
- Extracts `general.architecture`, `general.name`, block count, embedding
  length, head count, KV head count, key/value head dim (or `embedding /
  head_count`), context length, expert count / experts used, and computes
  weights from tensor dimensions × ggml type bits-per-weight.
- `budget_model()`: `weights + KV cache (layers × kv_heads × head_dim × ctx ×
  (k_bits + v_bits) / 8) + compute buffer (max 256 MiB, 5%) + context overhead
  allowance (384 MiB base, +256 MiB per extra visible GPU)`. Overrides:
  `--ctx`, `--cache-type-k/v`, `--compute-buffer-mib`,
  `--context-overhead-mib`.
- `workload_from_gguf()`: builds `Workload` with derived `vram_required_mib`,
  kind `moe_hybrid` for expert models, ctx/cache fields, `kv_cache_vram_mib`,
  `compute_buffer_mib`, model path, and tags.

### CLI model derivation

- `plan --from-gguf PATH` and `explain --from-gguf PATH` (mutually exclusive
  with a positional workload): text output adds `model:` / `budget:` lines;
  JSON adds `model` and `vram_budget`; the placement receipt/workload carries
  the derived requirement.
- Options: `--ctx`, `--cache-type-k`, `--cache-type-v`, `--workload-id`,
  `--compute-buffer-mib`, `--context-overhead-mib`, `--allow-cpu-offload`
  (MoE only), `--calibration PATH`, `--no-calibration`.

### Calibration state (`calibration.py`)

- `calibrate --telemetry PATH --commit [--calibration PATH]` groups telemetry
  records by workload, merges max observed peak VRAM and sample counts into
  `~/.local/state/silicon-sched/calibration.json` (0600, atomic temp + replace,
  fsync; versioned schema; corrupt state fails closed). Checked-in presets and
  configs are never rewritten.
- `plan --from-gguf` (and `explain`) read the calibration state by default
  (state dir, or `--calibration PATH`); a matching workload entry raises the
  derived requirement to `max(derived, ceil(observed_peak × 1.10))` and reports
  the adjustment. `--no-calibration` disables it.

### Engine capability probing (`engine_probe.py`)

- `emit-cmd --probe-engine [--engine-cache PATH]` resolves the engine binary,
  hashes it (SHA-256), runs `--version` and `--help` under a hard 3 s timeout,
  parses advertised flags, caches them keyed by SHA-256, and filters the
  generated argv: unsupported optional flags are omitted with a warning;
  missing required flags (`-m`, `--ctx-size`, `--n-gpu-layers` for llama;
  `-m`, `--width`, `--height`, `--steps`, `--cfg-scale`, `-o` for sd-cli)
  refuse the command. A changed binary invalidates the cache.
- `doctor --engines [--engine-cache PATH]` reports `llama-server`, `llama-cli`
  and `sd-cli` presence, resolved path, version, SHA-256 and cache state
  without running `--help`.

### Docs

- README: v0.7 section, CLI reference, honest budget/engine-probe
  limitations; SECURITY: engine probe/calibration notes; ARCHITECTURE: new
  modules + model-physics section; ROADMAP: v0.7 marked shipped (next: v0.8
  queue/policy v2/serving).

## Verification

- Full suite: 374 tests pass, coverage >= 85% (gate enforced by
  `scripts/verify_all.sh`).
- New `tests/test_model_physics.py` (24 tests): synthetic GGUF fixtures for
  dense/MoE budgets and exact weight/KV math, fail-closed parse cases
  (magic/version/truncation/missing metadata/unknown tensor type/head
  geometry), workload derivation, `plan`/`explain --from-gguf` JSON+text,
  calibration commit/merge/apply + CLI round-trip, engine probe cache/SHA
  invalidation/timeout/no-flags errors, flag filtering + required-flag refusal,
  `emit-cmd --probe-engine` and `doctor --engines` CLI paths.
- `ruff check`, `ruff format --check`, `mypy --strict src tests`, privacy scan,
  wheel/sdist build + isolated-venv smoke test, live `probe`, and
  `doctor --engines` pass.
- CI / Release / CodeQL / Dependency Graph green on the tagged commit.

## Residual limitations

- Budgets are derived estimates: bits-per-weight approximations by ggml type,
  no allocator fragmentation, CUDA graph buffers, vision/MMProj towers, or
  measured per-driver context overhead. Use `calibrate --commit` keyed by
  workload id to raise budgets from observed peaks.
- GGUF v1 is rejected; GGUF v2/v3 only. Engine help parsing is textual and
  best-effort across engine versions; probing executes the engine binary
  (`--version`/`--help`), always user-initiated (`--probe-engine` or
  `doctor --engines`).
- Still no queue/preemption (v0.8), off-host Ed25519 receipts (v0.9), seccomp/
  namespaces (out of scope).
