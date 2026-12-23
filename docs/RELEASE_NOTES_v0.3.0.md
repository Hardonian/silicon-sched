# silicon-sched v0.3.0 — Release Notes

Released: 2026-12-23

## Highlights

- **`agent-64k` fits tight HBM2/16 GB cards**: the preset now defaults to
  `--cache-type-k q8_0 --cache-type-v q8_0` and requests FlashAttention
  (`prefer_flash_attn=True`). Codegen emits `--flash-attn on` only when every
  selected GPU has a verified FlashAttention baseline; otherwise it omits the
  flag and prints a warning explaining that the q8_0 KV cache keeps
  long-context VRAM lower.
- **Multi-GPU splits verified end to end**: a new heterogeneous no-P2P fixture
  (`examples/multi_gpu_hetero_no_p2p.json`: Ada 24G, P40 24G, RTX 3060 12G —
  uneven VRAM, temps, and bandwidth) plus a 48 GiB workload
  (`examples/workloads/multi-gpu-split.json`) produce a 3-way
  `--split-mode layer` with a thermal/headroom-weighted
  `--tensor-split` (`usable VRAM × projected thermal headroom`), ordered
  Ada > P40 > RTX 3060, with the no-P2P PCIe warning.
- **`sd-cli` image engine**: `emit-cmd --engine sdcli` (and
  `plan --emit-cmd --engine sdcli`) emits stable-diffusion.cpp-compatible
  flags (`-m`, `--width`, `--height`, `--steps`, `--cfg-scale`, `-o`).
  FP8/BF16 requests are refused on Pascal/Volta with explicit
  `sd-cli: avoid ...` reasons; Pascal/Volta selections carry a warning.
- **Explainability**: `silicon-sched explain [WORKLOAD] [--json]` reports
  per-device score components (bandwidth tier + score, capacity, tensor,
  display, thermal headroom/slope, memory-class bonus), the pairwise P2P
  penalty (`no_p2p` = −40 per pair), a predicted VRAM budget
  (`weights + KV cache + compute buffer + reserve`, heuristic or explicit),
  exact rejection reasons for every disqualified card, and advice.
- **Deterministic burst simulator**: `silicon-sched simulate [--json]` steps a
  short queue through a real `LeaseManager` on an ephemeral store with a
  deterministic clock, fixed lease ids, and synthetic hardware. It proves
  thermal backoff (hot/leased card rejected, job reroutes to P40), lease
  rejection, FP8 hard-guard rejection, oversized MoE GPU+RAM offload with the
  no-AVX-512 note, and cooldown preservation through every rejected admission
  (`cooldown_preserved=True`, 5 healthy-release markers).
- **Loopback `/v1/*` HTTP API**: `silicon-sched serve` now defaults to
  `127.0.0.1:11490` and serves read-only `GET /healthz`, `/v1/topology`,
  `/v1/leases`, and `GET`/`POST /v1/plan` returning the placement receipt plus
  an exit-equivalent `exit_code` (0 ok, 2 rejected, 4 malformed input, 1 store
  error). Non-loopback binds remain refused unless `--allow-non-loopback` is
  passed, and planning endpoints never mutate leases or cooldowns.
- **Packaging & release workflow**: `scripts/verify_package.sh` builds the
  wheel + sdist, writes `SHA256SUMS.txt`, installs the wheel into a fresh
  temporary venv, and smoke-tests `--help`, `--version`, and `demo`.
  `.github/workflows/release.yml` runs on `v*` tags with `contents: read`
  permissions, concurrency, a 15-minute timeout, pinned actions, tag/version
  verification, checksum generation, smoke install, and artifact upload (no
  PyPI publish secrets).

## New / changed CLI surface

- New subcommands: `explain`, `simulate`.
- `emit-cmd` / `plan --emit-cmd` gain `--engine {llama,sdcli}`.
- `serve` default port is now `11490` (was `8765`); pass `--port` to override.
- JSON command payloads now include `"engine": "llama" | "sdcli"`.
- Exit codes unchanged: 0 ok, 2 admission rejected/hard guard, 3 lease busy /
  run timeout, 4 config/input error, 1 other error.

## Invariants preserved

- Failed-Admission Cooldown Invariant (failed admission leaves cooldown bytes,
  mtime, size, and inode untouched; only explicit healthy release writes
  markers) — covered by lease, API, and simulation tests.
- Flock exclusivity, atomic JSON writes, dead-PID/TTL reaping.
- Runner `SIGTERM → grace → SIGKILL` cleanup and lease release in `finally`.
- Telemetry remains opt-in, alias-only, and `calibrate`/`stats` remain
  read-only.
- Loopback binding guard, no shell interpolation, privacy defaults (masked
  probe identifiers and PCI addresses, synthetic fixtures only).

## Verification snapshot

- `pytest` — all tests pass, coverage ≥ 85%.
- `ruff check .`, `ruff format --check .`, `mypy --strict src tests` clean.
- Privacy scan (GPU UUIDs, PCI BDFs, home paths, emails, tokens/API keys,
  private keys, non-loopback IPs, hostname) clean.
- Package smoke test: wheel + sdist build, checksums, fresh-venv install,
  `--help`, `--version`, `demo` pass.
- Live dry-run `silicon-sched probe` (masked identifiers only), `demo`, and
  `simulate` pass.

## Upgrade notes

- No runtime dependencies added; Python 3.11+ stdlib only.
- Workload schema additions are optional with defaults: `prefer_flash_attn`,
  `kv_cache_vram_mib`, `compute_buffer_mib`, `image_width`, `image_height`,
  `image_steps`, `image_cfg_scale`, `image_output`.
- `agent-64k` output changes from `f16` KV cache to `q8_0` KV cache; on
  non-FlashAttention silicon the command omits `--flash-attn` (with warning).
- If you pinned the old `serve` port `8765`, pass `--port 8765` explicitly.
