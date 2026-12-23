# silicon-sched

**Capability-aware, thermal-slope-aware, crash-proof scheduler for mixed
multi-GPU + big-RAM AI rigs.**

Tell it what a workload needs (VRAM, dtypes, FlashAttention, multi-GPU, RAM
offload). Tell it what your GPUs actually are (vendor, architecture, free VRAM,
temperature, thermal slope, P2P links). Get a deterministic placement receipt —
or exact per-GPU reasons why nothing fits — plus a ready-to-run safe
`llama-server` / `llama-cli` command.

It is not an inference engine. It is the placement, lease, and command layer
*underneath* `llama-server`, `vllm`, ComfyUI, or plain Python jobs, built for
the kind of machine people actually own: a V100 + a P40 + an RTX 3060 sharing
one PCIe root complex, with 256 GB of host RAM.

```
Workload ──► Capability Filter ──► Physics Solver ──► Flock Lease Manager ──► Supervised Runner
              (hard guards,       (transparent        (atomic JSON store,     (telemetry poll,
               fail closed)        weights, no ML)     temp+fsync+replace)     SIGTERM→SIGKILL)
                                          │
                                          └──► emit-cmd ──► llama-server / llama-cli argv
```

## What's new in 0.2

| Area | Capability |
| --- | --- |
| Multi-vendor capability matrix | NVIDIA Pascal→Blackwell (sm_61–sm_100), AMD CDNA 2/3 + RDNA 3/4, Intel Arc Alchemist/Battlemage, Apple M1–M4 unified memory — hard dtype/feature guards, fail closed |
| Graceful probes | Optional `nvidia-smi`, `rocm-smi`, `xpu-smi`, and Apple `sysctl`/`system_profiler` probes; each returns empty when absent, never crashes; `probe` masks device ids by default |
| llama.cpp command generator | `emit-cmd` / `plan --emit-cmd`: exact argv, thermal/headroom-weighted `--tensor-split`, `--split-mode`, cache types, `--flash-attn` guard, `--cache-ram`, `--cpu-moe`/`--n-cpu-moe`, MTP guidance, hard refusal |
| Profiles & config | Built-in presets `agent-64k`, `coding-fast-mtp`, `image-gguf-safe`, `moe-ram-offload`; strict TOML config (`tomllib`) with reserves, thermal ceilings, exclusions, default preset/store |
| Telemetry & calibration | Opt-in JSONL run telemetry (hashed device aliases only) + read-only `calibrate`/`stats` summary with p50/p95 and reserve suggestions |
| Ops & demo | `silicon-sched demo` (synthetic fixtures only), systemd user reaper templates, shell health check using the JSON exit-code contract |
| Stable exit codes | `0` ok · `2` admission rejected / hard guard · `3` lease busy / timeout · `4` config/input error |

## Why not Ollama / llama-swap / vLLM?

| Tool | What it does | What it does not do |
| --- | --- | --- |
| **Ollama** | Runs models, picks a GPU from free VRAM | No compute-capability guard (FP8/BF16 silently mis-scheduled), no thermal-slope projection, no cross-process lease, no P2P-aware split scoring, no RAM-offload advisory |
| **llama-swap** | Proxies and swaps local `llama.cpp` servers on demand | No heterogeneous-GPU arbitration, no VRAM ledger across callers, no capability or thermal hard filters |
| **vLLM** | High-throughput LLM serving with tensor parallelism | Built for homogeneous GPU pools; no mixed Pascal/Volta/Ampere placement, no thermal or lease discipline, heavy dependency stack |
| **silicon-sched** | Placement + lease + supervised run + safe command emission | Does not serve models; it decides *where* a job may run, *guards* it, and tells `llama.cpp` exactly how to use the selected cards |

More detail in [`docs/COMPARISON.md`](docs/COMPARISON.md).

## 30-second quickstart (works on a laptop with zero GPUs)

```bash
git clone https://github.com/Hardonian/silicon-sched.git
cd silicon-sched
python3 -m venv .venv && . .venv/bin/activate
pip install -e ".[dev]"

# 0. Run the synthetic demo (no live hardware, no host state touched)
silicon-sched demo

# 1. Inspect the synthetic 3-GPU rig (device ids masked by default)
silicon-sched probe --mock examples/frankenstein_3gpu_no_p2p.json

# 2. Emit a llama.cpp command for a preset (runs on the synthetic topology)
silicon-sched emit-cmd agent-64k \
  --topology examples/frankenstein_3gpu_no_p2p.json --store .state/leases.json

# 3. Plan an image workload -> 24 GB P40-class card
silicon-sched plan image-gguf-safe \
  --topology examples/frankenstein_3gpu_no_p2p.json --store .state/leases.json

# 4. FP8 workload -> hard refusal with exact reasons (exit code 2)
silicon-sched plan examples/workloads/fp8-llm.json \
  --topology examples/frankenstein_3gpu_no_p2p.json --store .state/leases.json
```

### Demo output (verified, synthetic)

```text
$ silicon-sched demo
silicon-sched demo (synthetic mixed-GPU rig: V100-class + P40-class + RTX 3060-class)
identifiers are synthetic; no live hardware or host state is touched

[PASS] fp8-rejection: FP8 request rejected on Pascal/Volta/Ampere silicon (exit code 2)
  result: mode=rejected advice=Workload requires fp8, which needs Ada (sm_89) or newer; re-quantize to fp16/bf16 or INT8 and retry. FlashAttention requires sm_80+ GPUs; disable requires_flash_attn or target an Ampere-or-newer card.

[PASS] image-gguf-safe: image GGUF routed to the 24G P40-class card (capacity headroom)
  result: mode=single_gpu selected=Tesla P40
  cmd: llama-server -m models/image-gguf.gguf --host 127.0.0.1 --port 8080 --ctx-size 4096 --n-gpu-layers 999 --cache-type-k f16 --cache-type-v f16 --cache-ram 16384

[PASS] agent-64k: 64K LLM routed to the V100-class HBM2 card (bandwidth + tensor cores)
  result: mode=single_gpu selected=Tesla V100-SXM2-16GB
  cmd: llama-server -m models/agent-64k.gguf --host 127.0.0.1 --port 8080 --ctx-size 65536 --n-gpu-layers 999 --cache-type-k f16 --cache-type-v f16 --cache-ram 16384
  warn: MTP/speculative decoding disabled for long-prompt agent profiles (prompt-processing / PP regression); enable only for short prompts.

[PASS] moe-ram-offload: oversized MoE falls back to GPU+RAM offload with no-AVX-512 warning
  result: mode=gpu_plus_ram_offload selected=Tesla V100-SXM2-16GB
  cmd: llama-server -m models/moe.gguf --host 127.0.0.1 --port 8080 --ctx-size 32768 --n-gpu-layers 999 --n-cpu-moe 24 --cache-type-k q8_0 --cache-type-v q8_0 --cache-ram 16384
  warn: Host CPU lacks AVX-512 (Zen2-class): CPU MoE/prompt processing is memory-bandwidth-bound; expect lower TG t/s.

demo: ALL SCENARIOS PASS
```

### `emit-cmd` for the four built-in profiles (synthetic topology)

```text
# coding-fast-mtp  (short-prompt: MTP/speculative decoding enabled)
llama-server -m models/coding-fast.gguf --host 127.0.0.1 --port 8080 \
  --ctx-size 16384 --n-gpu-layers 999 --cache-type-k q8_0 --cache-type-v q8_0 \
  --spec-type draft-mtp --cache-ram 16384

# agent-64k  (long-prompt: MTP off with PP-regression warning, emitted to stderr)
warning: MTP/speculative decoding disabled for long-prompt agent profiles (prompt-processing / PP regression); enable only for short prompts.
llama-server -m models/agent-64k.gguf --host 127.0.0.1 --port 8080 \
  --ctx-size 65536 --n-gpu-layers 999 --cache-type-k f16 --cache-type-v f16 \
  --cache-ram 16384

# image-gguf-safe  (single GPU, no MTP/FlashAttention)
llama-server -m models/image-gguf.gguf --host 127.0.0.1 --port 8080 \
  --ctx-size 4096 --n-gpu-layers 999 --cache-type-k f16 --cache-type-v f16 \
  --cache-ram 16384

# moe-ram-offload  (oversized MoE: expert offload + no-AVX-512 warning to stderr)
warning: Host CPU lacks AVX-512 (Zen2-class): CPU MoE/prompt processing is memory-bandwidth-bound; expect lower TG t/s.
llama-server -m models/moe.gguf --host 127.0.0.1 --port 8080 \
  --ctx-size 32768 --n-gpu-layers 999 --n-cpu-moe 24 --cache-type-k q8_0 \
  --cache-type-v q8_0 --cache-ram 16384
```

Notes: `--host` is loopback (`127.0.0.1`) by default; multi-GPU splits emit
`--split-mode layer|row` (row only for NVLink pairs) and a thermal/headroom-
weighted `--tensor-split`; `--flash-attn` is emitted only when requested and
supported by every selected GPU; CPU offload without AVX-512 always warns.

## Using it on a real rig

```bash
# Read-only probe across vendors (nvidia-smi, rocm-smi, xpu-smi, Apple sysctl).
# Device ids are masked to synthetic dev-<hash> aliases; add --show-uuids to reveal.
silicon-sched probe

# Plan against live hardware and the default lease store
silicon-sched plan agent-64k --json

# Generate a command for the placement (model/host/port are overridable)
silicon-sched emit-cmd agent-64k --model models/agent-64k.gguf \
  --host 127.0.0.1 --port 8080

# Run any command under a lease (sets CUDA_VISIBLE_DEVICES, watches temp/VRAM,
# optional opt-in JSONL telemetry)
silicon-sched run agent-64k --telemetry .state/telemetry.jsonl -- \
  llama-server -m models/agent-64k.gguf --host 127.0.0.1 --port 8080

# Calibrate from collected telemetry (read-only: never edits config or cooldown)
silicon-sched calibrate --telemetry .state/telemetry.jsonl

# Leases and health
silicon-sched lease status
silicon-sched lease reap
silicon-sched doctor --fix

# Loopback-only HTTP API
silicon-sched serve --host 127.0.0.1 --port 8765
curl -s localhost:8765/health
```

For CI, dry-runs, and "what-if I buy a second P40" planning, pass
`--topology my-rig.json` (or YAML) and skip live probing entirely.

## CLI reference

| Command | Purpose |
| --- | --- |
| `silicon-sched probe [--mock FILE] [--json] [--show-uuids]` | Read-only multi-vendor probe, or load a topology file (ids masked by default) |
| `silicon-sched plan [WORKLOAD] [--config FILE] [--topology FILE] [--store PATH] [--explain] [--json] [--emit-cmd]` | Deterministic placement receipt |
| `silicon-sched emit-cmd [WORKLOAD] [--config FILE] [--topology FILE] [--binary llama-server\|llama-cli] [--model PATH] [--host H] [--port N] [--json]` | Generate a safe llama.cpp command (exit 2 on refusal) |
| `silicon-sched lease status\|acquire\|release\|reap [--timeout S] [--config FILE] [--store PATH]` | Crash-proof priority lease store |
| `silicon-sched run [WORKLOAD] [--config FILE] [--topology FILE] [--dry-run] [--telemetry PATH] -- <cmd...>` | Supervised run with thermal/reserve trip |
| `silicon-sched doctor [--config FILE] [--store PATH] [--fix] [--json]` | Store health: stale/dead leases, corruption, orphan temps |
| `silicon-sched calibrate\|stats --telemetry PATH [--window N] [--json]` | Read-only telemetry summary and reserve/thermal suggestions |
| `silicon-sched demo [--json]` | Synthetic demo scenarios (no live hardware/state) |
| `silicon-sched serve [--host 127.0.0.1] [--port 8765]` | Loopback-only HTTP API (`/health`, `/status`, `/plan`) |

### Exit-code contract (for shell wrappers)

| Code | Meaning |
| --- | --- |
| `0` | OK |
| `2` | Admission rejected or hard-guard refusal (plan, lease acquire, emit-cmd) |
| `3` | Lease store busy (lock timeout) or supervised run timeout |
| `4` | Config / input error (bad args, workload, config, missing tool) |
| `1` | Other error (doctor found issues, unexpected runtime error) |

With `--json`, handled errors are emitted on stderr as
`{"ok": false, "exit_code": <n>, "error": "<message>"}`.

### Built-in workload profiles

| Preset | Kind | Envelope | Notes |
| --- | --- | --- | --- |
| `agent-64k` | llm | 13000 MiB, ctx 65536, fp16, `preferred_mem_class=hbm` | long-prompt profile: MTP explicitly off with PP warning |
| `coding-fast-mtp` | llm | 8000 MiB, ctx 16384, fp16, q8_0 KV | short-prompt profile: `--spec-type draft-mtp` enabled |
| `image-gguf-safe` | image | 9000 MiB, single GPU, fp16 | capacity headroom favors large-VRAM cards |
| `moe-ram-offload` | moe_hybrid | 90000 MiB, `allow_cpu_offload=true`, `n_cpu_moe=24` | oversized MoE → GPU+RAM offload + AVX-512 warning |

Workloads may also be JSON/YAML files or inline JSON objects. Unknown fields
are rejected loudly (typos fail closed).

### TOML config

```toml
[defaults]
preset = "agent-64k"              # used when no workload argument is given
store = ".state/leases.json"      # default lease store path
horizon_min = 10.0                # thermal projection horizon
# telemetry = ".state/telemetry.jsonl"

[devices."GPU-synth-v100-16g"]    # keyed by topology device uuid
reserve_mib = 2048                # raise the safety reserve for this device
max_temp_c = 70.0                 # lower the effective thermal limit

[devices."GPU-synth-rtx3060-12g"]
excluded = true                   # remove the device from the topology
```

Unknown keys, unknown presets, unknown device uuids, and bad types are all
config errors (exit 4). See [`examples/config.toml`](examples/config.toml).

## Telemetry & calibration (opt-in, non-mutating)

- Recording is opt-in: `silicon-sched run ... --telemetry PATH` appends JSONL
  records with timestamp, workload id, device class (`nvidia:8.6`,
  `amd:cdna3`, ...), a hashed synthetic alias (`dev-<hash>`), peak VRAM MiB,
  peak temp C, peak thermal slope C/s, and optional observed PP/TG tok/s.
- Never recorded: raw device UUIDs, PCI addresses, hostnames, prompts, model
  paths, or secrets.
- `calibrate` / `stats` only reads the JSONL and prints p50/p95 summary,
  temperature drift, and reserve/thermal suggestions. It reports
  `config_edited: false` and `cooldown_touched: false`; it never edits configs
  or touches cooldown files.

## Ops integration

- [`contrib/systemd/silicon-sched-reaper.service`](contrib/systemd/silicon-sched-reaper.service)
  and [`.timer`](contrib/systemd/silicon-sched-reaper.timer): user units
  (oneshot + 15-minute timer, `Persistent=true`) to reap dead-PID / TTL-expired
  leases. Ordering note included: the reaper never touches the GPU driver, so
  it only orders after the local filesystem.
- [`contrib/health-check.sh`](contrib/health-check.sh): minimal wrapper that
  maps the JSON exit-code contract to ok/degraded/busy/config-error messages.

## What it guarantees

The full set of invariants lives in
[`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md). The load-bearing ones:

- **Failed-Admission Cooldown Invariant** — a failed admission (VRAM-short,
  thermal, capability, contention, lock timeout) never creates, touches, or
  extends the cooldown file. Only an explicit healthy `release()` writes
  lifecycle markers.
- **Hard capability guards, fail closed** — NVIDIA FP8 needs Ada `sm_89`+,
  BF16 needs Ampere `sm_80`+; AMD/Intel/Apple baseline tables; FlashAttention
  only where verified; unknown vendors/architectures are rejected, never
  assumed.
- **Deterministic, transparent scoring** — pure function, UUID tie-break,
  documented weights, per-GPU rejection reasons, plain-English advice.
- **Single-writer atomic lease store** — `fcntl.flock` + temp file + `fsync` +
  `os.replace`; exclusive GPU allocations; dead-PID and TTL reaping; optional
  lock wait timeout (`--timeout`, exit 3); concurrency stress-tested across
  processes and threads.
- **Safe command generation** — hard refusal for unsupported precision or
  unpermitted offload; no shell strings (argv list + `shlex.join`); loopback
  bind for `llama-server` by default.
- **Loopback-only HTTP API** — `127.0.0.1` by default, non-loopback refused
  without an explicit flag, and `POST /plan` can never execute a command.
- **Supervised runner** — injectable telemetry, thermal/reserve trip with
  `SIGTERM → grace → SIGKILL`, lease always released in `finally`.
- **Privacy by default** — `probe` masks device ids; telemetry logs aliases
  only; repo tests scan for real UUIDs, PCI BDFs, home paths, emails, tokens,
  keys, and the local hostname.

## Honest caveats

- The per-vendor capability tables are conservative **baselines**, not
  benchmark results. Verify vendor-specific flags (especially AMD FP8 and
  Apple Metal kernels) against your runtime before relying on them; unknown
  entries fail closed until added with tests.
- `llama.cpp` flags evolve: `--cache-ram`, `--spec-type draft-mtp`, and
  `--n-cpu-moe` are emitted for recent builds; check `llama-server --help` on
  your pinned version.
- `llama.cpp` only consumes the command shell line; other engines (vLLM,
  ComfyUI) take the placement receipt / `CUDA_VISIBLE_DEVICES` directly.
- Unified-memory devices (Apple Silicon) share their pool with host RAM;
  `probe` reports the unified size and the scheduler refuses redundant RAM
  offload for those devices, but VRAM/OS sharing is approximate.
- The lease store is a local coordination file, not a security boundary
  between mutually hostile local users (see [`SECURITY.md`](SECURITY.md)).

## Development

```bash
pip install -e ".[dev]"
bash scripts/verify_all.sh   # ruff check, ruff format --check, mypy --strict, pytest (coverage >= 85%), privacy scan
```

Zero runtime dependencies — Python 3.11+ standard library only. Optional
PyYAML is not required; JSON and a safe YAML subset are parsed in-tree.

## License & citation

MIT — see [`LICENSE`](LICENSE). Citation metadata is in
[`CITATION.cff`](CITATION.cff). Security policy: [`SECURITY.md`](SECURITY.md).
Contributions: [`CONTRIBUTING.md`](CONTRIBUTING.md).
