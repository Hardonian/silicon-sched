# silicon-sched

**Capability-aware, thermal-slope-aware, crash-proof scheduler for mixed
multi-GPU + big-RAM AI rigs.**

Tell it what a workload needs (VRAM, dtypes, FlashAttention, multi-GPU, RAM
offload). Tell it what your GPUs actually are (vendor, architecture, free VRAM,
temperature, thermal slope, P2P links). Get a deterministic placement receipt —
or exact per-GPU reasons why nothing fits — plus a ready-to-run safe
`llama-server` / `llama-cli` / `sd-cli` command and a full explainability report.

It is not an inference engine. It is the placement, lease, explanation, and
command layer *underneath* `llama-server`, `sd-cli`, `vllm`, ComfyUI, or plain
Python jobs, built for the kind of machine people actually own: a V100 + a P40
+ an RTX 3060 sharing one PCIe root complex, with 256 GB of host RAM.

```
Workload ──► Capability Filter ──► Physics Solver ──► Flock Lease Manager ──► Supervised Runner
              (hard guards,       (transparent        (atomic JSON store,     (telemetry poll,
               fail closed)        weights, no ML)     temp+fsync+replace)     SIGTERM→SIGKILL)
                                          │
                                          ├──► emit-cmd ──► llama-server / llama-cli / sd-cli
                                          ├──► explain  ──► per-device scores + VRAM budget
                                          └──► serve    ──► loopback read-only /v1/* HTTP API
```

## What's new in 0.4.0

| Area | Capability |
| --- | --- |
| Deterministic policy kernel | Declarative TOML policy (`--policy`): `privacy_tier = "local_only"` refuses cloud/non-loopback endpoints and remote model URLs; thermal ceilings; allowed/denied precisions; strict `allowed_model_roots` (blocks `..` and escaping symlinks); host-RAM-offload allow + GiB cap; `require_flash_attn_for_ctx_over`; `deny_by_default`; deterministic violation ordering + `policy_hash`; denial exits `2` |
| Proof-carrying receipts | Canonical JSON schema `1.0` with `receipt_id`, `timestamp_utc`, `prev_receipt_hash` chain, `policy_hash` + decision, masked `topology_hash`, workload/engine/argv, placement summary + VRAM budget, optional lease pre/post hashes, exit code, duration, `receipt_hash`; optional HMAC-SHA256 signature from `SILICON_SCHED_RECEIPT_KEY` (never written or printed) |
| Receipt log | Append-only JSONL writer with `fcntl` lock, atomic temp+fsync+replace writes, `0600` permissions, and full-chain validation before appending |
| Offline verification & replay | `verify-receipt <path>` checks canonical hash, chain continuity, and optional HMAC (exit 0 valid / 2 tampered); `replay <receipt.json> [--policy FILE]` re-evaluates recorded masked topology + workload and prints a deterministic drift diff with zero lease/cooldown mutation |
| CLI/API wiring | `--policy` and `--receipt-out` on `plan`, `emit-cmd`, `run`; `serve --policy` with read-only `GET /v1/policy` and `POST /v1/verify-receipt`; `/v1/plan` applies the policy; `demo` adds a policy-blocked remote-endpoint step and a signed receipt-chain check |
| Policy example | [`contrib/policies/local-strict.toml`](contrib/policies/local-strict.toml) |

## What's new in 0.3.0

| Area | Capability |
| --- | --- |
| `agent-64k` tight-memory fix | Defaults to `--cache-type-k q8_0 --cache-type-v q8_0` and requests `--flash-attn on`; emitted only on silicon that supports FlashAttention, otherwise omitted with a warning |
| Multi-GPU split verification | New heterogeneous no-P2P fixture (`examples/multi_gpu_hetero_no_p2p.json`) and 3-GPU split workload; asserts layer split + thermal/headroom-weighted `--tensor-split` (Ada > P40 > RTX 3060) |
| `sd-cli` image engine | `emit-cmd --engine sdcli` emits `--width/--height/--steps/--cfg-scale/-o`; refuses FP8/BF16 on Pascal/Volta with explicit reasons and warns on Pascal/Volta selections |
| `explain` command | Per-device score components (bandwidth tier, capacity/headroom, tensor/HBM, thermal headroom/slope, P2P penalty), predicted VRAM budget (weights + KV cache + compute buffer + reserve), exact rejection reasons |
| `simulate` command | Deterministic synthetic queue proving thermal backoff (hot card disqualified, job reroutes), lease contention, FP8 hard guard, MoE GPU+RAM offload, and cooldown preservation through rejections |
| Loopback `/v1/*` API | `serve --host 127.0.0.1 --port 11490`; read-only `GET /healthz`, `/v1/topology`, `/v1/leases`, `/v1/plan` (GET `?preset=`/`?workload=`, POST JSON) returning placement + `exit_code` without mutating leases or cooldowns |
| Release packaging | `scripts/verify_package.sh` builds wheel + sdist, SHA256SUMS, fresh-venv install smoke (`--help`, `--version`, `demo`); `.github/workflows/release.yml` runs on `v*` tags and uploads artifacts |

## Why silicon-sched vs raw `nvidia-smi`?

| Question | Raw `nvidia-smi` + shell scripts | silicon-sched |
| --- | --- | --- |
| Does this card support FP8/BF16/FlashAttention? | You grep names and hope | Hard, fail-closed capability matrix (NVIDIA/AMD/Intel/Apple), per-GPU reasons |
| How much VRAM can a job really use? | Free number (races, ignores leases/reserves) | Free − active leases − per-GPU reserve; exclusive flock lease |
| Which GPU should run a 64K LLM / image GGUF / MoE? | Ad-hoc table, differs per script | Deterministic weighted score with tie-breaks and documented components |
| Is a hot card about to throttle? | Post-hoc throttling flags | Thermal ceiling + projected temp (`temp + slope × horizon`) with reroute |
| What command should `llama.cpp` / `sd-cli` get? | Copy-paste, easy to get split/cache flags wrong | Exact argv with P2P-aware split, headroom-weighted `--tensor-split`, cache/RAM sizing, hard refusal |
| Why was my job rejected? | Vibes and logs | `explain` output: per-device score breakdown, VRAM budget, exact reasons, advice |
| Can two scripts double-book one GPU? | No (race) | Atomic JSON lease store + `fcntl.flock`; failed admission never touches cooldown |
| Did my last run hit limits? | Manual reading | Opt-in JSONL telemetry + read-only `calibrate` p50/p95 summary |

More in [`docs/COMPARISON.md`](docs/COMPARISON.md).

## 30-second quickstart (works on a laptop with zero GPUs)

```bash
git clone https://github.com/Hardonian/silicon-sched.git
cd silicon-sched
python3 -m venv .venv && . .venv/bin/activate
pip install -e ".[dev]"

# 0. Synthetic demo and deterministic simulation (no live hardware/state)
silicon-sched demo
silicon-sched simulate

# 1. Inspect a synthetic heterogeneous rig (device ids masked by default)
silicon-sched probe --mock examples/multi_gpu_hetero_no_p2p.json

# 2. Agent-64K command on the multi-GPU rig (Ada card supports FlashAttention)
silicon-sched emit-cmd agent-64k \
  --topology examples/multi_gpu_hetero_no_p2p.json --store .state/leases.json

# 3. Three-GPU layer split with thermal/headroom-weighted tensor split
silicon-sched emit-cmd examples/workloads/multi-gpu-split.json \
  --topology examples/multi_gpu_hetero_no_p2p.json --store .state/leases.json

# 4. Explain a placement (scores, VRAM budget, rejection reasons)
silicon-sched explain image-gguf-safe \
  --topology examples/multi_gpu_hetero_no_p2p.json --store .state/leases.json

# 5. FP8 workload -> hard refusal with exact reasons (exit code 2)
silicon-sched plan examples/workloads/fp8-llm.json \
  --topology examples/frankenstein_3gpu_no_p2p.json --store .state/leases.json

# 6. Policy-gated plan + proof-carrying receipt, then verify offline
silicon-sched plan image-gguf-safe \
  --topology examples/frankenstein_3gpu_no_p2p.json --store .state/leases.json \
  --policy contrib/policies/local-strict.toml --receipt-out .state/receipt.json
silicon-sched verify-receipt .state/receipt.json
silicon-sched replay .state/receipt.json --policy contrib/policies/local-strict.toml
```

### Demo output (verified, synthetic)

```text
$ silicon-sched demo
[PASS] fp8-rejection: FP8 request rejected on Pascal/Volta/Ampere silicon (exit code 2)
[PASS] image-gguf-safe: image GGUF routed to the 24G P40-class card (capacity headroom)
  cmd: llama-server -m models/image-gguf.gguf --host 127.0.0.1 --port 8080 --ctx-size 4096 --n-gpu-layers 999 --cache-type-k f16 --cache-type-v f16 --cache-ram 16384
[PASS] agent-64k: 64K LLM routed to the V100-class HBM2 card (bandwidth + tensor cores)
  cmd: llama-server -m models/agent-64k.gguf --host 127.0.0.1 --port 8080 --ctx-size 65536 --n-gpu-layers 999 --cache-type-k q8_0 --cache-type-v q8_0 --cache-ram 16384
  warn: FlashAttention requested (prefer_flash_attn) but not supported by Tesla V100-SXM2-16GB; --flash-attn omitted — q8_0 KV cache keeps long-context VRAM lower.
  warn: MTP/speculative decoding disabled for long-prompt agent profiles (prompt-processing / PP regression); enable only for short prompts.
[PASS] moe-ram-offload: oversized MoE falls back to GPU+RAM offload with no-AVX-512 warning
  cmd: llama-server -m models/moe.gguf --host 127.0.0.1 --port 8080 --ctx-size 32768 --n-gpu-layers 999 --n-cpu-moe 24 --cache-type-k q8_0 --cache-type-v q8_0 --cache-ram 16384
  warn: Host CPU lacks AVX-512 (Zen2-class): CPU MoE/prompt processing is memory-bandwidth-bound; expect lower TG t/s.
[PASS] policy-remote-endpoint-denied: local_only policy refuses remote endpoint + remote model URL (exit code 2)
  result: policy_allowed=False violations=4 rules=privacy_tier
[PASS] receipt-chain-verified: signed two-receipt chain verifies (canonical hash + prev chain + HMAC)
  result: receipts=2 signatures_verified=2 chain_valid=True
demo: ALL SCENARIOS PASS
```

### Multi-GPU `agent-64k` example (verified, synthetic)

On a heterogeneous no-P2P rig with an Ada 24G + P40 24G + RTX 3060 12G,
`agent-64k` (64K context, q8_0 KV cache) picks the Ada card and emits
`--flash-attn on`; on a V100/P40 rig it keeps q8_0 KV and omits the flag with a
warning because those cards have no FlashAttention baseline.

```text
$ silicon-sched emit-cmd agent-64k --topology examples/multi_gpu_hetero_no_p2p.json
llama-server -m models/agent-64k.gguf --host 127.0.0.1 --port 8080 \
  --ctx-size 65536 --n-gpu-layers 999 --cache-type-k q8_0 --cache-type-v q8_0 \
  --flash-attn on --cache-ram 16384
warning: MTP/speculative decoding disabled for long-prompt agent profiles (prompt-processing / PP regression); enable only for short prompts.
```

When a model genuinely spans the whole rig, placement is `multi_gpu_split`
with `--split-mode layer` and a thermal/headroom-weighted `--tensor-split`
(`usable VRAM × projected thermal headroom`):

```text
$ silicon-sched emit-cmd examples/workloads/multi-gpu-split.json \
    --topology examples/multi_gpu_hetero_no_p2p.json
warning: Selected GPUs have no NVLink P2P link; layer split over PCIe is slow.
llama-server -m models/multi-gpu-llm.gguf --host 127.0.0.1 --port 8080 \
  --ctx-size 8192 --n-gpu-layers 999 --split-mode layer \
  --tensor-split 0.447,0.368,0.185 --cache-type-k f16 --cache-type-v f16 \
  --cache-ram 16384
```

`sd-cli` engine for the image preset (Pascal/Volta selection warns; FP8/BF16
requests are refused with exact reasons):

```text
$ silicon-sched emit-cmd image-gguf-safe --topology examples/frankenstein_3gpu_no_p2p.json --engine sdcli
warning: sd-cli: Pascal/Volta selected — use fp16 or quantized weights; avoid fp8/bf16 (not natively supported on this silicon).
sd-cli -m models/image-gguf.gguf --width 1024 --height 1024 --steps 25 --cfg-scale 6.5 -o output.png
```

### `explain` output (abridged)

```text
$ silicon-sched explain image-gguf-safe --topology examples/multi_gpu_hetero_no_p2p.json
workload: image-gguf-safe
result: ADMITTED (mode=single_gpu)
selected: GPU-synth-ada-24g
CUDA_VISIBLE_DEVICES=GPU-synth-ada-24g
vram budget (predicted): weights=8550 + kv_cache=0 + compute_buffer=450 + reserve=512 = 9512 MiB (heuristic)
devices:
  [SELECTED] GPU-synth-ada-24g (NVIDIA GeForce RTX 4090) nvidia 8.9 tier=very_high score=36.312 eligible=True
    components: bandwidth=6.0, capacity=23.581, tensor=2.0, display=0.0, thermal_headroom=4.831, thermal_slope=-0.1, mem_class=0.0
    thermal: 45.0 C -> projected 46.0 C (limit 89.0 C, margin 43.0 C) | usable_vram=23488 MiB reserve=512 MiB
  [REJECTED] GPU-synth-p40-24g (Tesla P40) nvidia 6.1 tier=moderate score=28.462 eligible=True
    rejection reasons:
      - not selected: lower score than selected GPU (28.46 vs 36.31)
```

Splits add a `p2p penalty` line (for example `-120.0` = 3 no-P2P pairs × -40).

### `simulate` proof transcript (tail)

```text
[REJECTED] agent-contention (agent-64k): mode=rejected targets=-
  cooldown_preserved=yes reasons=4
  - no usable VRAM: free 23000 MiB - active leases 22488 MiB - safety reserve 512 MiB = 0 MiB
[REJECTED] fp8-hard-guard (fp8-hard-guard): mode=rejected targets=-
  cooldown_preserved=yes reasons=8
[ADMITTED] moe-ram-offload (moe-ram-offload): mode=gpu_plus_ram_offload targets=NVIDIA GeForce RTX 3060
proof: thermal_backoff=True lease_contention=True fp8_rejected=True moe_offload=True cooldown_preserved=True cooldown_markers=5
simulate: ALL PROOFS PASS
```

The simulation steps a short queue through a real `LeaseManager` on an
ephemeral store with a deterministic clock, fixed lease ids, and synthetic
hardware — it never touches your host state.

## Proof-Carrying Local Execution

A policy file (`--policy contrib/policies/local-strict.toml`) is evaluated
before any command is emitted or spawned. Violations are deterministic, sorted,
and mapped to exit code `2`; denied admissions never touch lease or cooldown
files.

```json
{
  "ok": false,
  "placement_ok": true,
  "policy_decision": {
    "allowed": false,
    "policy_hash": "fa7d8591fe239c2de8f52687747e7cef0b456dca1ed80e9884a35bb16228bf69",
    "violations": [
      {
        "rule": "max_temp_c",
        "device_alias": "dev-5171d057",
        "message": "GPU dev-5171d057 temperature 42.0 C is at or above policy max_temp_c 10.0 C"
      }
    ]
  }
}
```

`--receipt-out receipt.json` writes a canonical proof-carrying receipt
(`0600`, atomic replace); `--receipt-out receipts.jsonl` appends to a
hash-chained log. Raw GPU UUIDs, PCI BDFs, hostnames, home paths, prompts, and
signing keys never appear in receipts — devices are recorded as `dev-<8hex>`
aliases and topology is stored masked.

```json
{
  "schema_version": "1.0",
  "receipt_id": "rcpt-ea0bd093d2524d23",
  "timestamp_utc": "2026-12-23T18:51:04Z",
  "prev_receipt_hash": null,
  "policy_hash": "9ebaa9ca67ded4268f2dd3b954fdf374da98ebdb6078b88a5d40e558973e9860",
  "policy_decision": {"allowed": true, "violations": [], "policy_hash": "9ebaa9ca..."},
  "topology_hash": "48804b3a0cbfeea22cc86891b9b32d0a006d1bcde19c81ffc3511470ba85082f",
  "workload_preset": "image-gguf-safe",
  "engine": "llama",
  "emitted_argv": [],
  "placement_summary": {
    "mode": "single_gpu",
    "selected_aliases": ["dev-5171d057"],
    "estimated_peak_vram_mib": 9000,
    "thermal_margin_c": 43.0
  },
  "lease_pre_hash": null,
  "lease_post_hash": null,
  "exit_code": 0,
  "duration_s": 0.0,
  "receipt_hash": "d7e1debe78b0d67aba5e4ad7bc1666a51209a3906b06fb7623c09c7e80a149b0"
}
```

Set `SILICON_SCHED_RECEIPT_KEY` in the environment to attach an optional
HMAC-SHA256 `signature` (the key is read only from the environment and is
never written to receipts or printed). Offline verification and replay:

```text
$ silicon-sched verify-receipt receipt.json --json
{"errors": [], "first_hash": "d7e1…", "last_hash": "d7e1…", "ok": true,
 "receipts_checked": 1, "signatures_verified": 0}

$ silicon-sched replay receipt.json --policy contrib/policies/local-strict.toml
receipt: rcpt-ea0bd093d2524d23 (engine=llama)
placement: mode=single_gpu selected=dev-5171d057
lease mutations: no | cooldown mutations: no
drift: none (deterministic match with current scheduler/policy)
```

`replay` re-runs the recorded masked topology + workload through the current
scheduler and optional current policy and prints a JSON/text drift diff; exit
`0` means no drift, exit `2` means drift or a tampered receipt.

## Using it on a real rig

```bash
# Read-only probe across vendors (nvidia-smi, rocm-smi, xpu-smi, Apple sysctl).
# Device ids are masked to synthetic dev-<hash> aliases; add --show-uuids to reveal.
silicon-sched probe

# Plan against live hardware and the default lease store
silicon-sched plan agent-64k --json
silicon-sched explain agent-64k --json

# Generate a command for the placement (model/host/port are overridable)
silicon-sched emit-cmd agent-64k --model models/agent-64k.gguf --host 127.0.0.1 --port 8080
silicon-sched emit-cmd image-gguf-safe --engine sdcli --model models/sd.gguf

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

# Loopback-only HTTP API (read-only status/plan endpoints)
silicon-sched serve --host 127.0.0.1 --port 11490 --policy contrib/policies/local-strict.toml
curl -s localhost:11490/healthz
curl -s localhost:11490/v1/topology
curl -s localhost:11490/v1/leases
curl -s localhost:11490/v1/policy
curl -s 'localhost:11490/v1/plan?preset=agent-64k'
curl -s -X POST localhost:11490/v1/plan -d @examples/workloads/image-gguf.json
curl -s -X POST localhost:11490/v1/verify-receipt -d @.state/receipt.json
```

For CI, dry-runs, and "what-if I buy a second P40" planning, pass
`--topology my-rig.json` (or YAML) and skip live probing entirely.

### HTTP endpoints

| Endpoint | Method | Purpose |
| --- | --- | --- |
| `/health`, `/healthz` | GET | Service/version health |
| `/v1/topology` | GET | Full topology JSON |
| `/v1/leases` | GET | Lease store snapshot (read-only, no reaping) |
| `/v1/plan` | GET (`?preset=` or `?workload=<json>`) / POST (workload JSON) | Dry-run placement receipt + `exit_code` (0 ok, 2 rejected/policy denied, 4 bad input); never mutates leases/cooldown |
| `/v1/policy` | GET | Active policy document + `policy_hash` (or `null` / no-policy hash) |
| `/v1/verify-receipt` | POST (receipt JSON, receipts list, or `{"receipts": [...]}`) | Offline verification of canonical hash, chain, and optional HMAC signature; read-only |
| `/status`, `/plan` | GET / POST | Legacy v0.2 endpoints (kept for compatibility) |

Non-loopback binds are refused unless `--allow-non-loopback` is passed.

## CLI reference

| Command | Purpose |
| --- | --- |
| `silicon-sched probe [--mock FILE] [--json] [--show-uuids]` | Read-only multi-vendor probe, or load a topology file (ids masked by default) |
| `silicon-sched plan [WORKLOAD] [--config FILE] [--topology FILE] [--store PATH] [--explain] [--json] [--emit-cmd] [--engine llama\|sdcli] [--policy FILE] [--receipt-out PATH]` | Deterministic placement receipt, optional policy gate and receipt |
| `silicon-sched explain [WORKLOAD] [--config FILE] [--topology FILE] [--store PATH] [--json]` | Per-device score breakdown, VRAM budget, exact rejection reasons, advice |
| `silicon-sched emit-cmd [WORKLOAD] [--engine llama\|sdcli] [--binary llama-server\|llama-cli] [--model PATH] [--host H] [--port N] [--policy FILE] [--receipt-out PATH] [--json]` | Generate a safe `llama-server`/`llama-cli`/`sd-cli` command (exit 2 on refusal/policy denial) |
| `silicon-sched verify-receipt <PATH> [--json]` | Verify receipt hash, chain continuity and optional HMAC (exit 0 valid, 2 tampered/mismatch) |
| `silicon-sched replay <RECEIPT.json> [--policy FILE] [--json]` | Offline replay + deterministic drift diff (no lease/cooldown mutation) |
| `silicon-sched simulate [--json]` | Deterministic synthetic multi-job proof transcript |
| `silicon-sched lease status\|acquire\|release\|reap [--timeout S] [--config FILE] [--store PATH]` | Crash-proof priority lease store |
| `silicon-sched run [WORKLOAD] [--config FILE] [--topology FILE] [--dry-run] [--telemetry PATH] [--policy FILE] [--receipt-out PATH] -- <cmd...>` | Supervised run with policy gate, thermal/reserve trip, receipt |
| `silicon-sched doctor [--config FILE] [--store PATH] [--fix] [--json]` | Store health: stale/dead leases, corruption, orphan temps |
| `silicon-sched calibrate\|stats --telemetry PATH [--window N] [--json]` | Read-only telemetry summary and reserve/thermal suggestions |
| `silicon-sched demo [--json]` | Synthetic demo scenarios (no live hardware/state) |
| `silicon-sched serve [--host 127.0.0.1] [--port 11490] [--policy FILE] [--allow-non-loopback]` | Loopback-only HTTP API |

### Exit-code contract (for shell wrappers)

| Code | Meaning |
| --- | --- |
| `0` | OK |
| `2` | Admission rejected or hard-guard refusal (plan, explain, lease acquire, emit-cmd) |
| `3` | Lease store busy (lock timeout) or supervised run timeout |
| `4` | Config / input error (bad args, workload, config, missing tool) |
| `1` | Other error (doctor found issues, simulation proof failed, unexpected runtime error) |

With `--json`, handled errors are emitted on stderr as
`{"ok": false, "exit_code": <n>, "error": "<message>"}`.

### Built-in workload profiles

| Preset | Kind | Envelope | Notes |
| --- | --- | --- | --- |
| `agent-64k` | llm | 13000 MiB, ctx 65536, fp16, `preferred_mem_class=hbm` | q8_0 KV cache; `prefer_flash_attn` → `--flash-attn on` when supported, omitted with warning otherwise; long-prompt MTP off with PP warning |
| `coding-fast-mtp` | llm | 8000 MiB, ctx 16384, fp16, q8_0 KV | short-prompt profile: `--spec-type draft-mtp` enabled |
| `image-gguf-safe` | image | 9000 MiB, single GPU, fp16 | capacity headroom favors large-VRAM cards; carries `sd-cli` defaults (1024×1024, 25 steps, cfg 6.5) |
| `moe-ram-offload` | moe_hybrid | 90000 MiB, `allow_cpu_offload=true`, `n_cpu_moe=24` | oversized MoE → GPU+RAM offload + AVX-512 warning |

Workloads may also be JSON/YAML files or inline JSON objects. Unknown fields
are rejected loudly (typos fail closed). Optional workload fields
`prefer_flash_attn`, `kv_cache_vram_mib`, `compute_buffer_mib`,
`image_width/height/steps/cfg_scale/output` tune command emission and the
explanation budget.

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
  leases.
- [`contrib/health-check.sh`](contrib/health-check.sh): minimal wrapper that
  maps the JSON exit-code contract to ok/degraded/busy/config-error messages.
- [`scripts/verify_package.sh`](scripts/verify_package.sh): builds wheel +
  sdist, SHA256SUMS, fresh-venv install smoke (`--help`, `--version`, `demo`).
- [`.github/workflows/release.yml`](.github/workflows/release.yml): `v*` tag
  release workflow (build, checksums, smoke install, artifact upload; no PyPI
  secrets required).

## What it guarantees

The full set of invariants lives in
[`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md). The load-bearing ones:

- **Failed-Admission Cooldown Invariant** — a failed admission (VRAM-short,
  thermal, capability, contention, lock timeout) never creates, touches, or
  extends the cooldown file. Only an explicit healthy `release()` writes
  lifecycle markers.
- **Hard capability guards, fail closed** — NVIDIA FP8 needs Ada `sm_89`+,
  BF16 needs Ampere `sm_80`+; AMD/Intel/Apple baseline tables; FlashAttention
  only where verified; `sd-cli` refuses FP8/BF16 on Pascal/Volta; unknown
  vendors/architectures are rejected, never assumed.
- **Deterministic, transparent scoring** — pure function, UUID tie-break,
  documented weights, per-GPU rejection reasons, plain-English advice, and an
  `explain` breakdown of every component and the VRAM budget.
- **Single-writer atomic lease store** — `fcntl.flock` + temp file + `fsync` +
  `os.replace`; exclusive GPU allocations; dead-PID and TTL reaping.
- **Safe command generation** — hard refusal for unsupported precision or
  unpermitted offload; no shell strings (argv list + `shlex.join`); loopback
  bind by default; FlashAttention emitted only when the selected silicon
  supports it.
- **Loopback-only HTTP API** — `127.0.0.1` by default; non-loopback refused
  without an explicit flag; `/v1/plan` is dry-run and can never execute a
  command or mutate leases/cooldown.
- **Fail-closed policy gate** — invalid/missing required policy fields exit 4;
  denials exit 2; `local_only` refuses remote endpoints/URLs; strict model-root
  checks block traversal and escaping symlinks; denied admissions leave
  cooldown bytes/mtime/size/inode untouched.
- **Tamper-evident receipts** — canonical sorted-key SHA-256 `receipt_hash`
  over every field except `signature`, `prev_receipt_hash` chain continuity
  across JSONL logs, optional HMAC-SHA256 verified offline; receipts contain
  aliases/masked topology only and never signing keys.
- **Supervised runner** — injectable telemetry, thermal/reserve trip with
  `SIGTERM → grace → SIGKILL`, lease always released in `finally`.
- **Privacy by default** — `probe` masks device ids and PCI addresses;
  telemetry logs aliases only; repo tests scan for real UUIDs, PCI BDFs, home
  paths, emails, tokens, keys, and the local hostname.

## Honest caveats (v0.4.0)

- **Receipts record masked synthetic topology** (`dev-<hash>` aliases, masked
  PCI) for privacy. Replay can only detect drift that is visible on that
  masked record; raw device identity and host-specific absolute paths are
  intentionally absent (home paths in argv are redacted to `<home>`).
- HMAC signatures prove integrity + knowledge of the shared env key, not
  identity or provenance. The key is read only from
  `SILICON_SCHED_RECEIPT_KEY`; keep it out of logs and rotate it if exposed.
- Replay evaluates with an empty active-lease set (lease state is not embedded
  in receipts; only opaque `lease_pre_hash`/`lease_post_hash` are recorded),
  so drift caused solely by concurrent leases is expected.
- `allowed_model_roots` is a lexical + symlink-resolved prefix check performed
  at evaluation time against the current working directory; it is not a
  sandbox for the spawned process (the runner still executes your command).
- Policy `max_temp_c` / `max_projected_temp_c` apply to the selected GPUs;
  `require_flash_attn_for_ctx_over` applies when `ctx_size` is strictly
  greater than the threshold.
- The per-vendor capability tables are conservative **baselines**, not
  benchmark results. Verify vendor-specific flags (especially AMD FP8 and
  Apple Metal kernels) against your runtime before relying on them; unknown
  entries fail closed until added with tests.
- `llama.cpp` / `stable-diffusion.cpp` flags evolve: `--flash-attn on`,
  `--cache-ram`, `--spec-type draft-mtp`, and `--n-cpu-moe` are emitted for
  recent builds; check `llama-server --help` / `sd-cli --help` on your pinned
  versions. `sd-cli` flag names follow the current stable-diffusion.cpp CLI
  (`-m`, `--width`, `--height`, `--steps`, `--cfg-scale`, `-o`).
- `float16` is assumed to run on all supported silicon; FP8/BF16 are gated by
  capability. Quantized GGUF precision is not modeled per-quant.
- Explanations use a documented VRAM budget heuristic (5% compute buffer, 20%
  KV cache for LLM/MoE, 0 for image) unless the workload supplies
  `compute_buffer_mib` / `kv_cache_vram_mib`.
- `simulate` uses synthetic hardware and an ephemeral lease store; it proves
  scheduler/lease invariants, not real GPU performance.
- The lease store is a local coordination file, not a security boundary
  between mutually hostile local users (see [`SECURITY.md`](SECURITY.md)).

## Development

```bash
pip install -e ".[dev]"
bash scripts/verify_all.sh       # ruff check, ruff format --check, mypy --strict, pytest (coverage >= 85%), privacy scan
bash scripts/verify_package.sh   # build wheel + sdist, SHA256SUMS, fresh-venv install smoke
```

Zero runtime dependencies — Python 3.11+ standard library only. Optional
PyYAML is not required; JSON and a safe YAML subset are parsed in-tree.

## License & citation

MIT — see [`LICENSE`](LICENSE). Citation metadata is in
[`CITATION.cff`](CITATION.cff). Security policy: [`SECURITY.md`](SECURITY.md).
Contributions: [`CONTRIBUTING.md`](CONTRIBUTING.md). Release notes:
[`docs/RELEASE_NOTES_v0.4.0.md`](docs/RELEASE_NOTES_v0.4.0.md) and
[`docs/RELEASE_NOTES_v0.3.0.md`](docs/RELEASE_NOTES_v0.3.0.md).
