# silicon-sched

**Capability-aware, thermal-slope-aware, crash-proof scheduler for mixed
multi-GPU + big-RAM AI rigs.**

Tell it what a workload needs (VRAM, dtypes, FlashAttention, multi-GPU, RAM
offload). Tell it what your GPUs actually are (compute capability, free VRAM,
temperature, thermal slope, P2P links). Get a deterministic placement receipt —
or exact per-GPU reasons why nothing fits.

It is not an inference engine. It is the placement and lease layer *underneath*
`llama-server`, `vllm`, ComfyUI, or plain Python jobs, built for the kind of
machine people actually own: a V100 + a P40 + an RTX 3060 sharing one PCIe root
complex, with 256 GB of host RAM.

```
Workload ──► Capability Filter ──► Physics Solver ──► Flock Lease Manager ──► Supervised Runner
              (hard guards,       (transparent        (atomic JSON store,     (telemetry poll,
               fail closed)        weights, no ML)     temp+fsync+replace)     SIGTERM→SIGKILL)
```

## Why not Ollama / llama-swap / vLLM?

| Tool | What it does | What it does not do |
| --- | --- | --- |
| **Ollama** | Runs models, picks a GPU from free VRAM | No compute-capability guard (FP8/BF16 silently mis-scheduled), no thermal-slope projection, no cross-process lease, no P2P-aware split scoring, no RAM-offload advisory |
| **llama-swap** | Proxies and swaps local `llama.cpp` servers on demand | No heterogeneous-GPU arbitration, no VRAM ledger across callers, no capability or thermal hard filters |
| **vLLM** | High-throughput LLM serving with tensor parallelism | Built for homogeneous GPU pools; no mixed Pascal/Volta/Ampere placement, no thermal or lease discipline, heavy dependency stack |
| **silicon-sched** | Placement + priority lease + supervised execution | Does not serve models; it decides *where* a job may run and *guards* it while it runs |

Use silicon-sched as the front door, then hand the selected
`CUDA_VISIBLE_DEVICES` to the engine you already trust. More detail (including
when each tool is the right choice) in [`docs/COMPARISON.md`](docs/COMPARISON.md).

## 30-second quickstart (works on a laptop with zero GPUs)

```bash
git clone https://github.com/Hardonian/silicon-sched.git
cd silicon-sched
python3 -m venv .venv && . .venv/bin/activate
pip install -e ".[dev]"

# 1. Inspect the synthetic 3-GPU rig (V100 + P40 + RTX 3060, no P2P, no AVX-512)
silicon-sched probe --mock examples/frankenstein_3gpu_no_p2p.json

# 2. Image workload -> 24 GB P40 (capacity headroom beats the 3060's display penalty)
silicon-sched plan examples/workloads/image-gguf.json \
  --topology examples/frankenstein_3gpu_no_p2p.json --store /tmp/ss/leases.json

# 3. FP8 workload -> rejected on P40 / V100 / 3060 with exact reasons (exit code 2)
silicon-sched plan examples/workloads/fp8-llm.json \
  --topology examples/frankenstein_3gpu_no_p2p.json --store /tmp/ss/leases.json

# 4. 64K-context LLM -> V100 HBM2 (bandwidth + FP16 Tensor Cores + HBM bonus)
silicon-sched plan examples/workloads/llm-64k.json \
  --topology examples/frankenstein_3gpu_no_p2p.json --store /tmp/ss/leases.json

# 5. Oversized MoE -> GPU + host-RAM offload, with a no-AVX-512 warning
silicon-sched plan examples/workloads/moe-oversized.json \
  --topology examples/frankenstein_3gpu_no_p2p.json --store /tmp/ss/leases.json
```

### Example output

Image GGUF → **P40 24G**:

```text
workload: image-gguf-demo
result: ADMITTED (mode=single_gpu)
selected: GPU-synth-p40-24g
CUDA_VISIBLE_DEVICES=GPU-synth-p40-24g
estimated peak VRAM: 9000 MiB
thermal margin: 43.0 C
score breakdown:
  GPU-synth-p40-24g (Tesla P40): score=29.16 [bandwidth=2.307, capacity=21.953, tensor=0.0, display=0.0, thermal_headroom=5.0, thermal_slope=-0.1, mem_class=0.0]
rejected candidates:
  GPU-synth-rtx3060-12g (NVIDIA GeForce RTX 3060): not selected: lower score than selected GPU (-4.18 vs 29.16)
  GPU-synth-v100-16g (Tesla V100-SXM2-16GB): not selected: lower score than selected GPU (20.73 vs 29.16)
```

FP8 LLM → **rejected** (exit code `2`):

```text
workload: fp8-llm-demo
result: REJECTED (mode=rejected)
rejected candidates:
  GPU-synth-p40-24g (Tesla P40): Tesla P40 (sm_6.1) does not support fp8; native FP8 requires Ada (sm_89) or newer; re-quantize to fp16/bf16 or INT8; Tesla P40 (sm_6.1) cannot run FlashAttention (requires sm_80+ Ampere or newer)
  GPU-synth-rtx3060-12g (NVIDIA GeForce RTX 3060): NVIDIA GeForce RTX 3060 (sm_8.6) does not support fp8; native FP8 requires Ada (sm_89) or newer; re-quantize to fp16/bf16 or INT8
  GPU-synth-v100-16g (Tesla V100-SXM2-16GB): Tesla V100-SXM2-16GB (sm_7.0) does not support fp8; native FP8 requires Ada (sm_89) or newer; re-quantize to fp16/bf16 or INT8; Tesla V100-SXM2-16GB (sm_7.0) cannot run FlashAttention (requires sm_80+ Ampere or newer)
advice: Workload requires fp8, which needs Ada (sm_89) or newer; re-quantize to fp16/bf16 or INT8 and retry. FlashAttention requires sm_80+ GPUs; disable requires_flash_attn or target an Ampere-or-newer card.
```

64K LLM → **V100 HBM2**:

```text
workload: llm-64k-demo
result: ADMITTED (mode=single_gpu)
selected: GPU-synth-v100-16g
CUDA_VISIBLE_DEVICES=GPU-synth-v100-16g
estimated peak VRAM: 12000 MiB
thermal margin: 36.0 C
```

Oversized MoE → **GPU + RAM offload**:

```text
workload: moe-oversized-demo
result: ADMITTED (mode=gpu_plus_ram_offload)
selected: GPU-synth-v100-16g
CUDA_VISIBLE_DEVICES=GPU-synth-v100-16g
estimated peak VRAM: 14488 MiB
thermal margin: 36.0 C
CPU offload recommended: yes
note: Place 14.1 GiB on Tesla V100-SXM2-16GB and offload ~73.7 GiB of weights to host RAM (--cpu-moe / --n-gpu-layers split) plus 8.0 GiB KV cache; host has 200.0 GiB free of 256.0 GiB. Host CPU lacks AVX-512 (Zen2-class): CPU MoE/prompt processing is memory-bandwidth-bound and slow; keep prompt batches small.
```

## Using it on a real rig

```bash
# Read-only probe of the live machine (nvidia-smi + lscpu + /proc/meminfo)
silicon-sched probe

# Plan against live hardware and the default lease store
silicon-sched plan my-workload.json

# Run any command under a lease (sets CUDA_VISIBLE_DEVICES, watches temp/VRAM)
silicon-sched run my-workload.json -- llama-server -m model.gguf --port 8080

# Lease inspection / recovery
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
| `silicon-sched probe [--mock FILE] [--json]` | Read-only hardware probe, or load a topology file |
| `silicon-sched plan <workload> [--topology FILE] [--store PATH] [--explain] [--json]` | Deterministic placement receipt |
| `silicon-sched lease status\|acquire\|release\|reap [--store PATH]` | Crash-proof priority lease store |
| `silicon-sched run <workload> [--topology FILE] [--store PATH] [--dry-run] -- <cmd...>` | Supervised run with thermal/reserve trip |
| `silicon-sched doctor [--store PATH] [--fix] [--json]` | Store health: stale/dead leases, corruption, orphan temps |
| `silicon-sched serve [--host 127.0.0.1] [--port 8765]` | Loopback-only HTTP API (`/health`, `/status`, `/plan`) |

Exit codes: `0` OK, `2` admission denied / incompatible, `1` error.

Workloads are JSON (or YAML-subset) files, or inline JSON objects:

```json
{
  "id": "llm-64k-demo",
  "kind": "llm",
  "priority": "interactive",
  "vram_required_mib": 12000,
  "requires_dtypes": ["fp16"],
  "requires_flash_attn": false,
  "allow_multi_gpu": true,
  "allow_cpu_offload": false,
  "preferred_mem_class": "hbm",
  "max_temp_c": 85.0,
  "kv_cache_ram_gb": 24.0,
  "ttl_s": 3600,
  "tags": ["64k-context"]
}
```

Unknown fields are rejected loudly (typos fail closed).

## What it guarantees

The full set of invariants lives in
[`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md). The load-bearing ones:

- **Failed-Admission Cooldown Invariant** — a failed admission (VRAM-short,
  thermal, capability, contention) never creates, touches, or extends the
  cooldown file. Only an explicit healthy `release()` writes lifecycle markers.
- **Hard capability guards, fail closed** — FP8 on Pascal/Volta/Ampere, BF16 on
  Pascal/Volta, FlashAttention below `sm_80`, and unknown compute capabilities
  are rejected with reasons; never silently scheduled.
- **Deterministic, transparent scoring** — pure function, UUID tie-break,
  documented weights, per-GPU rejection reasons, plain-English advice.
- **Single-writer atomic lease store** — `fcntl.flock` + temp file + `fsync` +
  `os.replace`; exclusive GPU allocations; dead-PID and TTL reaping; concurrency
  stress-tested across processes and threads.
- **Loopback-only HTTP API** — `127.0.0.1` by default, non-loopback refused
  without an explicit flag, and `POST /plan` can never execute a command.
- **Supervised runner** — injectable telemetry, thermal/reserve trip with
  `SIGTERM → grace → SIGKILL`, lease always released in `finally`.

## Development

```bash
pip install -e ".[dev]"
bash scripts/verify_all.sh   # ruff check, ruff format --check, mypy, pytest, privacy scan
```

Zero runtime dependencies — Python 3.10+ standard library only. Optional
PyYAML is not required; JSON and a safe YAML subset are parsed in-tree.

## License & citation

MIT — see [`LICENSE`](LICENSE). Citation metadata is in
[`CITATION.cff`](CITATION.cff). Security policy: [`SECURITY.md`](SECURITY.md).
Contributions: [`CONTRIBUTING.md`](CONTRIBUTING.md).
