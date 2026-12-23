# Comparison: silicon-sched vs Ollama, llama-swap, and vLLM

silicon-sched is **not** an inference engine. It is a placement, capability,
thermal, and lease layer that sits in front of one. The right question is not
"which one wins" but "which one owns which decision".

## Decision ownership

| Decision | silicon-sched | Ollama | llama-swap | vLLM |
| --- | --- | --- | --- | --- |
| Which GPU / GPUs should run this job? | Yes — deterministic, weighted, explainable | Heuristic from free VRAM | No — proxy for preconfigured servers | Tensor-parallel across a pool |
| Hard dtype/architecture guards (FP8, BF16, FlashAttention) | Yes — fail closed, exact reasons | No | No | Runtime error after load |
| Thermal ceiling and thermal-slope projection | Yes | No | No | No |
| Cross-process exclusive GPU leases with crash reaping | Yes | No | No | No |
| P2P-aware multi-GPU split penalties (NVLink / PCIe / none) | Yes | No | No | Assumes fast interconnect |
| Host-RAM offload advisory (`--cpu-moe`, KV cache, AVX-512 warning) | Yes | Partial (model-level flags) | Pass-through flags | CPU offload limited |
| Serves tokens / images | No | Yes | Yes (proxies llama.cpp) | Yes |
| Model download / registry | No | Yes | No | No |
| Request batching / continuous batching | No | Partial | No | Yes |

## Ollama

Ollama runs models and decides which GPU to use from free memory. That is fine
on a single GPU or a homogeneous box. It has no capability table (an FP8 or
BF16 model can be scheduled onto a card that cannot accelerate it), no thermal
slope awareness, no cross-process lease, and no way to ask "why was this GPU
rejected". On a mixed Pascal/Volta/Ampere rig, those are exactly the decisions
that go wrong at 2 a.m.

**Combine them:** use silicon-sched to place and lease, then run Ollama with an
explicit `OLLAMA_SCHEDULER_...` / `CUDA_VISIBLE_DEVICES` pinned to the receipt.

## llama-swap

llama-swap is a clean proxy that starts and stops preconfigured `llama.cpp`
servers on request. It does not know about compute capabilities, thermal
limits, or cross-caller VRAM ledgers; two clients requesting different servers
are not arbitrated against each other at the GPU level.

**Combine them:** let silicon-sched decide the placement for a server instance
and lease the GPUs before llama-swap starts it.

## vLLM

vLLM is the right tool when you have a homogeneous pool of fast GPUs with
NVLink and want high-throughput serving with tensor parallelism. It assumes
fast interconnect, uniform compute capability, and it does not model thermal
slope, per-GPU rejection reasons, or crash-proof leases across unrelated local
processes. On mixed GeForce/Tesla datacenter cards, vLLM's tensor-parallel
split is frequently slower than two independent single-GPU workers — which is
why silicon-sched's `no_p2p` split penalty exists.

**Combine them:** use silicon-sched only for single-GPU placement of vLLM
instances, or for homogeneous subsets of your rig.

## When silicon-sched is the wrong tool

- You have one GPU and one workload. Use the engine directly.
- You need multi-tenant, networked GPU scheduling across many machines. Use a
  cluster scheduler (Kubernetes + device plugin, Slurm, Ray). silicon-sched is
  local, single-host, and file-based by design.
- You want a model server. This is not one.

## v0.2 additions

silicon-sched now also emits the llama.cpp invocation for the chosen placement
(`emit-cmd` / `plan --emit-cmd`): exact argv, headroom-weighted tensor split,
layer/row split mode, cache types, FlashAttention guard, RAM cache sizing, and
MoE expert-offload flags with explicit warnings. The same placement receipt can
still be handed to any other engine instead.

The capability matrix is multi-vendor: NVIDIA Pascal through Blackwell, AMD
CDNA 2/3 and RDNA 3/4, Intel Arc Alchemist/Battlemage, and Apple Silicon
M1–M4 (unified memory). Probe coverage includes `rocm-smi`, `xpu-smi`, and
Apple `sysctl`/`system_profiler` when present; missing tools are skipped
gracefully.

## v0.3 additions

- `explain` exposes every score component and the VRAM budget behind a
  placement, so "why not the P40?" has a numeric answer instead of a guess.
- `simulate` demonstrates thermal backoff, lease contention, and cooldown
  preservation on synthetic hardware without a real multi-GPU rig.
- `emit-cmd --engine sdcli` covers stable-diffusion.cpp image workloads with
  resolution/steps/cfg-scale flags and Pascal/Volta FP8/BF16 refusals.
- `serve` adds read-only `/v1/*` endpoints (`/healthz`, `/v1/topology`,
  `/v1/leases`, `/v1/plan`) for dashboards and shell wrappers without
  mutating leases or cooldowns.
- `scripts/verify_package.sh` and `.github/workflows/release.yml` provide a
  reproducible wheel/sdist build with checksums and a fresh-venv smoke test.

## Design trade-offs

- **File-based lease store instead of a daemon.** No service to babysit, no
  port to lose, crash-safe via `flock` + atomic replace. Trade-off: local
  filesystem reliability is assumed and it is not a security boundary against
  other local users.
- **Hard filters before scoring.** Incompatible GPUs are never "scored low" —
  they are excluded with an exact reason. Trade-off: new GPU architectures
  require an explicit capability-table entry (fail closed on purpose).
- **No ML in placement.** Weights are constants you can read in
  `scheduler.py` and unit tests assert them. Trade-off: no learned performance
  model; latency tuning is the engine's job.
- **Zero runtime dependencies.** Stdlib only, including a safe YAML subset
  parser. Trade-off: exotic YAML features (anchors, tags, block scalars) are
  rejected; use JSON if you need anything unusual.
