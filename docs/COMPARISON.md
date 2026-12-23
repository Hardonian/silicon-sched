# Comparison: where silicon-sched fits (and where it does not)

silicon-sched is **not** an inference engine, a scheduler daemon, or a sandbox.
It is a single-host placement preflight + lease-led supervised launcher that
sits in front of `llama-server`, `sd-cli`, `vllm`, ComfyUI, or plain Python
jobs. The honest question is: which tool should own which decision?

## Decision ownership

| Decision | silicon-sched | `systemd-run --scope` + env | llama-swap | Ollama | vLLM | GPUStack | Slurm (GRES) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Mixed-arch capability guards + exact refusal reasons | **yes** (NVIDIA table solid; AMD/Intel/Apple baselines) | no | no | no | runtime error | partial | no |
| Deterministic explainable placement | **yes** | no | no | heuristic | no | partial | no |
| Device containment (kernel-enforced) | **no** | **yes** (`DeviceAllow=`, cgroup devices, `AllowedCPUs=`) | no | no | no | yes (containers) | **yes** |
| Queue, priority ordering, preemption, fair share | **no** (priority is audit metadata) | no | no | no | no | no | **yes** |
| Cross-process lease + crash residue detection | advisory file lease + fencing epoch | scope lifetime | N/A | N/A | N/A | DB scheduler | controller |
| Multi-host coordination | **no** | no | no | no | no | yes | yes |
| Metrics / structured logs / health | JSON request logs + opt-in JSONL telemetry | journal + systemd | proxy logs | metrics | rich | rich | rich |
| Serves tokens/images | no | no | proxies engines | yes | yes | no | no |

## Against raw scripts + `systemd-run --scope`

A ten-line script with `CUDA_VISIBLE_DEVICES`, `nvidia-smi --query-gpu`, and
`systemd-run --scope -p DeviceAllow=...` already beats silicon-sched on
**enforcement** (device cgroups, CPU affinity, kill-all semantics) and on
**process lifetime** (scope teardown). silicon-sched wins only when you need:

- per-architecture capability/dtype refusals with reasons (FP8/BF16/FlashAttention),
- a deterministic weighted choice across heterogeneous cards,
- the same placement knowledge baked into a generated engine command, and
- an audit record of what was planned and admitted.

If you only need "pin this job to GPU 1", use the script. If you need hostile
workload isolation, use `systemd-run --scope` or a container with device cgroups
— silicon-sched does not sandbox.

## Against llama-swap

llama-swap is a proxy that starts/stops preconfigured `llama.cpp` servers on
request. It does not arbitrate GPU capacity between unrelated callers, model
capabilities, or thermals; that is by design. silicon-sched can plan a server
instance and mark a lease before llama-swap starts it, but there is no built-in
integration. For "one model at a time, hot swap" llama-swap is the better tool.

## Against Ollama

Ollama owns model registry, loading, and serving; its placement is a free-VRAM
heuristic. It has no per-dtype capability table, no lease arbitration across
independent clients, and no explainable rejection reasons. On a mixed
Pascal/Volta/Ampere rig those are the decisions that fail late. Combine:
silicon-sched plans and prints `CUDA_VISIBLE_DEVICES`; run Ollama with that pin.

## Against vLLM

vLLM is the right tool for homogeneous fast GPUs with NVLink and throughput
serving. It assumes uniform capability and fast interconnect, and reports many
mistakes only at load/run time. silicon-sched is useful for single-GPU vLLM
instances or for deciding whether a split on this rig is even sane (the
`no_p2p` penalty). It is not a substitute for vLLM scheduling.

## Against GPUStack and Slurm

GPUStack and Slurm are real schedulers: queues, multi-host, container/cgroup
isolation, fair share. silicon-sched has none of that. If you need any of
those properties, use them. silicon-sched is for one box, one cooperative
user, and a heterogeneous GPU mix — and for that box its "why this card"
explanation and legacy capability guards are the differentiator.

## When silicon-sched is the wrong tool

- You have one GPU and one workload. Use the engine directly.
- You need preemption, fairness, queues, or multi-host. Use Slurm, GPUStack,
  Kubernetes device plugins, or Ray.
- You need process/filesystem/network isolation. Use `systemd-run --scope`,
  containers, or VMs; the runner is not a sandbox.
- You want a model server. This is not one.

## Design trade-offs

- **File-based lease store instead of a daemon.** No service to babysit; one
  JSON file guarded by `flock`, shared locks for readers, atomic writes,
  boot-id/PID-start identity, monotonic TTL, fencing epochs. Trade-off: it is
  local-filesystem coordination, refused on NFS/FUSE-class mounts, and a lease
  is advisory (a surviving process can still use the GPU).
- **Hard filters before scoring.** Incompatible or cooled-down GPUs are
  excluded with exact reasons, never "scored low". Trade-off: new architectures
  need an explicit table entry; unknown NVIDIA names warn and use conservative
  defaults.
- **No ML in placement.** Weights are constants in `scheduler.py`; no learned
  performance model, no GGUF introspection. VRAM demand is user-supplied and the
  budget is a documented heuristic.
- **Userspace policy, not a boundary.** Policy checks argv/env/model paths at
  evaluation time and again before spawn; it cannot stop a child from opening
  its own sockets or following a symlink swapped after the check.
- **Zero runtime dependencies.** Python 3.11+ stdlib only, including a YAML
  subset parser. Trade-off: exotic YAML is rejected; JSON is always accepted.
- **No binary version probing yet.** `llama.cpp`/`sd-cli` flags churn; emitted
  flags target recent builds and must be checked against your pinned binary.
