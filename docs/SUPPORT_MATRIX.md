# Support matrix (v1.0)

Honest scope: **Linux single-host is the production target.** Everything else
is either modeled in static capability tables (used for placement decisions)
or best-effort probing, and is labeled as such.

## Runtime and platforms

| Platform | Status | Notes |
| --- | --- | --- |
| Linux x86_64/arm64, Python 3.11+ | **Supported / tested** | Pure stdlib runtime (`dependencies = []`). cgroup v2 containment, `/proc` PID identity, `flock`, loopback HTTP. |
| macOS, Python 3.11+ | Probe/model only | `sysctl` probe, static Apple capability table, no device-masking env var (explicitly reported); containment backend `none`. Not tested in CI. |
| Windows | Not supported | POSIX locks/PGID/pidfd/signals are required. |

## GPU backends

Static capability tables drive placement (VRAM, memory class, dtype support,
FlashAttention, P2P penalty); live probes (`nvidia-smi`, `rocm-smi`,
`xpu-smi`, `sysctl`) refine topology when available.

| Vendor / compute caps | Static placement | Live probe | Validation status |
| --- | --- | --- | --- |
| NVIDIA `sm_60`–`sm_120` | Yes | `nvidia-smi` | Matrix covers Pascal (sm_61, e.g. P40 24GB), Volta (sm_70, e.g. V100 16GB), Ampere (sm_86, e.g. RTX 3060 12GB) and newer caps; mixed-arch reference scenarios (no P2P, host-RAM offload) are exercised in tests/demo. Hardware-specific behavior still depends on your driver/toolkit; verify with `silicon-sched probe` and `doctor`. |
| AMD CDNA2/CDNA3, RDNA3/RDNA4 | Yes | `rocm-smi` | Capability matrix + probe parsing; **not validated on AMD hardware**. Visibility env (`HIP_VISIBLE_DEVICES`, `ROCR_VISIBLE_DEVICES`) is emitted. |
| Intel Alchemist/Battlemage | Yes | `xpu-smi` | Capability matrix + probe parsing; **not validated on Intel hardware**. Visibility env `ZE_AFFINITY_MASK` is emitted. |
| Apple Silicon M1–M4 | Yes (unified memory with 0.75 usable fraction) | `sysctl` | Probe/model only; no OS-level device masking; mixed-vendor placements fail closed unless `--allow-mixed-vendor`. **Not validated on Apple hardware.** |

No P2P is assumed unless the topology reports it; P2P links are penalized in
scoring. Device visibility masking is environment-variable based and is not a
kernel boundary.

## Containment backends

| Backend | Platform | Status |
| --- | --- | --- |
| `systemd` (`systemd-run --user --scope`) | Linux with reachable `systemd --user` | Preferred; tested. Adds cgroup v2 scope, optional MemoryMax/TasksMax/AllowedCPUs. |
| `cgroupfs` | Linux with writable delegated cgroup v2 subtree | Tested with fake cgroupfs + host availability; post-spawn attach caveat documented. |
| `none` | Any | Explicit opt-out (`--containment none`) or fallback when unavailable (warns); lease + process-group + pidfd cleanup still active. |

Containment is not a seccomp/namespace sandbox; see `SECURITY.md`.

## Engines and adapters

| Engine | Support | Notes |
| --- | --- | --- |
| llama.cpp `llama-server` / `llama-cli` | **Supported** | `--probe-engine` filters emitted flags to advertised ones (cached by binary SHA-256); required flags missing → refusal. |
| `sd-cli` (stable-diffusion.cpp) | Supported adapter | Flag filter/capability probing; image workloads only. |
| vLLM (`vllm serve`) | Single-GPU only (v0.8+) | No tensor-parallel/offload; `--gpu-memory-utilization` derived from budget (capped 0.95). `--probe-engine` does not probe vLLM serve flags. |
| ComfyUI | Loopback HTTP adapter | `POST /prompt` + poll `/history/<id>`; no auth/upload/websocket; API-format workflow JSON. |
| Ollama / LM Studio / other runners | Not managed | Run them via `silicon-sched run <workload> -- <cmd...>` with your own command; placement/lease/containment apply. |

## Feature summary

| Capability | Where |
| --- | --- |
| Deterministic placement + explain | `plan`, `explain`, `emit-cmd` |
| GGUF-derived VRAM budgets + calibration | `plan --from-gguf`, `calibrate --commit` |
| Durable queue (priority + FIFO, no preemption) | `run --queue`, `queue status|cancel` |
| Lease-scoped ports + loopback readiness | `run --auto-port`, `run --ready-url` |
| Policy gate v2 (roots, SHA-256 allowlists, flags/engines/env) | `--policy`, `contrib/policies/` |
| Receipts (hash chain, HMAC, Ed25519, anchors) | `verify-receipt`, `keygen`, `anchor` |
| Observability (Prometheus `/metrics`, OTLP JSON push) | `serve`, `metrics`, `export-metrics` |
| Read-only MCP stdio server | `mcp` |
| Loopback API | `serve` |

## Verification

```bash
silicon-sched doctor --containment --engines
silicon-sched probe --json            # live topology; read-only
silicon-sched demo                    # synthetic mixed-GPU scenarios
scripts/verify_all.sh                 # tests/lint/types/privacy
scripts/audit_examples.sh             # bundled examples + read-only commands
```
