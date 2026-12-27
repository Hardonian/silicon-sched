# 62–77 tok/s on a 38 GB MoE Model Using a Used V100, a P40, and 8-Channel DDR4

*Full writeup also published on [hardonia.store/blog](https://hardonia.store/blog).*

Most local-LLM guides assume a matched pair of modern 24–32 GB GPUs. Real homelabs are heterogeneous: a 16 GB Tesla V100 (`sm_70`), a 24 GB Tesla P40 (`sm_61`), a 12 GB RTX 3060 (`sm_86`), and 256 GB of 8-channel DDR4 RAM on a 32-core Zen 2 server CPU (AVX2).

These seven benchmark-verified findings drove the Volta KV, MTP, `--chat-template-file`, and `--moe-cache-mib` guardrails in `silicon-sched`:

## 1. On Volta (`sm_70`), `f16` KV Cache Beats `q8_0` KV
Volta dequantizes `q8_0` KV cache back to `f16` on every FlashAttention call. On hybrid linear-attention MoE models (only 10 full-attention layers), switching `-ctk f16 -ctv f16` fits 64K context on a 16 GB V100 and boosted `pp512` by **+23.8%** (`646.0` vs `521.8 tok/s`), `pp4096` by **+4.0%** (`966.8` vs `929.8 tok/s`), and `tg128` by **+1.0%**.

## 2. Native MTP Self-Speculative Decoding Is Free Speed — With a Draft Context Cap
Enabling `--spec-type mtp:n_max=1,p_min=0.0` initially OOM'd until paired with `-cd 8192` and stepping `-ncmoe 30` → `32`. Result: **91–97% draft acceptance**, **61–67 tok/s live decode**, and **+1.4 GB more free VRAM** on the V100.

## 3. Dynamic MoE Expert Cache (`--moe-cache-mib`) Only Wins With Large Budgets
On a single 16 GB V100, `--moe-cache-mib 7500` thrashed PCIe down to **34.7 tok/s** (vs **61.3 tok/s** static `-ncmoe 32`). Across V100 + P40 (`-sm layer`) with `--moe-cache-mib 24000`, warm decode reached **64.15 tok/s** with >3 GB free on both GPUs.

## 4. DeltaNet Recurrent Checkpoints Cut Multi-Turn TTFT by 10–32×
Hybrid linear-attention models restore from saved context checkpoints rather than arbitrary KV truncation. In real multi-turn agent sessions, checkpoint restore cut a 5,354-token prompt from **11.0 s → 336 ms** (**32.8× faster**).

## 5. Missing `tokenizer.chat_template` Breaks Tool Calling Silently
HF-converted GGUFs whose upstream repo stores `chat_template.jinja` outside `tokenizer_config.json` omit `tokenizer.chat_template`, causing `llama-server --jinja` to fall back to plain ChatML (HTTP 200, `0 tool calls`). Passing `--chat-template-file` restores structured OpenAI tool calling immediately.

## 6. Zero-Dollar P40 Unlock: `IQ4_KS_R4` + `--estimate-imatrix` Hits 77.5 tok/s in 100% VRAM
Quantizing the 36.0 GB `Q8_0` model to `IQ4_KS_R4` (`18.2 GiB`) with `--estimate-imatrix` while keeping `output.weight`, `token_embd.weight`, `attn_k/v`, MoE routers, and the native MTP head at `Q8_0` fits **100% inside a 24 GB P40** (`21.7 / 24.0 GiB`, `0%` CPU offload, `33–38°C`) at **75.4–77.5 tok/s** with **95–100% MTP acceptance** and full OpenAI tool calling.

## 7. Zen 2 Physical-Core Pinning + 32 GB RAM Prompt Cache
Pinning `llama-server` strictly to physical cores `0–31` (`taskset -c 0-31`, one thread per physical core across all 8 × 16 MiB L3 CCXs) with `--cache-ram 32768` lifted V100 + DDR4 hybrid decode to **66.7–67.2 tok/s** while keeping hundreds of DeltaNet checkpoints warm in host RAM.
