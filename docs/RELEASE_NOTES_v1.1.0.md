# silicon-sched v1.1.0 Release Notes

Zero-dependency Python 3.11+ stdlib release focused on mixed-architecture MoE serving, Volta KV performance, native MTP speculative decoding, and safe tool-calling codegen.

## Highlights

- **Tool-calling & chat template flags (`enable_jinja`, `chat_template_file`):**
  - `Workload.enable_jinja` emits `--jinja` on `llama-server` (omitted on `llama-cli`, registered in `_BOOL_FLAGS` for `supported_flags` filtering).
  - `Workload.chat_template_file` emits `--chat-template-file <path>` so HF-converted GGUFs lacking embedded `tokenizer.chat_template` metadata do not silently fall back to plain ChatML with zero tool calls.
- **Micro-batch & native MTP speculative decoding (`ubatch_size`, `spec_type`, `ctx_size_draft`):**
  - Emits `--ubatch-size`, `--spec-type`, and `--ctx-size-draft` when configured (`>= 0` validated).
- **Dynamic MoE expert cache guardrail (`moe_cache_mib`):**
  - Emits `--moe-cache-mib N` and warns when a small single-GPU budget (`< 12000 MiB`) risks PCIe thrashing on large MoE models.
- **Volta (`sm_70`) quantized-KV advisory:**
  - Warns when FlashAttention is paired with non-`f16` KV cache on Volta GPUs, where per-call dequantization penalizes prefill throughput.
- **New built-in preset `moe-hbm-64k`:**
  - Preconfigured for HBM-first 64K hybrid MoE serving (`f16` KV, `n_cpu_moe=32`, `ubatch_size=2048`, `ctx_size_draft=8192`, `spec_type="mtp:n_max=1,p_min=0.0"`, `enable_jinja=True`).
- **Field benchmark notes:** Added [`docs/mixed-gpu-zen2-moe-tuning.md`](mixed-gpu-zen2-moe-tuning.md).
