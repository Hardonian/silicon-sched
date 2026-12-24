"""GGUF model physics, calibration state and engine probing tests (v0.7)."""

from __future__ import annotations

import json
import math
import os
import stat
import struct
from collections.abc import Callable
from pathlib import Path

import pytest

import silicon_sched.cli as cli
from conftest import make_gpu, make_topology
from silicon_sched.calibration import (
    CalibrationError,
    apply_calibration,
    commit_calibration,
    load_calibration,
    observed_peaks,
)
from silicon_sched.codegen import generate_command
from silicon_sched.engine_probe import (
    EngineProbeError,
    load_engine_cache,
    parse_help_flags,
    probe_engine,
)
from silicon_sched.gguf import (
    BASE_CONTEXT_OVERHEAD_MIB,
    EXTRA_GPU_CONTEXT_OVERHEAD_MIB,
    GgufError,
    budget_model,
    context_overhead_mib,
    parse_gguf,
    workload_from_gguf,
)
from silicon_sched.models import PlacementReceipt, Topology, Workload
from silicon_sched.scheduler import plan_placement
from silicon_sched.telemetry import RunTelemetryRecord

# ------------------------------------------------------------------ GGUF builder


def _gguf_string(text: str) -> bytes:
    raw = text.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def _kv_string(key: str, value: str) -> bytes:
    return _gguf_string(key) + struct.pack("<I", 8) + _gguf_string(value)


def _kv_int(key: str, value: int) -> bytes:
    return _gguf_string(key) + struct.pack("<I", 4) + struct.pack("<I", value)


def _kv_bool(key: str, value: bool) -> bytes:
    return _gguf_string(key) + struct.pack("<I", 7) + struct.pack("<?", value)


def _kv_array_strings(key: str, values: list[str]) -> bytes:
    body = b"".join(_gguf_string(value) for value in values)
    return (
        _gguf_string(key)
        + struct.pack("<I", 9)
        + struct.pack("<I", 8)
        + struct.pack("<Q", len(values))
        + body
    )


def write_gguf(
    path: Path,
    *,
    arch: str = "llama",
    name: str = "Synthetic Model",
    layers: int = 32,
    embedding: int = 4096,
    heads: int = 32,
    kv_heads: int | None = 8,
    ctx: int = 8192,
    experts: int | None = None,
    experts_used: int | None = None,
    tensors: list[tuple[str, tuple[int, ...], int]] | None = None,
    version: int = 3,
    include_block_count: bool = True,
    include_arch: bool = True,
    magic: bytes = b"GGUF",
) -> Path:
    if tensors is None:
        tensors = [
            ("token_embd.weight", (embedding, embedding), 12),
            ("blk.0.attn_q.weight", (embedding, embedding), 12),
            ("blk.0.ffn_down.weight", (embedding, embedding * 2), 12),
            ("blk.0.attn_norm.weight", (embedding,), 0),
        ]
    meta: list[bytes] = []
    if include_arch:
        meta.append(_kv_string("general.architecture", arch))
    meta.append(_kv_string("general.name", name))
    meta.append(_kv_int("general.file_type", 15))
    if include_block_count:
        meta.append(_kv_int(f"{arch}.block_count", layers))
    meta.append(_kv_int(f"{arch}.embedding_length", embedding))
    meta.append(_kv_int(f"{arch}.attention.head_count", heads))
    if kv_heads is not None:
        meta.append(_kv_int(f"{arch}.attention.head_count_kv", kv_heads))
    meta.append(_kv_int(f"{arch}.context_length", ctx))
    if experts is not None:
        meta.append(_kv_int(f"{arch}.expert_count", experts))
    if experts_used is not None:
        meta.append(_kv_int(f"{arch}.expert_used_count", experts_used))
    meta.append(_kv_array_strings("tokenizer.ggml.tokens", ["<unk>", "<s>", "</s>"]))

    tensor_table = b""
    for tensor_name, dims, tensor_type in tensors:
        tensor_table += _gguf_string(tensor_name)
        tensor_table += struct.pack("<I", len(dims))
        tensor_table += b"".join(struct.pack("<Q", dim) for dim in dims)
        tensor_table += struct.pack("<I", tensor_type)
        tensor_table += struct.pack("<Q", 0)
    payload = (
        magic
        + struct.pack("<I", version)
        + struct.pack("<Q", len(tensors))
        + struct.pack("<Q", len(meta))
        + b"".join(meta)
        + tensor_table
    )
    path.write_bytes(payload)
    return path


def _lineage() -> tuple[Topology, Workload, PlacementReceipt]:
    topology = make_topology([make_gpu("GPU-mp-a", vram_total_mib=24576, vram_free_mib=22000)])
    workload = Workload(id="mp-workload", vram_required_mib=1024)
    receipt = plan_placement(topology, workload)
    return topology, workload, receipt


# ------------------------------------------------------------------ GGUF parser


def test_parse_gguf_dense_and_budget_math(tmp_path: Path) -> None:
    path = write_gguf(tmp_path / "tiny-llama.gguf")
    info = parse_gguf(path)
    assert info.version == 3
    assert info.architecture == "llama"
    assert info.name == "Synthetic Model"
    assert info.quantization == "Q4_K"
    assert info.layers == 32
    assert info.context_length == 8192
    assert info.embedding_length == 4096
    assert info.head_count == 32
    assert info.head_count_kv == 8
    assert info.head_dim == 128
    assert info.expert_count == 0 and info.expert_used_count == 0
    assert info.tensor_count == 4
    assert len(info.sha256) == 64
    assert info.weights_mib > 0

    expected_weights = sum(
        math.ceil(elements * bits / 8)
        for elements, bits in (
            (4096 * 4096, 4.5),
            (4096 * 4096, 4.5),
            (4096 * 8192, 4.5),
            (4096, 32.0),
        )
    )
    assert info.weights_bytes == expected_weights
    assert info.weights_mib == math.ceil(info.weights_bytes / (1024 * 1024))

    budget = budget_model(info)
    kv_expected = 32 * 8 * 128 * 8192 * (16.0 + 16.0) / 8
    assert budget.kv_cache_mib == math.ceil(kv_expected / (1024 * 1024))
    assert budget.compute_buffer_mib == max(
        256, math.ceil((budget.weights_mib + budget.kv_cache_mib) * 0.05)
    )
    assert budget.context_overhead_mib == BASE_CONTEXT_OVERHEAD_MIB
    assert budget.total_mib == (
        budget.weights_mib
        + budget.kv_cache_mib
        + budget.compute_buffer_mib
        + budget.context_overhead_mib
    )
    assert budget.cache_type_k == "f16" and budget.cache_type_v == "f16"
    assert budget.ctx_size == 8192


def test_budget_overrides_moe_and_quant_kv(tmp_path: Path) -> None:
    path = write_gguf(
        tmp_path / "moe.gguf",
        arch="qwen2moe",
        name="Synthetic MoE",
        layers=48,
        embedding=2048,
        heads=16,
        kv_heads=4,
        ctx=32768,
        experts=60,
        experts_used=4,
        tensors=[
            ("token_embd.weight", (2048, 2048), 14),
            ("blk.0.ffn_gate_exps.weight", (2048, 1408 * 60), 12),
        ],
    )
    info = parse_gguf(path)
    assert info.architecture == "qwen2moe"
    assert info.expert_count == 60 and info.expert_used_count == 4
    assert info.head_dim == 128
    assert info.quantization == "Q4_K"

    budget = budget_model(
        info,
        ctx=4096,
        cache_type_k="q8_0",
        cache_type_v="q8_0",
        compute_buffer_mib=512,
        context_overhead_mib=128,
    )
    assert budget.ctx_size == 4096
    kv_expected = math.ceil(48 * 4 * 128 * 4096 * (8.5 + 8.5) / 8 / (1024 * 1024))
    assert budget.kv_cache_mib == kv_expected
    assert budget.compute_buffer_mib == 512
    assert budget.context_overhead_mib == 128
    assert budget.total_mib == budget.weights_mib + kv_expected + 512 + 128

    workload = workload_from_gguf(info, budget, allow_cpu_offload=True)
    assert workload.kind == "moe_hybrid"
    assert workload.allow_cpu_offload is True
    assert workload.vram_required_mib == budget.total_mib
    assert workload.ctx_size == 4096
    assert workload.kv_cache_vram_mib == budget.kv_cache_mib
    assert workload.compute_buffer_mib == 512
    assert workload.cache_type_k == "q8_0" and workload.cache_type_v == "q8_0"
    assert workload.model_path.endswith("moe.gguf")
    assert workload.id == "gguf:moe"
    assert "moe" in workload.tags


def test_context_overhead_scales_with_visible_gpus() -> None:
    assert context_overhead_mib(1) == BASE_CONTEXT_OVERHEAD_MIB
    assert context_overhead_mib(2) == BASE_CONTEXT_OVERHEAD_MIB + EXTRA_GPU_CONTEXT_OVERHEAD_MIB
    assert context_overhead_mib(0) == BASE_CONTEXT_OVERHEAD_MIB


@pytest.mark.parametrize(
    "mutator, match",
    [
        (lambda p: p.write_bytes(b"NOPE" + b"\x00" * 64), "bad magic"),
        (lambda p: write_gguf(p, version=1), "unsupported GGUF version"),
        (lambda p: write_gguf(p, include_arch=False), "general.architecture"),
        (lambda p: write_gguf(p, include_block_count=False), "block_count"),
        (
            lambda p: write_gguf(p, tensors=[("bad.weight", (16, 16), 250)]),
            "unsupported ggml tensor type",
        ),
        (lambda p: write_gguf(p).write_bytes(b"GGUF\x03\x00\x00\x00\x01"), "truncated"),
        (
            lambda p: write_gguf(p, embedding=4096, heads=30, kv_heads=8),
            "not divisible by head_count",
        ),
        (
            lambda p: write_gguf(p, layers=8, embedding=1024, heads=8, kv_heads=16),
            "exceeds head_count",
        ),
    ],
)
def test_parse_gguf_fails_closed(
    tmp_path: Path, mutator: Callable[[Path], object], match: str
) -> None:
    path = tmp_path / "bad.gguf"
    mutator(path)
    with pytest.raises(GgufError, match=match):
        parse_gguf(path)


def test_parse_gguf_missing_file_and_bad_cache_types(tmp_path: Path) -> None:
    with pytest.raises(GgufError, match="not found"):
        parse_gguf(tmp_path / "absent.gguf")
    info = parse_gguf(write_gguf(tmp_path / "ok.gguf"))
    with pytest.raises(GgufError, match="unknown KV cache type"):
        budget_model(info, cache_type_k="q3_k")
    with pytest.raises(GgufError, match="ctx must be"):
        budget_model(info, ctx=0)


# ---------------------------------------------------------------------- CLI plan


def _topology_file(tmp_path: Path) -> tuple[Path, str]:
    topology = make_topology(
        [make_gpu("GPU-plane-a", vram_total_mib=8192, vram_free_mib=7600)],
    )
    path = tmp_path / "topology.json"
    path.write_text(json.dumps(topology.to_dict()), encoding="utf-8")
    return path, "GPU-plane-a"


def _workload_file(tmp_path: Path) -> Path:
    workload = Workload(
        id="short-cut",
        vram_required_mib=1024,
        prompt_profile="short",
        requires_dtypes=("fp16",),
    )
    path = tmp_path / "short-cut.json"
    path.write_text(json.dumps(workload.to_dict()), encoding="utf-8")
    return path


def test_cli_plan_from_gguf_json_and_text(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    gguf_path = write_gguf(
        tmp_path / "mini.gguf",
        layers=4,
        embedding=512,
        heads=8,
        kv_heads=2,
        ctx=512,
        tensors=[("token_embd.weight", (512, 512), 12)],
    )
    topology_path, _uuid = _topology_file(tmp_path)
    store = tmp_path / "state" / "leases.json"
    code = cli.main(
        [
            "plan",
            "--from-gguf",
            str(gguf_path),
            "--topology",
            str(topology_path),
            "--store",
            str(store),
            "--no-calibration",
            "--json",
        ]
    )
    payload = json.loads(capsys.readouterr().out)
    assert code == 0
    assert payload["ok"] is True
    assert payload["model"]["file"] == "mini.gguf"
    assert payload["model"]["layers"] == 4
    assert payload["vram_budget"]["ctx_size"] == 512
    assert payload["vram_budget"]["total_mib"] < 2048
    assert "calibration" not in payload

    code = cli.main(
        [
            "plan",
            "--from-gguf",
            str(gguf_path),
            "--topology",
            str(topology_path),
            "--store",
            str(store),
            "--no-calibration",
            "--ctx",
            "512",
        ]
    )
    out = capsys.readouterr().out
    assert code == 0
    assert "model: Synthetic Model" in out
    assert "budget:" in out

    code = cli.main(
        [
            "plan",
            "--from-gguf",
            str(gguf_path),
            "--topology",
            str(topology_path),
            "--store",
            str(store),
            "--ctx",
            "10000000",
        ]
    )
    assert code == 2


def test_cli_plan_from_gguf_rejects_positional_workload(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    gguf_path = write_gguf(tmp_path / "mini.gguf")
    topology_path, _ = _topology_file(tmp_path)
    code = cli.main(
        [
            "plan",
            "agent-64k",
            "--from-gguf",
            str(gguf_path),
            "--topology",
            str(topology_path),
            "--store",
            str(tmp_path / "leases.json"),
        ]
    )
    captured = capsys.readouterr()
    assert code == 4
    assert "--from-gguf cannot be combined" in captured.err


def test_cli_explain_from_gguf(capsys: pytest.CaptureFixture[str], tmp_path: Path) -> None:
    gguf_path = write_gguf(
        tmp_path / "mini.gguf",
        layers=4,
        embedding=512,
        heads=8,
        kv_heads=2,
        ctx=512,
        tensors=[("token_embd.weight", (512, 512), 12)],
    )
    topology_path, _ = _topology_file(tmp_path)
    code = cli.main(
        [
            "explain",
            "--from-gguf",
            str(gguf_path),
            "--topology",
            str(topology_path),
            "--store",
            str(tmp_path / "leases.json"),
            "--no-calibration",
            "--json",
        ]
    )
    payload = json.loads(capsys.readouterr().out)
    assert code == 0
    assert payload["model"]["file"] == "mini.gguf"
    assert payload["vram_budget"]["total_mib"] > 0


# ------------------------------------------------------------------ calibration


def test_calibration_commit_merge_and_apply(tmp_path: Path) -> None:
    path = tmp_path / "calibration.json"
    records = [
        RunTelemetryRecord(
            ts="2026-01-01T00:00:00Z",
            workload="gguf:mini",
            device_class="nvidia:8.6",
            device_alias="dev-aaaaaaaa",
            peak_vram_mib=3000,
            peak_temp_c=70.0,
            thermal_slope_c_per_s=0.1,
        ),
        RunTelemetryRecord(
            ts="2026-01-01T00:01:00Z",
            workload="gguf:mini",
            device_class="nvidia:8.6",
            device_alias="dev-aaaaaaaa",
            peak_vram_mib=4200,
            peak_temp_c=71.0,
            thermal_slope_c_per_s=0.1,
        ),
        RunTelemetryRecord(
            ts="2026-01-01T00:02:00Z",
            workload="other",
            device_class="nvidia:8.6",
            device_alias="dev-bbbbbbbb",
            peak_vram_mib=500,
            peak_temp_c=60.0,
            thermal_slope_c_per_s=0.0,
        ),
    ]
    peaks = observed_peaks(records)
    assert peaks["gguf:mini"] == {"observed_peak_vram_mib": 4200, "samples": 2}
    merged = commit_calibration(path, peaks, now=1_700_000_000)
    assert merged["gguf:mini"]["observed_peak_vram_mib"] == 4200
    assert load_calibration(path) == merged
    assert stat.S_IMODE(path.stat().st_mode) == 0o600

    again = commit_calibration(
        path, {"gguf:mini": {"observed_peak_vram_mib": 4000, "samples": 1}}, now=1_700_000_100
    )
    assert again["gguf:mini"] == {"observed_peak_vram_mib": 4200, "samples": 3}

    adjusted, info = apply_calibration(1000, again["gguf:mini"])
    assert adjusted == 4620
    assert info["applied"] is True
    assert info["observed_peak_vram_mib"] == 4200
    same, info_same = apply_calibration(9000, again["gguf:mini"])
    assert same == 9000 and info_same["applied"] is False
    untouched, none_info = apply_calibration(9000, None)
    assert untouched == 9000 and none_info["applied"] is False


def test_calibration_bad_state_fails_closed(tmp_path: Path) -> None:
    path = tmp_path / "calibration.json"
    path.write_text('{"version": 99, "workloads": {}}', encoding="utf-8")
    with pytest.raises(CalibrationError, match="unsupported calibration state version"):
        load_calibration(path)
    path.write_text(
        '{"version": 1, "workloads": {"x": {"observed_peak_vram_mib": -1, "samples": 1}}}',
        encoding="utf-8",
    )
    with pytest.raises(CalibrationError):
        load_calibration(path)
    path.write_text("{not json", encoding="utf-8")
    with pytest.raises(CalibrationError):
        load_calibration(path)


def test_cli_calibrate_commit_and_plan_uses_calibration(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    gguf_path = write_gguf(
        tmp_path / "mini.gguf",
        layers=4,
        embedding=512,
        heads=8,
        kv_heads=2,
        ctx=512,
        tensors=[("token_embd.weight", (512, 512), 12)],
    )
    topology_path, _ = _topology_file(tmp_path)
    telemetry = tmp_path / "telemetry.jsonl"
    records = [
        RunTelemetryRecord(
            ts="2026-01-01T00:00:00Z",
            workload="gguf:mini",
            device_class="nvidia:8.6",
            device_alias="dev-aaaaaaaa",
            peak_vram_mib=9000,
            peak_temp_c=70.0,
            thermal_slope_c_per_s=0.1,
        )
    ]
    telemetry.write_text(
        "\n".join(json.dumps(record.to_dict()) for record in records) + "\n",
        encoding="utf-8",
    )
    calibration = tmp_path / "calibration.json"
    code = cli.main(
        [
            "calibrate",
            "--telemetry",
            str(telemetry),
            "--commit",
            "--calibration",
            str(calibration),
            "--json",
        ]
    )
    payload = json.loads(capsys.readouterr().out)
    assert code == 0
    assert payload["calibration_commit"]["workloads"]["gguf:mini"]["observed_peak_vram_mib"] == 9000

    store = tmp_path / "state" / "leases.json"
    base = [
        "plan",
        "--from-gguf",
        str(gguf_path),
        "--topology",
        str(topology_path),
        "--store",
        str(store),
        "--json",
    ]
    code = cli.main([*base, "--calibration", str(calibration)])
    payload = json.loads(capsys.readouterr().out)
    assert code == 2
    assert payload["calibration"]["applied"] is True
    assert payload["calibration"]["to_mib"] == 9900

    code = cli.main([*base, "--no-calibration"])
    payload = json.loads(capsys.readouterr().out)
    assert code == 0
    assert "calibration" not in payload

    code = cli.main([*base, "--calibration", str(tmp_path / "missing.json")])
    assert code == 4


# --------------------------------------------------------------- engine probing


def _fake_engine(
    directory: Path, name: str, help_text: str, version: str = "version: 9999"
) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    script = directory / name
    script.write_text(
        "#!/bin/sh\n"
        'if [ "$1" = "--version" ]; then\n'
        f"  echo '{version}'\n"
        "  exit 0\n"
        "fi\n"
        'if [ "$1" = "--help" ]; then\n'
        "  cat <<'EOF'\n"
        f"{help_text}\n"
        "EOF\n"
        "  exit 0\n"
        "fi\n"
        "exit 2\n",
        encoding="utf-8",
    )
    script.chmod(0o755)
    return script


LLAMA_HELP = """usage: llama-server [options]

  -m, --model FNAME          model path
  --host HOST                listen host
  --port PORT                listen port
  --ctx-size N               context size
  --n-gpu-layers N           layers on GPU
  --cache-type-k TYPE        K cache type
  --cache-type-v TYPE        V cache type
  --flash-attn [on|off]      flash attention
"""


def test_parse_help_flags_extracts_long_and_short() -> None:
    flags = parse_help_flags(LLAMA_HELP)
    assert {"-m", "--model", "--host", "--port", "--ctx-size", "--n-gpu-layers"} <= flags
    assert "--cache-ram" not in flags
    assert flags == frozenset(
        {
            "-m",
            "--model",
            "--host",
            "--port",
            "--ctx-size",
            "--n-gpu-layers",
            "--cache-type-k",
            "--cache-type-v",
            "--flash-attn",
        }
    )


def test_probe_engine_caches_by_sha256(tmp_path: Path) -> None:
    binary = _fake_engine(tmp_path / "bin", "llama-server", LLAMA_HELP)
    cache = tmp_path / "engine-capabilities.json"
    first = probe_engine(str(binary), cache_path=cache)
    assert first.cached is False
    assert len(first.sha256) == 64
    assert "--ctx-size" in first.flags
    assert "--spec-type" not in first.flags
    assert first.version == "version: 9999"
    assert stat.S_IMODE(cache.stat().st_mode) == 0o600
    stored = load_engine_cache(cache)
    assert first.sha256 in stored

    second = probe_engine(str(binary), cache_path=cache)
    assert second.cached is True
    assert second.flags == first.flags
    assert second.probed_at == first.probed_at

    # A changed binary invalidates the SHA-256 key.
    binary.write_text(binary.read_text(encoding="utf-8").replace("9999", "10000"), encoding="utf-8")
    third = probe_engine(str(binary), cache_path=cache)
    assert third.cached is False
    assert third.sha256 != first.sha256
    assert third.version == "version: 10000"


def test_probe_engine_failures(tmp_path: Path) -> None:
    with pytest.raises(EngineProbeError, match="not found"):
        probe_engine(str(tmp_path / "nope"), cache_path=tmp_path / "c.json")
    empty = _fake_engine(tmp_path / "bin", "llama-cli", "no flags here")
    with pytest.raises(EngineProbeError, match="advertised no flags"):
        probe_engine(str(empty), cache_path=tmp_path / "c.json")
    hanging = tmp_path / "bin" / "slow"
    hanging.write_text("#!/bin/sh\nsleep 5\n", encoding="utf-8")
    hanging.chmod(0o755)
    with pytest.raises(EngineProbeError, match="timed out"):
        probe_engine(str(hanging), cache_path=tmp_path / "c.json", timeout_s=0.2)


def test_generate_command_filters_unsupported_and_refuses_required(
    tmp_path: Path,
) -> None:
    topology, workload, receipt = _lineage()
    supported = frozenset({"-m", "--model", "--host", "--port", "--ctx-size", "--n-gpu-layers"})
    command = generate_command(receipt, workload, topology, supported_flags=supported)
    assert command.ok is True
    assert "--spec-type" not in command.argv
    assert "--ctx-size" in command.argv
    assert any("omitted flags not advertised" in warning for warning in command.warnings)

    missing_required = frozenset({"-m", "--model", "--host", "--port"})
    refused = generate_command(receipt, workload, topology, supported_flags=missing_required)
    assert refused.ok is False
    assert any("required flag" in reason for reason in refused.refusal_reasons)


def test_cli_emit_cmd_probe_engine_and_doctor_engines(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    bin_dir = tmp_path / "bin"
    binary = _fake_engine(bin_dir, "llama-server", LLAMA_HELP)
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}")
    topology_path, _ = _topology_file(tmp_path)
    workload_path = _workload_file(tmp_path)
    cache = tmp_path / "engine-cache.json"
    store = tmp_path / "state" / "leases.json"

    code = cli.main(
        [
            "emit-cmd",
            str(workload_path),
            "--topology",
            str(topology_path),
            "--store",
            str(store),
            "--probe-engine",
            "--engine-cache",
            str(cache),
            "--json",
        ]
    )
    payload = json.loads(capsys.readouterr().out)
    assert code == 0
    assert payload["ok"] is True
    argv = payload["argv"]
    assert "--spec-type" not in argv
    assert "--ctx-size" in argv
    assert any("omitted flags not advertised" in w for w in payload["warnings"])
    assert cache.exists()

    code = cli.main(
        [
            "doctor",
            "--engines",
            "--engine-cache",
            str(cache),
            "--store",
            str(store),
            "--json",
        ]
    )
    report = json.loads(capsys.readouterr().out)
    assert code in (0, 1)
    llama = next(engine for engine in report["engines"] if engine["name"] == "llama-server")
    assert llama["found"] is True
    assert llama["path"] == str(binary)
    assert llama["cache"] is True
    assert llama["cached_flags"] == 9
    assert llama["version"] == "version: 9999"
    assert {engine["name"] for engine in report["engines"]} == {
        "llama-server",
        "llama-cli",
        "sd-cli",
    }

    # Restrict PATH so llama-cli cannot resolve and the probe fails closed.
    monkeypatch.setenv("PATH", str(bin_dir))
    code = cli.main(
        [
            "emit-cmd",
            str(workload_path),
            "--topology",
            str(topology_path),
            "--store",
            str(store),
            "--binary",
            "llama-cli",
            "--probe-engine",
            "--engine-cache",
            str(cache),
        ]
    )
    captured = capsys.readouterr()
    assert code == 4
    assert "engine binary not found" in captured.err


def test_cli_emit_cmd_probe_engine_missing_required_flag(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    bin_dir = tmp_path / "bin"
    _fake_engine(bin_dir, "llama-server", "-m, --model FNAME\n--host HOST\n--port PORT\n")
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}")
    topology_path, _ = _topology_file(tmp_path)
    workload_path = _workload_file(tmp_path)
    code = cli.main(
        [
            "emit-cmd",
            str(workload_path),
            "--topology",
            str(topology_path),
            "--store",
            str(tmp_path / "state" / "leases.json"),
            "--probe-engine",
            "--engine-cache",
            str(tmp_path / "engine-cache.json"),
            "--json",
        ]
    )
    payload = json.loads(capsys.readouterr().out)
    assert code == 2
    assert payload["ok"] is False
    assert any("required flag" in reason for reason in payload["refusal_reasons"])
