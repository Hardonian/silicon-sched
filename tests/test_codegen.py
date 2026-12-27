"""llama.cpp command generator tests (S9 gate)."""

from __future__ import annotations

import json
import shlex
from pathlib import Path

import pytest

import silicon_sched.cli as cli
from conftest import EXAMPLES, make_gpu, make_host, make_topology, make_workload
from silicon_sched.cli import main
from silicon_sched.codegen import generate_command
from silicon_sched.models import GPUDevice, PlacementReceipt, Topology, Workload
from silicon_sched.probe import load_topology
from silicon_sched.profiles import get_preset
from silicon_sched.scheduler import plan_placement

FRANKENSTEIN = str(EXAMPLES / "frankenstein_3gpu_no_p2p.json")
MULTIGPU = str(EXAMPLES / "multi_gpu_hetero_no_p2p.json")
MULTI_GPU_SPLIT = str(EXAMPLES / "workloads" / "multi-gpu-split.json")
IMAGE_WORKLOAD = str(EXAMPLES / "workloads" / "image-gguf.json")
FP8_WORKLOAD = str(EXAMPLES / "workloads" / "fp8-llm.json")


@pytest.fixture
def frank() -> Topology:
    return load_topology(FRANKENSTEIN)


def _receipt_for(topology: Topology, workload: Workload) -> PlacementReceipt:
    return plan_placement(topology, workload)


def _forced_receipt(uuid: str, mode: str = "single_gpu") -> PlacementReceipt:
    return PlacementReceipt(
        ok=True,
        mode=mode,
        workload_id="forced",
        selected_uuids=(uuid,),
        cuda_visible_devices=uuid,
    )


def _arg_after(argv: tuple[str, ...], flag: str) -> str:
    index = argv.index(flag)
    return argv[index + 1]


def test_agent_64k_command_long_prompt_mtp_off(frank: Topology) -> None:
    workload = get_preset("agent-64k")
    receipt = _receipt_for(frank, workload)
    assert receipt.selected_uuids == ("GPU-synth-v100-16g",)
    command = generate_command(receipt, workload, frank)
    assert command.ok is True
    assert command.mode == "llama-server"
    assert command.profile == "long"
    assert command.mtp_enabled is False
    assert command.argv[0] == "llama-server"
    assert _arg_after(command.argv, "-m") == "models/agent-64k.gguf"
    assert _arg_after(command.argv, "--ctx-size") == "65536"
    assert _arg_after(command.argv, "--n-gpu-layers") == "999"
    assert _arg_after(command.argv, "--host") == "127.0.0.1"
    assert _arg_after(command.argv, "--port") == "8080"
    assert _arg_after(command.argv, "--cache-type-k") == "q8_0"
    assert _arg_after(command.argv, "--cache-type-v") == "q8_0"
    assert _arg_after(command.argv, "--cache-ram") == "16384"
    assert "--spec-type" not in command.argv
    assert "--flash-attn" not in command.argv
    assert any("PP regression" in warning for warning in command.warnings)
    assert any("FlashAttention requested" in warning for warning in command.warnings)
    assert shlex.split(command.shell_line) == [
        "CUDA_VISIBLE_DEVICES=GPU-synth-v100-16g",
        *command.argv,
    ]


def test_agent_64k_emits_flash_attn_on_when_silicon_supports_it() -> None:
    topology = load_topology(MULTIGPU)
    workload = get_preset("agent-64k")
    receipt = _receipt_for(topology, workload)
    assert receipt.selected_uuids == ("GPU-synth-ada-24g",)
    command = generate_command(receipt, workload, topology)
    assert command.ok is True
    assert _arg_after(command.argv, "--cache-type-k") == "q8_0"
    assert _arg_after(command.argv, "--cache-type-v") == "q8_0"
    assert _arg_after(command.argv, "--flash-attn") == "on"
    assert not any("FlashAttention requested" in warning for warning in command.warnings)
    assert any("PP regression" in warning for warning in command.warnings)


def test_coding_fast_mtp_enables_spec_type(frank: Topology) -> None:
    workload = get_preset("coding-fast-mtp")
    receipt = _receipt_for(frank, workload)
    command = generate_command(receipt, workload, frank)
    assert command.ok is True
    assert command.profile == "short"
    assert command.mtp_enabled is True
    assert _arg_after(command.argv, "--spec-type") == "draft-mtp"
    assert _arg_after(command.argv, "--ctx-size") == "16384"
    assert _arg_after(command.argv, "--cache-type-k") == "q8_0"
    assert not any("PP regression" in warning for warning in command.warnings)


def test_image_gguf_safe_routes_p40(frank: Topology) -> None:
    workload = get_preset("image-gguf-safe")
    receipt = _receipt_for(frank, workload)
    assert receipt.selected_uuids == ("GPU-synth-p40-24g",)
    command = generate_command(receipt, workload, frank)
    assert command.ok is True
    assert command.profile == "none"
    assert command.mtp_enabled is False
    assert "--spec-type" not in command.argv
    assert "--flash-attn" not in command.argv
    assert _arg_after(command.argv, "-m") == "models/image-gguf.gguf"
    assert _arg_after(command.argv, "--cache-ram") == "16384"


def test_moe_ram_offload_emits_n_cpu_moe_and_avx512_warning(frank: Topology) -> None:
    workload = get_preset("moe-ram-offload")
    receipt = _receipt_for(frank, workload)
    assert receipt.mode == "gpu_plus_ram_offload"
    command = generate_command(receipt, workload, frank)
    assert command.ok is True
    assert _arg_after(command.argv, "--n-cpu-moe") == "24"
    assert "--cpu-moe" not in command.argv
    assert any("AVX-512" in warning for warning in command.warnings)
    assert _arg_after(command.argv, "--cache-type-k") == "q8_0"
    assert _arg_after(command.argv, "--cache-ram") == "16384"


def test_moe_offload_default_cpu_moe_flag_when_n_cpu_moe_zero(frank: Topology) -> None:
    workload = make_workload(
        id="moe-generic",
        kind="moe_hybrid",
        vram_required_mib=90000,
        requires_dtypes=["fp16"],
        allow_cpu_offload=True,
        kv_cache_ram_gb=8.0,
        tags=["moe"],
    )
    receipt = _receipt_for(frank, workload)
    assert receipt.mode == "gpu_plus_ram_offload"
    command = generate_command(receipt, workload, frank)
    assert "--cpu-moe" in command.argv
    assert "--n-cpu-moe" not in command.argv
    assert any("AVX-512" in warning for warning in command.warnings)


def test_flash_attn_emitted_when_requested_and_supported() -> None:
    gpu = make_gpu("GPU-amp", compute_cap="8.6", vram_total_mib=12288, vram_free_mib=11000)
    topology = make_topology([gpu])
    workload = make_workload(
        id="fa", vram_required_mib=4000, requires_dtypes=["fp16"], requires_flash_attn=True
    )
    receipt = _receipt_for(topology, workload)
    assert receipt.ok is True
    command = generate_command(receipt, workload, topology)
    assert command.ok is True
    assert _arg_after(command.argv, "--flash-attn") == "on"


def test_multi_gpu_hetero_three_way_split_cli() -> None:
    topology = load_topology(MULTIGPU)
    workload = Workload.from_dict(json.loads(Path(MULTI_GPU_SPLIT).read_text(encoding="utf-8")))
    receipt = _receipt_for(topology, workload)
    assert receipt.ok is True
    assert receipt.mode == "multi_gpu_split"
    assert len(receipt.selected_uuids) == 3
    command = generate_command(receipt, workload, topology)
    assert command.ok is True
    assert _arg_after(command.argv, "--split-mode") == "layer"
    ratios_raw = _arg_after(command.argv, "--tensor-split").split(",")
    assert len(ratios_raw) == 3
    ratios = [float(item) for item in ratios_raw]
    assert sum(ratios) == pytest.approx(1.0, abs=0.003)
    # Thermal/headroom-weighted: Ada (most usable VRAM x headroom) > P40 > RTX 3060.
    relative = {uuid: ratios[index] for index, uuid in enumerate(receipt.selected_uuids)}
    assert relative["GPU-synth-ada-24g"] > relative["GPU-synth-p40-24g"]
    assert relative["GPU-synth-p40-24g"] > relative["GPU-synth-rtx3060-12g"]
    assert any("P2P" in warning or "PCIe" in warning for warning in command.warnings)


def test_cli_emit_cmd_multi_gpu_split_json(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    store = str(tmp_path / "state" / "leases.json")
    code = main(
        [
            "emit-cmd",
            MULTI_GPU_SPLIT,
            "--topology",
            MULTIGPU,
            "--store",
            store,
            "--json",
        ]
    )
    captured = capsys.readouterr()
    assert code == 0, captured.err
    payload = json.loads(captured.out)
    assert payload["ok"] is True
    assert payload["placement_mode"] == "multi_gpu_split"
    argv = payload["argv"]
    assert _arg_after(tuple(argv), "--split-mode") == "layer"
    assert len(_arg_after(tuple(argv), "--tensor-split").split(",")) == 3


def test_sdcli_engine_image_flags_and_pascal_warning(frank: Topology) -> None:
    workload = get_preset("image-gguf-safe")
    receipt = _receipt_for(frank, workload)
    assert receipt.selected_uuids == ("GPU-synth-p40-24g",)
    command = generate_command(receipt, workload, frank, engine="sdcli")
    assert command.ok is True
    assert command.engine == "sdcli"
    assert command.mode == "sd-cli"
    assert command.argv[0] == "sd-cli"
    assert _arg_after(command.argv, "-m") == "models/image-gguf.gguf"
    assert _arg_after(command.argv, "--width") == "1024"
    assert _arg_after(command.argv, "--height") == "1024"
    assert _arg_after(command.argv, "--steps") == "25"
    assert _arg_after(command.argv, "--cfg-scale") == "6.5"
    assert _arg_after(command.argv, "-o") == "output.png"
    assert "--host" not in command.argv and "--ctx-size" not in command.argv
    assert any(
        "Pascal/Volta" in warning and "avoid fp8/bf16" in warning for warning in command.warnings
    )


def test_sdcli_refuses_fp8_bf16_on_pascal_and_volta(frank: Topology) -> None:
    fp8_image = make_workload(
        id="sd-fp8", kind="image", vram_required_mib=4000, requires_dtypes=["fp8"]
    )
    forced_p40 = _forced_receipt("GPU-synth-p40-24g")
    refused = generate_command(forced_p40, fp8_image, frank, engine="sdcli")
    assert refused.ok is False
    assert refused.mode == "sd-cli"
    assert any("avoid fp8" in reason for reason in refused.refusal_reasons)

    bf16_image = make_workload(
        id="sd-bf16", kind="image", vram_required_mib=4000, requires_dtypes=["bf16"]
    )
    forced_v100 = _forced_receipt("GPU-synth-v100-16g")
    refused = generate_command(forced_v100, bf16_image, frank, engine="sdcli")
    assert refused.ok is False
    assert any("avoid bf16" in reason for reason in refused.refusal_reasons)


def test_sdcli_refuses_non_image_workloads_and_bad_engine(frank: Topology) -> None:
    workload = get_preset("agent-64k")
    receipt = _receipt_for(frank, workload)
    refused = generate_command(receipt, workload, frank, engine="sdcli")
    assert refused.ok is False
    assert any("image workloads only" in reason for reason in refused.refusal_reasons)
    with pytest.raises(ValueError, match="engine"):
        generate_command(receipt, workload, frank, engine="bogus")


def test_cli_emit_cmd_sdcli_and_refusal(capsys: pytest.CaptureFixture[str], tmp_path: Path) -> None:
    store = str(tmp_path / "state" / "leases.json")
    code = main(
        [
            "emit-cmd",
            "image-gguf-safe",
            "--topology",
            FRANKENSTEIN,
            "--store",
            store,
            "--engine",
            "sdcli",
            "--json",
        ]
    )
    captured = capsys.readouterr()
    assert code == 0, captured.err
    payload = json.loads(captured.out)
    assert payload["engine"] == "sdcli"
    assert payload["mode"] == "sd-cli"
    assert "--width" in payload["argv"]
    assert any("Pascal/Volta" in warning for warning in payload["warnings"])

    code = main(
        [
            "emit-cmd",
            "coding-fast-mtp",
            "--topology",
            FRANKENSTEIN,
            "--store",
            store,
            "--engine",
            "sdcli",
        ]
    )
    captured = capsys.readouterr()
    assert code == 2
    assert "REFUSED" in captured.err
    assert "image workloads only" in captured.err

    code = main(
        [
            "plan",
            "image-gguf-safe",
            "--topology",
            FRANKENSTEIN,
            "--store",
            store,
            "--emit-cmd",
            "--engine",
            "sdcli",
            "--json",
        ]
    )
    captured = capsys.readouterr()
    assert code == 0
    assert json.loads(captured.out)["command"]["mode"] == "sd-cli"


def test_hard_refusal_fp8_on_non_fp8_silicon(frank: Topology) -> None:
    workload = make_workload(id="fp8", vram_required_mib=1000, requires_dtypes=["fp8"])
    forced = _forced_receipt("GPU-synth-p40-24g")
    command = generate_command(forced, workload, frank)
    assert command.ok is False
    assert command.argv == ()
    assert command.shell_line == ""
    assert any("fp8" in reason and "sm_89" in reason for reason in command.refusal_reasons)


def test_hard_refusal_bf16_on_volta(frank: Topology) -> None:
    workload = make_workload(id="bf16", vram_required_mib=1000, requires_dtypes=["bf16"])
    forced = _forced_receipt("GPU-synth-v100-16g")
    command = generate_command(forced, workload, frank)
    assert command.ok is False
    assert any("bf16" in reason for reason in command.refusal_reasons)


def test_rejected_receipt_produces_refusal_with_reasons(frank: Topology) -> None:
    workload = make_workload(id="fp8", vram_required_mib=4000, requires_dtypes=["fp8"])
    receipt = _receipt_for(frank, workload)
    assert receipt.ok is False
    command = generate_command(receipt, workload, frank)
    assert command.ok is False
    assert command.refusal_reasons
    assert any("fp8" in reason for reason in command.refusal_reasons)


def test_offload_without_permission_refused(frank: Topology) -> None:
    workload = make_workload(
        id="disallowed-offload",
        kind="moe_hybrid",
        vram_required_mib=90000,
        requires_dtypes=["fp16"],
        allow_cpu_offload=False,
    )
    forced = _forced_receipt("GPU-synth-v100-16g", mode="gpu_plus_ram_offload")
    command = generate_command(forced, workload, frank)
    assert command.ok is False
    assert any("allow_cpu_offload" in reason for reason in command.refusal_reasons)


def test_multi_gpu_no_p2p_split_layer_and_tensor_split(frank: Topology) -> None:
    workload = make_workload(
        id="split", kind="moe_hybrid", vram_required_mib=36000, allow_cpu_offload=False
    )
    receipt = _receipt_for(frank, workload)
    assert receipt.mode == "multi_gpu_split"
    command = generate_command(receipt, workload, frank)
    assert command.ok is True
    assert _arg_after(command.argv, "--split-mode") == "layer"
    ratios_raw = _arg_after(command.argv, "--tensor-split").split(",")
    assert len(ratios_raw) == 2
    ratios = [float(item) for item in ratios_raw]
    assert sum(ratios) == pytest.approx(1.0, abs=0.002)
    # P40 has more usable VRAM and thermal headroom than the V100 in the fixture.
    assert ratios[0] > ratios[1]
    assert any("P2P" in warning or "PCIe" in warning for warning in command.warnings)


def test_nvlink_pair_uses_row_split_without_warning() -> None:
    first = make_gpu(
        "GPU-nv-a",
        compute_cap="7.0",
        name="Tesla V100",
        vram_total_mib=16384,
        vram_free_mib=16000,
        bandwidth_gbs=900.0,
        mem_type="hbm2",
        temp_c=40.0,
        temp_limit_c=90.0,
    )
    second = make_gpu(
        "GPU-nv-b",
        compute_cap="7.0",
        name="Tesla V100",
        vram_total_mib=16384,
        vram_free_mib=16000,
        bandwidth_gbs=900.0,
        mem_type="hbm2",
        temp_c=40.0,
        temp_limit_c=90.0,
    )
    topology = make_topology([first, second], p2p={"GPU-nv-a|GPU-nv-b": "nvlink"})
    workload = make_workload(id="nvsplit", vram_required_mib=20000, allow_cpu_offload=False)
    receipt = _receipt_for(topology, workload)
    assert receipt.mode == "multi_gpu_split"
    command = generate_command(receipt, workload, topology)
    assert command.ok is True
    assert _arg_after(command.argv, "--split-mode") == "row"
    assert not any("PCIe" in warning for warning in command.warnings)


def test_cache_ram_omitted_when_host_ram_tight() -> None:
    gpu = make_gpu("GPU-tight", vram_total_mib=12288, vram_free_mib=11000)
    topology = make_topology([gpu], host=make_host(ram_total_gb=16.0, ram_free_gb=8.0))
    workload = make_workload(
        id="tight-ram", vram_required_mib=4000, kv_cache_ram_gb=4.0, allow_cpu_offload=False
    )
    receipt = _receipt_for(topology, workload)
    command = generate_command(receipt, workload, topology)
    assert command.ok is True
    assert "--cache-ram" not in command.argv
    assert any("cache-ram omitted" in warning for warning in command.warnings)


def test_unified_memory_warning_and_no_offload() -> None:
    apple = GPUDevice(
        uuid="GPU-apple-m2",
        pci_bus_id="unified",
        name="Apple M2 Pro",
        vendor="apple",
        compute_cap="m2",
        vram_total_mib=16384,
        vram_free_mib=16384,
        reserve_mib=2048,
        temp_c=50.0,
        temp_limit_c=100.0,
        bandwidth_gbs=120.0,
        mem_type="unified",
    )
    topology = make_topology([apple])
    fitting = make_workload(id="apple-fit", vram_required_mib=8000, requires_dtypes=["fp16"])
    receipt = _receipt_for(topology, fitting)
    assert receipt.ok is True
    command = generate_command(receipt, fitting, topology)
    assert command.ok is True
    assert any("Unified memory" in warning for warning in command.warnings)

    oversized = make_workload(
        id="apple-big",
        kind="moe_hybrid",
        vram_required_mib=60000,
        requires_dtypes=["fp16"],
        allow_cpu_offload=True,
    )
    big_receipt = _receipt_for(topology, oversized)
    assert big_receipt.ok is False
    assert big_receipt.mode == "rejected"


def test_llama_cli_mode_and_overrides(frank: Topology) -> None:
    workload = get_preset("agent-64k")
    receipt = _receipt_for(frank, workload)
    command = generate_command(
        receipt,
        workload,
        frank,
        binary="llama-cli",
        model_path="models/custom.gguf",
    )
    assert command.ok is True
    assert command.argv[0] == "llama-cli"
    assert "--host" not in command.argv and "--port" not in command.argv
    assert _arg_after(command.argv, "-m") == "models/custom.gguf"
    command = generate_command(
        receipt, workload, frank, host="localhost", port=9090, model_path="models/x.gguf"
    )
    assert _arg_after(command.argv, "--host") == "localhost"
    assert _arg_after(command.argv, "--port") == "9090"


def test_invalid_binary_or_port_raises(frank: Topology) -> None:
    workload = get_preset("agent-64k")
    receipt = _receipt_for(frank, workload)
    with pytest.raises(ValueError, match="binary"):
        generate_command(receipt, workload, frank, binary="vllm")
    with pytest.raises(ValueError, match="port"):
        generate_command(receipt, workload, frank, port=0)
    with pytest.raises(ValueError, match="port"):
        generate_command(receipt, workload, frank, port=70000)


def test_cli_emit_cmd_all_profiles(capsys: pytest.CaptureFixture[str], tmp_path: Path) -> None:
    store = str(tmp_path / "state" / "leases.json")
    for preset, expected_flag in (
        ("agent-64k", "--ctx-size"),
        ("coding-fast-mtp", "--spec-type"),
        ("image-gguf-safe", "--cache-ram"),
        ("moe-ram-offload", "--n-cpu-moe"),
    ):
        code = main(
            [
                "emit-cmd",
                preset,
                "--topology",
                FRANKENSTEIN,
                "--store",
                store,
            ]
        )
        captured = capsys.readouterr()
        assert code == 0, captured.err
        tokens = shlex.split(captured.out.strip())
        assert tokens[0].startswith("CUDA_VISIBLE_DEVICES=")
        assert tokens[1] == "llama-server"
        assert expected_flag in tokens


def test_cli_emit_cmd_json_and_warnings(capsys: pytest.CaptureFixture[str], tmp_path: Path) -> None:
    store = str(tmp_path / "state" / "leases.json")
    code = main(
        [
            "emit-cmd",
            "agent-64k",
            "--topology",
            FRANKENSTEIN,
            "--store",
            store,
            "--binary",
            "llama-cli",
            "--model",
            "models/custom.gguf",
            "--json",
        ]
    )
    captured = capsys.readouterr()
    assert code == 0
    payload = json.loads(captured.out)
    assert payload["ok"] is True
    assert payload["workload"] == "agent-64k"
    assert payload["placement_mode"] == "single_gpu"
    assert payload["mode"] == "llama-cli"
    assert payload["profile"] == "long"
    assert payload["mtp_enabled"] is False
    assert payload["argv"][0] == "llama-cli"
    assert "models/custom.gguf" in payload["argv"]
    assert any("PP regression" in warning for warning in payload["warnings"])


def test_cli_emit_cmd_refusal_exit_2(capsys: pytest.CaptureFixture[str], tmp_path: Path) -> None:
    store = str(tmp_path / "state" / "leases.json")
    code = main(["emit-cmd", FP8_WORKLOAD, "--topology", FRANKENSTEIN, "--store", store])
    captured = capsys.readouterr()
    assert code == 2
    assert captured.out == ""
    assert "REFUSED" in captured.err
    assert "fp8" in captured.err
    code = main(
        [
            "emit-cmd",
            FP8_WORKLOAD,
            "--topology",
            FRANKENSTEIN,
            "--store",
            store,
            "--json",
        ]
    )
    captured = capsys.readouterr()
    assert code == 2
    payload = json.loads(captured.out)
    assert payload["ok"] is False
    assert payload["refusal_reasons"]


def test_cli_plan_with_emit_cmd(capsys: pytest.CaptureFixture[str], tmp_path: Path) -> None:
    store = str(tmp_path / "state" / "leases.json")
    code = main(
        [
            "plan",
            "image-gguf-safe",
            "--topology",
            FRANKENSTEIN,
            "--store",
            store,
            "--emit-cmd",
        ]
    )
    captured = capsys.readouterr()
    assert code == 0
    assert "command: CUDA_VISIBLE_DEVICES=GPU-synth-p40-24g llama-server" in captured.out
    assert "models/image-gguf.gguf" in captured.out

    code = main(
        [
            "plan",
            "image-gguf-safe",
            "--topology",
            FRANKENSTEIN,
            "--store",
            store,
            "--emit-cmd",
            "--json",
        ]
    )
    captured = capsys.readouterr()
    assert code == 0
    payload = json.loads(captured.out)
    assert payload["ok"] is True
    assert payload["command"]["ok"] is True
    assert "--cache-ram" in payload["command"]["argv"]

    code = main(
        [
            "plan",
            FP8_WORKLOAD,
            "--topology",
            FRANKENSTEIN,
            "--store",
            store,
            "--emit-cmd",
        ]
    )
    captured = capsys.readouterr()
    assert code == 2
    assert "command: REFUSED" in captured.out


def test_cli_emit_cmd_requires_refusal_with_mocked_codegen(
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from silicon_sched.codegen import CommandPlan

    def fake_generate(*args: object, **kwargs: object) -> CommandPlan:
        return CommandPlan(
            ok=False,
            mode="llama-server",
            profile="long",
            mtp_enabled=False,
            argv=(),
            shell_line="",
            warnings=(),
            refusal_reasons=("synthetic refusal",),
        )

    monkeypatch.setattr(cli, "generate_command", fake_generate)
    store = str(tmp_path / "state" / "leases.json")
    code = main(["emit-cmd", "agent-64k", "--topology", FRANKENSTEIN, "--store", store])
    captured = capsys.readouterr()
    assert code == 2
    assert "synthetic refusal" in captured.err


def test_enable_jinja_and_ubatch_size_in_codegen(frankenstein: Topology) -> None:
    workload = get_preset("moe-hbm-64k")
    receipt = plan_placement(frankenstein, workload)
    assert receipt.ok is True
    plan = generate_command(receipt, workload, frankenstein)
    assert plan.ok is True
    assert "--jinja" in plan.argv
    assert "--ubatch-size" in plan.argv
    idx = plan.argv.index("--ubatch-size")
    assert plan.argv[idx + 1] == "2048"
    assert "--n-cpu-moe" in plan.argv
    assert "--cache-type-k" in plan.argv
    assert plan.argv[plan.argv.index("--cache-type-k") + 1] == "f16"
    assert not any("dequantizes quantized KV cache" in w for w in plan.warnings)

    # llama-cli must not emit server-only --jinja
    cli_plan = generate_command(receipt, workload, frankenstein, binary="llama-cli")
    assert cli_plan.ok is True
    assert "--jinja" not in cli_plan.argv
    assert "--ubatch-size" in cli_plan.argv


def test_volta_quantized_kv_warning(frankenstein: Topology) -> None:
    agent = get_preset("agent-64k")
    receipt = plan_placement(frankenstein, agent)
    assert receipt.ok is True
    plan = generate_command(receipt, agent, frankenstein)
    assert plan.ok is True
    assert any("dequantizes quantized KV cache" in w for w in plan.warnings)


def test_negative_ubatch_size_rejected() -> None:
    with pytest.raises(ValueError, match="ubatch_size"):
        Workload(id="bad-ub", vram_required_mib=4096, ubatch_size=-1)
    with pytest.raises(ValueError, match="ctx_size_draft"):
        Workload(id="bad-cd", vram_required_mib=4096, ctx_size_draft=-1)
    with pytest.raises(ValueError, match="moe_cache_mib"):
        Workload(id="bad-mc", vram_required_mib=4096, moe_cache_mib=-1)


def test_mtp_chat_template_and_small_moe_cache_guard(frankenstein: Topology) -> None:
    workload = Workload(
        id="moe-template-test",
        kind="moe_hybrid",
        vram_required_mib=38000,
        requires_dtypes=("fp16",),
        allow_multi_gpu=False,
        allow_cpu_offload=True,
        preferred_mem_class="hbm",
        ctx_size=65536,
        enable_jinja=True,
        chat_template_file="templates/qwen35.jinja",
        spec_type="mtp:n_max=1,p_min=0.0",
        ctx_size_draft=8192,
        moe_cache_mib=7500,
    )
    receipt = plan_placement(frankenstein, workload)
    assert receipt.ok is True
    plan = generate_command(receipt, workload, frankenstein)
    assert plan.ok is True
    assert "--chat-template-file" in plan.argv
    assert "--spec-type" in plan.argv
    assert "--ctx-size-draft" in plan.argv
    assert "--moe-cache-mib" in plan.argv
    assert any("thrash PCIe" in w for w in plan.warnings)
