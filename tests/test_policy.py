"""Policy kernel tests (S19/S22 gate)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from conftest import EXAMPLES, REPO_ROOT, make_workload
from silicon_sched.cli import main
from silicon_sched.demo import synthetic_topology
from silicon_sched.lease import LeaseManager
from silicon_sched.models import Lease, Workload
from silicon_sched.policy import (
    Policy,
    PolicyError,
    check_model_path,
    evaluate_policy,
    find_remote_references,
    load_policy,
)
from silicon_sched.probe import load_topology
from silicon_sched.profiles import get_preset
from silicon_sched.scheduler import plan_placement

FRANKENSTEIN = str(EXAMPLES / "frankenstein_3gpu_no_p2p.json")
MULTIGPU = str(EXAMPLES / "multi_gpu_hetero_no_p2p.json")
FP8_WORKLOAD = str(EXAMPLES / "workloads" / "fp8-llm.json")
EXAMPLE_POLICY = str(REPO_ROOT / "contrib" / "policies" / "local-strict.toml")


def _write_policy(tmp_path: Path, body: str, name: str = "policy.toml") -> Path:
    path = tmp_path / name
    path.write_text(body, encoding="utf-8")
    return path


def _minimal(body_extra: str = "") -> str:
    return 'version = 1\nprivacy_tier = "standard"\n' + body_extra


def test_load_minimal_and_full_policy(tmp_path: Path) -> None:
    path = _write_policy(tmp_path, _minimal())
    policy = load_policy(path)
    assert policy.version == 1
    assert policy.privacy_tier == "standard"
    assert policy.deny_by_default is False
    assert policy.allow_host_ram_offload is False
    assert policy.max_temp_c is None
    assert policy.allowed_precisions == ()
    assert policy.allowed_model_roots == ()
    assert policy.policy_hash() == policy.policy_hash()
    assert len(policy.policy_hash()) == 64

    full = _write_policy(
        tmp_path,
        """
version = 1
privacy_tier = "local_only"
deny_by_default = true
max_temp_c = 80.0
max_projected_temp_c = 84.5
allowed_precisions = ["FP16", "int8_dp4a"]
denied_precisions = ["fp8", "bf16"]
allowed_model_roots = ["models", "outputs/renders"]
allow_host_ram_offload = true
max_host_ram_offload_gib = 96.0
require_flash_attn_for_ctx_over = 32768
""",
        name="full.toml",
    )
    loaded = load_policy(full)
    assert loaded.privacy_tier == "local_only"
    assert loaded.deny_by_default is True
    assert loaded.max_temp_c == 80.0
    assert loaded.max_projected_temp_c == 84.5
    assert loaded.allowed_precisions == ("fp16", "int8_dp4a")
    assert loaded.denied_precisions == ("bf16", "fp8")
    assert loaded.allowed_model_roots == ("models", "outputs/renders")
    assert loaded.allow_host_ram_offload is True
    assert loaded.max_host_ram_offload_gib == 96.0
    assert loaded.require_flash_attn_for_ctx_over == 32768
    # Semantically identical policy in different key order has the same hash.
    reordered = _write_policy(
        tmp_path,
        """
privacy_tier = "local_only"
version = 1
require_flash_attn_for_ctx_over = 32768
allowed_model_roots = ["outputs/renders", "models"]
max_host_ram_offload_gib = 96.0
denied_precisions = ["fp8", "bf16"]
allowed_precisions = ["fp16", "int8_dp4a"]
allow_host_ram_offload = true
max_projected_temp_c = 84.5
max_temp_c = 80.0
deny_by_default = true
""",
        name="reordered.toml",
    )
    assert load_policy(reordered).policy_hash() == loaded.policy_hash()


@pytest.mark.parametrize(
    ("body", "match"),
    [
        ("version = 1\n", "missing required field 'privacy_tier'"),
        ('privacy_tier = "local_only"\n', "missing required field 'version'"),
        ('version = 2\nprivacy_tier = "local_only"\n', "version must be 1"),
        ('version = true\nprivacy_tier = "local_only"\n', "version must be 1"),
        ('version = 1\nprivacy_tier = "cloud"\n', "privacy_tier must be one of"),
        (_minimal("unknown_key = true\n"), "unknown key"),
        (_minimal("deny_by_default = 1\n"), "deny_by_default must be a boolean"),
        (_minimal("max_temp_c = -1\n"), "max_temp_c must be > 0"),
        (_minimal("max_projected_temp_c = 0\n"), "max_projected_temp_c must be > 0"),
        (_minimal('max_temp_c = "80"\n'), "max_temp_c must be a positive number"),
        (_minimal("allowed_precisions = []\n"), "allowed_precisions must be a non-empty list"),
        (_minimal("allowed_precisions = [1]\n"), "entries must be non-empty strings"),
        (
            _minimal('allowed_precisions = ["fp8"]\ndenied_precisions = ["fp8"]\n'),
            "both allowed and denied",
        ),
        (_minimal('allowed_model_roots = ["../escape"]\n'), "traversal components"),
        (_minimal("allow_host_ram_offload = 1\n"), "must be a boolean"),
        (_minimal("max_host_ram_offload_gib = 0\n"), "must be > 0"),
        (_minimal("require_flash_attn_for_ctx_over = 1.5\n"), "must be an integer"),
        (_minimal("require_flash_attn_for_ctx_over = 0\n"), "must be > 0"),
        ("version = [broken\n", "invalid TOML policy"),
    ],
)
def test_policy_validation_errors(tmp_path: Path, body: str, match: str) -> None:
    path = _write_policy(tmp_path, body)
    with pytest.raises(PolicyError, match=match):
        load_policy(path)


def test_load_policy_missing_file(tmp_path: Path) -> None:
    with pytest.raises(PolicyError, match="cannot read policy file"):
        load_policy(tmp_path / "missing.toml")


def test_example_policy_loads_and_allows_safe_image_plan(tmp_path: Path) -> None:
    policy = load_policy(EXAMPLE_POLICY)
    assert policy.privacy_tier == "local_only"
    assert policy.denied_precisions == ("bf16", "fp8")
    topology = load_topology(FRANKENSTEIN)
    workload = get_preset("image-gguf-safe")
    receipt = plan_placement(topology, workload)
    decision = evaluate_policy(
        policy, topology, workload, receipt, model_path=workload.model_path, base_dir=REPO_ROOT
    )
    assert decision.allowed is True
    assert decision.violations == ()
    assert decision.policy_hash == policy.policy_hash()


def test_local_only_refuses_remote_endpoint_and_urls() -> None:
    topology = load_topology(FRANKENSTEIN)
    workload = get_preset("image-gguf-safe")
    receipt = plan_placement(topology, workload)
    policy = Policy(privacy_tier="local_only")

    allowed = evaluate_policy(
        policy, topology, workload, receipt, endpoint_host="127.0.0.1", base_dir=Path.cwd()
    )
    assert allowed.allowed is True

    denied = evaluate_policy(
        policy, topology, workload, receipt, endpoint_host="0.0.0.0", base_dir=Path.cwd()
    )
    assert denied.allowed is False
    assert any(v.rule == "privacy_tier" and "'0.0.0.0'" in v.message for v in denied.violations)

    remote_model = evaluate_policy(
        policy,
        topology,
        workload,
        receipt,
        model_path="https://models.example.invalid/model.gguf",
        base_dir=Path.cwd(),
    )
    assert remote_model.allowed is False
    assert any("remote model URL" in v.message for v in remote_model.violations)

    argv = (
        "llama-server",
        "-m",
        "models/x.gguf",
        "--host",
        "0.0.0.0",
        "--base-url",
        "https://api.example.invalid:8443",
        "--endpoint",
        "http://localhost:8080",
        "--server",
        "http://127.0.0.1:9000",
    )
    refs = find_remote_references(argv)
    assert refs == ["--host 0.0.0.0", "https://api.example.invalid:8443"]
    remote_argv = evaluate_policy(
        policy, topology, workload, receipt, argv=argv, base_dir=Path.cwd()
    )
    assert remote_argv.allowed is False
    assert sum(1 for v in remote_argv.violations if v.rule == "privacy_tier") == 2

    inline_host = evaluate_policy(
        policy,
        topology,
        workload,
        receipt,
        argv=("llama-server", "--host=0.0.0.0", "http://example.invalid/x"),
        base_dir=Path.cwd(),
    )
    assert inline_host.allowed is False

    standard = evaluate_policy(
        Policy(privacy_tier="standard"),
        topology,
        workload,
        receipt,
        endpoint_host="0.0.0.0",
        base_dir=Path.cwd(),
    )
    assert standard.allowed is True


def test_model_root_prefix_traversal_and_symlink_rules(tmp_path: Path) -> None:
    (tmp_path / "models").mkdir()
    (tmp_path / "outside").mkdir()
    (tmp_path / "models" / "ok.gguf").write_text("x", encoding="utf-8")
    secret = tmp_path / "outside" / "secret.gguf"
    secret.write_text("x", encoding="utf-8")
    link = tmp_path / "models" / "escape.gguf"
    link.symlink_to(secret)

    ok, reason = check_model_path("models/ok.gguf", ("models",), tmp_path)
    assert ok is True and reason == ""
    ok, reason = check_model_path("models/nested/../ok.gguf", ("models",), tmp_path)
    assert ok is False and "traversal" in reason
    ok, reason = check_model_path("outside/secret.gguf", ("models",), tmp_path)
    assert ok is False and "outside allowed_model_roots" in reason
    ok, reason = check_model_path("models/escape.gguf", ("models",), tmp_path)
    assert ok is False and "outside allowed_model_roots" in reason
    ok, reason = check_model_path("https://example.invalid/m.gguf", ("models",), tmp_path)
    assert ok is False and "remote model URL" in reason
    ok, reason = check_model_path("", ("models",), tmp_path)
    assert ok is False and "empty" in reason
    ok, reason = check_model_path("models/ok.gguf", (str(tmp_path / "models"),), tmp_path)
    assert ok is True

    topology = synthetic_topology()
    workload = get_preset("image-gguf-safe")
    workload = Workload.from_dict({**workload.to_dict(), "model_path": "models/escape.gguf"})
    receipt = plan_placement(topology, workload)
    policy = Policy(privacy_tier="standard", allowed_model_roots=("models",))
    decision = evaluate_policy(policy, topology, workload, receipt, base_dir=tmp_path)
    assert decision.allowed is False
    assert any(
        v.rule == "allowed_model_roots" and "outside allowed_model_roots" in v.message
        for v in decision.violations
    )


def test_precision_rules() -> None:
    topology = load_topology(FRANKENSTEIN)
    fp8 = Workload.from_dict(json.loads(Path(FP8_WORKLOAD).read_text(encoding="utf-8")))
    fp8_receipt = plan_placement(topology, fp8)
    policy = Policy(
        privacy_tier="standard", allowed_precisions=("fp16",), denied_precisions=("fp8", "bf16")
    )
    decision = evaluate_policy(policy, topology, fp8, fp8_receipt)
    assert decision.allowed is False
    rules = [v.rule for v in decision.violations]
    assert rules == ["allowed_precisions", "denied_precisions"]
    assert "denied by policy" in decision.violations[1].message

    fp16 = get_preset("image-gguf-safe")
    receipt = plan_placement(topology, fp16)
    allowed = evaluate_policy(policy, topology, fp16, receipt)
    assert allowed.allowed is True

    bf16 = make_workload(id="bf16", vram_required_mib=4000, requires_dtypes=["bf16"])
    bf16_receipt = plan_placement(topology, bf16)
    denied = evaluate_policy(
        Policy(privacy_tier="standard", denied_precisions=("bf16",)), topology, bf16, bf16_receipt
    )
    assert denied.allowed is False
    assert any("bf16" in v.message for v in denied.violations)


def test_thermal_policy_limits() -> None:
    topology = load_topology(FRANKENSTEIN)
    workload = get_preset("agent-64k")  # selects V100 at 52 C, slope 0.2 -> proj 54 C
    receipt = plan_placement(topology, workload)
    assert receipt.selected_uuids == ("GPU-synth-v100-16g",)

    hot = evaluate_policy(
        Policy(privacy_tier="standard", max_temp_c=50.0), topology, workload, receipt
    )
    assert hot.allowed is False
    thermal = [v for v in hot.violations if v.rule == "max_temp_c"]
    assert len(thermal) == 1 and thermal[0].device_alias is not None
    assert thermal[0].device_alias is not None and thermal[0].device_alias.startswith("dev-")
    assert "52.0 C" in thermal[0].message and "max_temp_c 50.0 C" in thermal[0].message

    projected = evaluate_policy(
        Policy(privacy_tier="standard", max_projected_temp_c=54.0), topology, workload, receipt
    )
    assert projected.allowed is False
    assert any(
        v.rule == "max_projected_temp_c" and "projected temperature 54.0 C" in v.message
        for v in projected.violations
    )

    cool_policy = Policy(privacy_tier="standard", max_temp_c=80.0, max_projected_temp_c=84.0)
    assert evaluate_policy(cool_policy, topology, workload, receipt).allowed is True


def test_flash_attn_ctx_policy() -> None:
    topology = load_topology(FRANKENSTEIN)
    workload = make_workload(
        id="long-ctx",
        kind="llm",
        vram_required_mib=13000,
        requires_dtypes=["fp16"],
        ctx_size=70000,
        preferred_mem_class="hbm",
        max_temp_c=85.0,
    )
    receipt = plan_placement(topology, workload)
    assert receipt.ok is True and receipt.selected_uuids == ("GPU-synth-v100-16g",)
    policy = Policy(privacy_tier="standard", require_flash_attn_for_ctx_over=32768)
    decision = evaluate_policy(policy, topology, workload, receipt)
    assert decision.allowed is False
    assert any(
        v.rule == "require_flash_attn_for_ctx_over" and "lacks FlashAttention" in v.message
        for v in decision.violations
    )

    permissive = Policy(privacy_tier="standard", require_flash_attn_for_ctx_over=80000)
    assert evaluate_policy(permissive, topology, workload, receipt).allowed is True

    # Ada card supports FlashAttention: 64K agent-64k passes a 32K threshold.
    multi = load_topology(MULTIGPU)
    agent = get_preset("agent-64k")
    agent_receipt = plan_placement(multi, agent)
    assert agent_receipt.selected_uuids == ("GPU-synth-ada-24g",)
    strict = Policy(privacy_tier="standard", require_flash_attn_for_ctx_over=32768)
    assert evaluate_policy(strict, multi, agent, agent_receipt).allowed is True


def test_host_ram_offload_policy() -> None:
    topology = load_topology(FRANKENSTEIN)
    workload = get_preset("moe-ram-offload")
    receipt = plan_placement(topology, workload)
    assert receipt.mode == "gpu_plus_ram_offload"

    denied = evaluate_policy(
        Policy(privacy_tier="standard", allow_host_ram_offload=False), topology, workload, receipt
    )
    assert denied.allowed is False
    assert any(v.rule == "allow_host_ram_offload" for v in denied.violations)

    capped = evaluate_policy(
        Policy(privacy_tier="standard", allow_host_ram_offload=True, max_host_ram_offload_gib=10.0),
        topology,
        workload,
        receipt,
    )
    assert capped.allowed is False
    assert any(
        v.rule == "max_host_ram_offload_gib" and "GiB" in v.message for v in capped.violations
    )

    allowed = evaluate_policy(
        Policy(
            privacy_tier="standard", allow_host_ram_offload=True, max_host_ram_offload_gib=200.0
        ),
        topology,
        workload,
        receipt,
    )
    assert allowed.allowed is True


def test_deny_by_default_requires_explicit_allowlists() -> None:
    topology = load_topology(FRANKENSTEIN)
    workload = get_preset("image-gguf-safe")
    receipt = plan_placement(topology, workload)
    locked = Policy(privacy_tier="local_only", deny_by_default=True)
    decision = evaluate_policy(locked, topology, workload, receipt, base_dir=Path.cwd())
    assert decision.allowed is False
    by_default = [v for v in decision.violations if v.rule == "deny_by_default"]
    assert len(by_default) == 2
    assert any("allowed_precisions" in v.message for v in by_default)
    assert any("allowed_model_roots" in v.message for v in by_default)

    not_local = Policy(
        privacy_tier="standard",
        deny_by_default=True,
        allowed_precisions=("fp16",),
        allowed_model_roots=("models",),
    )
    decision = evaluate_policy(not_local, topology, workload, receipt, base_dir=REPO_ROOT)
    assert any(
        v.rule == "deny_by_default" and "local_only" in v.message for v in decision.violations
    )

    locked_ok = Policy(
        privacy_tier="local_only",
        deny_by_default=True,
        allowed_precisions=("fp16",),
        allowed_model_roots=("models",),
    )
    decision = evaluate_policy(locked_ok, topology, workload, receipt, base_dir=REPO_ROOT)
    assert decision.allowed is True


def test_violations_deterministic_order_and_policy_hash() -> None:
    topology = load_topology(FRANKENSTEIN)
    workload = get_preset("agent-64k")
    receipt = plan_placement(topology, workload)
    policy = Policy(
        privacy_tier="local_only",
        deny_by_default=True,
        max_temp_c=50.0,
        denied_precisions=("fp8", "bf16"),
    )
    first = evaluate_policy(
        policy,
        topology,
        workload,
        receipt,
        model_path="https://models.example.invalid/m.gguf",
        endpoint_host="0.0.0.0",
        argv=("llama-server", "--host", "0.0.0.0"),
        base_dir=Path.cwd(),
    )
    second = evaluate_policy(
        policy,
        topology,
        workload,
        receipt,
        model_path="https://models.example.invalid/m.gguf",
        endpoint_host="0.0.0.0",
        argv=("llama-server", "--host", "0.0.0.0"),
        base_dir=Path.cwd(),
    )
    assert first.to_dict() == second.to_dict()
    keys = [(v.rule, v.device_alias or "", v.message) for v in first.violations]
    assert keys == sorted(keys)
    assert first.policy_hash != Policy(privacy_tier="local_only").policy_hash()


def test_cli_policy_allow_deny_and_receipt_and_cooldown_invariant(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    store = tmp_path / "state" / "leases.json"
    topology = load_topology(FRANKENSTEIN)
    manager = LeaseManager(store)
    lease = manager.acquire(get_preset("image-gguf-safe"), topology)
    assert isinstance(lease, Lease)
    assert manager.release(lease.lease_id, reason="test", healthy=True)
    cooldown = manager.cooldown_path
    cooldown_snapshot = (cooldown.read_bytes(), cooldown.stat().st_mtime_ns, cooldown.stat().st_ino)
    store_snapshot = store.read_bytes()

    allow_path = _write_policy(tmp_path, _minimal("max_temp_c = 80.0\n"), name="allow.toml")
    code = main(
        [
            "plan",
            "image-gguf-safe",
            "--topology",
            FRANKENSTEIN,
            "--store",
            str(store),
            "--policy",
            str(allow_path),
            "--json",
            "--receipt-out",
            str(tmp_path / "allowed.json"),
        ]
    )
    captured = capsys.readouterr()
    assert code == 0, captured.err
    payload = json.loads(captured.out)
    assert payload["ok"] is True
    assert payload["policy_decision"]["allowed"] is True
    assert payload["policy_hash"] == load_policy(allow_path).policy_hash()
    receipt_doc = json.loads((tmp_path / "allowed.json").read_text(encoding="utf-8"))
    assert receipt_doc["policy_decision"]["allowed"] is True
    assert receipt_doc["exit_code"] == 0

    deny_path = _write_policy(tmp_path, _minimal("max_temp_c = 10.0\n"), name="deny.toml")
    code = main(
        [
            "plan",
            "image-gguf-safe",
            "--topology",
            FRANKENSTEIN,
            "--store",
            str(store),
            "--policy",
            str(deny_path),
            "--json",
            "--receipt-out",
            str(tmp_path / "denied.json"),
        ]
    )
    captured = capsys.readouterr()
    assert code == 2
    payload = json.loads(captured.out)
    assert payload["policy_decision"]["allowed"] is False
    assert any(v["rule"] == "max_temp_c" for v in payload["policy_decision"]["violations"])
    denied_doc = json.loads((tmp_path / "denied.json").read_text(encoding="utf-8"))
    assert denied_doc["policy_decision"]["allowed"] is False
    assert denied_doc["exit_code"] == 2
    assert (cooldown.read_bytes(), cooldown.stat().st_mtime_ns, cooldown.stat().st_ino) == (
        cooldown_snapshot
    )
    assert store.read_bytes() == store_snapshot


def test_cli_emit_cmd_policy_local_only_endpoint(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    store = tmp_path / "state" / "leases.json"
    policy_path = _write_policy(tmp_path, 'version = 1\nprivacy_tier = "local_only"\n')
    code = main(
        [
            "emit-cmd",
            "image-gguf-safe",
            "--topology",
            FRANKENSTEIN,
            "--store",
            str(store),
            "--policy",
            str(policy_path),
            "--host",
            "0.0.0.0",
        ]
    )
    captured = capsys.readouterr()
    assert code == 2
    assert "POLICY DENIED" in captured.err
    assert captured.out == ""
    assert not store.exists()
    assert not (tmp_path / "state" / "cooldown.json").exists()

    code = main(
        [
            "emit-cmd",
            "image-gguf-safe",
            "--topology",
            FRANKENSTEIN,
            "--store",
            str(store),
            "--policy",
            str(policy_path),
            "--host",
            "127.0.0.1",
            "--receipt-out",
            str(tmp_path / "emit.json"),
        ]
    )
    captured = capsys.readouterr()
    assert code == 0, captured.err
    assert "llama-server" in captured.out
    doc = json.loads((tmp_path / "emit.json").read_text(encoding="utf-8"))
    assert doc["policy_decision"]["allowed"] is True
    assert doc["emitted_argv"]


def test_cli_invalid_policy_is_input_error(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    bad = _write_policy(tmp_path, 'version = 1\nprivacy_tier = "nope"\n')
    code = main(["plan", "image-gguf-safe", "--topology", FRANKENSTEIN, "--policy", str(bad)])
    captured = capsys.readouterr()
    assert code == 4
    assert "invalid policy" in captured.err
    assert "Traceback" not in captured.err


def test_policy_denial_does_not_leave_partial_lease(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    store = tmp_path / "state" / "leases.json"
    deny_path = _write_policy(tmp_path, _minimal("max_temp_c = 10.0\n"), name="deny.toml")
    receipt_path = tmp_path / "run-denied.json"
    code = main(
        [
            "run",
            "image-gguf-safe",
            "--topology",
            FRANKENSTEIN,
            "--store",
            str(store),
            "--policy",
            str(deny_path),
            "--receipt-out",
            str(receipt_path),
            "--",
            "true",
        ]
    )
    captured = capsys.readouterr()
    assert code == 2
    assert "POLICY DENIED" in captured.out
    assert not store.exists()
    assert not (tmp_path / "state" / "cooldown.json").exists()
    doc = json.loads(receipt_path.read_text(encoding="utf-8"))
    assert doc["policy_decision"]["allowed"] is False
    assert doc["exit_code"] == 2
    assert doc["emitted_argv"] == []
    assert doc["lease_pre_hash"] == doc["lease_post_hash"]
