"""Adversarial regression tests for the v0.4.0 red-team findings.

Each test exercises the actual failure mode (real subprocesses, real sockets,
real files) rather than mocking the behaviour under test.
"""

from __future__ import annotations

import contextlib
import http.client
import json
import os
import shlex
import shutil
import subprocess
import sys
import threading
import time
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

import silicon_sched.cli as cli
import silicon_sched.probe as probe_module
from conftest import EXAMPLES, SRC_DIR, make_gpu, make_host, make_topology, make_workload
from silicon_sched.api import make_server
from silicon_sched.canonical import canonical_json, sha256_hex, stable_alias
from silicon_sched.capabilities import build_visibility_env
from silicon_sched.codegen import generate_command
from silicon_sched.demo import synthetic_topology
from silicon_sched.lease import (
    LeaseManager,
    current_boot_id,
    pid_starttime_ticks,
)
from silicon_sched.models import GPUDevice, Lease, Topology, Workload
from silicon_sched.policy import Policy, evaluate_policy
from silicon_sched.probe import (
    ProbeError,
    _run_with_hard_timeout,
    load_topology,
    load_workload,
)
from silicon_sched.profiles import get_preset
from silicon_sched.receipts import (
    RECEIPT_KEY_ENV,
    ReceiptLog,
    build_receipt,
    compute_receipt_hash,
    key_fingerprint,
    sign_receipt,
    verify_receipt_file,
    verify_receipts,
    write_receipt_file,
)
from silicon_sched.runner import build_child_env, run_supervised
from silicon_sched.scheduler import plan_placement

FRANKENSTEIN = str(EXAMPLES / "frankenstein_3gpu_no_p2p.json")
MULTIGPU = str(EXAMPLES / "multi_gpu_hetero_no_p2p.json")
MULTI_GPU_SPLIT = str(EXAMPLES / "workloads" / "multi-gpu-split.json")
SINGLE: Topology = make_topology([make_gpu("GPU-rt-a", vram_total_mib=12288, vram_free_mib=11000)])
WORKLOAD: Workload = make_workload(id="rt-workload", vram_required_mib=2048, ttl_s=60)
TEST_KEY = "synthetic-redteam-key-0042"


class _Clock:
    def __init__(self, value: float) -> None:
        self.value = value

    def __call__(self) -> float:
        return self.value


def _topology_file(tmp_path: Path, topology: Topology, name: str = "topology.json") -> str:
    path = tmp_path / name
    path.write_text(json.dumps(topology.to_dict()), encoding="utf-8")
    return str(path)


def _env_with_pythonpath() -> dict[str, str]:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(SRC_DIR) + os.pathsep + env.get("PYTHONPATH", "")
    return env


@contextlib.contextmanager
def _serve(
    topology: Topology,
    manager: LeaseManager,
    **kwargs: Any,
) -> Iterator[tuple[str, int]]:
    server = make_server("127.0.0.1", 0, topology, manager, **kwargs)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    host = str(server.server_address[0])
    port = int(server.server_address[1])
    try:
        yield host, port
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def _http(
    host: str,
    port: int,
    method: str,
    path: str,
    *,
    body: bytes | None = None,
    headers: dict[str, str] | None = None,
    auto_host: bool = True,
) -> tuple[int, dict[str, Any]]:
    conn = http.client.HTTPConnection(host, port, timeout=10)
    try:
        conn.putrequest(method, path, skip_host=not auto_host)
        for key, value in (headers or {}).items():
            conn.putheader(key, value)
        if body is not None:
            conn.putheader("Content-Length", str(len(body)))
        conn.endheaders(body)
        response = conn.getresponse()
        payload = json.loads(response.read().decode("utf-8"))
        return int(response.status), payload
    finally:
        conn.close()


# ---------------------------------------------------------------- R1: runner


def test_child_env_allowlist_strips_secrets_and_signing_key(tmp_path: Path) -> None:
    manager = LeaseManager(tmp_path / "state" / "leases.json")
    out = tmp_path / "child_env.json"
    code = f"import json, os; open({str(out)!r}, 'w').write(json.dumps(dict(os.environ)))"
    source = {
        "PATH": os.environ.get("PATH", ""),
        "HOME": "/tmp",
        "SILICON_SCHED_RECEIPT_KEY": "receipt-key-synthetic",
        "HF_TOKEN": "hf_synthetic_token_value_123456",
        "OPENAI_API_KEY": "synthetic-openai-key-value",
        "ANTHROPIC_API_KEY": "synthetic-anthropic-key",
        "AWS_SECRET_ACCESS_KEY": "synthetic-aws-secret",
        "LD_PRELOAD": "/tmp/synthetic-evil.so",
        "HTTP_PROXY": "http://proxy.example:8080",
        "KEEP_ME": "yes",
        "DROP_ME": "no",
    }
    result = run_supervised(
        [sys.executable, "-c", code],
        WORKLOAD,
        SINGLE,
        manager,
        telemetry_fn=None,
        poll_interval_s=0.05,
        env_source=source,
        env_pass=("KEEP_ME", "SILICON_SCHED_RECEIPT_KEY"),
        strip_remote_env=True,
    )
    assert result.stop_reason == "exited"
    assert result.exit_code == 0
    child = json.loads(out.read_text(encoding="utf-8"))
    assert child["PATH"] == source["PATH"]
    assert child["CUDA_VISIBLE_DEVICES"] == "GPU-rt-a"
    assert child["KEEP_ME"] == "yes"
    for blocked in (
        "SILICON_SCHED_RECEIPT_KEY",
        "HF_TOKEN",
        "OPENAI_API_KEY",
        "ANTHROPIC_API_KEY",
        "AWS_SECRET_ACCESS_KEY",
        "LD_PRELOAD",
        "HTTP_PROXY",
        "DROP_ME",
    ):
        assert blocked not in child

    # LD_PRELOAD can be opted in explicitly, but the signing key never passes.
    env = build_child_env(
        {},
        env_source=source,
        env_pass=("LD_PRELOAD", "SILICON_SCHED_RECEIPT_KEY"),
    )
    assert env["LD_PRELOAD"] == "/tmp/synthetic-evil.so"
    assert "SILICON_SCHED_RECEIPT_KEY" not in env


def test_orphan_grandchild_is_killed_before_release(tmp_path: Path) -> None:
    manager = LeaseManager(tmp_path / "state" / "leases.json")
    pid_file = tmp_path / "grandchild.pid"
    command = ["sh", "-c", f"sleep 31337 & echo $! > {shlex.quote(str(pid_file))}; exit 0"]
    result = run_supervised(
        command,
        WORKLOAD,
        SINGLE,
        manager,
        telemetry_fn=None,
        poll_interval_s=0.05,
        grace_s=1.0,
    )
    assert result.stop_reason == "exited"
    assert result.exit_code == 0
    assert result.released is True
    assert result.process_tree_alive is False
    pid = int(pid_file.read_text(encoding="utf-8").strip())
    deadline = time.monotonic() + 2.0
    alive = True
    while time.monotonic() < deadline:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            alive = False
            break
        time.sleep(0.05)
    assert alive is False, "grandchild survived lease release"
    assert manager.status()["active_count"] == 0


def test_runner_re_evaluates_policy_before_spawn(tmp_path: Path) -> None:
    manager = LeaseManager(tmp_path / "state" / "leases.json")
    marker = tmp_path / "should_not_exist.txt"
    code = f"open({str(marker)!r}, 'w').write('spawned')"
    result = run_supervised(
        [sys.executable, "-c", code],
        WORKLOAD,
        SINGLE,
        manager,
        telemetry_fn=None,
        poll_interval_s=0.05,
        pre_spawn=lambda: "POLICY DENIED: synthetic late recheck",
    )
    assert result.stop_reason == "policy_denied"
    assert result.exit_code == 2
    assert result.released is True
    assert not marker.exists()
    assert any("POLICY DENIED" in warning for warning in result.warnings)
    assert manager.status()["active_count"] == 0


def test_cli_run_file_topology_telemetry_default_and_opt_in(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    calls: list[int] = []

    def fail_if_called() -> list[GPUDevice]:
        calls.append(1)
        raise AssertionError("default_telemetry should not be called")

    monkeypatch.setattr(cli, "default_telemetry", fail_if_called)
    store = str(tmp_path / "state" / "leases.json")
    code = cli.main(
        [
            "run",
            "image-gguf-safe",
            "--topology",
            FRANKENSTEIN,
            "--store",
            store,
            "--poll-interval",
            "0.02",
            "--max-seconds",
            "0.2",
            "--grace",
            "0.3",
            "--",
            sys.executable,
            "-c",
            "import time; time.sleep(30)",
        ]
    )
    captured = capsys.readouterr()
    assert code == 3
    assert "stop_reason=timeout" in captured.out
    assert "live thermal/reserve telemetry is disabled" in captured.err
    assert calls == []

    def broken_telemetry() -> list[GPUDevice]:
        calls.append(1)
        raise ProbeError("synthetic probe failure")

    monkeypatch.setattr(cli, "default_telemetry", broken_telemetry)
    code = cli.main(
        [
            "run",
            "image-gguf-safe",
            "--topology",
            FRANKENSTEIN,
            "--store",
            store,
            "--live-telemetry",
            "--poll-interval",
            "0.01",
            "--grace",
            "0.3",
            "--max-seconds",
            "5",
            "--",
            sys.executable,
            "-c",
            "import time; time.sleep(30)",
        ]
    )
    captured = capsys.readouterr()
    assert code == 143
    assert "stop_reason=telemetry_lost" in captured.out
    assert calls  # live telemetry was actually attempted


# ------------------------------------------------------- R3: leases and CLI


def test_cli_lease_acquire_requires_pid_or_hold(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    store = str(tmp_path / "state" / "leases.json")
    code = cli.main(
        ["lease", "acquire", "image-gguf-safe", "--topology", FRANKENSTEIN, "--store", store]
    )
    captured = capsys.readouterr()
    assert code == 4
    assert "--pid" in captured.err and "--hold" in captured.err

    code = cli.main(
        [
            "lease",
            "acquire",
            "image-gguf-safe",
            "--topology",
            FRANKENSTEIN,
            "--store",
            store,
            "--pid",
            str(os.getpid()),
        ]
    )
    capsys.readouterr()
    assert code == 0
    assert LeaseManager(store).status()["active_count"] == 1


def test_cli_lease_acquire_hold_blocks_then_releases(tmp_path: Path) -> None:
    store = tmp_path / "hold-state" / "leases.json"
    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "silicon_sched",
            "lease",
            "acquire",
            "image-gguf-safe",
            "--topology",
            FRANKENSTEIN,
            "--store",
            str(store),
            "--hold",
        ],
        env=_env_with_pythonpath(),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        manager = LeaseManager(store)
        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline:
            if store.exists() and manager.status()["active_count"] == 1:
                break
            time.sleep(0.05)
        assert manager.status()["active_count"] == 1
        time.sleep(0.2)  # let the CLI install its signal handlers
        proc.terminate()
        proc.wait(timeout=10)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)
    status = manager.status()
    assert status["active_count"] == 0
    markers = json.loads(manager.cooldown_path.read_text(encoding="utf-8"))["markers"]
    assert markers[-1]["reason"] == "manual"
    assert markers[-1]["healthy"] is True


def test_lock_fd_is_cloexec_across_exec(tmp_path: Path) -> None:
    manager = LeaseManager(tmp_path / "state" / "leases.json")
    child_code = (
        "import os\n"
        "paths = []\n"
        "for fd in os.listdir('/proc/self/fd'):\n"
        "    p = f'/proc/self/fd/{fd}'\n"
        "    try:\n"
        "        paths.append(os.readlink(p))\n"
        "    except OSError:\n"
        "        pass\n"
        "print('\\n'.join(paths))\n"
    )
    with manager._locked():
        proc = subprocess.run(
            [sys.executable, "-c", child_code],
            close_fds=False,
            capture_output=True,
            text=True,
            check=True,
        )
    assert str(manager.lock_path) not in proc.stdout


def test_monotonic_ttl_survives_wall_clock_jump(tmp_path: Path) -> None:
    wall = _Clock(1_000_000.0)
    mono = _Clock(500.0)
    manager = LeaseManager(tmp_path / "state" / "leases.json", now_fn=wall, mono_fn=mono)
    lease = manager.acquire(make_workload(id="ttl-mono", ttl_s=60), SINGLE)
    assert isinstance(lease, Lease)
    wall.value += 7200.0  # wall clock jumps two hours; monotonic clock does not
    assert manager.status()["active_count"] == 1
    mono.value += 61.0
    status = manager.status()
    assert status["active_count"] == 0
    assert status["leases"][0]["stale_reasons"] == ["ttl_expired"]


def test_boot_mismatch_and_pid_reuse_are_detected(tmp_path: Path) -> None:
    wall = _Clock(1_000_000.0)
    mono = _Clock(500.0)
    manager = LeaseManager(
        tmp_path / "state" / "leases.json",
        now_fn=wall,
        mono_fn=mono,
        boot_id_fn=lambda: "boot-current",
    )
    my_pid = os.getpid()
    boot_lease = Lease(
        lease_id="lease-old-boot",
        workload_id="w",
        priority="background",
        uuid_allocations={"GPU-rt-a": 5000},
        pid=my_pid,
        started_at=wall.value,
        ttl_s=3600,
        boot_id="boot-other",
        expires_at_mono=mono.value + 3600,
    )
    manager._atomic_write_json(
        manager.store_path,
        {"version": 2, "leases": [boot_lease.to_dict()], "fencing_epochs": {}},
    )
    assert "boot_mismatch" in manager.status()["leases"][0]["stale_reasons"]

    reused = Lease(
        lease_id="lease-reused",
        workload_id="w",
        priority="background",
        uuid_allocations={"GPU-rt-a": 5000},
        pid=my_pid,
        started_at=wall.value,
        ttl_s=3600,
        boot_id="boot-current",
        pid_starttime=pid_starttime_ticks(my_pid) + 1,
        expires_at_mono=mono.value + 3600,
    )
    manager._atomic_write_json(
        manager.store_path,
        {"version": 2, "leases": [reused.to_dict()], "fencing_epochs": {}},
    )
    assert "pid_reused" in manager.status()["leases"][0]["stale_reasons"]
    assert current_boot_id()  # Linux test host exposes a boot id


def test_cooldown_blocks_admission_and_failed_admission_is_side_effect_free(tmp_path: Path) -> None:
    clock = _Clock(1_000_000.0)
    manager = LeaseManager(tmp_path / "state" / "leases.json", now_fn=clock)
    lease = manager.acquire(make_workload(id="first", ttl_s=60), SINGLE)
    assert isinstance(lease, Lease)
    assert manager.release(lease.lease_id, reason="thermal_trip", healthy=False) is True
    markers = json.loads(manager.cooldown_path.read_text(encoding="utf-8"))["markers"]
    assert markers[0]["cooldown_until"] == clock.value + 120.0

    before_bytes = manager.cooldown_path.read_bytes()
    before_stat = manager.cooldown_path.stat()
    denied = manager.acquire(make_workload(id="second", ttl_s=60), SINGLE)
    from silicon_sched.models import AdmissionDenied

    assert isinstance(denied, AdmissionDenied)
    assert any("cooldown" in reason for reason in denied.reasons)
    after_stat = manager.cooldown_path.stat()
    assert manager.cooldown_path.read_bytes() == before_bytes
    assert after_stat.st_mtime_ns == before_stat.st_mtime_ns
    assert after_stat.st_ino == before_stat.st_ino

    clock.value += 121.0
    admitted = manager.acquire(make_workload(id="third", ttl_s=60), SINGLE)
    assert isinstance(admitted, Lease)
    assert admitted.fencing_epoch == 2
    status = manager.status()
    assert status["fencing_epochs"]["GPU-rt-a"] == 2

    # A healthy release does not create a cooldown window.
    assert manager.release(admitted.lease_id, reason="exited", healthy=True) is True
    markers = json.loads(manager.cooldown_path.read_text(encoding="utf-8"))["markers"]
    assert markers[-1]["cooldown_until"] is None


# --------------------------------------------------------------- R2: policy


def test_allowed_model_roots_checks_argv_paths(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    policy_path = tmp_path / "roots.toml"
    policy_path.write_text(
        'version = 1\nprivacy_tier = "standard"\nallowed_model_roots = ["models"]\n',
        encoding="utf-8",
    )
    store = str(tmp_path / "state" / "leases.json")
    base = [
        "run",
        "image-gguf-safe",
        "--topology",
        FRANKENSTEIN,
        "--store",
        store,
        "--policy",
        str(policy_path),
        "--dry-run",
        "--",
    ]
    code = cli.main([*base, "llama-server", "-m", "/etc/shadow", "--host", "127.0.0.1"])
    out = capsys.readouterr().out
    assert code == 2
    assert "allowed_model_roots" in out

    code = cli.main(
        [*base, "llama-server", "-m", "models/image-gguf.gguf", "--lora", "/etc/passwd"]
    )
    out = capsys.readouterr().out
    assert code == 2
    assert "allowed_model_roots" in out

    code = cli.main([*base, "llama-server", "-m=models/image-gguf.gguf", "--host", "127.0.0.1"])
    capsys.readouterr()
    assert code == 0


def test_local_only_blocks_hf_repo_and_remote_env(
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    topology = synthetic_topology()
    workload = get_preset("image-gguf-safe")
    receipt = plan_placement(topology, workload)
    policy = Policy(privacy_tier="local_only")
    decision = evaluate_policy(
        policy,
        topology,
        workload,
        receipt,
        argv=["llama-server", "--hf-repo", "org/synthetic-model"],
    )
    assert decision.allowed is False
    assert any("hf-repo" in violation.message for violation in decision.violations)

    env_decision = evaluate_policy(
        policy,
        topology,
        workload,
        receipt,
        env={"HF_ENDPOINT": "https://hf.example"},
    )
    assert env_decision.allowed is False
    assert any("HF_ENDPOINT" in violation.message for violation in env_decision.violations)

    loopback_proxy = evaluate_policy(
        policy,
        topology,
        workload,
        receipt,
        env={"HTTP_PROXY": "http://127.0.0.1:8080"},
    )
    assert loopback_proxy.allowed is True

    policy_path = tmp_path / "local.toml"
    policy_path.write_text('version = 1\nprivacy_tier = "local_only"\n', encoding="utf-8")
    monkeypatch.setenv("HF_ENDPOINT", "https://hf.example")
    code = cli.main(
        [
            "run",
            "image-gguf-safe",
            "--topology",
            FRANKENSTEIN,
            "--store",
            str(tmp_path / "state" / "leases.json"),
            "--policy",
            str(policy_path),
            "--dry-run",
            "--",
            "llama-server",
            "-m",
            "models/image-gguf.gguf",
        ]
    )
    out = capsys.readouterr().out
    assert code == 2
    assert "privacy_tier" in out


def test_deny_by_default_requires_dtypes_engine_and_flags(tmp_path: Path) -> None:
    model = tmp_path / "models" / "m.gguf"
    workload = Workload(id="no-dtypes", vram_required_mib=1000, model_path=str(model))
    receipt = plan_placement(SINGLE, workload)
    strict = Policy(
        privacy_tier="local_only",
        deny_by_default=True,
        allowed_precisions=("fp16",),
        allowed_model_roots=(str(tmp_path),),
    )
    decision = evaluate_policy(strict, SINGLE, workload, receipt)
    assert decision.allowed is False
    assert any(
        violation.rule == "deny_by_default" and "requires_dtypes" in violation.message
        for violation in decision.violations
    )
    exempt = Policy(
        privacy_tier="local_only",
        deny_by_default=True,
        allowed_precisions=("fp16",),
        allowed_model_roots=(str(tmp_path),),
        allow_missing_dtypes=True,
    )
    assert evaluate_policy(exempt, SINGLE, workload, receipt).allowed is True

    engine_policy = Policy(privacy_tier="standard", allowed_engines=("llama",))
    engine_decision = evaluate_policy(engine_policy, SINGLE, workload, receipt, engine="sdcli")
    assert engine_decision.allowed is False
    assert any(v.rule == "allowed_engines" for v in engine_decision.violations)

    flag_policy = Policy(privacy_tier="standard", allowed_flags=("-m", "--host"))
    flag_decision = evaluate_policy(
        flag_policy,
        SINGLE,
        workload,
        receipt,
        argv=["llama-server", "-m", "models/m.gguf", "--host", "127.0.0.1", "--port", "8080"],
    )
    assert flag_decision.allowed is False
    assert any(
        v.rule == "allowed_flags" and "--port" in v.message for v in flag_decision.violations
    )


# ------------------------------------------------------------- R5: receipts


def test_unsigned_receipt_is_unauthenticated_and_require_signature_fails(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    topology = synthetic_topology()
    workload = get_preset("image-gguf-safe")
    placement = plan_placement(topology, workload)
    receipt = build_receipt(
        topology=topology,
        workload=workload,
        receipt=placement,
        engine="llama",
        emitted_argv=("llama-server", "-m", "models/image-gguf.gguf"),
    )
    unsigned = verify_receipts([receipt], key=None)
    assert unsigned.ok is True
    assert unsigned.authenticated is False
    assert unsigned.to_dict()["authenticated"] is False
    required = verify_receipts([receipt], key=None, require_signature=True)
    assert required.ok is False
    assert any("unsigned receipt" in error for error in required.errors)

    signed = sign_receipt(receipt, TEST_KEY)
    assert signed["key_id"] == key_fingerprint(TEST_KEY)
    assert TEST_KEY not in canonical_json(signed)
    verified = verify_receipts([signed], key=TEST_KEY)
    assert verified.ok is True and verified.authenticated is True
    assert verified.signatures_verified == 1

    path = tmp_path / "unsigned.json"
    write_receipt_file(path, receipt)
    code = cli.main(["verify-receipt", str(path), "--require-signature", "--json"])
    captured = capsys.readouterr()
    assert code == 2
    assert json.loads(captured.out)["authenticated"] is False


def test_tail_truncation_detected_with_expected_count_and_tail_hash(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    log_path = tmp_path / "receipts.jsonl"
    log = ReceiptLog(log_path)
    topology = synthetic_topology()
    workload = get_preset("image-gguf-safe")
    placement = plan_placement(topology, workload)
    docs: list[dict[str, Any]] = []
    for index in range(3):
        receipt = build_receipt(
            topology=topology,
            workload=workload,
            receipt=placement,
            engine="llama",
            emitted_argv=("llama-server", "-m", "models/image-gguf.gguf"),
            receipt_id=f"rcpt-tail-{index}",
        )
        docs.append(log.append(receipt, signing_key=TEST_KEY))
    assert [doc["seq"] for doc in docs] == [1, 2, 3]
    last_hash = str(docs[-1]["receipt_hash"])

    lines = log_path.read_text(encoding="utf-8").splitlines()
    log_path.write_text("\n".join(lines[:2]) + "\n", encoding="utf-8")
    plain = verify_receipt_file(log_path, key=TEST_KEY)
    assert plain.ok is True  # tail truncation leaves a self-consistent prefix
    counted = verify_receipt_file(log_path, key=TEST_KEY, expected_count=3)
    assert counted.ok is False
    assert any("count mismatch" in error for error in counted.errors)
    tail = verify_receipt_file(log_path, key=TEST_KEY, expected_tail_hash=last_hash)
    assert tail.ok is False
    assert any("tail hash mismatch" in error for error in tail.errors)

    code = cli.main(["verify-receipt", str(log_path), "--expected-count", "3", "--json"])
    captured = capsys.readouterr()
    assert code == 2
    assert any("count mismatch" in error for error in json.loads(captured.out)["errors"])


def test_receipt_log_uses_true_append(tmp_path: Path) -> None:
    log_path = tmp_path / "append.jsonl"
    log = ReceiptLog(log_path)
    topology = synthetic_topology()
    workload = get_preset("image-gguf-safe")
    placement = plan_placement(topology, workload)
    receipt = build_receipt(
        topology=topology,
        workload=workload,
        receipt=placement,
        engine="llama",
        emitted_argv=("llama-server", "-m", "models/image-gguf.gguf"),
    )
    first = log.append(receipt, signing_key=TEST_KEY)
    inode_before = log_path.stat().st_ino
    second = log.append(receipt, signing_key=TEST_KEY)
    inode_after = log_path.stat().st_ino
    assert inode_before == inode_after
    assert first["seq"] == 1 and second["seq"] == 2
    assert second["prev_receipt_hash"] == compute_receipt_hash(first)


def test_secrets_redacted_in_receipts_and_lease_store(tmp_path: Path) -> None:
    api_key = "synthetic-api-key-value-123"
    prompt = "private synthetic prompt text"
    url = "https://" + "user" + ":" + "pass" + "@example.invalid/model.gguf"
    bearer = "Bearer " + "syntheticbearertokenvalue123"
    argv = (
        "llama-server",
        "-m",
        "models/x.gguf",
        "--api-key",
        api_key,
        "--prompt",
        prompt,
        "--endpoint",
        url,
        "-H",
        bearer,
    )
    topology = synthetic_topology()
    workload = get_preset("image-gguf-safe")
    placement = plan_placement(topology, workload)
    receipt = build_receipt(
        topology=topology,
        workload=workload,
        receipt=placement,
        engine="llama",
        emitted_argv=argv,
    )
    blob = canonical_json(receipt)
    for secret in (api_key, prompt, "user:pass", "syntheticbearertokenvalue123"):
        assert secret not in blob
    assert "<redacted>" in blob

    manager = LeaseManager(tmp_path / "state" / "leases.json")
    lease = manager.acquire(workload, SINGLE, command=list(argv))
    assert isinstance(lease, Lease)
    store_text = manager.store_path.read_text(encoding="utf-8")
    for secret in (api_key, prompt, "user:pass", "syntheticbearertokenvalue123"):
        assert secret not in store_text
    assert api_key not in lease.command_preview
    assert "<redacted>" in lease.command_preview
    assert lease.command_hash == sha256_hex(" ".join(argv))

    # Legacy `command` field migrates to hash + sanitized preview on read.
    legacy = Lease(
        lease_id="lease-legacy",
        workload_id="w",
        priority="background",
        uuid_allocations={"GPU-rt-a": 1000},
        pid=os.getpid(),
        started_at=1.0,
        ttl_s=60,
    ).to_dict()
    legacy.pop("command_hash")
    legacy.pop("command_preview")
    legacy["command"] = f"llama-server --api-key {api_key}"
    migrated = Lease.from_dict(legacy)
    assert api_key not in migrated.command_preview
    assert migrated.command_hash == sha256_hex(f"llama-server --api-key {api_key}")


# ------------------------------------------------------------ R4: probe/run


def test_hanging_probe_times_out_and_runner_fails_closed(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    def hanging_run(*args: object, **kwargs: object) -> subprocess.CompletedProcess[str]:
        time.sleep(2.0)
        return subprocess.CompletedProcess(["nvidia-smi"], 0, stdout="", stderr="")

    monkeypatch.setattr(probe_module, "PROBE_TIMEOUT_S", 0.05)
    monkeypatch.setattr(subprocess, "run", hanging_run)
    started = time.monotonic()
    with pytest.raises(ProbeError, match="hard timeout"):
        _run_with_hard_timeout(["nvidia-smi"])
    assert time.monotonic() - started < 1.5

    manager = LeaseManager(tmp_path / "state" / "leases.json")

    def broken() -> list[GPUDevice]:
        raise ProbeError("telemetry timeout")

    result = run_supervised(
        [sys.executable, "-c", "import time; time.sleep(30)"],
        WORKLOAD,
        SINGLE,
        manager,
        telemetry_fn=broken,
        poll_interval_s=0.01,
        grace_s=0.5,
    )
    assert result.stop_reason == "telemetry_lost"
    assert result.exit_code == 143
    assert result.released is True
    assert manager.status()["active_count"] == 0


def test_probe_outcome_distinguishes_errors_and_unknown_gpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    unknown = GPUDevice(
        uuid="GPU-unknown-a",
        pci_bus_id="synth-pci-0001",
        name="Synthetic Unknown Accelerator",
        compute_cap="8.6",
        vram_total_mib=16384,
        vram_free_mib=15000,
        bandwidth_gbs=0.0,
    )
    monkeypatch.setattr(shutil, "which", lambda name: f"/usr/bin/{name}")
    monkeypatch.setattr(
        probe_module, "probe_nvidia_detailed", lambda: ([unknown], ["nvidia probe failed: boom"])
    )
    monkeypatch.setattr(probe_module, "probe_amd_detailed", lambda: ([], []))
    monkeypatch.setattr(probe_module, "probe_intel_detailed", lambda: ([], []))
    monkeypatch.setattr(probe_module, "probe_host", lambda: make_host())
    outcome = probe_module.probe_live_outcome()
    assert outcome.ok is True
    assert outcome.degraded is True
    assert any("boom" in error for error in outcome.errors)
    assert any("unknown_capability" in warning for warning in outcome.warnings)

    monkeypatch.setattr(
        probe_module,
        "probe_nvidia_detailed",
        lambda: ([], ["nvidia probe failed: driver not loaded"]),
    )
    failed = probe_module.probe_live_outcome()
    assert failed.ok is False
    assert failed.topology is None
    assert any("driver not loaded" in error for error in failed.errors)


def test_slope_trip_fires_before_instantaneous_ceiling(tmp_path: Path) -> None:
    manager = LeaseManager(tmp_path / "state" / "leases.json")
    gpu = SINGLE.gpus[0]
    temps = iter([60.0, 70.0, 78.0, 80.0, 81.0, 82.0])
    workload = make_workload(id="slope", max_temp_c=83.0, vram_required_mib=2048)

    def telemetry() -> list[GPUDevice]:
        return [replace(gpu, temp_c=next(temps, 82.0))]

    result = run_supervised(
        [sys.executable, "-c", "import time; time.sleep(30)"],
        workload,
        SINGLE,
        manager,
        telemetry_fn=telemetry,
        poll_interval_s=0.02,
        grace_s=1.0,
    )
    assert result.stop_reason == "thermal_slope"
    assert result.exit_code == 143
    assert result.released is True


# ---------------------------------------------------------------- R6: HTTP


def test_api_rejects_dns_rebinding_host_and_origin(tmp_path: Path) -> None:
    topology = synthetic_topology()
    manager = LeaseManager(tmp_path / "state" / "leases.json")
    with _serve(topology, manager) as (host, port):
        status, payload = _http(
            host,
            port,
            "GET",
            "/v1/topology",
            headers={"Host": "evil.example"},
            auto_host=False,
        )
        assert status == 403
        assert payload["ok"] is False

        status, payload = _http(
            host,
            port,
            "GET",
            "/v1/topology",
            headers={
                "Host": f"127.0.0.1:{port}",
                "Origin": "http://evil.example",
            },
            auto_host=False,
        )
        assert status == 403

        status, payload = _http(
            host,
            port,
            "GET",
            "/v1/topology",
            headers={"Host": f"127.0.0.1:{port}"},
            auto_host=False,
        )
        assert status == 200
        assert payload["ok"] is True


def test_api_content_type_and_body_limit(tmp_path: Path) -> None:
    topology = synthetic_topology()
    manager = LeaseManager(tmp_path / "state" / "leases.json")
    workload = get_preset("image-gguf-safe").to_dict()
    body = json.dumps(workload).encode("utf-8")
    with _serve(topology, manager, max_body_bytes=256) as (host, port):
        status, payload = _http(
            host,
            port,
            "POST",
            "/v1/plan",
            body=body,
            headers={"Host": f"127.0.0.1:{port}"},
        )
        assert status == 415
        assert "Content-Type" in payload["error"]

        status, payload = _http(
            host,
            port,
            "POST",
            "/v1/plan",
            body=b"x" * 512,
            headers={
                "Host": f"127.0.0.1:{port}",
                "Content-Type": "application/json",
            },
        )
        assert status == 413
        assert "limit" in payload["error"]

    server = make_server("127.0.0.1", 0, topology, manager, max_concurrent=1)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        port = int(server.server_address[1])
        handler_cls: Any = server.RequestHandlerClass
        ctx: Any = handler_cls.ctx
        assert ctx._semaphore.acquire(blocking=False)
        try:
            status, payload = _http(
                "127.0.0.1",
                port,
                "GET",
                "/healthz",
                headers={"Host": f"127.0.0.1:{port}"},
            )
            assert status == 429
            assert payload["exit_code"] == 3
        finally:
            ctx._semaphore.release()
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_api_masks_identifiers_and_lease_commands(tmp_path: Path) -> None:
    topology = make_topology(
        [make_gpu("GPU-rt-a", name="Tesla P40", vram_total_mib=12288, vram_free_mib=11000)]
    )
    manager = LeaseManager(tmp_path / "state" / "leases.json")
    lease = manager.acquire(
        get_preset("image-gguf-safe"),
        topology,
        command=["llama-server", "--api-key", "synthetic-api-key-value-123"],
    )
    assert isinstance(lease, Lease)
    with _serve(topology, manager) as (host, port):
        status, payload = _http(host, port, "GET", "/v1/topology")
        assert status == 200
        blob = json.dumps(payload)
        assert "GPU-rt-a" not in blob
        assert "synth-pci-0001" not in blob
        assert stable_alias("GPU-rt-a") in blob

        status, payload = _http(host, port, "GET", "/v1/leases")
        assert status == 200
        blob = json.dumps(payload)
        assert "GPU-rt-a" not in blob
        assert "synthetic-api-key-value-123" not in blob
        assert "command_preview" not in blob
        assert payload["active_count"] == 1
        assert manager.release(lease.lease_id) is True

        status, payload = _http(host, port, "GET", "/v1/plan?preset=image-gguf-safe")
        assert status == 200
        blob = json.dumps(payload)
        assert "GPU-rt-a" not in blob
        assert payload["selected_uuids"] == [stable_alias("GPU-rt-a")]


def test_api_verify_requires_bearer_token_when_configured(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    topology = synthetic_topology()
    manager = LeaseManager(tmp_path / "state" / "leases.json")
    workload = get_preset("image-gguf-safe")
    placement = plan_placement(topology, workload)
    receipt = sign_receipt(
        build_receipt(
            topology=topology,
            workload=workload,
            receipt=placement,
            engine="llama",
            emitted_argv=("llama-server", "-m", "models/image-gguf.gguf"),
        ),
        TEST_KEY,
    )
    monkeypatch.setenv(RECEIPT_KEY_ENV, TEST_KEY)
    body = json.dumps(receipt).encode("utf-8")
    with _serve(topology, manager, api_token="synthetic-bearer-token") as (host, port):
        status, payload = _http(
            host,
            port,
            "POST",
            "/v1/verify-receipt",
            body=body,
            headers={
                "Host": f"127.0.0.1:{port}",
                "Content-Type": "application/json",
            },
        )
        assert status == 401
        assert payload["ok"] is False

        status, payload = _http(
            host,
            port,
            "POST",
            "/v1/verify-receipt",
            body=body,
            headers={
                "Host": f"127.0.0.1:{port}",
                "Content-Type": "application/json",
                "Authorization": "Bearer wrong-token-value",
            },
        )
        assert status == 401

        status, payload = _http(
            host,
            port,
            "POST",
            "/v1/verify-receipt",
            body=body,
            headers={
                "Host": f"127.0.0.1:{port}",
                "Content-Type": "application/json",
                "Authorization": "Bearer synthetic-bearer-token",
            },
        )
        assert status == 200
        assert payload["valid"] is True
        assert payload["signatures_verified"] == 1
        assert payload["authenticated"] is True


# ------------------------------------------------------- R1/R6: device env


def test_multi_gpu_shell_line_carries_device_visibility() -> None:
    topology = load_topology(MULTIGPU)
    workload = load_workload(MULTI_GPU_SPLIT)
    receipt = plan_placement(topology, workload)
    assert receipt.ok is True
    assert len(receipt.selected_uuids) >= 2
    command = generate_command(receipt, workload, topology)
    assert command.ok is True
    expected = ",".join(receipt.selected_uuids)
    assert command.environment == {"CUDA_VISIBLE_DEVICES": expected}
    tokens = shlex.split(command.shell_line)
    assert tokens[0] == f"CUDA_VISIBLE_DEVICES={expected}"
    assert tokens[1:] == list(command.argv)
    assert command.to_dict()["environment"] == {"CUDA_VISIBLE_DEVICES": expected}


def test_vendor_visibility_env_and_mixed_vendor_refusal() -> None:
    nvidia = make_gpu("GPU-rt-a")
    amd = GPUDevice(
        uuid="amd-rt-0",
        pci_bus_id="synth-pci-0002",
        name="Synthetic AMD",
        vendor="amd",
        compute_cap="cdna3",
        vram_total_mib=65536,
        vram_free_mib=60000,
        mem_type="hbm",
    )
    intel = GPUDevice(
        uuid="intel-rt-0",
        pci_bus_id="synth-pci-0003",
        name="Synthetic Intel",
        vendor="intel",
        compute_cap="battlemage",
        vram_total_mib=12288,
        vram_free_mib=11000,
        mem_type="gddr6",
    )
    apple = GPUDevice(
        uuid="apple-rt-unified",
        pci_bus_id="unified",
        name="Apple M2",
        vendor="apple",
        compute_cap="m2",
        vram_total_mib=32768,
        vram_free_mib=24576,
        mem_type="unified",
        memory_model="unified_estimated",
    )
    env, warnings = build_visibility_env([nvidia])
    assert env == {"CUDA_VISIBLE_DEVICES": "GPU-rt-a"}
    assert warnings == []
    env, _warnings = build_visibility_env([amd])
    assert env == {"HIP_VISIBLE_DEVICES": "amd-rt-0", "ROCR_VISIBLE_DEVICES": "amd-rt-0"}
    env, _warnings = build_visibility_env([intel])
    assert env == {"ZE_AFFINITY_MASK": "intel-rt-0"}
    env, warnings = build_visibility_env([apple])
    assert env == {}
    assert any("no OS-level device-masking" in warning for warning in warnings)
    with pytest.raises(ValueError, match="mixed-vendor"):
        build_visibility_env([nvidia, amd])
    env, _warnings = build_visibility_env([nvidia, amd], allow_mixed_vendor=True)
    assert env["CUDA_VISIBLE_DEVICES"] == "GPU-rt-a"
    assert env["HIP_VISIBLE_DEVICES"] == "amd-rt-0"
