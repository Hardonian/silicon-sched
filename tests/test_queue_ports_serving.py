"""v0.8 tests: durable queue, lease-scoped ports, readiness, policy v2, vLLM, ComfyUI."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, ClassVar

import pytest

import silicon_sched.cli as cli
from conftest import make_gpu, make_topology, make_workload
from silicon_sched.adapters import (
    ReadinessError,
    is_http_ready,
    llama_health_url,
    validate_loopback_http_url,
    wait_for_ready,
)
from silicon_sched.codegen import generate_command
from silicon_sched.comfyui import (
    ComfyUIError,
    load_workflow,
    submit_prompt,
    wait_for_result,
)
from silicon_sched.lease import LeaseManager
from silicon_sched.models import AdmissionDenied, Lease, Workload
from silicon_sched.policy import (
    PolicyError,
    evaluate_policy,
    load_policy,
)
from silicon_sched.ports import PortError, PortManager
from silicon_sched.queue import QueueError, QueueManager
from silicon_sched.receipts import verify_receipt_file
from silicon_sched.runner import run_supervised
from silicon_sched.scheduler import plan_placement

ONE_GPU = make_topology(
    [make_gpu("GPU-q-a", vram_total_mib=12288, vram_free_mib=11000, reserve_mib=512)]
)
WORKLOAD = make_workload(id="q-workload", vram_required_mib=2048, ttl_s=60)


# --------------------------------------------------------------- queue basics


def test_queue_order_priority_then_fifo(tmp_path: Path) -> None:
    queue = QueueManager(tmp_path / "queue.db")
    bg1 = queue.submit(make_workload(id="bg1", priority="background", vram_required_mib=1024))
    bg2 = queue.submit(make_workload(id="bg2", priority="background", vram_required_mib=1024))
    img = queue.submit(make_workload(id="img1", priority="image_burst", vram_required_mib=1024))
    interactive = queue.submit(
        make_workload(id="int1", priority="interactive", vram_required_mib=1024)
    )
    assert bg1.seq < bg2.seq < img.seq < interactive.seq
    head = queue.head()
    assert head is not None and head.id == interactive.id
    assert queue.cancel(interactive.id) is True
    assert queue.cancel(interactive.id) is False
    head = queue.head()
    assert head is not None and head.id == img.id
    assert queue.cancel(img.id) is True
    head = queue.head()
    assert head is not None and head.id == bg1.id
    assert queue.cancel(bg1.id) is True
    head = queue.head()
    assert head is not None and head.id == bg2.id
    assert queue.cancel(bg2.id) is True
    assert queue.head() is None
    status = queue.status()
    assert status["queued"] == 0
    assert status["counts"].get("cancelled") == 4


def test_queue_rejects_bad_timeout_and_corrupt_version(tmp_path: Path) -> None:
    queue = QueueManager(tmp_path / "queue.db")
    with pytest.raises(QueueError, match="timeout_s"):
        queue.submit(WORKLOAD, timeout_s=0)
    bad = tmp_path / "bad.db"
    import sqlite3

    conn = sqlite3.connect(bad)
    conn.execute("CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
    conn.execute("INSERT INTO meta(key, value) VALUES ('version', '99')")
    conn.commit()
    conn.close()
    with pytest.raises(QueueError, match="unsupported queue schema version"):
        QueueManager(bad)


def test_queue_backoff_deterministic_and_owner_only(tmp_path: Path) -> None:
    manager = LeaseManager(tmp_path / "state" / "leases.json")
    clock = [0.0]
    queue = QueueManager(
        tmp_path / "queue.db",
        mono_fn=lambda: clock[0],
        now_fn=lambda: 1000.0 + clock[0],
        backoff_base_s=0.01,
        backoff_max_s=0.04,
    )
    first = queue.submit(WORKLOAD)
    second = queue.submit(WORKLOAD)
    attempt = queue.attempt(first.id, manager, ONE_GPU, command="cmd")
    assert attempt.status == "granted"
    assert isinstance(attempt.lease, Lease)
    lease = attempt.lease

    attempt2 = queue.attempt(second.id, manager, ONE_GPU, command="cmd")
    assert attempt2.status == "denied"
    assert isinstance(attempt2.denied, AdmissionDenied)
    assert attempt2.wait_s == pytest.approx(0.01)
    entry = queue.get(second.id)
    assert entry is not None and entry.attempts == 1 and entry.state == "queued"

    waiting = queue.attempt(second.id, manager, ONE_GPU, command="cmd")
    assert waiting.status == "waiting"
    assert waiting.wait_s == pytest.approx(0.01)
    clock[0] += 0.02
    third = queue.attempt(second.id, manager, ONE_GPU, command="cmd")
    assert third.status == "denied"
    assert third.wait_s == pytest.approx(0.02)
    assert queue.backoff_seconds(3) == pytest.approx(0.04)
    assert queue.backoff_seconds(10) == pytest.approx(0.04)

    # Another process/PID does not own the entry.
    victim = subprocess.Popen(["sleep", "5"])
    try:
        other = queue.submit(WORKLOAD, owner_pid=victim.pid)
        not_owner = queue.attempt(other.id, manager, ONE_GPU, command="cmd")
        assert not_owner.status == "not_owner"
    finally:
        victim.kill()
        victim.wait()

    assert manager.release(lease.lease_id, reason="done") is True
    clock[0] += 0.03
    final = queue.attempt(second.id, manager, ONE_GPU, command="cmd")
    assert final.status == "granted"
    assert isinstance(final.lease, Lease)
    assert queue.complete(second.id, state="completed", reason="exited") is True
    assert queue.complete(second.id, state="failed", reason="late") is False
    manager.release(final.lease.lease_id, reason="done")
    status = queue.status()
    assert status["counts"].get("completed") == 1
    assert status["counts"].get("abandoned") == 1  # dead owner victim pruned


def test_queue_expiry_uses_monotonic_clock(tmp_path: Path) -> None:
    clock = [100.0]
    queue = QueueManager(
        tmp_path / "queue.db",
        mono_fn=lambda: clock[0],
        now_fn=lambda: 1_700_000_000 + clock[0],
    )
    entry = queue.submit(WORKLOAD, timeout_s=10.0)
    clock[0] = 111.0
    pruned = queue.prune()
    assert len(pruned) == 1
    assert pruned[0].id == entry.id
    assert pruned[0].state == "expired"
    assert pruned[0].reason == "queue_wait_timeout"
    status = queue.status()
    assert status["counts"].get("expired") == 1
    assert status["head"] is None


def test_queue_cli_status_and_cancel(capsys: pytest.CaptureFixture[str], tmp_path: Path) -> None:
    db = tmp_path / "queue.db"
    queue = QueueManager(db)
    entry = queue.submit(WORKLOAD)
    code = cli.main(["queue", "status", "--db", str(db), "--json"])
    payload = json.loads(capsys.readouterr().out)
    assert code == 0
    assert payload["queued"] == 1
    assert payload["head"] == entry.id

    code = cli.main(["queue", "cancel", entry.id, "--db", str(db), "--json"])
    payload = json.loads(capsys.readouterr().out)
    assert code == 0 and payload["ok"] is True
    code = cli.main(["queue", "cancel", entry.id, "--db", str(db)])
    captured = capsys.readouterr()
    assert code == 2
    assert "not cancelled" in captured.out

    code = cli.main(["queue", "status", "--db", str(db)])
    captured = capsys.readouterr()
    assert code == 0
    assert "queued=0" in captured.out


# ------------------------------------------------------------ runner + queue


def test_runner_queues_until_lease_released(tmp_path: Path) -> None:
    store = tmp_path / "state" / "leases.json"
    db = tmp_path / "queue.db"
    times: dict[str, float] = {}

    def run_one(name: str, delay: float) -> Any:
        manager = LeaseManager(store)
        times[f"{name}_start"] = time.monotonic()
        result = run_supervised(
            [sys.executable, "-c", f"import time; time.sleep({delay})"],
            WORKLOAD,
            ONE_GPU,
            manager,
            telemetry_fn=None,
            poll_interval_s=0.05,
            grace_s=1.0,
            containment="none",
            queue=QueueManager(db),
        )
        times[f"{name}_end"] = time.monotonic()
        return result

    results: dict[str, Any] = {}
    thread1 = threading.Thread(target=lambda: results.setdefault("one", run_one("one", 0.5)))
    thread1.start()
    # Wait until thread1 holds the lease.
    deadline = time.monotonic() + 3.0
    while time.monotonic() < deadline:
        if LeaseManager(store).status()["active_count"] == 1:
            break
        time.sleep(0.02)
    thread2 = threading.Thread(target=lambda: results.setdefault("two", run_one("two", 0.1)))
    thread2.start()
    deadline = time.monotonic() + 3.0
    while time.monotonic() < deadline:
        if QueueManager(db).status()["queued"] == 1:
            break
        time.sleep(0.02)
    thread1.join(timeout=10)
    thread2.join(timeout=10)
    assert not thread1.is_alive() and not thread2.is_alive()
    assert results["one"].stop_reason == "exited" and results["one"].exit_code == 0
    assert results["two"].stop_reason == "exited" and results["two"].exit_code == 0
    assert results["two"].queue_entry_id is not None
    assert results["one"].queue_entry_id is None
    assert times["two_end"] > times["one_end"]
    status = QueueManager(db).status()
    assert status["counts"].get("completed") == 1
    assert status["queued"] == 0
    assert LeaseManager(store).status()["active_count"] == 0


def test_runner_queue_timeout_expires_entry(tmp_path: Path) -> None:
    store = tmp_path / "state" / "leases.json"
    manager = LeaseManager(store)
    hold = make_workload(id="holder", vram_required_mib=9000, ttl_s=60)
    held = manager.acquire(hold, ONE_GPU, command="hold")
    assert isinstance(held, Lease)
    db = tmp_path / "queue.db"
    result = run_supervised(
        [sys.executable, "-c", "print('never')"],
        WORKLOAD,
        ONE_GPU,
        manager,
        telemetry_fn=None,
        poll_interval_s=0.05,
        grace_s=0.5,
        containment="none",
        queue=QueueManager(db, backoff_base_s=0.02, backoff_max_s=0.05),
        queue_timeout_s=0.25,
    )
    assert result.stop_reason == "queue_timeout"
    assert result.exit_code == 3
    assert result.released is False
    assert result.queue_entry_id is not None
    entry = QueueManager(db).get(result.queue_entry_id)
    assert entry is not None and entry.state == "expired"
    assert manager.release(held.lease_id, reason="done") is True


def test_runner_auto_port_substitution_and_receipt(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    topology = make_topology(
        [make_gpu("GPU-p-a", vram_total_mib=8192, vram_free_mib=7600, reserve_mib=512)]
    )
    topology_path = tmp_path / "topology.json"
    topology_path.write_text(json.dumps(topology.to_dict()), encoding="utf-8")
    workload_path = tmp_path / "workload.json"
    workload = Workload(id="port-job", vram_required_mib=1024)
    workload_path.write_text(json.dumps(workload.to_dict()), encoding="utf-8")
    out = tmp_path / "got.json"
    script = (
        "import json, sys\nopen(sys.argv[2], 'w').write(json.dumps({'port': int(sys.argv[1])}))\n"
    )
    receipt = tmp_path / "receipt.json"
    code = cli.main(
        [
            "run",
            str(workload_path),
            "--topology",
            str(topology_path),
            "--store",
            str(tmp_path / "state" / "leases.json"),
            "--containment",
            "none",
            "--auto-port",
            "--port-range",
            "19100-19105",
            "--receipt-out",
            str(receipt),
            "--",
            sys.executable,
            "-c",
            script,
            "{port}",
            str(out),
        ]
    )
    captured = capsys.readouterr()
    assert code == 0, captured.err
    port = json.loads(out.read_text(encoding="utf-8"))["port"]
    assert 19100 <= port <= 19105
    receipt_data = json.loads(receipt.read_text(encoding="utf-8"))
    assert receipt_data["port"] == port
    assert verify_receipt_file(receipt, require_signature=False).ok is True


def test_cli_run_auto_port_requires_placeholder(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    topology = make_topology(
        [make_gpu("GPU-p-a", vram_total_mib=8192, vram_free_mib=7600, reserve_mib=512)]
    )
    topology_path = tmp_path / "topology.json"
    topology_path.write_text(json.dumps(topology.to_dict()), encoding="utf-8")
    code = cli.main(
        [
            "run",
            "agent-64k",
            "--topology",
            str(topology_path),
            "--store",
            str(tmp_path / "leases.json"),
            "--containment",
            "none",
            "--auto-port",
            "--",
            sys.executable,
            "-c",
            "print('x')",
        ]
    )
    captured = capsys.readouterr()
    assert code == 4
    assert "placeholder" in captured.err


# ------------------------------------------------------------------- ports


class _FakePorts:
    def __init__(self, tmp_path: Path) -> None:
        self.path = tmp_path / "ports.json"

    def manager(self, **kwargs: Any) -> PortManager:
        return PortManager(self.path, **kwargs)


def test_port_manager_allocates_distinct_releases_and_reclaims(tmp_path: Path) -> None:
    manager = PortManager(
        tmp_path / "ports.json",
        range_start=19200,
        range_end=19202,
        bind_check=lambda _port: True,
    )
    first = manager.allocate(owner="job-a")
    second = manager.allocate(owner="job-b")
    third = manager.allocate(owner="job-c")
    assert [first, second, third] == [19200, 19201, 19202]
    with pytest.raises(PortError, match="no free port in range 19200-19202"):
        manager.allocate(owner="job-d")
    assert manager.release(owner="job-b") == 1
    assert manager.allocate(owner="job-b") == 19201
    assert manager.release(owner="job-c") == 1

    victim = subprocess.Popen(["sleep", "5"])
    stale_port = manager.allocate(owner="stale", pid=victim.pid)
    assert stale_port == 19202
    victim.kill()
    victim.wait()
    status = manager.status()
    assert all(entry["owner"] != "stale" for entry in status["ports"])
    assert status["reclaimed"] == 1
    assert manager.release(port=19200) == 1
    assert manager.release(lease_id="anything") == 0
    with pytest.raises(PortError, match="requires owner"):
        manager.release()
    with pytest.raises(PortError, match="invalid port range"):
        PortManager(tmp_path / "x.json", range_start=10, range_end=1)
    assert manager.allocate(owner="after-stale") == 19200


def test_port_manager_skips_unbindable_and_corrupt_store(tmp_path: Path) -> None:
    manager = PortManager(
        tmp_path / "ports.json",
        range_start=19300,
        range_end=19301,
        bind_check=lambda port: port == 19301,
    )
    assert manager.allocate(owner="only-one") == 19301
    with pytest.raises(PortError, match="no free port"):
        manager.allocate(owner="second")

    bad = tmp_path / "bad.json"
    bad.write_text('{"version": 99, "ports": {}}', encoding="utf-8")
    with pytest.raises(PortError, match="unsupported port store version"):
        PortManager(bad).status()
    bad.write_text("{not json", encoding="utf-8")
    with pytest.raises(PortError, match="cannot read port store"):
        PortManager(bad).status()


# ----------------------------------------------------------------- readiness


class _ReadyHandler(BaseHTTPRequestHandler):
    status = 503

    def do_GET(self) -> None:
        code = type(self).status
        self.send_response(code)
        self.send_header("Content-Length", "0")
        self.end_headers()

    def log_message(self, format: str, *args: Any) -> None:
        return


def _start_server(handler: type[BaseHTTPRequestHandler]) -> tuple[ThreadingHTTPServer, str, int]:
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    port = int(server.server_address[1])
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, "127.0.0.1", port


def test_readiness_helpers_and_loopback_validation() -> None:
    assert llama_health_url("127.0.0.1", 8080) == "http://127.0.0.1:8080/health"
    with pytest.raises(ReadinessError):
        validate_loopback_http_url("http://example.com/health")
    with pytest.raises(ReadinessError):
        validate_loopback_http_url("ftp://127.0.0.1/health")
    assert validate_loopback_http_url("http://localhost:8080/health")
    assert wait_for_ready(
        "http://127.0.0.1:1/health", timeout_s=0.05, poll_s=0.01, ready_fn=lambda _u: True
    )
    calls = [0]

    def flipping(_url: str) -> bool:
        calls[0] += 1
        return calls[0] >= 2

    assert wait_for_ready(
        "http://127.0.0.1:1/health",
        timeout_s=1.0,
        poll_s=0.01,
        ready_fn=flipping,
        sleep=lambda _s: None,
    )
    assert is_http_ready("http://127.0.0.1:1/health", timeout_s=0.05) is False


def test_runner_readiness_failure_and_success(tmp_path: Path) -> None:
    class Failing(_ReadyHandler):
        status = 503

    server, host, port = _start_server(Failing)
    try:
        manager = LeaseManager(tmp_path / "state" / "leases.json")
        result = run_supervised(
            [sys.executable, "-c", "import time; time.sleep(5)"],
            WORKLOAD,
            ONE_GPU,
            manager,
            telemetry_fn=None,
            poll_interval_s=0.05,
            grace_s=0.5,
            containment="none",
            ready_url=f"http://{host}:{port}/health",
            ready_timeout_s=0.3,
        )
        assert result.stop_reason == "readiness_failed"
        assert result.exit_code == 143
        assert result.released is True
        assert manager.status()["active_count"] == 0
    finally:
        server.shutdown()
        server.server_close()

    class Ready(_ReadyHandler):
        status = 200

    server, host, port = _start_server(Ready)
    try:
        result = run_supervised(
            [sys.executable, "-c", "import time; time.sleep(0.4)"],
            WORKLOAD,
            ONE_GPU,
            manager,
            telemetry_fn=None,
            poll_interval_s=0.05,
            grace_s=0.5,
            containment="none",
            ready_url=f"http://{host}:{port}/health",
            ready_timeout_s=2.0,
        )
        assert result.stop_reason == "exited"
        assert result.exit_code == 0
    finally:
        server.shutdown()
        server.server_close()

    with pytest.raises(ReadinessError):
        run_supervised(
            [sys.executable, "-c", "print(1)"],
            WORKLOAD,
            ONE_GPU,
            manager,
            telemetry_fn=None,
            containment="none",
            ready_url="http://example.com/health",
        )


# --------------------------------------------------------------- policy v2


def _write_policy(path: Path, extra: str) -> Path:
    path.write_text(
        'version = 1\nprivacy_tier = "standard"\n' + extra,
        encoding="utf-8",
    )
    return path


def test_policy_v2_model_and_binary_sha_allowlists(tmp_path: Path) -> None:
    model = tmp_path / "model.bin"
    model.write_bytes(b"synthetic model bytes")
    model_hash = hashlib.sha256(model.read_bytes()).hexdigest()
    binary = tmp_path / "engine-bin"
    binary.write_bytes(b"#!/bin/sh\necho fake\n")
    binary_hash = hashlib.sha256(binary.read_bytes()).hexdigest()
    policy_path = _write_policy(
        tmp_path / "policy.toml",
        f'allowed_engines = ["llama", "vllm"]\n'
        f'allowed_model_sha256 = ["{model_hash}"]\n'
        f'allowed_binary_sha256 = ["{binary_hash}"]\n',
    )
    policy = load_policy(policy_path)
    assert policy.allowed_model_sha256 == (model_hash,)
    assert policy.allowed_binary_sha256 == (binary_hash,)
    topology = ONE_GPU
    workload = Workload(
        id="pol", vram_required_mib=1024, model_path=str(model), requires_dtypes=("fp16",)
    )
    receipt = plan_placement(topology, workload)
    argv = [str(binary), "-m", str(model), "--port", "8080"]
    decision = evaluate_policy(
        policy, topology, workload, receipt, engine="llama", argv=argv, base_dir=tmp_path
    )
    assert decision.allowed is True, decision.to_dict()

    other_model = tmp_path / "other.bin"
    other_model.write_bytes(b"other model bytes")
    bad_workload = Workload(id="pol2", vram_required_mib=1024, model_path=str(other_model))
    bad = evaluate_policy(
        policy,
        topology,
        bad_workload,
        receipt,
        engine="llama",
        argv=[str(binary), "-m", str(other_model)],
        base_dir=tmp_path,
    )
    assert bad.allowed is False
    assert {v.rule for v in bad.violations} == {"allowed_model_sha256"}

    missing = evaluate_policy(
        policy,
        topology,
        Workload(id="pol3", vram_required_mib=1024, model_path=str(tmp_path / "nope.bin")),
        receipt,
        engine="llama",
        argv=[str(tmp_path / "nope-bin"), "-m", str(model)],
        base_dir=tmp_path,
    )
    assert missing.allowed is False
    assert "allowed_model_sha256" in {v.rule for v in missing.violations}
    assert "allowed_binary_sha256" in {v.rule for v in missing.violations}

    wrong_binary = tmp_path / "wrong-bin"
    wrong_binary.write_bytes(b"different")
    bad_bin = evaluate_policy(
        policy,
        topology,
        workload,
        receipt,
        engine="llama",
        argv=[str(wrong_binary), "-m", str(model)],
        base_dir=tmp_path,
    )
    assert bad_bin.allowed is False
    assert {v.rule for v in bad_bin.violations} == {"allowed_binary_sha256"}

    # Plan-time (no argv) still enforces the model hash but skips binary hash.
    plan_only = evaluate_policy(
        policy, topology, workload, receipt, engine="llama", argv=(), base_dir=tmp_path
    )
    assert plan_only.allowed is True

    bad_policy = _write_policy(tmp_path / "bad.toml", 'allowed_model_sha256 = ["nothex"]\n')
    with pytest.raises(PolicyError, match="64-char lowercase hex"):
        load_policy(bad_policy)


# ------------------------------------------------------------- vLLM adapter


def test_vllm_single_gpu_emit_and_refusals(tmp_path: Path) -> None:
    topology = make_topology(
        [make_gpu("GPU-v-a", vram_total_mib=8192, vram_free_mib=7600, reserve_mib=512)]
    )
    workload = Workload(id="vllm-job", vram_required_mib=1024, ctx_size=4096)
    receipt = plan_placement(topology, workload)
    command = generate_command(receipt, workload, topology, engine="vllm", model_path="m.gguf")
    assert command.ok is True
    assert command.engine == "vllm"
    assert command.argv[:3] == ("vllm", "serve", "m.gguf")
    argv = list(command.argv)
    assert "--host" in argv and "--port" in argv and "--max-model-len" in argv
    assert argv[argv.index("--max-model-len") + 1] == "4096"
    util = argv[argv.index("--gpu-memory-utilization") + 1]
    expected = min(0.95, max((1024 + 512) / 8192, 0.05))
    assert util == f"{expected:.2f}"
    assert "CUDA_VISIBLE_DEVICES" in command.environment
    assert any("derived" in warning for warning in command.warnings)

    image = Workload(id="vllm-img", kind="image", vram_required_mib=1024)
    image_receipt = plan_placement(topology, image)
    refused = generate_command(image_receipt, image, topology, engine="vllm")
    assert refused.ok is False
    assert any("llm/moe_hybrid" in reason for reason in refused.refusal_reasons)

    multi_topology = make_topology(
        [
            make_gpu("GPU-v-b", vram_total_mib=8192, vram_free_mib=7600, reserve_mib=512),
            make_gpu("GPU-v-c", vram_total_mib=8192, vram_free_mib=7600, reserve_mib=512),
        ]
    )
    multi_workload = Workload(
        id="vllm-multi", vram_required_mib=12000, allow_multi_gpu=True, ctx_size=2048
    )
    multi_receipt = plan_placement(multi_topology, multi_workload)
    assert multi_receipt.ok is True and len(multi_receipt.selected_uuids) == 2
    multi = generate_command(multi_receipt, multi_workload, multi_topology, engine="vllm")
    assert multi.ok is False
    assert any("single-GPU placements only" in reason for reason in multi.refusal_reasons)


def test_cli_emit_cmd_vllm_and_probe_refusal(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    topology = make_topology(
        [make_gpu("GPU-v-a", vram_total_mib=8192, vram_free_mib=7600, reserve_mib=512)]
    )
    topology_path = tmp_path / "topology.json"
    topology_path.write_text(json.dumps(topology.to_dict()), encoding="utf-8")
    workload = Workload(id="vllm-cli", vram_required_mib=1024, requires_dtypes=("fp16",))
    workload_path = tmp_path / "workload.json"
    workload_path.write_text(json.dumps(workload.to_dict()), encoding="utf-8")
    code = cli.main(
        [
            "emit-cmd",
            str(workload_path),
            "--topology",
            str(topology_path),
            "--store",
            str(tmp_path / "state" / "leases.json"),
            "--engine",
            "vllm",
            "--model",
            "m.gguf",
            "--port",
            "8099",
            "--json",
        ]
    )
    payload = json.loads(capsys.readouterr().out)
    assert code == 0
    assert payload["ok"] is True
    assert payload["engine"] == "vllm"
    assert payload["argv"][:3] == ["vllm", "serve", "m.gguf"]
    assert "--port" in payload["argv"] and "8099" in payload["argv"]

    code = cli.main(
        [
            "emit-cmd",
            str(workload_path),
            "--topology",
            str(topology_path),
            "--store",
            str(tmp_path / "state" / "leases.json"),
            "--engine",
            "vllm",
            "--probe-engine",
        ]
    )
    captured = capsys.readouterr()
    assert code == 4
    assert "supports llama and sdcli engines only" in captured.err


# -------------------------------------------------------------- ComfyUI API


class _ComfyHandler(BaseHTTPRequestHandler):
    submitted: ClassVar[list[dict[str, Any]]] = []

    def _json(self, payload: dict[str, Any], status: int = 200) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self) -> None:
        if self.path != "/prompt":
            self._json({"error": "not found"}, 404)
            return
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length).decode("utf-8")
        data = json.loads(raw)
        type(self).submitted.append(data)
        self._json({"prompt_id": "pid-42", "number": 1})

    def do_GET(self) -> None:
        if self.path == "/history/pid-42":
            self._json(
                {
                    "pid-42": {
                        "outputs": {"9": {"images": [{"filename": "x.png"}]}},
                        "status": {"status_str": "success", "completed": True},
                    }
                }
            )
            return
        self._json({}, 200)

    def log_message(self, format: str, *args: Any) -> None:
        return


def test_comfyui_client_and_cli(capsys: pytest.CaptureFixture[str], tmp_path: Path) -> None:
    _ComfyHandler.submitted = []
    server, host, port = _start_server(_ComfyHandler)
    url = f"http://{host}:{port}"
    workflow = {"3": {"class_type": "KSampler", "inputs": {"seed": 1}}}
    workflow_path = tmp_path / "workflow.json"
    workflow_path.write_text(json.dumps(workflow), encoding="utf-8")
    try:
        assert load_workflow(workflow_path) == workflow
        prompt_id = submit_prompt(workflow, url=url, client_id="test-client")
        assert prompt_id == "pid-42"
        assert _ComfyHandler.submitted[0]["prompt"] == workflow
        entry = wait_for_result(prompt_id, url=url, timeout_s=2.0, poll_s=0.02)
        assert entry["status"]["completed"] is True

        code = cli.main(
            [
                "comfyui",
                "submit",
                str(workflow_path),
                "--url",
                url,
                "--poll-interval",
                "0.02",
                "--json",
            ]
        )
        payload = json.loads(capsys.readouterr().out)
        assert code == 0
        assert payload == {
            "ok": True,
            "prompt_id": "pid-42",
            "completed": True,
            "outputs": ["9"],
        }
        code = cli.main(
            ["comfyui", "submit", str(workflow_path), "--url", url, "--no-wait", "--json"]
        )
        payload = json.loads(capsys.readouterr().out)
        assert code == 0 and payload["completed"] is False

        code = cli.main(["comfyui", "submit", str(workflow_path), "--url", "http://example.com"])
        captured = capsys.readouterr()
        assert code == 4
        assert "loopback" in captured.err

        code = cli.main(["comfyui", "submit", str(tmp_path / "missing.json")])
        captured = capsys.readouterr()
        assert code == 4
        assert "cannot read workflow" in captured.err

        bad = tmp_path / "bad.json"
        bad.write_text("[]", encoding="utf-8")
        with pytest.raises(ComfyUIError):
            load_workflow(bad)
        with pytest.raises(ComfyUIError, match="did not complete"):
            wait_for_result(
                "pid-42", url=url, timeout_s=0.05, poll_s=0.01, fetch_fn=lambda *a, **k: {}
            )
    finally:
        server.shutdown()
        server.server_close()
    with pytest.raises(ComfyUIError, match="request failed"):
        submit_prompt(workflow, url="http://127.0.0.1:1")


def test_comfyui_reports_error_status(tmp_path: Path) -> None:
    class ErrorHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            body = json.dumps(
                {
                    "pid-err": {
                        "outputs": {},
                        "status": {"status_str": "error", "completed": False},
                    }
                }
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: Any) -> None:
            return

    server, host, port = _start_server(ErrorHandler)
    try:
        with pytest.raises(ComfyUIError, match="status_str=error"):
            wait_for_result("pid-err", url=f"http://{host}:{port}", timeout_s=1.0, poll_s=0.01)
    finally:
        server.shutdown()
        server.server_close()


# ------------------------------------------------- three-GPU CLI integration


def test_three_concurrent_jobs_three_gpus_distinct_ports(tmp_path: Path) -> None:
    gpus = [
        make_gpu(f"GPU-c-{index}", vram_total_mib=8192, vram_free_mib=7600, reserve_mib=512)
        for index in range(3)
    ]
    topology = make_topology(gpus)
    topology_path = tmp_path / "topology.json"
    topology_path.write_text(json.dumps(topology.to_dict()), encoding="utf-8")
    workload = Workload(
        id="three-gpu-job",
        vram_required_mib=5000,
        priority="interactive",
        requires_dtypes=("fp16",),
    )
    workload_path = tmp_path / "workload.json"
    workload_path.write_text(json.dumps(workload.to_dict()), encoding="utf-8")
    store = tmp_path / "state" / "leases.json"
    port_store = tmp_path / "state" / "ports.json"
    receipt_paths = [tmp_path / f"receipt-{i}.json" for i in range(3)]
    out_paths = [tmp_path / f"out-{i}.json" for i in range(3)]
    script = (
        "import json, sys, time\n"
        "port = int(sys.argv[1]); out = sys.argv[2]\n"
        "start = time.time()\n"
        "time.sleep(1.0)\n"
        "open(out, 'w').write(json.dumps({'port': port, 'start': start, 'end': time.time()}))\n"
    )
    processes: list[subprocess.Popen[str]] = []
    for index in range(3):
        argv = [
            sys.executable,
            "-m",
            "silicon_sched.cli",
            "run",
            str(workload_path),
            "--topology",
            str(topology_path),
            "--store",
            str(store),
            "--containment",
            "none",
            "--queue",
            "--queue-db",
            str(tmp_path / "state" / "queue.db"),
            "--auto-port",
            "--port-range",
            "19400-19410",
            "--port-store",
            str(port_store),
            "--receipt-out",
            str(receipt_paths[index]),
            "--poll-interval",
            "0.05",
            "--",
            sys.executable,
            "-c",
            script,
            "{port}",
            str(out_paths[index]),
        ]
        env = dict(os.environ)
        env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1] / "src")
        processes.append(
            subprocess.Popen(
                argv, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env
            )
        )
    results = [proc.communicate(timeout=30) for proc in processes]
    assert all(proc.returncode == 0 for proc in processes), results
    outputs = [json.loads(path.read_text(encoding="utf-8")) for path in out_paths]
    ports = [entry["port"] for entry in outputs]
    assert len(set(ports)) == 3
    assert all(19400 <= port <= 19410 for port in ports)
    # At least two jobs ran concurrently (distinct GPUs, overlapping windows).
    overlaps = sum(
        1
        for i in range(3)
        for j in range(i + 1, 3)
        if outputs[i]["start"] < outputs[j]["end"] and outputs[j]["start"] < outputs[i]["end"]
    )
    assert overlaps >= 2
    for index, receipt in enumerate(receipt_paths):
        data = json.loads(receipt.read_text(encoding="utf-8"))
        assert data["port"] == ports[index]
        assert verify_receipt_file(receipt, require_signature=False).ok is True
    assert LeaseManager(store).status()["active_count"] == 0
    port_status = PortManager(port_store, range_start=19400, range_end=19410).status()
    assert port_status["ports"] == []
