"""v1.0 tests: invariants, latency budget, migration, chaos and API Ed25519."""

from __future__ import annotations

import http.client
import json
import os
import random
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

import pytest

import silicon_sched
from conftest import EXAMPLES, REPO_ROOT, make_gpu, make_topology, make_workload
from silicon_sched import ed25519
from silicon_sched.api import make_server
from silicon_sched.lease import LeaseManager, LeaseStoreError
from silicon_sched.models import AdmissionDenied, Lease
from silicon_sched.probe import load_topology, load_workload
from silicon_sched.receipts import build_receipt, sign_receipt
from silicon_sched.scheduler import plan_placement

ONE_GPU = make_topology(
    [make_gpu("GPU-v1-a", vram_total_mib=8192, vram_free_mib=7600, reserve_mib=512)]
)


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


# ------------------------------------------------------------- invariants


def test_randomized_placement_invariants_and_lease_capacity(tmp_path: Path) -> None:
    rng = random.Random(20261224)
    compute_caps = ("6.1", "7.0", "8.6", "8.9", "9.0", "12.0")
    modes = ("single_gpu", "multi_gpu_split", "gpu_plus_ram_offload", "rejected")
    for case in range(40):
        count = rng.randint(1, 4)
        gpus = []
        for index in range(count):
            total = rng.choice((8192, 12288, 16384, 24576))
            free = rng.randint(total // 2, total)
            gpus.append(
                make_gpu(
                    f"GPU-prop-{case}-{index}",
                    compute_cap=rng.choice(compute_caps),
                    vram_total_mib=total,
                    vram_free_mib=free,
                    reserve_mib=rng.choice((256, 512, 1024)),
                    temp_c=rng.uniform(30.0, 70.0),
                    temp_limit_c=rng.choice((80.0, 85.0, 90.0)),
                )
            )
        topology = make_topology(gpus)
        workload = make_workload(
            id=f"prop-{case}",
            vram_required_mib=rng.choice((512, 1024, 4096, 12000)),
            requires_dtypes=rng.choice((("fp16",), ("fp16", "bf16"), ("int8_dp4a",))),
            allow_multi_gpu=rng.choice((True, False)),
            allow_cpu_offload=rng.choice((True, False)),
            priority=rng.choice(("interactive", "image_burst", "background", "benchmark")),
            ctx_size=rng.choice((4096, 32768, 65536)),
            ttl_s=rng.choice((30, 60, 120)),
        )
        first = plan_placement(topology, workload, ())
        second = plan_placement(topology, workload, ())
        assert first.to_dict() == second.to_dict()
        assert first.mode in modes
        assert len(set(first.selected_uuids)) == len(first.selected_uuids)
        assert set(first.selected_uuids) <= {gpu.uuid for gpu in topology.gpus}
        if first.ok:
            if first.mode == "single_gpu":
                assert len(first.selected_uuids) == 1
            elif first.mode == "multi_gpu_split":
                assert len(first.selected_uuids) >= 2
                if first.layer_split_ratios:
                    assert len(first.layer_split_ratios) == len(first.selected_uuids)
                    assert abs(sum(first.layer_split_ratios) - 1.0) < 0.05
                    assert all(ratio > 0 for ratio in first.layer_split_ratios)
            elif first.mode == "gpu_plus_ram_offload":
                assert first.cpu_offload_recommended is True
            selected = [topology.gpu(uuid) for uuid in first.selected_uuids]
            assert all(gpu is not None for gpu in selected)
            usable = sum(
                max(gpu.vram_free_mib - gpu.reserve_mib, 0) for gpu in selected if gpu is not None
            )
            if first.mode != "gpu_plus_ram_offload":
                assert first.estimated_peak_vram_mib <= usable
        else:
            assert first.selected_uuids == ()

        # Admission/lease invariants: a granted lease mirrors placement, stays
        # within each GPU's usable capacity, and releasing restores free state.
        manager = LeaseManager(tmp_path / f"store-{case}.json")
        acquired = manager.acquire(workload, topology, command="prop", pid=os.getpid())
        if first.ok:
            assert isinstance(acquired, Lease)
            assert acquired.uuids == first.selected_uuids
            for uuid, allocation in acquired.uuid_allocations.items():
                gpu = topology.gpu(uuid)
                assert gpu is not None
                assert 0 < allocation <= max(gpu.vram_free_mib - gpu.reserve_mib, 0)
            assert manager.release(acquired.lease_id, reason="done") is True
            assert manager.status()["active_count"] == 0
        else:
            assert isinstance(acquired, AdmissionDenied)


def test_plan_latency_p95_within_v1_budget() -> None:
    topology = load_topology(EXAMPLES / "frankenstein_3gpu_no_p2p.json")
    workload = load_workload(EXAMPLES / "workloads" / "llm-64k.json")
    plan_placement(topology, workload, ())
    samples: list[float] = []
    for _ in range(300):
        start = time.perf_counter()
        receipt = plan_placement(topology, workload, ())
        samples.append((time.perf_counter() - start) * 1000.0)
        assert receipt.ok
    samples.sort()
    p95 = samples[int(0.95 * (len(samples) - 1))]
    assert p95 < 50.0, f"p95 plan latency {p95:.2f}ms exceeds 50ms budget"


# ------------------------------------------------------------- migration


def test_lease_migrate_v1_and_legacy_list_with_backup(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    store = tmp_path / "state" / "leases.json"
    manager = LeaseManager(store)
    lease = manager.acquire(
        make_workload(id="mig-job", vram_required_mib=1024), ONE_GPU, command="x", pid=os.getpid()
    )
    assert isinstance(lease, Lease)
    document = json.loads(store.read_text(encoding="utf-8"))
    document["version"] = 1
    store.write_text(json.dumps(document), encoding="utf-8")

    report = manager.migrate()
    assert report["migrated"] is True
    assert report["from_version"] == 1
    assert report["to_version"] == 2
    assert report["leases"] == 1
    assert report["backup"] == "leases.json.v1.bak"
    backup = tmp_path / "state" / "leases.json.v1.bak"
    assert backup.exists()
    assert backup.stat().st_mode & 0o777 == 0o600
    assert json.loads(backup.read_text(encoding="utf-8"))["version"] == 1
    migrated = json.loads(store.read_text(encoding="utf-8"))
    assert migrated["version"] == 2
    assert migrated["leases"][0]["lease_id"] == lease.lease_id
    assert migrated["fencing_epochs"] == document["fencing_epochs"]
    again = manager.migrate()
    assert again["migrated"] is False and again["to_version"] == 2

    # Legacy bare list (pre-version) migrates with a v0 backup.
    legacy_store = tmp_path / "legacy.json"
    legacy_store.write_text(json.dumps(document["leases"]), encoding="utf-8")
    legacy = LeaseManager(legacy_store)
    legacy_report = legacy.migrate()
    assert legacy_report["migrated"] is True
    assert legacy_report["from_version"] == 0
    assert (tmp_path / "legacy.json.v0.bak").exists()
    assert json.loads(legacy_store.read_text(encoding="utf-8"))["version"] == 2

    # CLI path.
    cli_store = tmp_path / "cli.json"
    cli_store.write_text(json.dumps(document), encoding="utf-8")
    from silicon_sched.cli import main

    code = main(["lease", "migrate", "--store", str(cli_store), "--json"])
    payload = json.loads(capsys.readouterr().out)
    assert code == 0 and payload["migrated"] is True and payload["from_version"] == 1
    code = main(["lease", "migrate", "--store", str(cli_store)])
    captured = capsys.readouterr()
    assert code == 0
    assert "already at v2" in captured.out


def test_lease_migrate_refuses_conflicts_and_corruption(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    store = tmp_path / "leases.json"
    v1_doc = {"version": 1, "leases": [], "fencing_epochs": {}}
    store.write_text(json.dumps(v1_doc), encoding="utf-8")
    backup = tmp_path / "leases.json.v1.bak"
    backup.write_text(json.dumps({"version": 0, "leases": [], "different": True}), encoding="utf-8")
    with pytest.raises(LeaseStoreError, match=r"backup .* already exists with different content"):
        LeaseManager(store).migrate()
    assert json.loads(store.read_text(encoding="utf-8"))["version"] == 1

    corrupt = tmp_path / "corrupt.json"
    corrupt.write_text("{not json", encoding="utf-8")
    with pytest.raises(LeaseStoreError):
        LeaseManager(corrupt).migrate()
    unsupported = tmp_path / "future.json"
    unsupported.write_text(json.dumps({"version": 99, "leases": []}), encoding="utf-8")
    with pytest.raises(LeaseStoreError, match="unsupported version"):
        LeaseManager(unsupported).migrate()

    missing = tmp_path / "absent.json"
    report = LeaseManager(missing).migrate()
    assert report["migrated"] is False and report["leases"] == 0

    from silicon_sched.cli import main

    code = main(["lease", "migrate", "--store", str(corrupt)])
    captured = capsys.readouterr()
    assert code == 4
    assert "corrupt lease store" in captured.err


# ----------------------------------------------------------------- chaos


def test_chaos_sigkill_owner_reaps_lease() -> None:
    victim = subprocess.Popen(["sleep", "30"])
    try:
        with tempfile.TemporaryDirectory() as directory:
            manager = LeaseManager(Path(directory) / "leases.json")
            workload = make_workload(id="chaos-kill", vram_required_mib=7000, ttl_s=300)
            first = manager.acquire(workload, ONE_GPU, command="victim", pid=victim.pid)
            assert isinstance(first, Lease)
            victim.kill()
            victim.wait()
            second = manager.acquire(
                make_workload(id="chaos-next", vram_required_mib=7000, ttl_s=300),
                ONE_GPU,
                command="next",
                pid=os.getpid(),
            )
            assert isinstance(second, Lease)
            assert second.lease_id != first.lease_id
            assert manager.status()["active_count"] == 1
            assert manager.status()["total"] == 1
            assert manager.release(second.lease_id, reason="done") is True
    finally:
        if victim.poll() is None:
            victim.kill()
            victim.wait()


def test_chaos_sigstop_owner_still_holds_lease() -> None:
    victim = subprocess.Popen(["sleep", "30"])
    try:
        with tempfile.TemporaryDirectory() as directory:
            store = Path(directory) / "leases.json"
            manager = LeaseManager(store)
            workload = make_workload(id="chaos-stop", vram_required_mib=7000, ttl_s=300)
            first = manager.acquire(workload, ONE_GPU, command="victim", pid=victim.pid)
            assert isinstance(first, Lease)
            victim.send_signal(signal.SIGSTOP)
            time.sleep(0.1)
            denied = manager.acquire(
                make_workload(id="chaos-other", vram_required_mib=7000, ttl_s=300),
                ONE_GPU,
                command="other",
                pid=os.getpid(),
            )
            assert isinstance(denied, AdmissionDenied)
            assert denied.reasons  # frozen process is alive; lease is not stolen
            victim.send_signal(signal.SIGCONT)
            victim.kill()
            victim.wait()
            assert manager.release(first.lease_id, reason="cleanup") is True
            assert manager.status()["active_count"] == 0
    finally:
        if victim.poll() is None:
            victim.kill()
            victim.wait()


def test_chaos_clock_jumps_use_monotonic_ttl() -> None:
    wall = [1_700_000_000.0]
    mono = [100.0]
    with tempfile.TemporaryDirectory() as directory:
        manager = LeaseManager(
            Path(directory) / "leases.json",
            now_fn=lambda: wall[0],
            mono_fn=lambda: mono[0],
            boot_id_fn=lambda: "boot-fixed",
        )
        lease = manager.acquire(
            make_workload(id="chaos-clock", vram_required_mib=1024, ttl_s=60),
            ONE_GPU,
            command="clock",
            pid=os.getpid(),
        )
        assert isinstance(lease, Lease)
        wall[0] += 3600.0  # forward wall-clock jump must not expire a same-boot lease
        assert manager.status()["active_count"] == 1
        wall[0] -= 7200.0  # backward wall jump must not extend it either
        assert manager.status()["active_count"] == 1
        mono[0] += 61.0  # monotonic TTL expiry
        status = manager.status()
        assert status["active_count"] == 0 and status["stale_count"] == 1
        reaped = manager.reap()
        assert len(reaped) == 1
        assert manager.status()["total"] == 0


def test_runner_renew_failure_terminates_as_lease_lost(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from silicon_sched.runner import run_supervised

    store = tmp_path / "state" / "leases.json"
    manager = LeaseManager(store)
    monkeypatch.setattr(manager, "renew", lambda _lease_id: False)
    workload = make_workload(id="renew-lost", vram_required_mib=1024, ttl_s=1)
    result = run_supervised(
        [sys.executable, "-c", "import time; time.sleep(5)"],
        workload,
        ONE_GPU,
        manager,
        telemetry_fn=None,
        poll_interval_s=0.1,
        grace_s=0.5,
        containment="none",
    )
    assert result.stop_reason == "lease_lost"
    assert result.exit_code == 143
    assert result.released is True
    assert result.process_tree_alive is False
    assert any("lease renewal failed" in warning for warning in result.warnings)
    assert manager.status()["active_count"] == 0


def test_lock_inode_replacement_is_detected_and_retried(tmp_path: Path) -> None:
    import fcntl

    store = tmp_path / "state" / "leases.json"
    manager = LeaseManager(store)
    assert manager.status()["active_count"] == 0
    lock_path = manager.lock_path
    old_fd = os.open(lock_path, os.O_RDWR | os.O_CLOEXEC)
    fcntl.flock(old_fd, fcntl.LOCK_EX)
    outcome: dict[str, object] = {}

    def _waiter() -> None:
        try:
            outcome["status"] = LeaseManager(store).status()
        except BaseException as exc:  # pragma: no cover - surfaced by assertion
            outcome["error"] = exc

    waiter = threading.Thread(target=_waiter)
    waiter.start()
    time.sleep(0.15)  # waiter is blocked on the old inode's flock
    os.unlink(lock_path)
    new_fd = os.open(lock_path, os.O_CREAT | os.O_RDWR | os.O_CLOEXEC, 0o600)
    try:
        fcntl.flock(old_fd, fcntl.LOCK_UN)
        os.close(old_fd)
        old_fd = -1
        waiter.join(timeout=5)
        assert not waiter.is_alive()
        assert "error" not in outcome, outcome.get("error")
        status = outcome["status"]
        assert isinstance(status, dict)
        assert status["active_count"] == 0
    finally:
        if old_fd >= 0:
            os.close(old_fd)
        os.close(new_fd)


def test_api_lease_snapshot_hides_store_paths(tmp_path: Path) -> None:
    store = tmp_path / "home" / "scott" / "state" / "leases.json"
    manager = LeaseManager(store)
    lease = manager.acquire(
        make_workload(id="api-path", vram_required_mib=1024), ONE_GPU, command="x", pid=os.getpid()
    )
    assert isinstance(lease, Lease)
    server = make_server("127.0.0.1", 0, ONE_GPU, manager)
    port = int(server.server_address[1])
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        for path in ("/v1/leases", "/status"):
            connection = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
            connection.request("GET", path, headers={"Host": f"127.0.0.1:{port}"})
            response = connection.getresponse()
            body = response.read().decode("utf-8")
            connection.close()
            assert response.status == 200, path
            assert "/home/" not in body, path
            assert str(store) not in body, path
            assert "leases.json" not in body, path
            payload = json.loads(body)
            assert "store" not in payload and "cooldown_file" not in payload
    finally:
        server.shutdown()
        server.server_close()


def test_cooldown_marker_retention_is_capped(tmp_path: Path) -> None:
    from silicon_sched.lease import MAX_COOLDOWN_MARKERS

    store = tmp_path / "state" / "leases.json"
    manager = LeaseManager(store)
    store.parent.mkdir(parents=True, exist_ok=True)
    markers = [
        {
            "ts": 1.0,
            "lease_id": f"old-{index}",
            "workload_id": "old",
            "uuids": ["GPU-v1-a"],
            "reason": "manual",
            "healthy": False,
            "cooldown_until": 0.0,
        }
        for index in range(MAX_COOLDOWN_MARKERS + 5)
    ]
    manager.cooldown_path.write_text(
        json.dumps({"version": 1, "markers": markers}), encoding="utf-8"
    )
    lease = manager.acquire(
        make_workload(id="retention", vram_required_mib=1024), ONE_GPU, command="x", pid=os.getpid()
    )
    assert isinstance(lease, Lease)
    assert manager.release(lease.lease_id, reason="manual") is True
    document = json.loads(manager.cooldown_path.read_text(encoding="utf-8"))
    assert len(document["markers"]) == MAX_COOLDOWN_MARKERS
    assert document["markers"][-1]["lease_id"] == lease.lease_id
    assert document["markers"][0]["lease_id"] != "old-0"


# ------------------------------------------------------- API Ed25519 verify


def _signed_receipt() -> tuple[dict[str, Any], str]:
    topology = ONE_GPU
    workload = make_workload(id="api-prov", vram_required_mib=1024)
    placement = plan_placement(topology, workload)
    document = build_receipt(
        topology=topology,
        workload=workload,
        receipt=placement,
        engine="llama",
        timestamp_utc="2026-01-01T00:00:00Z",
        receipt_id="rcpt-api-prov",
    )
    seed = bytes.fromhex("99" * 32)
    return sign_receipt(document, ed25519_seed=seed), ed25519.public_key_hex(seed)


def _post(
    port: int, path: str, payload: object, headers: dict[str, str] | None = None
) -> tuple[int, dict[str, Any]]:
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    body = json.dumps(payload).encode("utf-8")
    request_headers = {
        "Host": f"127.0.0.1:{port}",
        "Content-Type": "application/json",
        "Content-Length": str(len(body)),
    }
    if headers:
        request_headers.update(headers)
    connection.request("POST", path, body=body, headers=request_headers)
    response = connection.getresponse()
    data = response.read().decode("utf-8")
    status = response.status
    connection.close()
    return status, json.loads(data)


def test_api_verify_receipt_ed25519_pinned_public_key(tmp_path: Path) -> None:
    topology = ONE_GPU
    manager = LeaseManager(tmp_path / "state" / "leases.json")
    server = make_server("127.0.0.1", 0, topology, manager)
    port = int(server.server_address[1])
    threading.Thread(target=server.serve_forever, daemon=True).start()
    signed, public_hex = _signed_receipt()
    try:
        status, payload = _post(
            port,
            "/v1/verify-receipt",
            {"receipts": [signed], "public_key": public_hex},
        )
        assert status == 200
        assert payload["ok"] is True and payload["authenticated"] is True
        assert payload["signatures_verified"] == 1

        status, payload = _post(
            port,
            "/v1/verify-receipt",
            {"receipts": [signed], "public_key": "aa" * 32},
        )
        assert status == 200
        assert payload["ok"] is False and payload["exit_code"] == 2

        # Without a pinned key and without a bearer token, signatures are
        # stripped: structural verification succeeds but is not authenticated.
        status, payload = _post(port, "/v1/verify-receipt", {"receipts": [signed]})
        assert status == 200
        assert payload["ok"] is True and payload["authenticated"] is False

        status, payload = _post(
            port,
            "/v1/verify-receipt",
            {"receipts": [signed], "public_key": public_hex, "extra": 1},
        )
        assert status == 400
        status, payload = _post(
            port,
            "/v1/verify-receipt",
            {"receipts": [signed], "public_key": 5},
        )
        assert status == 400
        status, payload = _post(port, "/v1/verify-receipt", {"receipts": []})
        assert status == 400
    finally:
        server.shutdown()
        server.server_close()


def test_api_verify_receipt_token_gate_with_public_key(tmp_path: Path) -> None:
    manager = LeaseManager(tmp_path / "state" / "leases.json")
    server = make_server("127.0.0.1", 0, ONE_GPU, manager, api_token="test-token-value")
    port = int(server.server_address[1])
    threading.Thread(target=server.serve_forever, daemon=True).start()
    signed, public_hex = _signed_receipt()
    try:
        status, _payload = _post(
            port,
            "/v1/verify-receipt",
            {"receipts": [signed], "public_key": public_hex},
        )
        assert status == 401
        status, payload = _post(
            port,
            "/v1/verify-receipt",
            {"receipts": [signed], "public_key": public_hex},
            headers={"Authorization": "Bearer test-token-value"},
        )
        assert status == 200
        assert payload["ok"] is True and payload["authenticated"] is True
    finally:
        server.shutdown()
        server.server_close()


# ------------------------------------------------------------- packaging


def test_v1_docs_scripts_and_release_attestation() -> None:
    assert silicon_sched.__version__ == "1.0.0"
    for name in ("MIGRATION.md", "SUPPORT_MATRIX.md"):
        assert (REPO_ROOT / "docs" / name).is_file()
    for script in ("bench_plan.py", "audit_examples.sh", "verify_release.sh"):
        path = REPO_ROOT / "scripts" / script
        assert path.is_file()
        assert path.stat().st_mode & 0o111
    release = (REPO_ROOT / ".github" / "workflows" / "release.yml").read_text(encoding="utf-8")
    assert (
        "actions/attest-build-provenance@4d101475d8b20a2381f78447822ac1eab6504dd8 # v4.2.2"
        in release
    )
    assert "attestations: write" in release and "id-token: write" in release
    assert "pypi" not in release.lower()
    import re

    for match in re.finditer(r"uses:\s*(\S+)", release):
        assert re.search(r"@[0-9a-f]{40}$", match.group(1))
