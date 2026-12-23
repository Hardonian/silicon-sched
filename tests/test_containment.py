"""Containment, fencing and receipt-binding tests (v0.6)."""

from __future__ import annotations

import contextlib
import http.client
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

import silicon_sched.cli as cli
from conftest import EXAMPLES, make_gpu, make_topology, make_workload
from silicon_sched.api import make_server
from silicon_sched.containment import (
    ENV_TRAMPOLINE,
    Capabilities,
    ContainmentError,
    build_systemd_argv,
    detect_capabilities,
    kill_ref,
    open_scope,
    probe_systemd_user,
    ref_active,
    ref_pids,
)
from silicon_sched.demo import synthetic_topology
from silicon_sched.lease import LeaseManager
from silicon_sched.models import AdmissionDenied, Lease, Topology
from silicon_sched.profiles import get_preset
from silicon_sched.receipts import build_receipt, verify_receipts
from silicon_sched.runner import run_supervised
from silicon_sched.scheduler import plan_placement

FRANKENSTEIN = str(EXAMPLES / "frankenstein_3gpu_no_p2p.json")
SINGLE: Topology = make_topology([make_gpu("GPU-ct-a", vram_total_mib=12288, vram_free_mib=11000)])
WORKLOAD = make_workload(id="ct-workload", vram_required_mib=2048, ttl_s=60)


def _systemd_ok() -> bool:
    return probe_systemd_user()[0]


def _fake_cgroup_root(tmp_path: Path) -> Path:
    root = tmp_path / "cgroup"
    root.mkdir()
    (root / "cgroup.kill").write_text("", encoding="utf-8")
    (root / "cgroup.subtree_control").write_text("memory pids cpuset", encoding="utf-8")
    return root


def _process_alive(pid: int) -> bool:
    try:
        stat = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8", errors="replace")
    except OSError:
        stat = ""
    if stat:
        with contextlib.suppress(IndexError, ValueError):
            if stat.rsplit(")", 1)[1].split()[0] == "Z":
                return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


# ---------------------------------------------------------------- detection


def test_detect_capabilities_prefers_systemd_and_reports_reasons(tmp_path: Path) -> None:
    root = _fake_cgroup_root(tmp_path)
    caps = detect_capabilities(systemd_probe=(True, "systemd ok"), cgroup_root=root)
    assert caps.systemd_user is True
    assert caps.cgroupfs is True
    assert caps.effective == "systemd"
    payload = caps.to_dict()
    assert payload["effective"] == "systemd"
    assert payload["systemd_user"]["available"] is True

    fallback = detect_capabilities(systemd_probe=(False, "no user manager"), cgroup_root=root)
    assert fallback.effective == "cgroupfs"
    assert fallback.to_dict()["systemd_user"]["reason"] == "no user manager"

    missing_root = tmp_path / "does-not-exist"
    none_caps = detect_capabilities(systemd_probe=(False, "no systemd"), cgroup_root=missing_root)
    assert none_caps.cgroupfs is False
    assert none_caps.effective == "none"


def test_open_scope_explicit_backends_fail_closed(tmp_path: Path) -> None:
    caps = Capabilities(
        systemd_user=False,
        systemd_reason="no systemd",
        cgroupfs=False,
        cgroupfs_reason="no cgroup",
        cgroup_root=None,
        effective="none",
    )
    with pytest.raises(ContainmentError, match="no systemd"):
        open_scope(["true"], backend="systemd", caps=caps)
    with pytest.raises(ContainmentError, match="no cgroup"):
        open_scope(["true"], backend="cgroupfs", caps=caps)
    none_scope = open_scope(["true"], backend="none", caps=caps)
    assert none_scope.backend == "none"
    assert none_scope.argv == ["true"]


def test_build_systemd_argv_service_form_and_env_trampoline() -> None:
    argv = build_systemd_argv(
        "silicon-sched-abc123",
        ["llama-server", "-m", "models/x.gguf"],
        memory_max_mib=8192,
        pids_max=128,
        cpuset="0-7",
        env_file="/tmp/env.json",
        python_executable="/usr/bin/python3",
    )
    assert argv[:5] == [
        "systemd-run",
        "--user",
        "--unit=silicon-sched-abc123",
        "--collect",
        "--wait",
    ]
    assert "--pipe" in argv and "--quiet" in argv
    assert "MemoryMax=8192M" in argv
    assert "TasksMax=128" in argv
    assert "AllowedCPUs=0-7" in argv
    separator = argv.index("--")
    wrapped = argv[separator + 1 :]
    assert wrapped[:4] == ["/usr/bin/python3", "-I", "-c", ENV_TRAMPOLINE]
    assert wrapped[4] == "/tmp/env.json"
    assert wrapped[5:] == ["llama-server", "-m", "models/x.gguf"]


# ------------------------------------------------------------------ cgroupfs


def test_cgroupfs_scope_lifecycle_with_fake_root(tmp_path: Path) -> None:
    root = _fake_cgroup_root(tmp_path)
    caps = detect_capabilities(systemd_probe=(False, "test"), cgroup_root=root)
    scope = open_scope(
        ["echo", "hi"],
        backend="cgroupfs",
        memory_max_mib=4096,
        pids_max=32,
        cpuset="0-3",
        environment={"PATH": "/usr/bin:/bin"},
        caps=caps,
    )
    assert scope.backend == "cgroupfs"
    assert scope.cgroup_path is not None
    assert scope.cgroup_path.is_dir()
    assert scope.active is True
    assert (scope.cgroup_path / "memory.max").read_text(encoding="utf-8").strip() == str(
        4096 * 1024 * 1024
    )
    assert (scope.cgroup_path / "pids.max").read_text(encoding="utf-8").strip() == "32"
    assert scope.limits == {"memory_max_mib": 4096, "pids_max": 32, "cpuset_cpus": "0-3"}

    victim = subprocess.Popen(["sleep", "30"])
    try:
        assert scope.attach(victim.pid) is True
        assert scope.attached is True
        assert victim.pid in scope.pids()
        assert scope.alive() is True
        ref = scope.ref()
        assert ref is not None
        assert ref_pids(ref) == [victim.pid]
        assert ref_active(ref) is True

        scope.signal_all(0)  # probe only: signal 0 must not kill
        scope.kill()
        # Emulate the kernel's cgroup.kill semantics for the fake root.
        (scope.cgroup_path / "cgroup.procs").write_text("", encoding="utf-8")
        assert scope.wait_gone(1.0) is True
        assert _wait_dead(victim.pid)
        for child in scope.cgroup_path.iterdir():
            child.unlink()
        cleanup_warnings = scope.cleanup()
        assert cleanup_warnings == []
        assert not scope.cgroup_path.exists()
    finally:
        if victim.poll() is None:
            victim.kill()
            victim.wait()


def _wait_dead(pid: int, timeout_s: float = 2.0) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if not _process_alive(pid):
            return True
        time.sleep(0.02)
    return not _process_alive(pid)


def test_ref_kill_terminates_process_in_fake_cgroup(tmp_path: Path) -> None:
    root = _fake_cgroup_root(tmp_path)
    leaf = root / "silicon-sched-fence"
    leaf.mkdir()
    (leaf / "cgroup.kill").write_text("", encoding="utf-8")
    victim = subprocess.Popen(["sleep", "30"])
    try:
        (leaf / "cgroup.procs").write_text(f"{victim.pid}\n", encoding="utf-8")
        ref = {"backend": "cgroupfs", "target": leaf.name, "root": str(root)}
        assert ref_active(ref) is True
        assert kill_ref(ref) is True
        # kill_ref clears nothing in a fake root on its own; emulate the kernel.
        (leaf / "cgroup.procs").write_text("", encoding="utf-8")
        assert _wait_dead(victim.pid)
        assert ref_active(ref) is False
    finally:
        if victim.poll() is None:
            victim.kill()
            victim.wait()


# -------------------------------------------------------------------- fencing


def _write_stale_fenced_lease(
    manager: LeaseManager, root: Path, *, pid: int, alive_leaf: bool
) -> str:
    leaf = root / "silicon-sched-stale"
    leaf.mkdir()
    (leaf / "cgroup.kill").write_text("", encoding="utf-8")
    (leaf / "cgroup.procs").write_text(f"{pid}\n" if alive_leaf else "", encoding="utf-8")
    lease = Lease(
        lease_id="lease-stale-fence",
        workload_id="ct-workload",
        priority="background",
        uuid_allocations={"GPU-ct-a": 11000},
        pid=999_999,
        started_at=1.0,
        ttl_s=10,
        boot_id="old-boot",
        containment={"backend": "cgroupfs", "target": leaf.name, "root": str(root)},
    )
    manager._atomic_write_json(
        manager.store_path,
        {
            "version": 2,
            "leases": [lease.to_dict()],
            "fencing_epochs": {"GPU-ct-a": 3},
        },
    )
    return lease.lease_id


def test_stale_lease_with_live_containment_blocks_admission(tmp_path: Path) -> None:
    root = _fake_cgroup_root(tmp_path)
    manager = LeaseManager(tmp_path / "state" / "leases.json")
    victim = subprocess.Popen(["sleep", "30"])
    try:
        _write_stale_fenced_lease(manager, root, pid=victim.pid, alive_leaf=True)
        denied = manager.acquire(WORKLOAD, SINGLE)
        assert isinstance(denied, AdmissionDenied)
        assert any("fence_holder_alive" in reason for reason in denied.reasons)
        assert "doctor --fix" in denied.advice

        status = manager.status()
        assert status["active_count"] == 0
        assert status["stale_count"] == 1
        assert "fence_holder_alive" in status["leases"][0]["stale_reasons"]

        assert manager.reap() == []
        assert manager.status()["stale_count"] == 1

        report = manager.doctor(fix=False)
        assert report["ok"] is False
        assert any("fence_holder_alive" in issue["detail"] for issue in report["issues"])
    finally:
        if victim.poll() is None:
            victim.kill()
            victim.wait()

    # The victim is dead now; the fake cgroup still lists it, so drop the file
    # as the kernel would after kill, then reap and admit.
    (root / "silicon-sched-stale" / "cgroup.procs").write_text("", encoding="utf-8")
    report = manager.doctor(fix=True)
    assert report["ok"] is True
    admitted = manager.acquire(WORKLOAD, SINGLE)
    assert isinstance(admitted, Lease)
    assert admitted.fencing_epoch == 4


# -------------------------------------------------------------------- runner


@pytest.mark.skipif(not _systemd_ok(), reason="systemd --user unavailable")
def test_runner_systemd_containment_kills_grandchild_and_keeps_env_allowlist(
    tmp_path: Path,
) -> None:
    manager = LeaseManager(tmp_path / "state" / "leases.json")
    out = tmp_path / "env_keys.json"
    pid_file = tmp_path / "grandchild.pid"
    script = (
        "import json, os, subprocess, time\n"
        f"open({str(out)!r}, 'w').write(json.dumps(sorted(os.environ)))\n"
        "p = subprocess.Popen(['sleep', '300'])\n"
        f"open({str(pid_file)!r}, 'w').write(str(p.pid))\n"
        "time.sleep(0.2)\n"
    )
    source = {
        "PATH": os.environ.get("PATH", ""),
        "HOME": "/tmp",
        "CUSTOM_PASS": "yes",
        "SILICON_SCHED_RECEIPT_KEY": "receipt-key-synthetic",
        "XDG_RUNTIME_DIR": os.environ.get("XDG_RUNTIME_DIR", ""),
        "DBUS_SESSION_BUS_ADDRESS": os.environ.get("DBUS_SESSION_BUS_ADDRESS", ""),
    }
    result = run_supervised(
        [sys.executable, "-c", script],
        WORKLOAD,
        SINGLE,
        manager,
        telemetry_fn=None,
        poll_interval_s=0.05,
        grace_s=1.0,
        env_source=source,
        env_pass=("CUSTOM_PASS",),
        containment="systemd",
        containment_memory_max_mib=512,
        containment_pids_max=64,
    )
    assert result.stop_reason == "exited"
    assert result.exit_code == 0
    assert result.released is True
    containment = result.containment
    assert containment["backend"] == "systemd"
    assert containment["enforced"] is True
    assert str(containment["target"]).endswith(".service")
    assert containment["limits"] == {"memory_max_mib": 512, "pids_max": 64}
    child_env = json.loads(out.read_text(encoding="utf-8"))
    assert "SILICON_SCHED_RECEIPT_KEY" not in child_env
    assert "XDG_RUNTIME_DIR" not in child_env
    assert "DBUS_SESSION_BUS_ADDRESS" not in child_env
    assert "CUSTOM_PASS" in child_env
    assert "CUDA_VISIBLE_DEVICES" in child_env
    assert result.binary["resolved"] is True
    assert isinstance(result.binary["sha256"], str) and len(result.binary["sha256"]) == 64
    assert result.wait_status == {"returncode": 0, "kind": "exited", "signal": None}
    pid = int(pid_file.read_text(encoding="utf-8").strip())
    assert _wait_dead(pid), "grandchild survived the systemd scope teardown"
    assert manager.status()["active_count"] == 0


@pytest.mark.skipif(not _systemd_ok(), reason="systemd --user unavailable")
def test_runner_systemd_containment_timeout_kills_whole_cgroup(tmp_path: Path) -> None:
    manager = LeaseManager(tmp_path / "state" / "leases.json")
    pid_file = tmp_path / "grandchild.pid"
    script = (
        "import subprocess, time\n"
        "p = subprocess.Popen(['sleep', '300'])\n"
        f"open({str(pid_file)!r}, 'w').write(str(p.pid))\n"
        "time.sleep(300)\n"
    )
    result = run_supervised(
        [sys.executable, "-c", script],
        WORKLOAD,
        SINGLE,
        manager,
        telemetry_fn=None,
        poll_interval_s=0.05,
        grace_s=1.0,
        max_seconds=2.0,
        containment="systemd",
    )
    assert result.stop_reason == "timeout"
    assert result.exit_code == 143
    assert result.released is True
    assert result.containment["backend"] == "systemd"
    pid = int(pid_file.read_text(encoding="utf-8").strip())
    assert _wait_dead(pid), "grandchild survived the containment kill"
    assert manager.status()["active_count"] == 0


def test_runner_cgroupfs_attach_and_cleanup_via_scope_contract(tmp_path: Path) -> None:
    # Runner-level unit path without a real kernel cgroup: the scope is opened
    # against a fake root and must fail closed if attach cannot happen.
    root = _fake_cgroup_root(tmp_path)
    caps = detect_capabilities(systemd_probe=(False, "test"), cgroup_root=root)
    scope = open_scope(
        ["true"], backend="cgroupfs", environment={"PATH": "/usr/bin:/bin"}, caps=caps
    )
    assert scope.attach(os.getpid()) is True
    assert scope.alive() is True
    assert scope.ref() is not None
    # Copy the fake cgroup state before cleanup so the test process is not
    # killed by kill_ref; the scope itself cleans up cleanly.
    assert scope.cgroup_path is not None
    (scope.cgroup_path / "cgroup.procs").write_text("", encoding="utf-8")
    assert scope.wait_gone(0.5) is True
    for child in scope.cgroup_path.iterdir():
        child.unlink()
    assert scope.cleanup() == []
    assert not scope.cgroup_path.exists()


# ------------------------------------------------------------- receipt binding


def test_receipt_binds_containment_binary_and_wait_status() -> None:
    topology = synthetic_topology()
    workload = get_preset("image-gguf-safe")
    placement = plan_placement(topology, workload)
    receipt = build_receipt(
        topology=topology,
        workload=workload,
        receipt=placement,
        engine="llama",
        emitted_argv=("llama-server", "-m", "models/image-gguf.gguf"),
        containment={
            "backend": "systemd",
            "target": "silicon-sched-aaaa.service",
            "enforced": True,
        },
        binary={"name": "llama-server", "sha256": "a" * 64, "resolved": True},
        wait_status={"returncode": 0, "kind": "exited", "signal": None},
    )
    assert receipt["containment"]["backend"] == "systemd"
    assert receipt["binary"]["sha256"] == "a" * 64
    assert receipt["wait_status"]["returncode"] == 0
    assert verify_receipts([receipt], key=None).ok is True

    tampered = dict(receipt)
    tampered["containment"] = {"backend": "none", "enforced": False}
    assert verify_receipts([tampered], key=None).ok is False


# ------------------------------------------------------------------- CLI glue


def test_cli_doctor_containment_reports_effective_backend(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    store = str(tmp_path / "state" / "leases.json")
    code = cli.main(["doctor", "--containment", "--json", "--store", store])
    payload = json.loads(capsys.readouterr().out)
    assert code in (0, 1)
    assert "containment" in payload
    assert payload["containment"]["effective"] in ("systemd", "cgroupfs", "none")
    assert "systemd_user" in payload["containment"]
    assert "cgroupfs" in payload["containment"]


def test_cli_run_containment_none_is_explicit_and_fenced_lease_blocks_run(
    tmp_path: Path,
) -> None:
    store = str(tmp_path / "state" / "leases.json")
    topology_path = tmp_path / "single.json"
    topology_path.write_text(json.dumps(SINGLE.to_dict()), encoding="utf-8")
    code = cli.main(
        [
            "run",
            "image-gguf-safe",
            "--topology",
            str(topology_path),
            "--store",
            store,
            "--containment",
            "none",
            "--poll-interval",
            "0.05",
            "--",
            sys.executable,
            "-c",
            "print('ok')",
        ]
    )
    assert code == 0

    root = _fake_cgroup_root(tmp_path)
    victim = subprocess.Popen(["sleep", "30"])
    try:
        manager = LeaseManager(store)
        _write_stale_fenced_lease(manager, root, pid=victim.pid, alive_leaf=True)
        code = cli.main(
            [
                "run",
                "image-gguf-safe",
                "--topology",
                str(topology_path),
                "--store",
                store,
                "--containment",
                "none",
                "--",
                sys.executable,
                "-c",
                "print('never')",
            ]
        )
        assert code == 2
    finally:
        if victim.poll() is None:
            victim.kill()
            victim.wait()


def test_api_strips_containment_root_and_secrets(tmp_path: Path) -> None:
    manager = LeaseManager(tmp_path / "state" / "leases.json")
    lease = manager.acquire(
        get_preset("image-gguf-safe"),
        SINGLE,
        command=["llama-server", "--api-key", "synthetic-secret-value-123"],
    )
    assert isinstance(lease, Lease)
    assert manager.attach_containment(
        lease.lease_id,
        {"backend": "cgroupfs", "target": "silicon-sched-abc", "root": "/sys/fs/cgroup/x"},
    )
    server = make_server("127.0.0.1", 0, SINGLE, manager)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        port = int(server.server_address[1])
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
        conn.request("GET", "/v1/leases", headers={"Host": f"127.0.0.1:{port}"})
        response = conn.getresponse()
        body = response.read().decode("utf-8")
        conn.close()
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
    assert response.status == 200
    assert "synthetic-secret-value-123" not in body
    assert "/sys/fs/cgroup/x" not in body
    assert "silicon-sched-abc" in body
