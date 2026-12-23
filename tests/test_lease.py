"""Crash-proof priority lease manager (S4 gate)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

from conftest import EXAMPLES, REPO_ROOT, SRC_DIR, make_gpu, make_topology, make_workload
from silicon_sched.lease import LeaseManager
from silicon_sched.models import AdmissionDenied, Lease, Topology, Workload

SINGLE_TOPOLOGY: Topology = make_topology(
    [make_gpu("GPU-lease-a", vram_total_mib=12288, vram_free_mib=11000)]
)
WORKLOAD: Workload = make_workload(id="lease-workload", vram_required_mib=4096, ttl_s=60)
TOO_BIG: Workload = make_workload(
    id="too-big", vram_required_mib=999999, allow_multi_gpu=False, allow_cpu_offload=False
)


class _Clock:
    def __init__(self, start: float = 1_000_000.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now


def _manager(tmp_path: Path, **kwargs: Any) -> LeaseManager:
    return LeaseManager(tmp_path / "state" / "leases.json", **kwargs)


def _write_store(manager: LeaseManager, leases: list[Lease]) -> None:
    manager._atomic_write_json(
        manager.store_path,
        {"version": 1, "leases": [lease.to_dict() for lease in leases]},
    )


def test_acquire_and_release_happy_path(tmp_path: Path) -> None:
    manager = _manager(tmp_path)
    lease = manager.acquire(WORKLOAD, SINGLE_TOPOLOGY)
    assert isinstance(lease, Lease)
    assert lease.uuids == ("GPU-lease-a",)
    assert lease.pid == os.getpid()
    assert lease.uuid_allocations == {"GPU-lease-a": 11000 - 512}
    assert lease.expires_at == lease.started_at + 60.0
    assert lease.total_reserved_mib == 10488
    assert manager.store_path.exists()
    status = manager.status()
    assert status["total"] == 1
    assert status["active_count"] == 1
    assert status["stale_count"] == 0
    assert status["leases"][0]["state"] == "active"
    assert not manager.cooldown_path.exists()

    assert manager.release(lease.lease_id, reason="completed", healthy=True) is True
    assert manager.status()["active_count"] == 0
    markers = json.loads(manager.cooldown_path.read_text(encoding="utf-8"))["markers"]
    assert len(markers) == 1
    assert markers[0]["healthy"] is True
    assert markers[0]["reason"] == "completed"
    assert markers[0]["lease_id"] == lease.lease_id
    assert manager.release(lease.lease_id) is False


def test_release_marks_unhealthy_lifecycle(tmp_path: Path) -> None:
    manager = _manager(tmp_path)
    lease = manager.acquire(WORKLOAD, SINGLE_TOPOLOGY)
    assert isinstance(lease, Lease)
    assert manager.release(lease.lease_id, reason="thermal_trip", healthy=False) is True
    marker = json.loads(manager.cooldown_path.read_text(encoding="utf-8"))["markers"][0]
    assert marker["reason"] == "thermal_trip"
    assert marker["healthy"] is False


def test_failed_admission_never_touches_cooldown(tmp_path: Path) -> None:
    """Failed-Admission Cooldown Invariant (docs/ARCHITECTURE.md #1)."""
    manager = _manager(tmp_path)
    denied = manager.acquire(TOO_BIG, SINGLE_TOPOLOGY)
    assert isinstance(denied, AdmissionDenied)
    assert denied.ok is False
    assert denied.reasons
    assert denied.advice
    assert not manager.cooldown_path.exists()
    assert manager.status()["total"] == 0

    # Pre-existing cooldown file must keep identical bytes, size and mtime.
    manager.cooldown_path.parent.mkdir(parents=True, exist_ok=True)
    seed = json.dumps({"version": 1, "markers": [{"ts": 1, "reason": "seed"}]})
    manager.cooldown_path.write_text(seed, encoding="utf-8")
    before_bytes = manager.cooldown_path.read_bytes()
    before_stat = manager.cooldown_path.stat()
    for _ in range(3):
        again = manager.acquire(TOO_BIG, SINGLE_TOPOLOGY)
        assert isinstance(again, AdmissionDenied)
    after_stat = manager.cooldown_path.stat()
    assert manager.cooldown_path.read_bytes() == before_bytes
    assert after_stat.st_mtime_ns == before_stat.st_mtime_ns
    assert after_stat.st_size == before_stat.st_size
    assert after_stat.st_ino == before_stat.st_ino


def test_contended_admission_never_touches_cooldown(tmp_path: Path) -> None:
    manager = _manager(tmp_path, is_pid_alive=lambda _pid: True)
    first = manager.acquire(WORKLOAD, SINGLE_TOPOLOGY)
    assert isinstance(first, Lease)
    second = manager.acquire(make_workload(id="second", vram_required_mib=4096), SINGLE_TOPOLOGY)
    assert isinstance(second, AdmissionDenied)
    assert second.active_lease_ids == (first.lease_id,)
    assert not manager.cooldown_path.exists()


def test_dead_pid_reap(tmp_path: Path) -> None:
    proc = subprocess.Popen([sys.executable, "-c", "pass"])
    proc.wait()
    manager = _manager(tmp_path, lease_id_factory=lambda: "lease-dead")
    dead = Lease(
        lease_id="lease-dead",
        workload_id="w",
        priority="background",
        uuid_allocations={"GPU-lease-a": 5000},
        pid=proc.pid,
        started_at=time.time(),
        ttl_s=3600,
    )
    _write_store(manager, [dead])
    reaped = manager.reap()
    assert [item["lease_id"] for item in reaped] == ["lease-dead"]
    assert reaped[0]["reasons"] == ["dead_pid"]
    assert manager.status()["active_count"] == 0
    assert not manager.cooldown_path.exists()
    fresh = manager.acquire(WORKLOAD, SINGLE_TOPOLOGY)
    assert isinstance(fresh, Lease)
    assert fresh.lease_id == "lease-dead"


def test_ttl_expiry_reaps_lease(tmp_path: Path) -> None:
    clock = _Clock()
    manager = _manager(tmp_path, now_fn=clock)
    lease = manager.acquire(make_workload(id="ttl", ttl_s=60), SINGLE_TOPOLOGY)
    assert isinstance(lease, Lease)
    clock.now += 61
    status = manager.status()
    assert status["active_count"] == 0
    assert status["stale_count"] == 1
    assert status["leases"][0]["stale_reasons"] == ["ttl_expired"]
    reaped = manager.reap()
    assert len(reaped) == 1
    assert reaped[0]["reasons"] == ["ttl_expired"]
    assert manager.status()["total"] == 0
    assert not manager.cooldown_path.exists()


def test_dead_pid_and_ttl_both_reported(tmp_path: Path) -> None:
    clock = _Clock()
    manager = _manager(tmp_path, now_fn=clock, is_pid_alive=lambda _pid: False)
    lease = Lease(
        lease_id="lease-both",
        workload_id="w",
        priority="background",
        uuid_allocations={"GPU-lease-a": 5000},
        pid=999999,
        started_at=clock.now,
        ttl_s=10,
    )
    _write_store(manager, [lease])
    clock.now += 11
    reaped = manager.reap()
    assert reaped[0]["reasons"] == ["dead_pid", "ttl_expired"]


def test_renew_extends_ttl(tmp_path: Path) -> None:
    clock = _Clock()
    manager = _manager(tmp_path, now_fn=clock)
    lease = manager.acquire(make_workload(id="renew", ttl_s=60), SINGLE_TOPOLOGY)
    assert isinstance(lease, Lease)
    clock.now += 40
    assert manager.renew(lease.lease_id) is True
    assert manager.renew("lease-missing") is False
    clock.now += 40  # 80s since original start, 40s since renew
    assert manager.reap() == []
    assert manager.status()["active_count"] == 1


def test_status_is_read_only(tmp_path: Path) -> None:
    manager = _manager(tmp_path, is_pid_alive=lambda _pid: False)
    lease = Lease(
        lease_id="lease-stale",
        workload_id="w",
        priority="background",
        uuid_allocations={"GPU-lease-a": 5000},
        pid=12345,
        started_at=time.time(),
        ttl_s=3600,
    )
    _write_store(manager, [lease])
    before = manager.store_path.read_bytes()
    status = manager.status()
    assert status["stale_count"] == 1
    assert manager.store_path.read_bytes() == before
    active = manager.active_leases()
    assert active == []
    assert manager.store_path.read_bytes() == before
    assert not manager.cooldown_path.exists()


def test_acquire_reaps_stale_before_planning(tmp_path: Path) -> None:
    clock = _Clock()
    manager = _manager(tmp_path, now_fn=clock)
    first = manager.acquire(make_workload(id="w1", ttl_s=10), SINGLE_TOPOLOGY)
    assert isinstance(first, Lease)
    clock.now += 11
    second = manager.acquire(make_workload(id="w2", ttl_s=10), SINGLE_TOPOLOGY)
    assert isinstance(second, Lease)
    assert second.lease_id != first.lease_id
    stored = json.loads(manager.store_path.read_text(encoding="utf-8"))["leases"]
    assert len(stored) == 1
    assert stored[0]["workload_id"] == "w2"


def test_audit_log_records_events(tmp_path: Path) -> None:
    manager = _manager(tmp_path, audit_log=tmp_path / "audit.jsonl")
    lease = manager.acquire(WORKLOAD, SINGLE_TOPOLOGY)
    assert isinstance(lease, Lease)
    assert manager.release(lease.lease_id) is True
    denied = manager.acquire(TOO_BIG, SINGLE_TOPOLOGY)
    assert isinstance(denied, AdmissionDenied)
    assert manager.audit_log is not None
    events = [
        json.loads(line)["event"]
        for line in manager.audit_log.read_text(encoding="utf-8").splitlines()
    ]
    assert events == ["acquire", "release", "admission_denied"]


def test_doctor_clean_store_does_not_create_cooldown(tmp_path: Path) -> None:
    manager = _manager(tmp_path)
    report = manager.doctor()
    assert report["ok"] is True
    assert report["issues"] == []
    assert report["fixed"] == []
    assert report["active_leases"] == 0
    assert report["stale_leases"] == 0
    assert report["lock_held"] is False
    assert not manager.cooldown_path.exists()


def test_doctor_detects_and_fixes_stale_lease(tmp_path: Path) -> None:
    clock = _Clock()
    manager = _manager(tmp_path, now_fn=clock)
    lease = manager.acquire(WORKLOAD, SINGLE_TOPOLOGY)
    assert isinstance(lease, Lease)
    clock.now += 120
    report = manager.doctor()
    assert report["ok"] is False
    assert report["stale_leases"] == 1
    assert report["issues"][0]["code"] == "stale_lease"
    fixed = manager.doctor(fix=True)
    assert fixed["ok"] is True
    assert any("reaped 1 stale lease" in item for item in fixed["fixed"])
    assert fixed["cooldown_markers"] == 0
    assert not manager.cooldown_path.exists()
    assert manager.status()["total"] == 0


def test_doctor_quarantines_corrupt_store(tmp_path: Path) -> None:
    manager = _manager(tmp_path)
    manager.store_path.parent.mkdir(parents=True, exist_ok=True)
    manager.store_path.write_text("{not json", encoding="utf-8")
    report = manager.doctor()
    assert report["ok"] is False
    assert report["issues"][0]["code"] == "corrupt_store"
    fixed = manager.doctor(fix=True)
    assert fixed["ok"] is True
    assert any("quarantined corrupt store" in item for item in fixed["fixed"])
    backups = list(manager.store_path.parent.glob("leases.json.corrupt.*"))
    assert len(backups) == 1
    assert json.loads(manager.store_path.read_text(encoding="utf-8"))["leases"] == []
    assert not manager.cooldown_path.exists()


def test_doctor_removes_orphan_temp_files(tmp_path: Path) -> None:
    manager = _manager(tmp_path)
    manager.store_path.parent.mkdir(parents=True, exist_ok=True)
    orphan = manager.store_path.with_name(".leases.json.999.999.tmp")
    orphan.write_text("partial", encoding="utf-8")
    report = manager.doctor()
    assert report["ok"] is False
    assert report["issues"][0]["code"] == "orphan_temp_file"
    fixed = manager.doctor(fix=True)
    assert fixed["ok"] is True
    assert not orphan.exists()
    assert any("orphan temp file" in item for item in fixed["fixed"])


def test_doctor_reports_and_quarantines_corrupt_cooldown(tmp_path: Path) -> None:
    manager = _manager(tmp_path)
    manager.cooldown_path.parent.mkdir(parents=True, exist_ok=True)
    manager.cooldown_path.write_text("not json", encoding="utf-8")
    report = manager.doctor()
    assert report["ok"] is False
    assert report["cooldown_markers"] == 0
    assert any(issue["code"] == "corrupt_cooldown" for issue in report["issues"])
    fixed = manager.doctor(fix=True)
    assert fixed["ok"] is True
    assert any("quarantined corrupt cooldown" in item for item in fixed["fixed"])
    assert list(manager.cooldown_path.parent.glob("cooldown.json.corrupt.*"))


def test_doctor_reports_lock_held(tmp_path: Path) -> None:
    manager = _manager(tmp_path)
    manager.store_path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(manager.lock_path, os.O_CREAT | os.O_RDWR, 0o600)
    try:
        import fcntl

        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        report = manager.doctor()
        assert report["lock_held"] is True
        assert report["ok"] is True
    finally:
        os.close(fd)
    assert manager.doctor()["lock_held"] is False


def test_store_rejects_invalid_lease_shapes(tmp_path: Path) -> None:
    manager = _manager(tmp_path)
    manager.store_path.parent.mkdir(parents=True, exist_ok=True)
    manager.store_path.write_text(json.dumps({"leases": ["not-an-object"]}), encoding="utf-8")
    report = manager.doctor()
    assert report["ok"] is False
    assert report["issues"][0]["code"] == "corrupt_store"
    manager.store_path.write_text(json.dumps({"leases": [{"lease_id": "x"}]}), encoding="utf-8")
    assert manager.doctor()["ok"] is False
    manager.store_path.write_text(json.dumps({"unexpected": 1}), encoding="utf-8")
    assert manager.doctor()["ok"] is False
    manager.store_path.write_text("[]", encoding="utf-8")
    assert manager.doctor()["ok"] is True
    manager.store_path.write_text("", encoding="utf-8")
    assert manager.doctor()["ok"] is True


def test_threaded_flock_zero_double_allocation(tmp_path: Path) -> None:
    store = tmp_path / "state" / "leases.json"
    results: list[str] = []
    lock = threading.Lock()
    barrier = threading.Barrier(8)

    def worker() -> None:
        barrier.wait(timeout=10)
        result = LeaseManager(store).acquire(WORKLOAD, SINGLE_TOPOLOGY)
        with lock:
            results.append(result.lease_id if isinstance(result, Lease) else "denied")

    threads = [threading.Thread(target=worker) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=20)
    admitted = [item for item in results if item != "denied"]
    assert len(results) == 8
    assert len(admitted) == 1
    stored = json.loads(store.read_text(encoding="utf-8"))["leases"]
    assert len(stored) == 1
    assert stored[0]["lease_id"] == admitted[0]


WORKER_SCRIPT = """\
import json
import os
import sys
import time

from silicon_sched.lease import LeaseManager
from silicon_sched.models import Workload
from silicon_sched.probe import load_topology

store, topology_path, start_marker, result_path = sys.argv[1:5]
topology = load_topology(topology_path)
workload = Workload(
    id="race",
    vram_required_mib=4096,
    ttl_s=30,
    requires_dtypes=("fp16",),
)
while not os.path.exists(start_marker):
    time.sleep(0.005)
result = LeaseManager(store).acquire(workload, topology)
out = {
    "admitted": hasattr(result, "lease_id"),
    "lease_id": getattr(result, "lease_id", None),
}
with open(result_path + ".tmp", "w", encoding="utf-8") as handle:
    json.dump(out, handle)
os.replace(result_path + ".tmp", result_path)
if out["admitted"]:
    time.sleep(2.0)
"""


def test_multiprocess_flock_zero_double_allocation(tmp_path: Path) -> None:
    store = tmp_path / "state" / "leases.json"
    topology_path = tmp_path / "topology.json"
    topology_path.write_text(json.dumps(SINGLE_TOPOLOGY.to_dict()), encoding="utf-8")
    start_marker = tmp_path / "go"
    script = tmp_path / "worker.py"
    script.write_text(WORKER_SCRIPT, encoding="utf-8")
    env = os.environ.copy()
    env["PYTHONPATH"] = str(SRC_DIR) + os.pathsep + env.get("PYTHONPATH", "")
    result_paths = [tmp_path / f"result-{index}.json" for index in range(6)]
    procs = [
        subprocess.Popen(
            [
                sys.executable,
                str(script),
                str(store),
                str(topology_path),
                str(start_marker),
                str(result_path),
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
            env=env,
            cwd=str(REPO_ROOT),
        )
        for result_path in result_paths
    ]
    time.sleep(0.4)  # let workers import and reach the barrier
    start_marker.write_text("go", encoding="utf-8")

    deadline = time.time() + 20.0
    while time.time() < deadline and not all(path.exists() for path in result_paths):
        time.sleep(0.05)
    assert all(path.exists() for path in result_paths), "workers did not finish in time"
    results = [json.loads(path.read_text(encoding="utf-8")) for path in result_paths]
    for proc in procs:
        _out, err = proc.communicate(timeout=30)
        assert proc.returncode == 0, err

    admitted = [item for item in results if item["admitted"]]
    assert len(results) == 6
    assert len(admitted) == 1
    stored = json.loads(store.read_text(encoding="utf-8"))["leases"]
    assert len(stored) == 1
    assert stored[0]["lease_id"] == admitted[0]["lease_id"]
    assert not (store.parent / "cooldown.json").exists()
    assert EXAMPLES.is_dir()
