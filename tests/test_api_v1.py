"""Loopback-only v0.3 HTTP endpoint tests (/healthz, /v1/*)."""

from __future__ import annotations

import json
import threading
from collections.abc import Iterator
from pathlib import Path
from typing import Any
from urllib.error import HTTPError
from urllib.parse import quote
from urllib.request import Request, urlopen

import pytest

from conftest import EXAMPLES
from silicon_sched.api import make_server
from silicon_sched.canonical import stable_alias
from silicon_sched.cli import build_parser
from silicon_sched.lease import LeaseManager
from silicon_sched.models import Lease, Topology
from silicon_sched.profiles import get_preset


@pytest.fixture
def api(tmp_path: Path, frankenstein: Topology) -> Iterator[tuple[str, LeaseManager, Topology]]:
    manager = LeaseManager(tmp_path / "state" / "leases.json")
    server = make_server("127.0.0.1", 0, frankenstein, manager)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    address = server.server_address
    host = str(address[0])
    port = int(address[1])
    try:
        yield f"http://{host}:{port}", manager, frankenstein
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def _request(
    url: str, *, method: str = "GET", body: bytes | None = None
) -> tuple[int, dict[str, Any]]:
    request = Request(url, data=body, method=method)
    if body is not None:
        request.add_header("Content-Type", "application/json")
    try:
        with urlopen(request, timeout=10) as response:
            status = int(response.status)
            payload = json.loads(response.read().decode("utf-8"))
    except HTTPError as exc:
        status = int(exc.code)
        payload = json.loads(exc.read().decode("utf-8"))
    return status, payload


def _snapshot(path: Path) -> tuple[bytes | None, int | None, int | None]:
    if not path.exists():
        return None, None, None
    stat = path.stat()
    return path.read_bytes(), stat.st_mtime_ns, stat.st_ino


def test_healthz_and_default_serve_parser() -> None:
    args = build_parser().parse_args(["serve"])
    assert args.host == "127.0.0.1"
    assert args.port == 11490
    assert args.allow_non_loopback is False


def test_healthz(api: tuple[str, LeaseManager, Topology]) -> None:
    base, _manager, _topology = api
    status, payload = _request(f"{base}/healthz")
    assert status == 200
    assert payload["ok"] is True
    assert payload["degraded"] is False
    assert payload["probe_error"] is None
    assert payload["service"] == "silicon-sched"
    assert payload["version"] == "0.7.0"


def test_v1_topology_schema(api: tuple[str, LeaseManager, Topology]) -> None:
    base, manager, _topology = api
    before = _snapshot(manager.store_path)
    status, payload = _request(f"{base}/v1/topology")
    assert status == 200
    assert payload["ok"] is True
    assert payload["version"] == "0.7.0"
    topology = payload["topology"]
    assert len(topology["gpus"]) == 3
    first = topology["gpus"][0]
    for key in (
        "uuid",
        "pci_bus_id",
        "name",
        "vendor",
        "compute_cap",
        "vram_total_mib",
        "vram_free_mib",
        "reserve_mib",
        "temp_c",
        "temp_limit_c",
        "bandwidth_gbs",
        "mem_type",
    ):
        assert key in first
    assert topology["host"]["has_avx512"] is False
    assert len(topology["p2p_matrix"]) == 3
    assert _snapshot(manager.store_path) == before


def test_v1_leases_read_only_with_active_lease(api: tuple[str, LeaseManager, Topology]) -> None:
    base, manager, topology = api
    status, payload = _request(f"{base}/v1/leases")
    assert status == 200
    assert payload["ok"] is True
    assert payload["active_count"] == 0
    assert payload["leases"] == []

    lease = manager.acquire(get_preset("image-gguf-safe"), topology)
    assert isinstance(lease, Lease)
    before_store = _snapshot(manager.store_path)
    before_cooldown = _snapshot(manager.cooldown_path)
    status, payload = _request(f"{base}/v1/leases")
    assert status == 200
    assert payload["active_count"] == 1
    assert payload["leases"][0]["lease_id"] == lease.lease_id
    assert payload["leases"][0]["state"] == "active"
    assert _snapshot(manager.store_path) == before_store
    assert _snapshot(manager.cooldown_path) == before_cooldown


def test_v1_plan_get_preset(api: tuple[str, LeaseManager, Topology]) -> None:
    base, _manager, _topology = api
    status, payload = _request(f"{base}/v1/plan?preset=image-gguf-safe")
    assert status == 200
    assert payload["ok"] is True
    assert payload["exit_code"] == 0
    assert payload["mode"] == "single_gpu"
    assert payload["selected_uuids"] == [stable_alias("GPU-synth-p40-24g")]


def test_v1_plan_get_inline_workload_rejected(api: tuple[str, LeaseManager, Topology]) -> None:
    base, manager, _topology = api
    fp8 = json.loads((EXAMPLES / "workloads" / "fp8-llm.json").read_text(encoding="utf-8"))
    before_store = _snapshot(manager.store_path)
    before_cooldown = _snapshot(manager.cooldown_path)
    status, payload = _request(f"{base}/v1/plan?workload={quote(json.dumps(fp8))}")
    assert status == 200
    assert payload["ok"] is False
    assert payload["exit_code"] == 2
    assert payload["mode"] == "rejected"
    assert payload["rejected_candidates"]
    assert any(
        "fp8" in reason for entry in payload["rejected_candidates"] for reason in entry["reasons"]
    )
    # Dry-run: nothing mutated, no cooldown file created.
    assert _snapshot(manager.store_path) == before_store
    assert _snapshot(manager.cooldown_path) == before_cooldown


def test_v1_plan_post_ok_and_rejection(api: tuple[str, LeaseManager, Topology]) -> None:
    base, manager, _topology = api
    image = json.loads((EXAMPLES / "workloads" / "image-gguf.json").read_text(encoding="utf-8"))
    before_store = _snapshot(manager.store_path)
    before_cooldown = _snapshot(manager.cooldown_path)
    status, payload = _request(
        f"{base}/v1/plan", method="POST", body=json.dumps(image).encode("utf-8")
    )
    assert status == 200
    assert payload["ok"] is True
    assert payload["exit_code"] == 0
    assert payload["selected_uuids"] == [stable_alias("GPU-synth-p40-24g")]

    fp8 = json.loads((EXAMPLES / "workloads" / "fp8-llm.json").read_text(encoding="utf-8"))
    status, payload = _request(
        f"{base}/v1/plan", method="POST", body=json.dumps(fp8).encode("utf-8")
    )
    assert status == 200
    assert payload["ok"] is False
    assert payload["exit_code"] == 2
    assert _snapshot(manager.store_path) == before_store
    assert _snapshot(manager.cooldown_path) == before_cooldown
    assert not manager.cooldown_path.exists()


def test_v1_plan_cooldown_preserved_when_file_exists(
    api: tuple[str, LeaseManager, Topology],
) -> None:
    base, manager, topology = api
    lease = manager.acquire(get_preset("image-gguf-safe"), topology)
    assert isinstance(lease, Lease)
    assert manager.release(lease.lease_id, reason="test", healthy=True)
    before = _snapshot(manager.cooldown_path)
    assert before[0] is not None
    fp8 = json.loads((EXAMPLES / "workloads" / "fp8-llm.json").read_text(encoding="utf-8"))
    status, payload = _request(
        f"{base}/v1/plan", method="POST", body=json.dumps(fp8).encode("utf-8")
    )
    assert status == 200
    assert payload["exit_code"] == 2
    assert _snapshot(manager.cooldown_path) == before
    assert (
        json.loads(manager.cooldown_path.read_text(encoding="utf-8"))["markers"][0]["lease_id"]
        == lease.lease_id
    )


def test_v1_plan_get_errors_400(api: tuple[str, LeaseManager, Topology]) -> None:
    base, _manager, _topology = api
    for query in (
        "",
        "?preset=agent-64k&workload={}",
        "?preset=no-such-preset",
        "?workload=not-json",
        "?workload=%5B1%2C2%5D",
        "?preset=agent-64k&preset=image-gguf-safe",
        "?preset=agent-64k&unknown=1",
    ):
        status, payload = _request(f"{base}/v1/plan{query}")
        assert status == 400, query
        assert payload["ok"] is False
        assert payload["exit_code"] == 4
        assert "error" in payload


def test_v1_plan_post_errors_400(api: tuple[str, LeaseManager, Topology]) -> None:
    base, _manager, _topology = api
    status, payload = _request(f"{base}/v1/plan", method="POST", body=b"{not json")
    assert status == 400
    assert payload == {
        "ok": False,
        "exit_code": 4,
        "error": payload["error"],
    }
    status, payload = _request(f"{base}/v1/plan", method="POST", body=b"[1, 2]")
    assert status == 400
    assert payload["exit_code"] == 4
    evil = {"id": "evil", "vram_required_mib": 1024, "command": "rm -rf /"}
    status, payload = _request(
        f"{base}/v1/plan", method="POST", body=json.dumps(evil).encode("utf-8")
    )
    assert status == 400
    assert payload["exit_code"] == 4
    assert "unknown field" in payload["error"]
    status, payload = _request(f"{base}/v1/plan", method="POST", body=b"")
    assert status == 400
    assert payload["exit_code"] == 4


def test_v1_unknown_route_and_method(api: tuple[str, LeaseManager, Topology]) -> None:
    base, _manager, _topology = api
    status, payload = _request(f"{base}/v1/nope")
    assert status == 404
    assert payload["exit_code"] == 4
    status, payload = _request(f"{base}/v1/plan", method="PUT", body=b"{}")
    assert status == 405
    assert payload["error"] == "method not allowed"
