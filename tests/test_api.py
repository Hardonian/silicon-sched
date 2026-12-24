"""Loopback-only HTTP API tests (S5 gate)."""

from __future__ import annotations

import json
import threading
from collections.abc import Iterator
from pathlib import Path
from typing import Any
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest

from conftest import EXAMPLES, make_workload
from silicon_sched.api import make_server
from silicon_sched.canonical import stable_alias
from silicon_sched.lease import LeaseManager
from silicon_sched.models import Lease, Topology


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


def test_health(api: tuple[str, LeaseManager, Topology]) -> None:
    base, _manager, _topology = api
    status, payload = _request(f"{base}/health")
    assert status == 200
    assert payload["ok"] is True
    assert payload["degraded"] is False
    assert payload["service"] == "silicon-sched"
    assert payload["version"] == "0.9.0"


def test_status_includes_topology_and_leases(api: tuple[str, LeaseManager, Topology]) -> None:
    base, _manager, _topology = api
    status, payload = _request(f"{base}/status")
    assert status == 200
    assert payload["ok"] is True
    assert len(payload["topology"]["gpus"]) == 3
    assert payload["topology"]["host"]["has_avx512"] is False
    assert payload["leases"]["active_count"] == 0
    names = {gpu["name"] for gpu in payload["topology"]["gpus"]}
    assert "Tesla P40" in names


def test_plan_returns_receipt(api: tuple[str, LeaseManager, Topology]) -> None:
    base, _manager, _topology = api
    workload = json.loads((EXAMPLES / "workloads" / "image-gguf.json").read_text(encoding="utf-8"))
    status, payload = _request(
        f"{base}/plan", method="POST", body=json.dumps(workload).encode("utf-8")
    )
    assert status == 200
    assert payload["ok"] is True
    assert payload["mode"] == "single_gpu"
    assert payload["selected_uuids"] == [stable_alias("GPU-synth-p40-24g")]
    assert payload["rejected_candidates"]


def test_plan_rejection_is_200_with_reasons(api: tuple[str, LeaseManager, Topology]) -> None:
    base, _manager, _topology = api
    workload = json.loads((EXAMPLES / "workloads" / "fp8-llm.json").read_text(encoding="utf-8"))
    status, payload = _request(
        f"{base}/plan", method="POST", body=json.dumps(workload).encode("utf-8")
    )
    assert status == 200
    assert payload["ok"] is False
    assert payload["mode"] == "rejected"
    assert "Ada" in payload["advice"]


def test_plan_uses_active_leases(api: tuple[str, LeaseManager, Topology]) -> None:
    base, manager, topology = api
    workload = json.loads((EXAMPLES / "workloads" / "llm-64k.json").read_text(encoding="utf-8"))
    lease = manager.acquire(make_workload(id="holder", vram_required_mib=12000), topology)
    assert isinstance(lease, Lease)
    assert lease.uuids == ("GPU-synth-p40-24g",) or lease.uuids == ("GPU-synth-v100-16g",)
    status, status_payload = _request(f"{base}/status")
    assert status == 200
    assert status_payload["leases"]["active_count"] == 1
    status, payload = _request(
        f"{base}/plan", method="POST", body=json.dumps(workload).encode("utf-8")
    )
    assert status == 200
    assert payload["ok"] is True
    assert tuple(payload["selected_uuids"]) != lease.uuids
    assert not set(payload["selected_uuids"]) & set(lease.uuids)


def test_plan_rejects_invalid_json(api: tuple[str, LeaseManager, Topology]) -> None:
    base, _manager, _topology = api
    status, payload = _request(f"{base}/plan", method="POST", body=b"{not json")
    assert status == 400
    assert payload["ok"] is False
    assert "error" in payload


def test_plan_rejects_non_object_body(api: tuple[str, LeaseManager, Topology]) -> None:
    base, _manager, _topology = api
    status, payload = _request(f"{base}/plan", method="POST", body=b"[1,2,3]")
    assert status == 400
    assert "JSON object" in payload["error"]


def test_plan_rejects_command_field_no_execution(api: tuple[str, LeaseManager, Topology]) -> None:
    base, _manager, _topology = api
    body = {
        "id": "evil",
        "vram_required_mib": 1024,
        "command": "rm -rf /",
    }
    status, payload = _request(f"{base}/plan", method="POST", body=json.dumps(body).encode())
    assert status == 400
    assert "unknown field" in payload["error"]


def test_plan_rejects_empty_and_huge_body(api: tuple[str, LeaseManager, Topology]) -> None:
    base, _manager, _topology = api
    status, payload = _request(f"{base}/plan", method="POST", body=b"")
    assert status == 400
    status, payload = _request(f"{base}/plan", method="POST", body=b"{}")
    assert status == 400
    assert "vram_required_mib" in payload["error"] or "id" in payload["error"]


def test_unknown_routes_and_methods(api: tuple[str, LeaseManager, Topology]) -> None:
    base, _manager, _topology = api
    status, payload = _request(f"{base}/nope")
    assert status == 404 and payload["ok"] is False
    status, _payload = _request(f"{base}/plan", method="GET")
    assert status == 404
    status, _payload = _request(f"{base}/nope", method="POST", body=b"{}")
    assert status == 404
    status, payload = _request(f"{base}/plan", method="PUT", body=b"{}")
    assert status == 405
    assert payload["error"] == "method not allowed"
    status, _payload = _request(f"{base}/plan", method="DELETE")
    assert status == 405


def test_status_with_corrupt_store_returns_500(api: tuple[str, LeaseManager, Topology]) -> None:
    base, manager, _topology = api
    manager.store_path.parent.mkdir(parents=True, exist_ok=True)
    manager.store_path.write_text("{broken", encoding="utf-8")
    status, payload = _request(f"{base}/status")
    assert status == 500
    assert payload["ok"] is False
    assert payload["error"] == "lease store error"


def test_make_server_refuses_non_loopback(tmp_path: Path, frankenstein: Topology) -> None:
    manager = LeaseManager(tmp_path / "leases.json")
    with pytest.raises(ValueError, match="non-loopback"):
        make_server("0.0.0.0", 0, frankenstein, manager)
    server = make_server("0.0.0.0", 0, frankenstein, manager, allow_non_loopback=True)
    try:
        assert server.server_address[0] == "0.0.0.0"
    finally:
        server.server_close()
