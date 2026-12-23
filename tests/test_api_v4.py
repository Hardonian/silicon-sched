"""HTTP v0.4 policy and receipt-verification endpoint tests (S22 gate)."""

from __future__ import annotations

import json
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest

from conftest import EXAMPLES
from silicon_sched.api import make_server
from silicon_sched.canonical import canonical_json, stable_alias
from silicon_sched.demo import synthetic_topology
from silicon_sched.lease import LeaseManager
from silicon_sched.models import Topology
from silicon_sched.policy import Policy
from silicon_sched.profiles import get_preset
from silicon_sched.receipts import (
    NO_POLICY_HASH,
    RECEIPT_KEY_ENV,
    build_receipt,
    compute_receipt_hash,
    sign_receipt,
)
from silicon_sched.scheduler import plan_placement

TEST_KEY = "synthetic-api-key-0009"


@contextmanager
def _server(
    tmp_path: Path,
    topology: Topology,
    policy: Policy | None = None,
) -> Iterator[tuple[str, LeaseManager]]:
    manager = LeaseManager(tmp_path / "state" / "leases.json")
    server = make_server("127.0.0.1", 0, topology, manager, policy=policy)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    host = str(server.server_address[0])
    port = int(server.server_address[1])
    try:
        yield f"http://{host}:{port}", manager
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


def _receipt_fixtures() -> tuple[dict[str, Any], dict[str, Any]]:
    topology = synthetic_topology()
    workload = get_preset("image-gguf-safe")
    placement = plan_placement(topology, workload)
    first = build_receipt(
        topology=topology,
        workload=workload,
        receipt=placement,
        engine="llama",
        emitted_argv=("llama-server", "-m", "models/image-gguf.gguf"),
        timestamp_utc="2026-01-01T00:00:01Z",
        receipt_id="rcpt-api-1",
    )
    second = build_receipt(
        topology=topology,
        workload=workload,
        receipt=placement,
        engine="llama",
        emitted_argv=("llama-server", "-m", "models/image-gguf.gguf"),
        timestamp_utc="2026-01-01T00:00:02Z",
        receipt_id="rcpt-api-2",
    )
    return first, second


def test_v1_policy_endpoint_with_and_without_policy(tmp_path: Path, frankenstein: Topology) -> None:
    with _server(tmp_path, frankenstein) as (base, manager):
        status, payload = _request(f"{base}/v1/policy")
        assert status == 200
        assert payload == {"ok": True, "policy_hash": NO_POLICY_HASH, "policy": None}
        assert _snapshot(manager.store_path) == (None, None, None)

    policy = Policy(privacy_tier="local_only", max_temp_c=80.0, denied_precisions=("fp8",))
    with _server(tmp_path, frankenstein, policy=policy) as (base, manager):
        before_store = _snapshot(manager.store_path)
        before_cooldown = _snapshot(manager.cooldown_path)
        status, payload = _request(f"{base}/v1/policy")
        assert status == 200
        assert payload["ok"] is True
        assert payload["policy_hash"] == policy.policy_hash()
        assert payload["policy"] == policy.to_document()
        assert _snapshot(manager.store_path) == before_store
        assert _snapshot(manager.cooldown_path) == before_cooldown


def test_v1_plan_applies_policy_and_preserves_store(tmp_path: Path, frankenstein: Topology) -> None:
    image = json.loads((EXAMPLES / "workloads" / "image-gguf.json").read_text(encoding="utf-8"))
    deny = Policy(privacy_tier="standard", max_temp_c=10.0)
    with _server(tmp_path, frankenstein, policy=deny) as (base, manager):
        before_store = _snapshot(manager.store_path)
        before_cooldown = _snapshot(manager.cooldown_path)
        status, payload = _request(
            f"{base}/v1/plan", method="POST", body=json.dumps(image).encode("utf-8")
        )
        assert status == 200
        assert payload["ok"] is False
        assert payload["placement_ok"] is True
        assert payload["exit_code"] == 2
        assert payload["policy_decision"]["allowed"] is False
        assert payload["policy_hash"] == deny.policy_hash()
        assert any(v["rule"] == "max_temp_c" for v in payload["policy_decision"]["violations"])
        assert _snapshot(manager.store_path) == before_store
        assert _snapshot(manager.cooldown_path) == before_cooldown

        status, payload = _request(f"{base}/v1/plan?preset=image-gguf-safe")
        assert status == 200
        assert payload["ok"] is False and payload["exit_code"] == 2

    allow = Policy(privacy_tier="local_only", max_temp_c=80.0)
    with _server(tmp_path, frankenstein, policy=allow) as (base, manager):
        status, payload = _request(f"{base}/v1/plan?preset=image-gguf-safe")
        assert status == 200
        assert payload["ok"] is True
        assert payload["exit_code"] == 0
        assert payload["policy_decision"]["allowed"] is True
        assert payload["selected_uuids"] == [stable_alias("GPU-synth-p40-24g")]
        assert _snapshot(manager.cooldown_path) == (None, None, None)

    # Non-loopback bind is still refused even with a policy configured.
    manager = LeaseManager(tmp_path / "leases.json")
    with pytest.raises(ValueError, match="non-loopback"):
        make_server("0.0.0.0", 0, frankenstein, manager, policy=allow)


def test_v1_verify_receipt_valid_tampered_and_unsigned(
    tmp_path: Path,
    frankenstein: Topology,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    first, second = _receipt_fixtures()
    signed_first = sign_receipt(first, TEST_KEY)
    signed_second = sign_receipt(second, TEST_KEY)
    with _server(tmp_path, frankenstein) as (base, manager):
        before_store = _snapshot(manager.store_path)
        before_cooldown = _snapshot(manager.cooldown_path)

        monkeypatch.setenv(RECEIPT_KEY_ENV, TEST_KEY)
        # Without a configured bearer token the HTTP endpoint verifies the hash
        # chain structurally only; signatures are not checked against the host key.
        status, payload = _request(
            f"{base}/v1/verify-receipt",
            method="POST",
            body=json.dumps(signed_first).encode("utf-8"),
        )
        assert status == 200
        assert payload["ok"] is True and payload["valid"] is True
        assert payload["authenticated"] is False
        assert payload["exit_code"] == 0
        assert payload["receipts_checked"] == 1
        assert payload["signatures_verified"] == 0
        assert payload["errors"] == []

        tampered = {**signed_first, "exit_code": 42}
        status, payload = _request(
            f"{base}/v1/verify-receipt",
            method="POST",
            body=json.dumps(tampered).encode("utf-8"),
        )
        assert status == 200
        assert payload["ok"] is False and payload["valid"] is False
        assert payload["exit_code"] == 2
        assert any("receipt_hash mismatch" in error for error in payload["errors"])

        # Signed chain via {"receipts": [...]} body.
        chained_second = {
            **signed_second,
            "seq": 2,
            "prev_receipt_hash": signed_first["receipt_hash"],
        }
        chained_second["receipt_hash"] = compute_receipt_hash(chained_second)
        chained_second = sign_receipt(chained_second, TEST_KEY)
        status, payload = _request(
            f"{base}/v1/verify-receipt",
            method="POST",
            body=json.dumps({"receipts": [signed_first, chained_second]}).encode("utf-8"),
        )
        assert status == 200
        assert payload["valid"] is True
        assert payload["receipts_checked"] == 2
        assert payload["signatures_verified"] == 0
        assert payload["authenticated"] is False

        # Broken chain: second prev points at zeros.
        broken = {**signed_second, "seq": 2, "prev_receipt_hash": "0" * 64}
        broken["receipt_hash"] = compute_receipt_hash(broken)
        broken = sign_receipt(broken, TEST_KEY)
        status, payload = _request(
            f"{base}/v1/verify-receipt",
            method="POST",
            body=json.dumps([signed_first, broken]).encode("utf-8"),
        )
        assert status == 200
        assert payload["valid"] is False
        assert any("broken hash chain" in error for error in payload["errors"])

        # Unsigned receipt with no key available is still valid.
        monkeypatch.delenv(RECEIPT_KEY_ENV, raising=False)
        status, payload = _request(
            f"{base}/v1/verify-receipt", method="POST", body=canonical_json(first).encode("utf-8")
        )
        assert status == 200
        assert payload["valid"] is True and payload["signatures_verified"] == 0
        assert payload["authenticated"] is False

        # A signed receipt is also verified structurally only (no key oracle).
        status, payload = _request(
            f"{base}/v1/verify-receipt",
            method="POST",
            body=json.dumps(signed_first).encode("utf-8"),
        )
        assert status == 200
        assert payload["valid"] is True
        assert payload["signatures_verified"] == 0
        assert payload["authenticated"] is False

        assert _snapshot(manager.store_path) == before_store
        assert _snapshot(manager.cooldown_path) == before_cooldown


def test_v1_verify_receipt_malformed_inputs_400(tmp_path: Path, frankenstein: Topology) -> None:
    with _server(tmp_path, frankenstein) as (base, _manager):
        for body in (b"{not json", b"[]", b"42", b'"text"', b'{"receipts": []}'):
            status, payload = _request(f"{base}/v1/verify-receipt", method="POST", body=body)
            assert status == 400, body
            assert payload["ok"] is False
            assert payload["exit_code"] == 4
            assert "error" in payload
        # A JSON object is accepted as a receipt candidate; missing fields are an invalid receipt.
        status, payload = _request(f"{base}/v1/verify-receipt", method="POST", body=b"{}")
        assert status == 200
        assert payload["valid"] is False and payload["exit_code"] == 2
        assert any("missing required field" in error for error in payload["errors"])
        status, payload = _request(f"{base}/v1/verify-receipt", method="GET")
        assert status == 404
        assert payload["exit_code"] == 4
        status, payload = _request(f"{base}/v1/verify-receipt", method="PUT", body=b"{}")
        assert status == 405
