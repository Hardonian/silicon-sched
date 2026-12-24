"""v0.9 tests: Ed25519 receipts, anchors, metrics, stdio MCP, units/workflow."""

from __future__ import annotations

import http.client
import io
import json
import os
import stat
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, ClassVar

import pytest

import silicon_sched.cli as cli
from conftest import REPO_ROOT, make_gpu, make_topology, make_workload
from silicon_sched import ed25519
from silicon_sched.anchors import (
    AnchorError,
    create_anchor,
    default_anchors_path,
    list_anchors,
    verify_anchors,
)
from silicon_sched.api import make_server
from silicon_sched.lease import LeaseManager
from silicon_sched.mcp import (
    McpServer,
    McpServerConfig,
    serve_stdio,
)
from silicon_sched.metrics import (
    MetricsError,
    build_otlp_metrics,
    collect_metrics,
    export_otlp,
    render_prometheus,
)
from silicon_sched.ports import PortManager
from silicon_sched.queue import QueueManager
from silicon_sched.receipts import (
    ED25519_KEY_ENV,
    ReceiptError,
    ReceiptLog,
    build_receipt,
    ed25519_key_id,
    sign_receipt,
    verify_receipt_file,
    verify_receipts,
    write_receipt_file,
)
from silicon_sched.runner import build_child_env
from silicon_sched.scheduler import plan_placement

TOPOLOGY = make_topology(
    [make_gpu("GPU-e-a", vram_total_mib=24576, vram_free_mib=23000, reserve_mib=512)]
)
WORKLOAD = make_workload(id="prov-job", vram_required_mib=1024)


def _receipt(seed: bytes | None = None, *, receipt_id: str = "rcpt-prov-0001") -> dict[str, Any]:
    placement = plan_placement(TOPOLOGY, WORKLOAD)
    document = build_receipt(
        topology=TOPOLOGY,
        workload=WORKLOAD,
        receipt=placement,
        engine="llama",
        timestamp_utc="2026-01-01T00:00:00Z",
        receipt_id=receipt_id,
    )
    if seed is not None:
        document = sign_receipt(document, ed25519_seed=seed)
    return document


# --------------------------------------------------------------- Ed25519 core


def test_ed25519_rfc8032_vectors() -> None:
    vectors = [
        (
            "9d61b19deffd5a60ba844af492ec2cc44449c5697b326919703bac031cae7f60",
            "d75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a",
            "",
            "e5564300c360ac729086e2cc806e828a84877f1eb8e5d974d873e065224901555fb8821590a33bacc61e39701cf9b46bd25bf5f0595bbe24655141438e7a100b",
        ),
        (
            "4ccd089b28ff96da9db6c346ec114e0f5b8a319f35aba624da8cf6ed4fb8a6fb",
            "3d4017c3e843895a92b70aa74d1b7ebc9c982ccf2ec4968cc0cd55f12af4660c",
            "72",
            "92a009a9f0d4cab8720e820b5f642540a2b27b5416503f8fb3762223ebdb69da085ac1e43e15996e458f3613d0f11d8c387b2eaeb4302aeeb00d291612bb0c00",
        ),
    ]
    for seed_hex, pub_hex, msg_hex, sig_hex in vectors:
        seed = bytes.fromhex(seed_hex)
        message = bytes.fromhex(msg_hex)
        assert ed25519.public_key_hex(seed) == pub_hex
        signature = ed25519.sign(seed, message)
        assert signature.hex() == sig_hex
        assert ed25519.verify(bytes.fromhex(pub_hex), message, signature) is True
        assert ed25519.verify(bytes.fromhex(pub_hex), message + b"x", signature) is False
        bad_signature = bytearray(signature)
        bad_signature[0] ^= 0x01
        assert ed25519.verify(bytes.fromhex(pub_hex), message, bytes(bad_signature)) is False
        assert ed25519.verify(bytes(32), message, signature) is False
        assert ed25519.verify(bytes.fromhex(pub_hex), message, signature[:63]) is False


def test_ed25519_seed_helpers_and_permissions(tmp_path: Path) -> None:
    seed = ed25519.generate_seed()
    assert len(seed) == 32
    assert ed25519.seed_from_hex(ed25519.seed_to_hex(seed)) == seed
    with pytest.raises(ed25519.Ed25519Error):
        ed25519.seed_from_hex("abc")
    with pytest.raises(ed25519.Ed25519Error):
        ed25519.seed_from_hex("zz" * 32)
    with pytest.raises(ed25519.Ed25519Error):
        ed25519.public_key_bytes(b"short")
    key_path = tmp_path / "key.seed"
    ed25519.write_seed_file(key_path, seed)
    assert stat.S_IMODE(key_path.stat().st_mode) == 0o600
    assert ed25519.load_seed_file(key_path) == seed
    with pytest.raises(ed25519.Ed25519Error, match="refusing to overwrite"):
        ed25519.write_seed_file(key_path, seed)
    key_path.chmod(0o644)
    with pytest.raises(ed25519.Ed25519Error, match="chmod 600"):
        ed25519.load_seed_file(key_path)


# ----------------------------------------------------- Ed25519 receipts + log


def test_ed25519_signed_receipt_verification_and_tamper() -> None:
    seed = bytes.fromhex("11" * 32)
    public_hex = ed25519.public_key_hex(seed)
    signed = _receipt(seed)
    signature = signed["signature"]
    assert signature["alg"] == "ed25519"
    assert signature["public_key"] == public_hex
    assert signature["key_id"] == ed25519_key_id(public_hex)
    assert signed["key_id"] == ed25519_key_id(public_hex)
    assert seed.hex() not in json.dumps(signed)

    ok = verify_receipts([signed], public_key=public_hex, require_first_prev_none=False)
    assert ok.ok is True and ok.authenticated is True and ok.signatures_verified == 1

    no_key = verify_receipts([signed], require_first_prev_none=False)
    assert no_key.ok is False
    assert any("no pinned public key" in error for error in no_key.errors)
    assert no_key.authenticated is False

    wrong_key = verify_receipts([signed], public_key="22" * 32, require_first_prev_none=False)
    assert wrong_key.ok is False
    assert any("public key mismatch" in error for error in wrong_key.errors)

    malformed_key = verify_receipts([signed], public_key="nothex", require_first_prev_none=False)
    assert malformed_key.ok is False
    assert any("pinned public key is malformed" in error for error in malformed_key.errors)

    tampered = dict(signed)
    tampered["exit_code"] = 9
    result = verify_receipts([tampered], public_key=public_hex, require_first_prev_none=False)
    assert result.ok is False
    assert any("receipt_hash mismatch" in error for error in result.errors)
    assert any("Ed25519 signature mismatch" in error for error in result.errors)

    with pytest.raises(ReceiptError):
        sign_receipt(_receipt(), ed25519_seed="not-hex")


def test_receipt_log_ed25519_signing_and_env_stripping(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seed = bytes.fromhex("33" * 32)
    public_hex = ed25519.public_key_hex(seed)
    key_file = tmp_path / "receipt.seed"
    ed25519.write_seed_file(key_file, seed)
    monkeypatch.setenv(ED25519_KEY_ENV, str(key_file))
    log = ReceiptLog(tmp_path / "receipts.jsonl")
    first = log.append(_receipt(receipt_id="rcpt-log-1"))
    second = log.append(_receipt(receipt_id="rcpt-log-2"))
    assert first["seq"] == 1 and second["seq"] == 2
    assert first["signature"]["alg"] == "ed25519"
    assert second["prev_receipt_hash"] == first["receipt_hash"]
    verified = verify_receipt_file(log.path, public_key=public_hex, require_signature=True)
    assert verified.ok is True and verified.authenticated is True
    assert verified.signatures_verified == 2

    monkeypatch.setenv("SILICON_SCHED_RECEIPT_PUBLIC_KEY", public_hex)
    env_result = verify_receipt_file(log.path, require_signature=True)
    assert env_result.ok is True and env_result.authenticated is True

    child_env = build_child_env(
        {},
        env_source={
            "PATH": "/usr/bin",
            "SILICON_SCHED_RECEIPT_KEY": "secret",
            "SILICON_SCHED_RECEIPT_ED25519_KEY_FILE": str(key_file),
            "SILICON_SCHED_RECEIPT_PUBLIC_KEY": public_hex,
        },
        env_pass=(ED25519_KEY_ENV,),
    )
    assert "SILICON_SCHED_RECEIPT_KEY" not in child_env
    assert ED25519_KEY_ENV not in child_env
    assert "SILICON_SCHED_RECEIPT_PUBLIC_KEY" not in child_env
    assert child_env["PATH"] == "/usr/bin"

    loose = tmp_path / "loose.seed"
    loose.write_text(seed.hex(), encoding="utf-8")
    loose.chmod(0o644)
    monkeypatch.setenv(ED25519_KEY_ENV, str(loose))
    with pytest.raises(ReceiptError, match="chmod 600"):
        ReceiptLog(tmp_path / "other.jsonl").append(_receipt())


def test_cli_keygen_and_verify_receipt_public_key(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    key_path = tmp_path / "signing.seed"
    code = cli.main(["keygen", "--out", str(key_path), "--json"])
    payload = json.loads(capsys.readouterr().out)
    assert code == 0
    assert payload["algorithm"] == "ed25519"
    assert len(payload["public_key"]) == 64
    assert key_path.exists() and stat.S_IMODE(key_path.stat().st_mode) == 0o600
    seed_text = key_path.read_text(encoding="utf-8").strip()
    assert seed_text not in json.dumps(payload)
    code = cli.main(["keygen", "--out", str(key_path)])
    captured = capsys.readouterr()
    assert code == 4
    assert "refusing to overwrite" in captured.err

    seed = bytes.fromhex(seed_text)
    signed = _receipt(seed)
    receipt_path = tmp_path / "receipt.json"
    write_receipt_file(receipt_path, signed)
    code = cli.main(
        [
            "verify-receipt",
            str(receipt_path),
            "--public-key",
            ed25519.public_key_hex(seed),
            "--json",
        ]
    )
    payload = json.loads(capsys.readouterr().out)
    assert code == 0 and payload["ok"] is True and payload["authenticated"] is True
    code = cli.main(["verify-receipt", str(receipt_path), "--json"])
    payload = json.loads(capsys.readouterr().out)
    assert code == 2 and payload["ok"] is False
    code = cli.main(["verify-receipt", str(tmp_path / "missing.json")])
    assert code == 4


# ---------------------------------------------------------------- anchors


def _make_log(tmp_path: Path, count: int, *, name: str = "receipts.jsonl") -> Path:
    log = ReceiptLog(tmp_path / name)
    for index in range(count):
        log.append(_receipt(receipt_id=f"rcpt-anchor-{index + 1}"))
    return log.path


def test_anchor_create_verify_truncation_and_cli(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    seed = bytes.fromhex("44" * 32)
    public_hex = ed25519.public_key_hex(seed)
    key_file = tmp_path / "anchor.seed"
    ed25519.write_seed_file(key_file, seed)
    log_path = _make_log(tmp_path, 3)
    anchors_path = default_anchors_path(log_path)

    code = cli.main(
        [
            "anchor",
            "create",
            "--log",
            str(log_path),
            "--key-file",
            str(key_file),
            "--json",
        ]
    )
    created = json.loads(capsys.readouterr().out)
    assert code == 0
    assert created["anchor"]["seq"] == 1
    assert created["anchor"]["receipt_count"] == 3
    assert created["anchor"]["signature"]["public_key"] == public_hex
    assert stat.S_IMODE(anchors_path.stat().st_mode) == 0o600
    assert seed.hex() not in json.dumps(created)

    code = cli.main(
        [
            "anchor",
            "verify",
            "--log",
            str(log_path),
            "--public-key",
            public_hex,
            "--require-signature",
            "--json",
        ]
    )
    result = json.loads(capsys.readouterr().out)
    assert code == 0 and result["ok"] is True and result["authenticated"] is True
    assert result["anchored_count"] == 3 and result["unanchored_receipts"] == 0

    # New receipt after the anchor: verification still succeeds, unanchored=1.
    ReceiptLog(log_path).append(_receipt(receipt_id="rcpt-anchor-4"))
    result = verify_anchors(log_path, public_key=public_hex)
    assert result["ok"] is True
    assert result["anchored_count"] == 3 and result["unanchored_receipts"] == 1
    code = cli.main(["anchor", "create", "--log", str(log_path), "--key-file", str(key_file)])
    captured = capsys.readouterr()
    assert code == 0
    assert "anchor seq: 2" in captured.out
    assert len(list_anchors(anchors_path)) == 2
    code = cli.main(["anchor", "list", "--anchors", str(anchors_path), "--json"])
    listed = json.loads(capsys.readouterr().out)
    assert code == 0 and listed["count"] == 2

    # Tail truncation: rewrite the log to only 2 receipts.
    lines = log_path.read_text(encoding="utf-8").splitlines()
    log_path.write_text("\n".join(lines[:2]) + "\n", encoding="utf-8")
    result = verify_anchors(log_path, public_key=public_hex)
    assert result["ok"] is False
    assert any("log truncated" in error for error in result["errors"])
    with pytest.raises(AnchorError, match="refusing to anchor"):
        create_anchor(log_path, anchors_path)
    code = cli.main(["anchor", "verify", "--log", str(log_path), "--public-key", public_hex])
    captured = capsys.readouterr()
    assert code == 2
    assert "INVALID" in captured.out


def test_anchor_unsigned_wrong_key_and_errors(tmp_path: Path) -> None:
    seed = bytes.fromhex("55" * 32)
    log_path = _make_log(tmp_path, 2)
    anchor = create_anchor(log_path, tmp_path / "anchors.jsonl")
    assert "signature" not in anchor
    unsigned = verify_anchors(log_path, tmp_path / "anchors.jsonl")
    assert unsigned["ok"] is True and unsigned["authenticated"] is False
    strict = verify_anchors(log_path, tmp_path / "anchors.jsonl", require_signature=True)
    assert strict["ok"] is False
    assert any("unsigned anchor" in error for error in strict["errors"])

    signed_path = tmp_path / "signed.jsonl"
    create_anchor(log_path, signed_path, seed=seed)
    wrong = verify_anchors(log_path, signed_path, public_key="66" * 32)
    assert wrong["ok"] is False
    assert any("public key mismatch" in error for error in wrong["errors"])
    no_key = verify_anchors(log_path, signed_path)
    assert no_key["ok"] is False
    assert any("no pinned public key" in error for error in no_key["errors"])
    bad_key = verify_anchors(log_path, signed_path, public_key="zz")
    assert bad_key["ok"] is False
    assert any("pinned public key is malformed" in error for error in bad_key["errors"])

    empty = tmp_path / "empty.jsonl"
    empty.write_text("", encoding="utf-8")
    with pytest.raises(AnchorError, match="empty receipt log"):
        create_anchor(empty)
    missing = verify_anchors(log_path, tmp_path / "absent.jsonl")
    assert missing["ok"] is False
    assert "no anchors found" in missing["errors"]

    tampered_log = tmp_path / "tampered.jsonl"
    lines = log_path.read_text(encoding="utf-8").splitlines()
    doc = json.loads(lines[0])
    doc["exit_code"] = 7
    lines[0] = json.dumps(doc)
    tampered_log.write_text("\n".join(lines) + "\n", encoding="utf-8")
    with pytest.raises(AnchorError, match="broken receipt log"):
        create_anchor(tampered_log)


# ---------------------------------------------------------------- metrics


class _MetricsHandler(BaseHTTPRequestHandler):
    status_code = 200

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", "0"))
        body = self.rfile.read(length)
        type(self).last_body = json.loads(body.decode("utf-8"))
        type(self).last_path = self.path
        type(self).last_content_type = self.headers.get("Content-Type")
        self.send_response(type(self).status_code)
        self.send_header("Content-Length", "0")
        self.end_headers()

    last_body: ClassVar[dict[str, Any]] = {}
    last_path: ClassVar[str] = ""
    last_content_type: ClassVar[str | None] = None

    def log_message(self, format: str, *args: object) -> None:
        return


def _metrics_state(tmp_path: Path) -> tuple[Path, Path, Path]:
    store = tmp_path / "state" / "leases.json"
    manager = LeaseManager(store)
    lease = manager.acquire(WORKLOAD, TOPOLOGY, command="smoke", pid=os.getpid())
    assert lease is not None
    queue_path = store.with_name("queue.db")
    QueueManager(queue_path).submit(make_workload(id="q-metric", vram_required_mib=512))
    PortManager(store.with_name("ports.json"), range_start=19600, range_end=19605).allocate(
        owner="metric-test"
    )
    return store, queue_path, store.with_name("ports.json")


def test_collect_render_and_otlp_metrics(tmp_path: Path) -> None:
    store, queue_path, port_store = _metrics_state(tmp_path)
    snapshot = collect_metrics(
        store_path=str(store),
        queue_db_path=str(queue_path),
        port_store_path=str(port_store),
        policy_hash="a" * 64,
        containment_backend="systemd",
    )
    assert snapshot["leases"]["active"] == 1
    assert snapshot["queue"]["queued"] == 1
    assert snapshot["queue"]["counts"].get("queued") == 1
    assert snapshot["ports"]["reserved"] == 1
    assert snapshot["policy_hash"] == "a" * 64
    assert snapshot["containment_backend"] == "systemd"

    text = render_prometheus(snapshot)
    assert "silicon_sched_info{version=" in text
    assert "silicon_sched_leases_active 1" in text
    assert 'silicon_sched_queue_entries{state="queued"} 1' in text
    assert "silicon_sched_ports_reserved 1" in text
    assert 'silicon_sched_containment_backend{backend="systemd"} 1' in text
    assert 'silicon_sched_policy_info{hash="' + "a" * 64 + '"} 1' in text
    assert str(tmp_path) not in text
    assert "GPU-e-a" not in text

    otlp = build_otlp_metrics(snapshot, time_unix_nano=123)
    resource_metrics = otlp["resourceMetrics"]
    assert resource_metrics[0]["resource"]["attributes"]
    metrics_list = resource_metrics[0]["scopeMetrics"][0]["metrics"]
    names = {entry["name"] for entry in metrics_list}
    assert "silicon_sched_leases_active" in names
    assert "silicon_sched_queue_entries" in names
    queue_metric = next(
        entry for entry in metrics_list if entry["name"] == "silicon_sched_queue_entries"
    )
    assert queue_metric["gauge"]["dataPoints"][0]["asInt"] == "1"
    assert queue_metric["gauge"]["dataPoints"][0]["timeUnixNano"] == "123"

    # Empty queue/port state renders zero-valued series.
    empty_dir = tmp_path / "empty"
    empty_store = LeaseManager(empty_dir / "leases.json")
    empty_snapshot = collect_metrics(store_path=str(empty_store.store_path))
    assert 'state="queued"' in render_prometheus(empty_snapshot)
    assert empty_snapshot["queue"]["queued"] == 0
    assert "silicon_sched_ports_reserved 0" in render_prometheus(empty_snapshot)


def _start_http(
    handler: type[BaseHTTPRequestHandler],
) -> tuple[ThreadingHTTPServer, str, int]:
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    port = int(server.server_address[1])
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, "127.0.0.1", port


def test_export_metrics_cli_and_api(capsys: pytest.CaptureFixture[str], tmp_path: Path) -> None:
    store, queue_path, port_store = _metrics_state(tmp_path)
    server, host, port = _start_http(_MetricsHandler)
    url = f"http://{host}:{port}/v1/metrics"
    try:
        snapshot = collect_metrics(
            store_path=str(store),
            queue_db_path=str(queue_path),
            port_store_path=str(port_store),
        )
        assert export_otlp(snapshot, url, time_unix_nano=456) == 200
        assert _MetricsHandler.last_path == "/v1/metrics"
        assert _MetricsHandler.last_content_type == "application/json"
        body = _MetricsHandler.last_body
        assert body["resourceMetrics"][0]["scopeMetrics"][0]["metrics"]

        code = cli.main(["export-metrics", "--store", str(store), "--endpoint", url, "--json"])
        payload = json.loads(capsys.readouterr().out)
        assert code == 0
        assert payload == {"ok": True, "status": 200}

        code = cli.main(["metrics", "--store", str(store), "--format", "prometheus"])
        out = capsys.readouterr().out
        assert code == 0
        assert "silicon_sched_leases_active 1" in out
        code = cli.main(["metrics", "--store", str(store), "--format", "json"])
        payload = json.loads(capsys.readouterr().out)
        assert payload["leases"]["active"] == 1
        assert payload["ports"]["reserved"] == 1
        code = cli.main(["metrics", "--store", str(store), "--format", "otlp"])
        payload = json.loads(capsys.readouterr().out)
        assert "resourceMetrics" in payload

        _MetricsHandler.status_code = 500
        with pytest.raises(MetricsError, match="HTTP 500"):
            export_otlp(snapshot, url)
        code = cli.main(["export-metrics", "--store", str(store), "--endpoint", url])
        capsys.readouterr()
        assert code == 4
        _MetricsHandler.status_code = 200

        with pytest.raises(MetricsError, match="refusing non-loopback"):
            export_otlp(snapshot, "http://example.com/v1/metrics")
        with pytest.raises(MetricsError, match=r"http\(s\)"):
            export_otlp(snapshot, "ftp://127.0.0.1/v1/metrics")
        code = cli.main(
            ["export-metrics", "--store", str(store), "--endpoint", "ftp://127.0.0.1/x"]
        )
        capsys.readouterr()
        assert code == 4
    finally:
        server.shutdown()
        server.server_close()


def test_api_metrics_endpoint_redacted(tmp_path: Path) -> None:
    store, queue_path, port_store = _metrics_state(tmp_path)
    manager = LeaseManager(store)
    server = make_server(
        "127.0.0.1",
        0,
        TOPOLOGY,
        manager,
        queue_db_path=str(queue_path),
        port_store_path=str(port_store),
        containment_backend="cgroupfs",
    )
    port = int(server.server_address[1])
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        conn.request("GET", "/metrics", headers={"Host": f"127.0.0.1:{port}"})
        response = conn.getresponse()
        body = response.read().decode("utf-8")
        assert response.status == 200
        assert response.getheader("Content-Type", "").startswith("text/plain; version=0.0.4")
        assert "silicon_sched_leases_active 1" in body
        assert 'silicon_sched_queue_entries{state="queued"} 1' in body
        assert 'backend="cgroupfs"' in body
        assert str(tmp_path) not in body
        assert "GPU-e-a" not in body
        conn.close()

        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        conn.request("GET", "/metrics", headers={"Host": "evil.example"})
        response = conn.getresponse()
        response.read()
        assert response.status == 403
        conn.close()
    finally:
        server.shutdown()
        server.server_close()


# -------------------------------------------------------------------- MCP


def _mcp_server(tmp_path: Path, policy_path: str | None = None) -> tuple[McpServer, Path, Path]:
    store = tmp_path / "state" / "leases.json"
    queue_db = store.with_name("queue.db")
    return (
        McpServer(
            McpServerConfig(
                store_path=str(store),
                queue_db_path=str(queue_db),
                policy_path=policy_path,
            )
        ),
        store,
        queue_db,
    )


def _rpc(
    server: McpServer, method: str, params: object = None, request_id: int = 1
) -> dict[str, Any]:
    request: dict[str, object] = {"jsonrpc": "2.0", "id": request_id, "method": method}
    if params is not None:
        request["params"] = params
    response = server.handle_request(request)
    assert response is not None
    return response


def test_mcp_protocol_and_readonly_tools(tmp_path: Path) -> None:
    server, store, queue_db = _mcp_server(tmp_path)
    init = _rpc(
        server,
        "initialize",
        {
            "protocolVersion": "2025-03-26",
            "capabilities": {},
            "clientInfo": {"name": "test", "version": "1"},
        },
    )
    assert init["result"]["protocolVersion"] == "2025-03-26"
    assert init["result"]["serverInfo"]["name"] == "silicon-sched"
    assert init["result"]["capabilities"]["tools"]["listChanged"] is False
    other_init = _rpc(server, "initialize", {"protocolVersion": "1999-01-01"})
    assert other_init["result"]["protocolVersion"] == "2025-06-18"
    assert server.handle_request({"jsonrpc": "2.0", "method": "notifications/initialized"}) is None
    assert _rpc(server, "ping")["result"] == {}

    tools = _rpc(server, "tools/list")["result"]["tools"]
    assert {tool["name"] for tool in tools} == {
        "plan",
        "emit_cmd",
        "lease_status",
        "queue_status",
        "doctor",
        "verify_receipt",
        "metrics",
    }
    topology_dict = TOPOLOGY.to_dict()

    res = _rpc(
        server,
        "tools/call",
        {"name": "plan", "arguments": {"preset": "agent-64k", "topology": topology_dict}},
    )
    assert res["result"]["isError"] is False
    payload = json.loads(res["result"]["content"][0]["text"])
    assert payload["ok"] is True
    assert payload["placement"]["mode"]

    res = _rpc(
        server,
        "tools/call",
        {"name": "plan", "arguments": {"workload": WORKLOAD.to_dict(), "topology": topology_dict}},
    )
    assert json.loads(res["result"]["content"][0]["text"])["ok"] is True
    res = _rpc(
        server,
        "tools/call",
        {"name": "plan", "arguments": {"preset": "agent-64k", "topology": "bad"}},
    )
    assert res["result"]["isError"] is True
    res = _rpc(server, "tools/call", {"name": "plan", "arguments": {"topology": topology_dict}})
    assert res["result"]["isError"] is True

    res = _rpc(
        server,
        "tools/call",
        {
            "name": "emit_cmd",
            "arguments": {
                "preset": "agent-64k",
                "topology": topology_dict,
                "engine": "llama",
                "model": "models/a.gguf",
            },
        },
    )
    payload = json.loads(res["result"]["content"][0]["text"])
    assert payload["command"]["ok"] is True
    assert payload["command"]["argv"][0] == "llama-server"
    res = _rpc(
        server,
        "tools/call",
        {
            "name": "emit_cmd",
            "arguments": {"preset": "agent-64k", "topology": topology_dict, "port": "x"},
        },
    )
    assert res["result"]["isError"] is True
    res = _rpc(
        server,
        "tools/call",
        {
            "name": "emit_cmd",
            "arguments": {"preset": "agent-64k", "topology": topology_dict, "bogus": 1},
        },
    )
    assert res["result"]["isError"] is True

    manager = LeaseManager(store)
    lease = manager.acquire(WORKLOAD, TOPOLOGY, pid=os.getpid())
    assert lease is not None
    payload = json.loads(
        _rpc(server, "tools/call", {"name": "lease_status", "arguments": {}})["result"]["content"][
            0
        ]["text"]
    )
    assert payload["active_count"] == 1
    assert payload["leases"][0]["workload_id"] == "prov-job"
    assert "store" not in payload
    payload = json.loads(
        _rpc(server, "tools/call", {"name": "doctor", "arguments": {}})["result"]["content"][0][
            "text"
        ]
    )
    assert payload["ok"] is True and "store" not in payload
    payload = json.loads(
        _rpc(server, "tools/call", {"name": "queue_status", "arguments": {}})["result"]["content"][
            0
        ]["text"]
    )
    assert payload["queued"] == 0 and payload["entries"] == []
    QueueManager(queue_db).submit(make_workload(id="mcp-q", vram_required_mib=256))
    payload = json.loads(
        _rpc(server, "tools/call", {"name": "queue_status", "arguments": {"limit": 5}})["result"][
            "content"
        ][0]["text"]
    )
    assert payload["queued"] == 1
    res = _rpc(server, "tools/call", {"name": "queue_status", "arguments": {"limit": 0}})
    assert res["result"]["isError"] is True
    payload = json.loads(
        _rpc(server, "tools/call", {"name": "metrics", "arguments": {}})["result"]["content"][0][
            "text"
        ]
    )
    assert payload["leases"]["active"] == 1 and payload["queue"]["queued"] == 1

    seed = bytes.fromhex("77" * 32)
    public = ed25519.public_key_hex(seed)
    signed = _receipt(seed)
    payload = json.loads(
        _rpc(
            server,
            "tools/call",
            {"name": "verify_receipt", "arguments": {"receipt": signed, "public_key": public}},
        )["result"]["content"][0]["text"]
    )
    assert payload["ok"] is True and payload["authenticated"] is True
    payload = json.loads(
        _rpc(
            server,
            "tools/call",
            {"name": "verify_receipt", "arguments": {"receipt": [signed], "public_key": "88" * 32}},
        )["result"]["content"][0]["text"]
    )
    assert payload["ok"] is False
    res = _rpc(server, "tools/call", {"name": "verify_receipt", "arguments": {"receipt": "nope"}})
    assert res["result"]["isError"] is True
    res = _rpc(
        server,
        "tools/call",
        {"name": "verify_receipt", "arguments": {"receipt": signed, "public_key": 5}},
    )
    assert res["result"]["isError"] is True

    assert _rpc(server, "tools/call", {"name": "nope", "arguments": {}})["error"]["code"] == -32602
    assert _rpc(server, "bogus/method")["error"]["code"] == -32601
    parse_error = server.handle_line("not json")
    assert parse_error is not None and parse_error["error"]["code"] == -32700
    parsed = server.handle_line("[]")
    assert parsed is not None and parsed["error"]["code"] == -32600
    assert _rpc(server, "ping", params="bad")["error"]["code"] == -32602
    no_name = _rpc(server, "tools/call", {"arguments": {}})
    assert no_name["error"]["code"] == -32602


def test_mcp_policy_and_stdio(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    policy_path = tmp_path / "policy.toml"
    policy_path.write_text(
        'version = 1\nprivacy_tier = "local_only"\n',
        encoding="utf-8",
    )
    server, store, queue_db = _mcp_server(tmp_path, policy_path=str(policy_path))
    _ = (store, queue_db)
    workload = make_workload(
        id="remote-model", vram_required_mib=512, model_path="https://example.com/model.gguf"
    )
    res = _rpc(
        server,
        "tools/call",
        {
            "name": "plan",
            "arguments": {"workload": workload.to_dict(), "topology": TOPOLOGY.to_dict()},
        },
    )
    payload = json.loads(res["result"]["content"][0]["text"])
    assert payload["ok"] is False
    assert payload["policy_hash"]
    assert any(
        violation["rule"] == "privacy_tier"
        for violation in payload["policy_decision"]["violations"]
    )

    inp = io.StringIO(
        "\n".join(
            [
                json.dumps(
                    {
                        "jsonrpc": "2.0",
                        "id": 1,
                        "method": "initialize",
                        "params": {"protocolVersion": "2025-06-18"},
                    }
                ),
                json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}),
                json.dumps(
                    {
                        "jsonrpc": "2.0",
                        "id": 2,
                        "method": "tools/call",
                        "params": {"name": "lease_status", "arguments": {}},
                    }
                ),
                "not-json",
            ]
        )
        + "\n"
    )
    out = io.StringIO()
    assert serve_stdio(server, instream=inp, outstream=out) == 0
    lines = [json.loads(line) for line in out.getvalue().splitlines()]
    assert len(lines) == 3
    assert lines[0]["id"] == 1 and lines[2]["error"]["code"] == -32700


def test_cli_mcp_stdio_subprocess(tmp_path: Path) -> None:
    import silicon_sched

    store = tmp_path / "state" / "leases.json"
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT / "src")
    lines_in = [
        json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}}),
        json.dumps(
            {
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {"name": "lease_status", "arguments": {}},
            }
        ),
    ]
    proc = subprocess.run(
        [sys.executable, "-m", "silicon_sched.cli", "mcp", "--store", str(store)],
        input="\n".join(lines_in) + "\n",
        text=True,
        capture_output=True,
        env=env,
        timeout=30,
    )
    assert proc.returncode == 0, proc.stderr
    output = [json.loads(line) for line in proc.stdout.splitlines()]
    assert len(output) == 2
    assert output[0]["result"]["serverInfo"]["version"] == silicon_sched.__version__
    payload = json.loads(output[1]["result"]["content"][0]["text"])
    assert payload["active_count"] == 0


# ------------------------------------------------------ units + publish gate


def test_systemd_unit_and_publish_workflow() -> None:
    unit = REPO_ROOT / "contrib" / "systemd" / "silicon-sched-serve.service"
    unit_text = unit.read_text(encoding="utf-8")
    assert "ExecStart=/usr/bin/env silicon-sched serve --host 127.0.0.1 --port 11490" in unit_text
    assert "Restart=on-failure" in unit_text
    assert "NoNewPrivileges=true" in unit_text
    assert "/home/" not in unit_text
    readme = (REPO_ROOT / "contrib" / "systemd" / "README.md").read_text(encoding="utf-8")
    assert "systemctl --user enable --now silicon-sched-serve.service" in readme

    workflow = (REPO_ROOT / ".github" / "workflows" / "publish.yml").read_text(encoding="utf-8")
    assert "workflow_dispatch:" in workflow
    assert "default: false" in workflow
    assert "environment: pypi" in workflow
    assert "id-token: write" in workflow
    assert "attestations: write" in workflow
    assert "actions/attest-build-provenance@" in workflow
    assert "pypa/gh-action-pypi-publish@" in workflow
    assert "${{ github.event." not in workflow
    import re

    for match in re.finditer(r"uses:\s*(\S+)", workflow):
        ref = match.group(1)
        assert re.search(r"@[0-9a-f]{40}$", ref), f"unpinned action: {ref}"
    publishing = (REPO_ROOT / "docs" / "PUBLISHING.md").read_text(encoding="utf-8")
    assert "trusted publishing" in publishing.lower()
    assert "anchor create" in publishing
