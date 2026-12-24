"""Proof-carrying receipt tests (S20 gate)."""

from __future__ import annotations

import json
import stat
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest

from conftest import EXAMPLES
from silicon_sched.canonical import canonical_json, sha256_hex, stable_alias
from silicon_sched.demo import synthetic_topology
from silicon_sched.models import Topology, Workload
from silicon_sched.policy import Policy, PolicyDecision, evaluate_policy
from silicon_sched.probe import load_topology
from silicon_sched.profiles import get_preset
from silicon_sched.receipts import (
    NO_POLICY_HASH,
    RECEIPT_KEY_ENV,
    REQUIRED_FIELDS,
    SCHEMA_VERSION,
    ReceiptError,
    ReceiptLog,
    build_receipt,
    compute_receipt_hash,
    compute_signature,
    key_fingerprint,
    lease_state_hash,
    masked_topology_record,
    sign_receipt,
    topology_from_masked_record,
    topology_hash,
    verify_receipt_file,
    verify_receipts,
    write_receipt_file,
)
from silicon_sched.scheduler import plan_placement

FRANKENSTEIN = str(EXAMPLES / "frankenstein_3gpu_no_p2p.json")
TEST_KEY = "synthetic-demo-key-0001"


def _make_receipt(
    *,
    topology: Topology | None = None,
    workload: Workload | None = None,
    policy_decision: PolicyDecision | None = None,
    emitted_argv: Sequence[str] | None = None,
    timestamp_utc: str = "2026-01-01T00:00:00Z",
    receipt_id: str = "rcpt-test-0001",
    exit_code: int = 0,
    duration_s: float = 0.0,
    lease_pre_hash: str | None = None,
    lease_post_hash: str | None = None,
) -> dict[str, Any]:
    topo = topology if topology is not None else synthetic_topology()
    wl = workload if workload is not None else get_preset("image-gguf-safe")
    placement = plan_placement(topo, wl)
    return build_receipt(
        topology=topo,
        workload=wl,
        receipt=placement,
        engine="llama",
        emitted_argv=emitted_argv or (),
        policy_decision=policy_decision,
        timestamp_utc=timestamp_utc,
        receipt_id=receipt_id,
        exit_code=exit_code,
        duration_s=duration_s,
        lease_pre_hash=lease_pre_hash,
        lease_post_hash=lease_post_hash,
    )


def test_receipt_schema_hash_and_no_raw_identifiers() -> None:
    topology = load_topology(FRANKENSTEIN)
    workload = get_preset("image-gguf-safe")
    receipt = _make_receipt(topology=topology, workload=workload)

    assert receipt["schema_version"] == SCHEMA_VERSION == "1.1"
    for field in REQUIRED_FIELDS:
        assert field in receipt
    assert receipt["receipt_id"] == "rcpt-test-0001"
    assert receipt["timestamp_utc"] == "2026-01-01T00:00:00Z"
    assert receipt["prev_receipt_hash"] is None
    assert receipt["policy_hash"] == NO_POLICY_HASH
    assert receipt["policy_decision"] == {
        "allowed": True,
        "violations": [],
        "policy_hash": NO_POLICY_HASH,
    }
    assert receipt["workload_preset"] == "image-gguf-safe"
    assert receipt["engine"] == "llama"
    assert receipt["lease_pre_hash"] is None and receipt["lease_post_hash"] is None
    assert receipt["exit_code"] == 0 and receipt["duration_s"] == 0.0
    assert (
        receipt["topology_hash"]
        == sha256_hex(canonical_json(masked_topology_record(topology)))
        == topology_hash(topology)
    )
    summary = receipt["placement_summary"]
    assert summary["mode"] == "single_gpu"
    assert summary["selected_aliases"] == [stable_alias("GPU-synth-p40-24g")]
    assert summary["selected_devices"][0]["alias"].startswith("dev-")
    assert summary["vram_budget"]["required_mib"] == 9000

    blob = canonical_json(receipt)
    assert "GPU-synth-p40-24g" not in blob
    assert "GPU-synth-v100-16g" not in blob
    assert "GPU-synth-rtx3060-12g" not in blob
    assert "synth-pci-0001" not in blob
    assert "synth-pci-0002" not in blob
    for gpu in receipt["topology_masked"]["gpus"]:
        assert gpu["uuid"].startswith("dev-")
        assert gpu["pci_bus_id"] == "masked"
    assert receipt["receipt_hash"] == compute_receipt_hash(receipt)

    # Hash is sensitive to every field except signature.
    tampered = {**receipt, "exit_code": 3}
    assert compute_receipt_hash(tampered) != receipt["receipt_hash"]
    signed_view = {**receipt, "signature": {"alg": "hmac-sha256", "value": "x"}}
    assert compute_receipt_hash(signed_view) == receipt["receipt_hash"]

    # Masked topology round-trips and preserves aliases.
    restored = topology_from_masked_record(receipt["topology_masked"])
    assert sorted(gpu.uuid for gpu in restored.gpus) == sorted(
        stable_alias(gpu.uuid) for gpu in topology.gpus
    )
    assert restored.gpu(stable_alias("GPU-synth-p40-24g")) is not None


def test_receipt_sanitizes_home_paths_and_raw_uuids_in_argv_and_workload() -> None:
    topology = synthetic_topology()
    raw_home_path = "/" + "home" + "/alice/models/x.gguf"
    raw_uuid = "GPU-" + "12345678-1234-1234-1234-123456789abc"
    workload = get_preset("image-gguf-safe")
    receipt = _make_receipt(
        topology=topology,
        workload=workload,
        emitted_argv=("llama-server", "-m", raw_home_path, "--device", raw_uuid),
    )
    blob = canonical_json(receipt)
    assert "/home/" not in blob
    assert raw_uuid not in blob
    assert receipt["emitted_argv"][2] == "<home>/models/x.gguf"
    assert receipt["emitted_argv"][4].startswith("dev-")


def test_receipt_includes_policy_decision_and_violations() -> None:
    topology = synthetic_topology()
    workload = get_preset("agent-64k")
    placement = plan_placement(topology, workload)
    policy = Policy(privacy_tier="local_only", max_temp_c=10.0)
    decision = evaluate_policy(policy, topology, workload, placement)
    assert decision.allowed is False
    receipt = _make_receipt(topology=topology, workload=workload, policy_decision=decision)
    assert receipt["policy_hash"] == policy.policy_hash()
    assert receipt["policy_decision"]["allowed"] is False
    assert receipt["policy_decision"]["violations"]
    assert receipt["policy_decision"]["violations"][0]["rule"] == "max_temp_c"
    assert "GPU-synth" not in canonical_json(receipt)


def test_receipt_build_rejects_bad_engine() -> None:
    topology = synthetic_topology()
    workload = get_preset("image-gguf-safe")
    placement = plan_placement(topology, workload)
    with pytest.raises(ReceiptError, match="engine"):
        build_receipt(topology=topology, workload=workload, receipt=placement, engine="bogus")


def test_signing_verification_and_tamper_detection() -> None:
    receipt = _make_receipt()
    signed = sign_receipt(receipt, TEST_KEY)
    assert signed["signature"]["alg"] == "hmac-sha256"
    assert signed["signature"]["value"] == compute_signature(signed, TEST_KEY)
    assert TEST_KEY not in canonical_json(signed)
    assert signed["key_id"] == key_fingerprint(TEST_KEY)
    assert signed["key_id"] != TEST_KEY
    assert compute_receipt_hash(signed) == signed["receipt_hash"]
    assert signed["receipt_hash"] != receipt["receipt_hash"]

    ok = verify_receipts([signed], key=TEST_KEY)
    assert ok.ok is True
    assert ok.authenticated is True
    assert ok.receipts_checked == 1
    assert ok.signatures_verified == 1
    assert ok.first_hash == signed["receipt_hash"] == ok.last_hash
    assert ok.errors == ()

    unsigned = verify_receipts([receipt], key=TEST_KEY)
    assert unsigned.ok is True and unsigned.signatures_verified == 0
    assert unsigned.authenticated is False
    unsigned_required = verify_receipts([receipt], key=TEST_KEY, require_signature=True)
    assert unsigned_required.ok is False
    assert unsigned_required.authenticated is False

    no_key = verify_receipts([signed], key=None)
    assert no_key.ok is False
    assert any("no verification key" in error for error in no_key.errors)

    wrong_key = verify_receipts([signed], key="synthetic-other-key-0002")
    assert wrong_key.ok is False
    assert any("HMAC signature mismatch" in error for error in wrong_key.errors)

    tampered = {**signed, "exit_code": 9}
    bad = verify_receipts([tampered], key=TEST_KEY)
    assert bad.ok is False
    assert any("receipt_hash mismatch" in error for error in bad.errors)

    malformed = {**signed, "signature": {"alg": "none", "value": "x"}}
    malformed_doc = verify_receipts([malformed], key=TEST_KEY)
    assert malformed_doc.ok is False
    assert any("malformed signature" in error for error in malformed_doc.errors)

    missing = {key: value for key, value in receipt.items() if key != "receipt_hash"}
    missing_doc = verify_receipts([missing], key=None)
    assert missing_doc.ok is False
    assert any("missing required field" in error for error in missing_doc.errors)


def test_verify_receipts_chain_continuity_and_schema() -> None:
    first = _make_receipt(receipt_id="rcpt-1", timestamp_utc="2026-01-01T00:00:01Z")
    second_raw = _make_receipt(receipt_id="rcpt-2", timestamp_utc="2026-01-01T00:00:02Z")
    second = {**second_raw, "seq": 2, "prev_receipt_hash": first["receipt_hash"]}
    second["receipt_hash"] = compute_receipt_hash(second)

    chain = verify_receipts([first, second], key=None)
    assert chain.ok is True
    assert chain.receipts_checked == 2
    assert chain.first_hash == first["receipt_hash"]
    assert chain.last_hash == second["receipt_hash"]

    broken_prev = {**second_raw, "seq": 2, "prev_receipt_hash": "0" * 64}
    broken_prev["receipt_hash"] = compute_receipt_hash(broken_prev)
    broken = verify_receipts([first, broken_prev], key=None)
    assert broken.ok is False
    assert any("broken hash chain" in error for error in broken.errors)

    first_with_prev = {**first, "prev_receipt_hash": "f" * 64}
    first_with_prev["receipt_hash"] = compute_receipt_hash(first_with_prev)
    bad_first = verify_receipts([first_with_prev], key=None)
    assert bad_first.ok is False
    assert any("must be null" in error for error in bad_first.errors)

    wrong_schema = {**first, "schema_version": "2.0"}
    wrong_schema["receipt_hash"] = compute_receipt_hash(wrong_schema)
    schema_bad = verify_receipts([wrong_schema], key=None)
    assert schema_bad.ok is False
    assert any("unsupported schema_version" in error for error in schema_bad.errors)

    empty = verify_receipts([])
    assert empty.ok is False
    assert empty.errors == ("no receipts found",)


def test_write_receipt_file_modes_signing_and_env_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    receipt = _make_receipt()
    unsigned_path = tmp_path / "unsigned.json"
    write_receipt_file(unsigned_path, receipt)
    assert stat.S_IMODE(unsigned_path.stat().st_mode) == 0o600
    result = verify_receipt_file(unsigned_path)
    assert result.ok is True and result.signatures_verified == 0

    explicit_path = tmp_path / "explicit.json"
    write_receipt_file(explicit_path, receipt, key=TEST_KEY)
    assert stat.S_IMODE(explicit_path.stat().st_mode) == 0o600
    result = verify_receipt_file(explicit_path, key=TEST_KEY)
    assert result.ok is True and result.signatures_verified == 1
    assert verify_receipt_file(explicit_path).ok is False  # no key for signature

    env_path = tmp_path / "env.json"
    monkeypatch.setenv(RECEIPT_KEY_ENV, TEST_KEY)
    write_receipt_file(env_path, receipt)
    assert TEST_KEY not in env_path.read_text(encoding="utf-8")
    result = verify_receipt_file(env_path)
    assert result.ok is True and result.signatures_verified == 1
    monkeypatch.setenv(RECEIPT_KEY_ENV, "synthetic-wrong-key-0003")
    wrong = verify_receipt_file(env_path)
    assert wrong.ok is False and any("HMAC" in error for error in wrong.errors)


def test_verify_receipt_file_formats_and_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(RECEIPT_KEY_ENV, raising=False)
    receipt = _make_receipt()
    path = tmp_path / "receipt.json"
    write_receipt_file(path, receipt)
    # Pretty-printed multi-line single receipt still verifies.
    pretty = tmp_path / "pretty.json"
    pretty.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    assert verify_receipt_file(pretty).ok is True

    tampered_path = tmp_path / "tampered.json"
    tampered_path.write_text(json.dumps({**receipt, "exit_code": 99}), encoding="utf-8")
    tampered = verify_receipt_file(tampered_path)
    assert tampered.ok is False
    assert any("receipt_hash mismatch" in error for error in tampered.errors)

    bad_json = tmp_path / "bad.jsonl"
    bad_json.write_text("{not json\n", encoding="utf-8")
    assert verify_receipt_file(bad_json).ok is False

    empty = tmp_path / "empty.jsonl"
    empty.write_text("", encoding="utf-8")
    empty_result = verify_receipt_file(empty)
    assert empty_result.ok is False and empty_result.errors == ("no receipts found",)

    list_path = tmp_path / "list.json"
    list_path.write_text(json.dumps([receipt]), encoding="utf-8")
    assert verify_receipt_file(list_path).ok is True
    bad_list = tmp_path / "bad-list.json"
    bad_list.write_text(json.dumps([1, 2]), encoding="utf-8")
    assert verify_receipt_file(bad_list).ok is False
    scalar = tmp_path / "scalar.json"
    scalar.write_text("42\n", encoding="utf-8")
    assert verify_receipt_file(scalar).ok is False


def test_receipt_log_chains_signs_and_uses_0600_permissions(tmp_path: Path) -> None:
    log_path = tmp_path / "state" / "receipts.jsonl"
    log = ReceiptLog(log_path)
    first = log.append(_make_receipt(receipt_id="rcpt-1"), signing_key=TEST_KEY)
    second = log.append(_make_receipt(receipt_id="rcpt-2"), signing_key=TEST_KEY)
    third = log.append(_make_receipt(receipt_id="rcpt-3"), signing_key=TEST_KEY)

    assert stat.S_IMODE(log_path.stat().st_mode) == 0o600
    assert first["prev_receipt_hash"] is None
    assert second["prev_receipt_hash"] == first["receipt_hash"]
    assert third["prev_receipt_hash"] == second["receipt_hash"]
    lines = log_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 3
    assert TEST_KEY not in log_path.read_text(encoding="utf-8")

    stored = log.read_receipts()
    assert [entry["receipt_id"] for entry in stored] == ["rcpt-1", "rcpt-2", "rcpt-3"]
    verified = verify_receipt_file(log_path, key=TEST_KEY)
    assert verified.ok is True
    assert verified.receipts_checked == 3
    assert verified.signatures_verified == 3
    assert verified.first_hash == first["receipt_hash"]
    assert verified.last_hash == third["receipt_hash"]


def test_receipt_log_detects_tampering_and_refuses_corrupt_append(tmp_path: Path) -> None:
    log_path = tmp_path / "receipts.jsonl"
    log = ReceiptLog(log_path)
    log.append(_make_receipt(receipt_id="rcpt-1"), signing_key=TEST_KEY)
    log.append(_make_receipt(receipt_id="rcpt-2"), signing_key=TEST_KEY)

    lines = log_path.read_text(encoding="utf-8").splitlines()
    first = json.loads(lines[0])
    second = json.loads(lines[1])
    # Tamper the first receipt's exit code only.
    first["exit_code"] = 77
    tampered_lines = [canonical_json(first), canonical_json(second)]
    log_path.write_text("\n".join(tampered_lines) + "\n", encoding="utf-8")
    result = verify_receipt_file(log_path, key=TEST_KEY)
    assert result.ok is False
    assert any("receipt_hash mismatch" in error for error in result.errors)
    assert any("broken hash chain" in error for error in result.errors)
    with pytest.raises(ReceiptError, match="corrupt or tampered"):
        log.append(_make_receipt(receipt_id="rcpt-3"))

    # Chain broken while hashes individually valid.
    log_path2 = tmp_path / "broken.jsonl"
    log2 = ReceiptLog(log_path2)
    one = log2.append(_make_receipt(receipt_id="rcpt-a"))
    two = log2.append(_make_receipt(receipt_id="rcpt-b"))
    two["prev_receipt_hash"] = "1" * 64
    two["receipt_hash"] = compute_receipt_hash(two)
    log_path2.write_text(canonical_json(one) + "\n" + canonical_json(two) + "\n", encoding="utf-8")
    broken = verify_receipt_file(log_path2)
    assert broken.ok is False
    assert broken.errors == (
        "receipt 1: broken hash chain (prev_receipt_hash does not match previous receipt)",
    )


def test_receipt_log_append_with_env_key(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(RECEIPT_KEY_ENV, TEST_KEY)
    log_path = tmp_path / "env-log.jsonl"
    log = ReceiptLog(log_path)
    doc = log.append(_make_receipt())
    assert doc["signature"]["alg"] == "hmac-sha256"
    result = verify_receipt_file(log_path)
    assert result.ok is True and result.signatures_verified == 1
    assert TEST_KEY not in log_path.read_text(encoding="utf-8")


def test_lease_state_hash_is_opaque_and_changes(tmp_path: Path) -> None:
    missing = tmp_path / "leases.json"
    assert lease_state_hash(missing) == sha256_hex(b"")
    missing.write_text('{"version":1,"leases":[]}', encoding="utf-8")
    first = lease_state_hash(missing)
    assert first != sha256_hex(b"")
    missing.write_text('{"version":1,"leases":[{}]}', encoding="utf-8")
    assert lease_state_hash(missing) != first
