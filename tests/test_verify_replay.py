"""CLI verify-receipt, replay and policy/receipt wiring tests (S21/S22)."""

from __future__ import annotations

import copy
import json
import stat
import sys
from pathlib import Path

import pytest

from conftest import EXAMPLES
from silicon_sched.canonical import canonical_json
from silicon_sched.cli import main
from silicon_sched.lease import LeaseManager
from silicon_sched.models import Lease
from silicon_sched.policy import load_policy
from silicon_sched.probe import load_topology
from silicon_sched.profiles import get_preset
from silicon_sched.receipts import (
    RECEIPT_KEY_ENV,
    compute_receipt_hash,
    verify_receipt_file,
)

FRANKENSTEIN = str(EXAMPLES / "frankenstein_3gpu_no_p2p.json")
IMAGE_PRESET = "image-gguf-safe"
TEST_KEY = "synthetic-cli-key-0007"


def _policy_file(tmp_path: Path, body: str, name: str = "policy.toml") -> str:
    path = tmp_path / name
    path.write_text(body, encoding="utf-8")
    return str(path)


def _allow_policy(tmp_path: Path) -> str:
    return _policy_file(
        tmp_path,
        'version = 1\nprivacy_tier = "standard"\nmax_temp_c = 80.0\n',
        name="allow.toml",
    )


def _deny_policy(tmp_path: Path) -> str:
    return _policy_file(
        tmp_path,
        'version = 1\nprivacy_tier = "standard"\nmax_temp_c = 10.0\n',
        name="deny.toml",
    )


def _run(capsys: pytest.CaptureFixture[str], argv: list[str]) -> tuple[int, str, str]:
    code = main(argv)
    captured = capsys.readouterr()
    return code, captured.out, captured.err


def test_plan_receipt_out_chain_verify_and_tamper(
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(RECEIPT_KEY_ENV, TEST_KEY)
    store = str(tmp_path / "state" / "leases.json")
    single = tmp_path / "single.json"
    code, out, err = _run(
        capsys,
        [
            "plan",
            IMAGE_PRESET,
            "--topology",
            FRANKENSTEIN,
            "--store",
            store,
            "--receipt-out",
            str(single),
            "--json",
        ],
    )
    assert code == 0, err
    assert json.loads(out)["ok"] is True
    assert not Path(store).exists()
    text = single.read_text(encoding="utf-8")
    doc = json.loads(text)
    assert doc["schema_version"] == "1.0"
    assert doc["signature"]["alg"] == "hmac-sha256"
    assert TEST_KEY not in text
    assert "GPU-synth" not in text
    assert "synth-pci" not in text
    assert stat.S_IMODE(single.stat().st_mode) == 0o600

    code, out, _err = _run(capsys, ["verify-receipt", str(single)])
    assert code == 0
    assert "verify-receipt: VALID" in out
    assert "signatures verified: 1" in out

    code, out, _err = _run(capsys, ["verify-receipt", str(single), "--json"])
    assert code == 0
    payload = json.loads(out)
    assert payload["ok"] is True and payload["receipts_checked"] == 1
    assert payload["signatures_verified"] == 1
    assert payload["errors"] == []

    tampered_path = tmp_path / "tampered.json"
    tampered = {**doc, "exit_code": 7}
    tampered_path.write_text(canonical_json(tampered) + "\n", encoding="utf-8")
    code, out, _err = _run(capsys, ["verify-receipt", str(tampered_path), "--json"])
    assert code == 2
    payload = json.loads(out)
    assert payload["ok"] is False
    assert any("receipt_hash mismatch" in error for error in payload["errors"])

    code, out, _err = _run(capsys, ["verify-receipt", str(tampered_path)])
    assert code == 2
    assert "verify-receipt: INVALID" in out

    monkeypatch.setenv(RECEIPT_KEY_ENV, "synthetic-wrong-key-0008")
    code, out, _err = _run(capsys, ["verify-receipt", str(single), "--json"])
    assert code == 2
    assert "HMAC signature mismatch" in json.loads(out)["errors"][0]

    monkeypatch.delenv(RECEIPT_KEY_ENV, raising=False)
    code, out, _err = _run(capsys, ["verify-receipt", str(single), "--json"])
    assert code == 2
    assert "no verification key" in json.loads(out)["errors"][0]

    # JSONL log appends a valid chain across two runs, signed via env.
    monkeypatch.setenv(RECEIPT_KEY_ENV, TEST_KEY)
    log_path = tmp_path / "receipts.jsonl"
    for preset in (IMAGE_PRESET, "coding-fast-mtp"):
        code, _out, err = _run(
            capsys,
            [
                "plan",
                preset,
                "--topology",
                FRANKENSTEIN,
                "--store",
                store,
                "--receipt-out",
                str(log_path),
                "--json",
            ],
        )
        assert code == 0, err
    lines = log_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    first, second = json.loads(lines[0]), json.loads(lines[1])
    assert first["prev_receipt_hash"] is None
    assert second["prev_receipt_hash"] == first["receipt_hash"]
    assert TEST_KEY not in log_path.read_text(encoding="utf-8")
    code, out, _err = _run(capsys, ["verify-receipt", str(log_path), "--json"])
    assert code == 0
    payload = json.loads(out)
    assert payload["receipts_checked"] == 2
    assert payload["signatures_verified"] == 2
    assert payload["last_hash"] == second["receipt_hash"]


def test_verify_receipt_input_errors_and_formats(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    code, _out, err = _run(capsys, ["verify-receipt", str(tmp_path / "missing.json")])
    assert code == 4
    assert "receipt not found" in err

    code, _out, err = _run(capsys, ["verify-receipt", str(tmp_path)])
    assert code == 4
    assert "not a file" in err

    bad = tmp_path / "bad.jsonl"
    bad.write_text("{not json\n", encoding="utf-8")
    code, out, _err = _run(capsys, ["verify-receipt", str(bad), "--json"])
    assert code == 2
    assert json.loads(out)["ok"] is False

    empty = tmp_path / "empty.jsonl"
    empty.write_text("\n", encoding="utf-8")
    code, out, _err = _run(capsys, ["verify-receipt", str(empty), "--json"])
    assert code == 2
    assert json.loads(out)["errors"] == ["no receipts found"]


def test_replay_matches_and_detects_policy_and_placement_drift(
    capsys: pytest.CaptureFixture[str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    allow = _allow_policy(tmp_path)
    deny = _deny_policy(tmp_path)
    store = str(tmp_path / "state" / "leases.json")
    receipt_path = tmp_path / "emit-receipt.json"
    code, _out, err = _run(
        capsys,
        [
            "plan",
            IMAGE_PRESET,
            "--topology",
            FRANKENSTEIN,
            "--store",
            store,
            "--policy",
            allow,
            "--emit-cmd",
            "--receipt-out",
            str(receipt_path),
            "--json",
        ],
    )
    assert code == 0, err
    assert verify_receipt_file(receipt_path).ok is True

    # Replay against the same policy: no drift.
    monkeypatch.chdir(tmp_path)
    code, out, _err = _run(capsys, ["replay", str(receipt_path), "--policy", allow])
    assert code == 0
    assert "drift: none" in out
    assert "lease mutations: no" in out

    code, out, _err = _run(capsys, ["replay", str(receipt_path), "--policy", allow, "--json"])
    assert code == 0
    payload = json.loads(out)
    assert payload["ok"] is True
    assert payload["drift"] == []
    assert payload["lease_mutations"] is False
    assert payload["cooldown_mutations"] is False
    assert payload["placement"]["mode"] == "single_gpu"

    # No policy argument: recorded policy decision hash must self-consist.
    code, out, _err = _run(capsys, ["replay", str(receipt_path), "--json"])
    assert code == 0
    assert json.loads(out)["drift"] == []

    # Replaying under a stricter current policy yields deterministic drift.
    code, out, _err = _run(capsys, ["replay", str(receipt_path), "--policy", deny, "--json"])
    assert code == 2
    payload = json.loads(out)
    assert payload["ok"] is False
    fields = {entry["field"] for entry in payload["drift"]}
    assert "policy.decision" in fields
    assert "policy.hash" in fields
    recorded_policy = load_policy(allow)
    deny_policy = load_policy(deny)
    assert recorded_policy.policy_hash() != deny_policy.policy_hash()
    assert any(
        entry["field"] == "policy.hash" and entry["recorded"] == recorded_policy.policy_hash()
        for entry in payload["drift"]
    )

    code, out, _err = _run(capsys, ["replay", str(receipt_path), "--policy", deny])
    assert code == 2
    assert "drift:" in out and "policy.decision" in out

    # Semantic placement drift with a valid receipt hash.
    doc = json.loads(receipt_path.read_text(encoding="utf-8"))
    drifted_doc = copy.deepcopy(doc)
    drifted_doc["placement_summary"]["mode"] = "rejected"
    drifted_doc["placement_summary"]["selected_aliases"] = []
    drifted_doc["receipt_hash"] = compute_receipt_hash(drifted_doc)
    drifted_path = tmp_path / "drifted.json"
    drifted_path.write_text(canonical_json(drifted_doc) + "\n", encoding="utf-8")
    assert verify_receipt_file(drifted_path).ok is True
    code, out, _err = _run(capsys, ["replay", str(drifted_path), "--policy", allow, "--json"])
    assert code == 2
    payload = json.loads(out)
    assert payload["ok"] is False
    assert any(entry["field"] == "placement.mode" for entry in payload["drift"])

    # Tampered receipt (hash mismatch) is refused offline.
    tampered = {**doc, "exit_code": 5}
    tampered_path = tmp_path / "tampered.json"
    tampered_path.write_text(canonical_json(tampered) + "\n", encoding="utf-8")
    code, out, _err = _run(capsys, ["replay", str(tampered_path), "--json"])
    assert code == 2
    assert "receipt_hash mismatch" in json.loads(out)["error"]

    code, _out, err = _run(capsys, ["replay", str(tmp_path / "missing.json")])
    assert code == 4
    assert "receipt not found" in err

    non_object = tmp_path / "list.json"
    non_object.write_text("[1, 2]\n", encoding="utf-8")
    code, _out, err = _run(capsys, ["replay", str(non_object)])
    assert code == 4
    assert "JSON object" in err


def test_replay_never_mutates_lease_or_cooldown_files(
    capsys: pytest.CaptureFixture[str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    allow = _allow_policy(tmp_path)
    receipt_path = tmp_path / "receipt.json"
    code, _out, err = _run(
        capsys,
        [
            "plan",
            IMAGE_PRESET,
            "--topology",
            FRANKENSTEIN,
            "--store",
            str(tmp_path / "state" / "leases.json"),
            "--policy",
            allow,
            "--receipt-out",
            str(receipt_path),
            "--json",
        ],
    )
    assert code == 0, err

    leases = tmp_path / "leases.json"
    cooldown = tmp_path / "cooldown.json"
    leases.write_text('{"version":1,"leases":[]}\n', encoding="utf-8")
    cooldown.write_text('{"version":1,"markers":[]}\n', encoding="utf-8")
    before_leases = (leases.read_bytes(), leases.stat().st_mtime_ns, leases.stat().st_ino)
    before_cooldown = (cooldown.read_bytes(), cooldown.stat().st_mtime_ns, cooldown.stat().st_ino)
    monkeypatch.chdir(tmp_path)
    code, _out, _err = _run(capsys, ["replay", str(receipt_path), "--policy", allow, "--json"])
    assert code == 0
    assert (leases.read_bytes(), leases.stat().st_mtime_ns, leases.stat().st_ino) == before_leases
    assert (
        cooldown.read_bytes(),
        cooldown.stat().st_mtime_ns,
        cooldown.stat().st_ino,
    ) == before_cooldown


def test_run_policy_denial_preserves_cooldown_bytes(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    topology = load_topology(FRANKENSTEIN)
    store = tmp_path / "state" / "leases.json"
    manager = LeaseManager(store)
    lease = manager.acquire(get_preset(IMAGE_PRESET), topology)
    assert isinstance(lease, Lease)
    assert manager.release(lease.lease_id, reason="seed", healthy=True)
    cooldown = manager.cooldown_path
    before_cooldown = (cooldown.read_bytes(), cooldown.stat().st_mtime_ns, cooldown.stat().st_ino)
    before_store = store.read_bytes()

    deny = _deny_policy(tmp_path)
    receipt_path = tmp_path / "run-denied.json"
    code, out, _err = _run(
        capsys,
        [
            "run",
            IMAGE_PRESET,
            "--topology",
            FRANKENSTEIN,
            "--store",
            str(store),
            "--policy",
            deny,
            "--receipt-out",
            str(receipt_path),
            "--",
            sys.executable,
            "-c",
            "pass",
        ],
    )
    assert code == 2
    assert "POLICY DENIED" in out
    assert (cooldown.read_bytes(), cooldown.stat().st_mtime_ns, cooldown.stat().st_ino) == (
        before_cooldown
    )
    assert store.read_bytes() == before_store
    doc = json.loads(receipt_path.read_text(encoding="utf-8"))
    assert doc["policy_decision"]["allowed"] is False
    assert doc["exit_code"] == 2
    assert doc["emitted_argv"] == []
    assert doc["lease_pre_hash"] is None and doc["lease_post_hash"] is None
    assert len(manager.active_leases()) == 0


def test_run_allowed_writes_receipt_with_lease_hashes(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    allow = _allow_policy(tmp_path)
    store = tmp_path / "state" / "leases.json"
    receipt_path = tmp_path / "run.json"
    code, out, err = _run(
        capsys,
        [
            "run",
            IMAGE_PRESET,
            "--topology",
            FRANKENSTEIN,
            "--store",
            str(store),
            "--policy",
            allow,
            "--receipt-out",
            str(receipt_path),
            "--poll-interval",
            "0.05",
            "--grace",
            "0.2",
            "--",
            sys.executable,
            "-c",
            "pass",
        ],
    )
    assert code == 0, err
    assert "exit=0" in out
    doc = json.loads(receipt_path.read_text(encoding="utf-8"))
    assert doc["engine"] == "llama"
    assert doc["emitted_argv"]
    assert doc["exit_code"] == 0
    assert doc["duration_s"] >= 0.0
    assert doc["policy_decision"]["allowed"] is True
    assert doc["lease_pre_hash"] is not None
    assert doc["lease_post_hash"] is not None
    assert doc["lease_pre_hash"] != doc["lease_post_hash"]
    verified = verify_receipt_file(receipt_path)
    assert verified.ok is True
    assert store.exists()


def test_run_dry_run_policy_and_receipt(capsys: pytest.CaptureFixture[str], tmp_path: Path) -> None:
    deny = _deny_policy(tmp_path)
    store = tmp_path / "state" / "leases.json"
    receipt_path = tmp_path / "dry.json"
    code, out, _err = _run(
        capsys,
        [
            "run",
            IMAGE_PRESET,
            "--topology",
            FRANKENSTEIN,
            "--store",
            str(store),
            "--policy",
            deny,
            "--dry-run",
            "--receipt-out",
            str(receipt_path),
        ],
    )
    assert code == 2
    assert "policy: DENIED" in out
    assert not store.exists()
    doc = json.loads(receipt_path.read_text(encoding="utf-8"))
    assert doc["policy_decision"]["allowed"] is False
    assert doc["exit_code"] == 2

    allow = _allow_policy(tmp_path)
    code, out, _err = _run(
        capsys,
        [
            "run",
            IMAGE_PRESET,
            "--topology",
            FRANKENSTEIN,
            "--store",
            str(store),
            "--policy",
            allow,
            "--dry-run",
            "--json",
            "--receipt-out",
            str(receipt_path),
        ],
    )
    assert code == 0
    payload = json.loads(out)
    assert payload["policy_decision"]["allowed"] is True
    assert not store.exists()


def test_emit_cmd_sdcli_receipt_replays_cleanly(
    capsys: pytest.CaptureFixture[str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    allow = _allow_policy(tmp_path)
    store = str(tmp_path / "state" / "leases.json")
    receipt_path = tmp_path / "sdcli.json"
    code, out, err = _run(
        capsys,
        [
            "emit-cmd",
            IMAGE_PRESET,
            "--topology",
            FRANKENSTEIN,
            "--store",
            store,
            "--policy",
            allow,
            "--engine",
            "sdcli",
            "--receipt-out",
            str(receipt_path),
            "--json",
        ],
    )
    assert code == 0, err
    payload = json.loads(out)
    assert payload["ok"] is True and payload["engine"] == "sdcli"
    doc = json.loads(receipt_path.read_text(encoding="utf-8"))
    assert doc["engine"] == "sdcli"
    assert doc["emitted_argv"][0] == "sd-cli"
    assert doc["emitted_argv"][:3] == ["sd-cli", "-m", "models/image-gguf.gguf"]
    assert not Path(store).exists()

    monkeypatch.chdir(tmp_path)
    code, out, _err = _run(capsys, ["replay", str(receipt_path), "--policy", allow, "--json"])
    assert code == 0
    assert json.loads(out)["drift"] == []


def test_emit_cmd_policy_denied_writes_refusal_receipt(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    deny = _deny_policy(tmp_path)
    store = str(tmp_path / "state" / "leases.json")
    receipt_path = tmp_path / "denied-emit.json"
    code, out, err = _run(
        capsys,
        [
            "emit-cmd",
            IMAGE_PRESET,
            "--topology",
            FRANKENSTEIN,
            "--store",
            store,
            "--policy",
            deny,
            "--receipt-out",
            str(receipt_path),
            "--json",
        ],
    )
    assert code == 2
    payload = json.loads(out)
    assert payload["command_ok"] is True
    assert payload["ok"] is False
    assert payload["command_ok"] is True
    assert payload["policy_decision"]["allowed"] is False
    doc = json.loads(receipt_path.read_text(encoding="utf-8"))
    assert doc["policy_decision"]["allowed"] is False
    assert doc["exit_code"] == 2
    assert doc["emitted_argv"] == []

    # Human mode: stdout stays empty and the denial goes to stderr.
    code, out, err = _run(
        capsys,
        [
            "emit-cmd",
            IMAGE_PRESET,
            "--topology",
            FRANKENSTEIN,
            "--store",
            store,
            "--policy",
            deny,
        ],
    )
    assert code == 2
    assert out == ""
    assert "POLICY DENIED" in err
