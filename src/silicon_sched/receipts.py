"""Tamper-evident signed audit receipts.

Canonical, hash-chained, optionally HMAC- or Ed25519-signed JSON audit
records. They are *not* proof of execution: they are self-attested by the host
that ran the job. Same-host HMAC proves integrity against an attacker who
lacks the shared key; Ed25519 with a key kept off-host (seed file supplied at
signing/anchor time) lets a holder of the pinned public key verify receipts
without trusting the host's software state. Neither scheme protects against a
compromised host while the signing key is present on it, and neither replaces
a transparency log (see ``anchors.py``).

Receipts never contain raw GPU UUIDs, PCI BDFs, home paths, credentials or
prompt text: devices are recorded as stable synthetic ``dev-<8hex>`` aliases,
topology is masked, and argv is scrubbed.
"""

from __future__ import annotations

import contextlib
import fcntl
import hashlib
import hmac
import json
import os
import secrets
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from . import ed25519
from .canonical import (
    canonical_json,
    sanitize_argv,
    sanitize_data,
    sanitize_string,
    sha256_hex,
    stable_alias,
)
from .explain import compute_vram_budget
from .models import PlacementReceipt, Topology, Workload
from .policy import PolicyDecision

SCHEMA_VERSION = "1.1"
SUPPORTED_SCHEMA_VERSIONS = ("1.0", "1.1")
RECEIPT_KEY_ENV = "SILICON_SCHED_RECEIPT_KEY"
ED25519_KEY_ENV = "SILICON_SCHED_RECEIPT_ED25519_KEY_FILE"
PUBLIC_KEY_ENV = "SILICON_SCHED_RECEIPT_PUBLIC_KEY"
SIGNATURE_ALG = "hmac-sha256"
SIGNATURE_ALG_ED25519 = "ed25519"
NO_POLICY_HASH = sha256_hex(canonical_json({"policy": "none"}))
ENGINES = ("llama", "sdcli", "vllm")
REQUIRED_FIELDS = (
    "schema_version",
    "receipt_id",
    "timestamp_utc",
    "prev_receipt_hash",
    "policy_hash",
    "policy_decision",
    "topology_hash",
    "topology_masked",
    "workload",
    "workload_preset",
    "engine",
    "emitted_argv",
    "placement_summary",
    "lease_pre_hash",
    "lease_post_hash",
    "exit_code",
    "duration_s",
    "receipt_hash",
)
REQUIRED_FIELDS_V11 = (*REQUIRED_FIELDS, "seq", "key_id", "fencing_epoch")


class ReceiptError(ValueError):
    """Invalid receipt data or log state."""


@dataclass(frozen=True, slots=True)
class VerifyResult:
    ok: bool
    receipts_checked: int
    signatures_verified: int
    first_hash: str | None
    last_hash: str | None
    errors: tuple[str, ...]
    authenticated: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "authenticated": self.authenticated,
            "receipts_checked": self.receipts_checked,
            "signatures_verified": self.signatures_verified,
            "unsigned_receipts": max(self.receipts_checked - self.signatures_verified, 0),
            "first_hash": self.first_hash,
            "last_hash": self.last_hash,
            "errors": list(self.errors),
        }


def _utc_now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds").replace("+00:00", "Z")


def key_fingerprint(key: str) -> str:
    """Short, non-reversible key identifier (never the key itself)."""
    return sha256_hex("silicon-sched-key-id:" + key)[:16]


def ed25519_key_id(public_key_hex: str) -> str:
    """Short identifier for an Ed25519 public key (fingerprint, never the seed)."""
    return sha256_hex("silicon-sched-ed25519-key-id:" + public_key_hex.lower())[:16]


def masked_topology_record(topology: Topology) -> dict[str, Any]:
    """Masked, replayable topology document (aliases only, PCI hidden)."""
    aliases = {gpu.uuid: stable_alias(gpu.uuid) for gpu in topology.gpus}
    gpus: list[dict[str, Any]] = []
    for gpu in sorted(topology.gpus, key=lambda item: item.uuid):
        record = gpu.to_dict()
        record["uuid"] = aliases[gpu.uuid]
        record["pci_bus_id"] = "masked"
        gpus.append(record)
    p2p: dict[str, str] = {}
    for key in sorted(topology.p2p_matrix):
        first, second = key.split("|", 1)
        aliased_pair = sorted([aliases.get(first, first), aliases.get(second, second)])
        p2p[f"{aliased_pair[0]}|{aliased_pair[1]}"] = topology.p2p_matrix[key]
    return {
        "gpus": gpus,
        "host": topology.host.to_dict(),
        "p2p_matrix": dict(sorted(p2p.items())),
        "timestamp": topology.timestamp,
    }


def topology_from_masked_record(record: Mapping[str, Any]) -> Topology:
    return Topology.from_dict(record)


def topology_hash(topology: Topology) -> str:
    return sha256_hex(canonical_json(masked_topology_record(topology)))


def _summary_score_lookup(receipt: PlacementReceipt) -> dict[str, float]:
    scores: dict[str, float] = {}
    for entry in receipt.score_breakdown:
        uuid_value = entry.get("uuid")
        score = entry.get("score")
        if isinstance(uuid_value, str) and isinstance(score, int | float):
            scores[uuid_value] = float(score)
    return scores


def build_placement_summary(
    topology: Topology,
    workload: Workload,
    receipt: PlacementReceipt,
    *,
    warnings: Sequence[str] = (),
    vram_budget: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    aliases = {gpu.uuid: stable_alias(gpu.uuid) for gpu in topology.gpus}
    scores = _summary_score_lookup(receipt)
    selected_devices: list[dict[str, Any]] = []
    selected_aliases: list[str] = []
    for uuid_value in receipt.selected_uuids:
        gpu = topology.gpu(uuid_value)
        if gpu is None:
            continue
        alias = aliases[uuid_value]
        selected_aliases.append(alias)
        selected_devices.append(
            {
                "alias": alias,
                "name": gpu.name,
                "vendor": gpu.vendor,
                "compute_cap": gpu.compute_cap,
                "score": scores.get(uuid_value),
            }
        )
    breakdown: list[dict[str, Any]] = []
    for entry in receipt.score_breakdown:
        clean = sanitize_data(dict(entry))
        raw_uuid = entry.get("uuid")
        if isinstance(raw_uuid, str):
            clean["uuid"] = aliases.get(raw_uuid, stable_alias(raw_uuid))
        breakdown.append(clean)
    rejected: list[dict[str, Any]] = []
    for entry in receipt.rejected_candidates:
        clean = sanitize_data(dict(entry))
        raw_uuid = entry.get("uuid")
        if isinstance(raw_uuid, str):
            clean["uuid"] = aliases.get(raw_uuid, stable_alias(raw_uuid))
        rejected.append(clean)
    budget = (
        dict(vram_budget)
        if vram_budget is not None
        else compute_vram_budget(workload, topology, receipt.selected_uuids)
    )
    return {
        "ok": receipt.ok,
        "mode": receipt.mode,
        "selected_devices": selected_devices,
        "selected_aliases": selected_aliases,
        "cuda_visible_aliases": selected_aliases,
        "layer_split_ratios": list(receipt.layer_split_ratios),
        "estimated_peak_vram_mib": receipt.estimated_peak_vram_mib,
        "thermal_margin_c": receipt.thermal_margin_c,
        "cpu_offload_recommended": receipt.cpu_offload_recommended,
        "cpu_offload_note": sanitize_string(receipt.cpu_offload_note),
        "vram_budget": budget,
        "warnings": [sanitize_string(str(warning)) for warning in warnings],
        "score_breakdown": breakdown,
        "rejected_candidates": rejected,
        "advice": sanitize_string(receipt.advice),
    }


def compute_receipt_hash(receipt: Mapping[str, Any]) -> str:
    body = {
        key: value for key, value in receipt.items() if key not in ("receipt_hash", "signature")
    }
    return sha256_hex(canonical_json(body))


def compute_signature(receipt: Mapping[str, Any], key: str) -> str:
    body = {key_name: value for key_name, value in receipt.items() if key_name != "signature"}
    return hmac.new(
        key.encode("utf-8"), canonical_json(body).encode("utf-8"), hashlib.sha256
    ).hexdigest()


def signing_key_from_env(env_var: str = RECEIPT_KEY_ENV) -> str | None:
    value = os.environ.get(env_var)
    return value if value else None


def ed25519_seed_from_env(env_var: str = ED25519_KEY_ENV) -> bytes | None:
    """Load an Ed25519 seed from the file named by ``env_var`` (fail closed)."""
    value = os.environ.get(env_var)
    if not value:
        return None
    try:
        return ed25519.load_seed_file(value)
    except ed25519.Ed25519Error as exc:
        raise ReceiptError(f"invalid Ed25519 signing key: {exc}") from exc


def public_key_from_env(env_var: str = PUBLIC_KEY_ENV) -> str | None:
    value = os.environ.get(env_var)
    return value.strip().lower() if value else None


def sign_receipt(
    receipt: Mapping[str, Any],
    key: str | None = None,
    *,
    ed25519_seed: bytes | str | None = None,
) -> dict[str, Any]:
    """Sign a receipt with Ed25519 (``ed25519_seed``) or HMAC-SHA256 (``key``).

    Ed25519 signs the canonical JSON of the receipt without its ``signature``
    field. The signature embeds the public key so a verifier can detect key
    substitution; only verification with a pinned public key counts as
    authenticated.
    """
    if ed25519_seed is not None:
        try:
            seed = (
                ed25519.seed_from_hex(ed25519_seed)
                if isinstance(ed25519_seed, str)
                else ed25519_seed
            )
            public_hex = ed25519.public_key_hex(seed)
        except ed25519.Ed25519Error as exc:
            raise ReceiptError(f"invalid Ed25519 seed: {exc}") from exc
        signed = dict(receipt)
        key_id = ed25519_key_id(public_hex)
        signed["key_id"] = key_id
        signed.pop("signature", None)
        signed["receipt_hash"] = compute_receipt_hash(signed)
        message = canonical_json(signed).encode("utf-8")
        signature_hex = ed25519.sign(seed, message).hex()
        signed["signature"] = {
            "alg": SIGNATURE_ALG_ED25519,
            "value": signature_hex,
            "key_id": key_id,
            "public_key": public_hex,
        }
        return signed
    if key is None:
        raise ReceiptError("sign_receipt requires key or ed25519_seed")
    signed = dict(receipt)
    key_id = key_fingerprint(key)
    signed["key_id"] = key_id
    signed.pop("signature", None)
    signed["receipt_hash"] = compute_receipt_hash(signed)
    signed["signature"] = {
        "alg": SIGNATURE_ALG,
        "value": compute_signature(signed, key),
        "key_id": key_id,
    }
    return signed


def build_receipt(
    *,
    topology: Topology,
    workload: Workload,
    receipt: PlacementReceipt,
    engine: str,
    emitted_argv: Sequence[str] = (),
    policy_decision: PolicyDecision | None = None,
    warnings: Sequence[str] = (),
    lease_pre_hash: str | None = None,
    lease_post_hash: str | None = None,
    exit_code: int = 0,
    duration_s: float = 0.0,
    timestamp_utc: str | None = None,
    receipt_id: str | None = None,
    prev_receipt_hash: str | None = None,
    vram_budget: Mapping[str, Any] | None = None,
    seq: int = 1,
    key_id: str | None = None,
    fencing_epoch: int | None = None,
    containment: Mapping[str, Any] | None = None,
    binary: Mapping[str, Any] | None = None,
    wait_status: Mapping[str, Any] | None = None,
    port: int | None = None,
) -> dict[str, Any]:
    """Build a complete, hashed receipt document (unsigned until signing)."""
    if engine not in ENGINES:
        raise ReceiptError(f"engine must be one of {ENGINES}, got {engine!r}")
    if seq < 0:
        raise ReceiptError("seq must be >= 0")
    masked = masked_topology_record(topology)
    decision = (
        policy_decision.to_dict()
        if policy_decision is not None
        else {"allowed": True, "violations": [], "policy_hash": NO_POLICY_HASH}
    )
    doc: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "seq": int(seq),
        "fencing_epoch": fencing_epoch,
        "receipt_id": receipt_id or f"rcpt-{uuid.uuid4().hex[:16]}",
        "timestamp_utc": timestamp_utc or _utc_now(),
        "prev_receipt_hash": prev_receipt_hash,
        "key_id": key_id,
        "policy_hash": str(decision["policy_hash"]),
        "policy_decision": sanitize_data(decision),
        "topology_hash": sha256_hex(canonical_json(masked)),
        "topology_masked": masked,
        "workload": sanitize_data(workload.to_dict()),
        "workload_preset": workload.id,
        "engine": engine,
        "emitted_argv": sanitize_argv(emitted_argv),
        "placement_summary": build_placement_summary(
            topology,
            workload,
            receipt,
            warnings=warnings,
            vram_budget=vram_budget,
        ),
        "lease_pre_hash": lease_pre_hash,
        "lease_post_hash": lease_post_hash,
        "exit_code": int(exit_code),
        "duration_s": round(float(duration_s), 3),
    }
    if containment is not None:
        doc["containment"] = sanitize_data(dict(containment))
    if binary is not None:
        doc["binary"] = sanitize_data(dict(binary))
    if wait_status is not None:
        doc["wait_status"] = sanitize_data(dict(wait_status))
    if port is not None:
        doc["port"] = int(port)
    doc["receipt_hash"] = compute_receipt_hash(doc)
    return doc


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_name = f".{path.name}.{os.getpid()}.{secrets.token_hex(4)}.tmp"
    tmp_path = path.with_name(tmp_name)
    fd = os.open(tmp_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_CLOEXEC, 0o600)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        with contextlib.suppress(OSError):
            tmp_path.unlink(missing_ok=True)
        raise
    with contextlib.suppress(OSError):
        dir_fd = os.open(path.parent, os.O_RDONLY | os.O_CLOEXEC)
        try:
            os.fsync(dir_fd)
        finally:
            os.close(dir_fd)


def write_receipt_file(
    path: str | Path,
    receipt: Mapping[str, Any],
    *,
    key: str | None = None,
    env_var: str = RECEIPT_KEY_ENV,
) -> dict[str, Any]:
    """Write one receipt as a single JSON document (0600, atomic replace)."""
    data = dict(receipt)
    data.setdefault("schema_version", SCHEMA_VERSION)
    if data.get("schema_version") == SCHEMA_VERSION:
        data.setdefault("seq", 1)
        data.setdefault("key_id", None)
        data.setdefault("fencing_epoch", None)
    data["receipt_hash"] = compute_receipt_hash(data)
    signing_key = key if key is not None else signing_key_from_env(env_var)
    if signing_key is not None and not data.get("signature"):
        data = sign_receipt(data, signing_key)
    required = (
        REQUIRED_FIELDS_V11 if data.get("schema_version") == SCHEMA_VERSION else REQUIRED_FIELDS
    )
    missing = [field for field in required if field not in data]
    if missing:
        raise ReceiptError(f"receipt missing required field(s): {', '.join(missing)}")
    _atomic_write_text(Path(path), canonical_json(data) + "\n")
    return data


def _validate_existing_log(existing: Sequence[Mapping[str, Any]]) -> str | None:
    """Validate hash chain + seq of an existing log; return the last hash."""
    expected_prev: str | None = None
    for index, item in enumerate(existing):
        stored = item.get("receipt_hash")
        computed = compute_receipt_hash(item)
        if not isinstance(stored, str) or not hmac.compare_digest(stored, computed):
            raise ReceiptError(
                f"existing receipt log is corrupt or tampered at line {index + 1} (hash mismatch)"
            )
        prev_value = item.get("prev_receipt_hash")
        if index == 0:
            if prev_value is not None:
                raise ReceiptError(
                    "existing receipt log is corrupt or tampered at line 1 "
                    "(first receipt has non-null prev_receipt_hash)"
                )
        elif prev_value != expected_prev:
            raise ReceiptError(
                f"existing receipt log is corrupt or tampered at line {index + 1} (broken chain)"
            )
        seq_value = item.get("seq")
        if seq_value is not None and seq_value != index + 1:
            raise ReceiptError(
                "existing receipt log is corrupt or tampered at line "
                f"{index + 1} (unexpected seq {seq_value!r}, expected {index + 1})"
            )
        expected_prev = computed
    return str(existing[-1]["receipt_hash"]) if existing else None


class ReceiptLog:
    """Append-only JSONL receipt log (O_APPEND under flock, hash chained, 0600)."""

    def __init__(
        self,
        path: str | Path,
        *,
        key_env: str = RECEIPT_KEY_ENV,
        ed25519_key_env: str = ED25519_KEY_ENV,
    ) -> None:
        self.path = Path(path)
        self.lock_path = self.path.with_name(f"{self.path.name}.lock")
        self.key_env = key_env
        self.ed25519_key_env = ed25519_key_env

    def read_receipts(self) -> list[dict[str, Any]]:
        return _parse_log_file(self.path)

    def append(
        self,
        receipt: Mapping[str, Any],
        *,
        signing_key: str | None = None,
        ed25519_seed: bytes | None = None,
    ) -> dict[str, Any]:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        lock_fd = os.open(self.lock_path, os.O_CREAT | os.O_RDWR | os.O_CLOEXEC, 0o600)
        try:
            fcntl.flock(lock_fd, fcntl.LOCK_EX)
            try:
                if os.stat(self.lock_path).st_ino != os.fstat(lock_fd).st_ino:
                    raise ReceiptError("receipt log lock file was replaced; refusing to append")
            except FileNotFoundError as exc:
                raise ReceiptError("receipt log lock file vanished; refusing to append") from exc
            existing = _parse_log_file(self.path)
            prev_hash = _validate_existing_log(existing)
            next_seq = len(existing) + 1
            data = dict(receipt)
            data["schema_version"] = SCHEMA_VERSION
            data["seq"] = next_seq
            data["prev_receipt_hash"] = prev_hash
            data["key_id"] = None
            data.setdefault("fencing_epoch", None)
            data.pop("signature", None)
            data["receipt_hash"] = compute_receipt_hash(data)
            signing_seed_effective = (
                ed25519_seed
                if ed25519_seed is not None
                else ed25519_seed_from_env(self.ed25519_key_env)
            )
            if signing_seed_effective is not None:
                data = sign_receipt(data, ed25519_seed=signing_seed_effective)
            else:
                signing_key_effective = (
                    signing_key if signing_key is not None else signing_key_from_env(self.key_env)
                )
                if signing_key_effective is not None:
                    data = sign_receipt(data, signing_key_effective)
            missing = [field for field in REQUIRED_FIELDS_V11 if field not in data]
            if missing:
                raise ReceiptError(f"receipt missing required field(s): {', '.join(missing)}")
            existing_text = self.path.read_text(encoding="utf-8") if self.path.exists() else ""
            prefix = "\n" if existing_text and not existing_text.endswith("\n") else ""
            payload = (prefix + canonical_json(data) + "\n").encode("utf-8")
            fd = os.open(
                self.path,
                os.O_WRONLY | os.O_CREAT | os.O_APPEND | os.O_CLOEXEC,
                0o600,
            )
            try:
                if os.fstat(fd).st_size == 0:
                    with contextlib.suppress(OSError):
                        os.fchmod(fd, 0o600)
                view = memoryview(payload)
                while view:
                    written = os.write(fd, view)
                    view = view[written:]
                os.fsync(fd)
            finally:
                os.close(fd)
            return data
        finally:
            os.close(lock_fd)


def _parse_log_file(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    try:
        raw = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ReceiptError(f"cannot read receipt log: {exc}") from exc
    receipts: list[dict[str, Any]] = []
    for index, line in enumerate(raw.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ReceiptError(f"receipt log line {index} is invalid JSON: {exc}") from exc
        if not isinstance(item, dict):
            raise ReceiptError(f"receipt log line {index} is not a JSON object")
        receipts.append(item)
    return receipts


def verify_receipts(
    receipts: Sequence[Mapping[str, Any]],
    *,
    key: str | None = None,
    public_key: str | None = None,
    require_first_prev_none: bool = True,
    require_signature: bool = False,
    expected_count: int | None = None,
    expected_tail_hash: str | None = None,
) -> VerifyResult:
    """Verify hashes, chain continuity, seq, signatures and optional anchors.

    HMAC signatures verify with ``key``; Ed25519 signatures verify only with a
    pinned ``public_key`` (the key embedded in the receipt is checked against
    it, but never trusted on its own).
    """
    errors: list[str] = []
    checked = 0
    signatures_verified = 0
    first_hash: str | None = None
    last_hash: str | None = None
    expected_prev: str | None = None
    pinned_public: str | None = None
    if public_key is not None:
        candidate = public_key.strip().lower()
        if len(candidate) == 64 and all(ch in "0123456789abcdef" for ch in candidate):
            pinned_public = candidate
        else:
            errors.append("pinned public key is malformed (expected 64 hex characters)")
    for index, item in enumerate(receipts):
        checked += 1
        if not isinstance(item, Mapping):
            errors.append(f"receipt {index}: not a JSON object")
            continue
        schema = item.get("schema_version")
        if schema not in SUPPORTED_SCHEMA_VERSIONS:
            errors.append(f"receipt {index}: unsupported schema_version {schema!r}")
        required = REQUIRED_FIELDS_V11 if schema == SCHEMA_VERSION else REQUIRED_FIELDS
        missing = [field for field in required if field not in item]
        if missing:
            errors.append(f"receipt {index}: missing required field(s): {', '.join(missing)}")
        stored = item.get("receipt_hash")
        computed = compute_receipt_hash(dict(item))
        if not isinstance(stored, str) or len(stored) != 64:
            errors.append(f"receipt {index}: receipt_hash missing or malformed")
        elif not hmac.compare_digest(stored, computed):
            errors.append(f"receipt {index}: receipt_hash mismatch (tampered content)")
        prev_value = item.get("prev_receipt_hash")
        if index == 0:
            if require_first_prev_none and prev_value is not None:
                errors.append(
                    f"receipt {index}: prev_receipt_hash must be null for the first receipt"
                )
        elif prev_value != expected_prev:
            errors.append(
                f"receipt {index}: broken hash chain (prev_receipt_hash does not match previous receipt)"
            )
        if "seq" in item:
            seq_value = item.get("seq")
            if isinstance(seq_value, bool) or not isinstance(seq_value, int):
                errors.append(f"receipt {index}: seq must be an integer")
            elif seq_value != index + 1:
                errors.append(
                    f"receipt {index}: unexpected seq {seq_value} (expected {index + 1}); "
                    "possible truncation or reordering"
                )
        expected_prev = computed
        signature = item.get("signature")
        if signature is not None:
            if not isinstance(signature, Mapping):
                errors.append(f"receipt {index}: malformed signature field")
            elif signature.get("alg") == SIGNATURE_ALG:
                if not isinstance(signature.get("value"), str):
                    errors.append(f"receipt {index}: malformed signature field")
                elif key is None:
                    errors.append(
                        f"receipt {index}: signature present but no verification key available"
                    )
                else:
                    expected_sig = compute_signature(dict(item), key)
                    if not hmac.compare_digest(str(signature.get("value")), expected_sig):
                        errors.append(f"receipt {index}: HMAC signature mismatch")
                    else:
                        signatures_verified += 1
            elif signature.get("alg") == SIGNATURE_ALG_ED25519:
                sig_value = signature.get("value")
                embedded_public = signature.get("public_key")
                if not isinstance(sig_value, str) or not isinstance(embedded_public, str):
                    errors.append(f"receipt {index}: malformed Ed25519 signature field")
                elif pinned_public is None:
                    errors.append(
                        f"receipt {index}: Ed25519 signature present but no pinned public key "
                        "available (--public-key / SILICON_SCHED_RECEIPT_PUBLIC_KEY)"
                    )
                elif not hmac.compare_digest(embedded_public.strip().lower(), pinned_public):
                    errors.append(
                        f"receipt {index}: Ed25519 public key mismatch "
                        "(receipt signed by a different key)"
                    )
                else:
                    body = {
                        key_name: value
                        for key_name, value in item.items()
                        if key_name != "signature"
                    }
                    message = canonical_json(body).encode("utf-8")
                    try:
                        signature_ok = ed25519.verify(
                            bytes.fromhex(pinned_public),
                            message,
                            bytes.fromhex(sig_value),
                        )
                    except ValueError:
                        signature_ok = False
                    if signature_ok:
                        signatures_verified += 1
                    else:
                        errors.append(f"receipt {index}: Ed25519 signature mismatch")
            else:
                errors.append(f"receipt {index}: malformed signature field")
        elif require_signature:
            errors.append(f"receipt {index}: unsigned receipt (require-signature is set)")
        if first_hash is None and isinstance(stored, str):
            first_hash = stored
        last_hash = computed
    if checked == 0:
        errors.append("no receipts found")
    if expected_count is not None and checked != expected_count:
        errors.append(
            f"receipt count mismatch: expected {expected_count}, found {checked} "
            "(possible tail truncation or extra entries)"
        )
    if (
        expected_tail_hash is not None
        and last_hash is not None
        and not hmac.compare_digest(last_hash, expected_tail_hash)
    ):
        errors.append("tail hash mismatch: expected tail hash does not match last receipt")
    authenticated = checked > 0 and signatures_verified == checked
    if require_signature and not authenticated:
        errors.append("not authenticated: require-signature set and not every receipt verified")
    return VerifyResult(
        ok=not errors,
        receipts_checked=checked,
        signatures_verified=signatures_verified,
        first_hash=first_hash,
        last_hash=last_hash,
        errors=tuple(dict.fromkeys(errors)),
        authenticated=authenticated,
    )


def verify_receipt_file(
    path: str | Path,
    *,
    key: str | None = None,
    key_env: str = RECEIPT_KEY_ENV,
    public_key: str | None = None,
    public_key_env: str = PUBLIC_KEY_ENV,
    require_signature: bool = False,
    expected_count: int | None = None,
    expected_tail_hash: str | None = None,
) -> VerifyResult:
    """Verify a single JSON receipt file or a JSONL receipt log."""
    receipt_path = Path(path)
    raw_text = receipt_path.read_text(encoding="utf-8")
    effective_key = key if key is not None else signing_key_from_env(key_env)
    effective_public = public_key if public_key is not None else public_key_from_env(public_key_env)
    stripped = raw_text.strip()
    verify_kwargs: dict[str, Any] = {
        "key": effective_key,
        "public_key": effective_public,
        "require_signature": require_signature,
        "expected_count": expected_count,
        "expected_tail_hash": expected_tail_hash,
    }
    if not stripped:
        return VerifyResult(
            ok=False,
            receipts_checked=0,
            signatures_verified=0,
            first_hash=None,
            last_hash=None,
            errors=("no receipts found",),
        )
    receipts: list[Mapping[str, Any]] = []
    parse_errors: list[str] = []
    try:
        single = json.loads(stripped)
    except json.JSONDecodeError:
        for index, line in enumerate(raw_text.splitlines(), start=1):
            if not line.strip():
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError as exc:
                parse_errors.append(f"receipt {index}: invalid JSON ({exc.msg})")
                continue
            if not isinstance(item, Mapping):
                parse_errors.append(f"receipt {index}: not a JSON object")
                continue
            receipts.append(item)
        if parse_errors:
            return VerifyResult(
                ok=False,
                receipts_checked=len(receipts) + len(parse_errors),
                signatures_verified=0,
                first_hash=None,
                last_hash=None,
                errors=tuple(parse_errors),
            )
        return verify_receipts(receipts, require_first_prev_none=True, **verify_kwargs)
    if isinstance(single, Mapping):
        return verify_receipts(
            [single],
            require_first_prev_none=receipt_path.suffix == ".jsonl",
            **verify_kwargs,
        )
    if isinstance(single, list):
        items = [entry for entry in single if isinstance(entry, Mapping)]
        if len(items) != len(single):
            return VerifyResult(
                ok=False,
                receipts_checked=len(single),
                signatures_verified=0,
                first_hash=None,
                last_hash=None,
                errors=("receipt list contains non-object entries",),
            )
        return verify_receipts(items, require_first_prev_none=True, **verify_kwargs)
    return VerifyResult(
        ok=False,
        receipts_checked=1,
        signatures_verified=0,
        first_hash=None,
        last_hash=None,
        errors=("receipt must be a JSON object or JSONL log",),
    )


def lease_state_hash(store_path: str | Path) -> str:
    """Opaque hash of the lease store file state (safe to record in receipts)."""
    path = Path(store_path)
    if not path.exists():
        return sha256_hex(b"")
    try:
        return sha256_hex(path.read_bytes())
    except OSError:
        return sha256_hex(b"")
