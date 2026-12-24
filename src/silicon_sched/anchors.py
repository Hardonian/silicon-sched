"""Append-only transparency anchors for receipt logs (v0.9).

An anchor is a small signed JSONL record that pins the receipt count and hash
chain tail at a point in time. Keeping a copy of the anchors file off-host (or
publishing it) turns tail truncation and history rewrites of the receipt log
into detectable events: verification checks every anchor's prefix tail against
the log and rejects logs shorter than the newest anchor.

Anchors are unauthenticated unless signed with an Ed25519 key whose public key
the verifier pins; an unsigned anchor still detects accidental truncation but
not an attacker who can rewrite both files.
"""

from __future__ import annotations

import contextlib
import fcntl
import json
import os
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from . import ed25519
from .canonical import canonical_json
from .receipts import (
    SIGNATURE_ALG_ED25519,
    compute_receipt_hash,
    ed25519_key_id,
)

ANCHOR_SCHEMA_VERSION = "1"
ANCHOR_REQUIRED_FIELDS = (
    "schema_version",
    "seq",
    "timestamp_utc",
    "receipt_count",
    "tail_hash",
)


class AnchorError(ValueError):
    """Invalid anchor file or log state."""


def _utc_now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds").replace("+00:00", "Z")


def default_anchors_path(log_path: str | Path) -> Path:
    log = Path(log_path)
    return log.with_name(f"{log.name}.anchors.jsonl")


def load_log_receipts(path: str | Path) -> list[dict[str, Any]]:
    """Load receipt documents from a JSON receipt, list, or JSONL log."""
    log_path = Path(path)
    try:
        raw = log_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise AnchorError(f"cannot read receipt log: {exc}") from exc
    stripped = raw.strip()
    if not stripped:
        return []
    try:
        single = json.loads(stripped)
    except json.JSONDecodeError:
        documents: list[dict[str, Any]] = []
        for index, line in enumerate(raw.splitlines(), start=1):
            if not line.strip():
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError as exc:
                raise AnchorError(f"receipt line {index}: invalid JSON ({exc.msg})") from exc
            if not isinstance(item, dict):
                raise AnchorError(f"receipt line {index}: not a JSON object") from None
            documents.append(item)
        return documents
    if isinstance(single, dict):
        return [single]
    if isinstance(single, list) and all(isinstance(item, dict) for item in single):
        return list(single)
    raise AnchorError("receipt log must be a JSON object, list of objects, or JSONL")


def _check_chain(receipts: list[dict[str, Any]]) -> list[str]:
    errors: list[str] = []
    expected_prev: str | None = None
    for index, item in enumerate(receipts):
        stored = item.get("receipt_hash")
        computed = compute_receipt_hash(item)
        if not isinstance(stored, str) or len(stored) != 64:
            errors.append(f"receipt {index}: receipt_hash missing or malformed")
        elif stored != computed:
            errors.append(f"receipt {index}: receipt_hash mismatch (tampered content)")
        prev = item.get("prev_receipt_hash")
        if index == 0:
            if prev is not None:
                errors.append(
                    f"receipt {index}: prev_receipt_hash must be null for the first receipt"
                )
        elif prev != expected_prev:
            errors.append(f"receipt {index}: broken hash chain")
        seq_value = item.get("seq")
        if "seq" in item and (
            isinstance(seq_value, bool) or not isinstance(seq_value, int) or seq_value != index + 1
        ):
            errors.append(f"receipt {index}: unexpected seq {seq_value!r} (expected {index + 1})")
        expected_prev = computed
    return errors


def _prefix_tail_hash(receipts: list[dict[str, Any]], count: int) -> str | None:
    if count <= 0 or count > len(receipts):
        return None
    return str(receipts[count - 1].get("receipt_hash"))


def _parse_anchors(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    try:
        raw = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise AnchorError(f"cannot read anchors file: {exc}") from exc
    anchors: list[dict[str, Any]] = []
    for index, line in enumerate(raw.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError as exc:
            raise AnchorError(f"anchor line {index}: invalid JSON ({exc.msg})") from exc
        if not isinstance(item, dict):
            raise AnchorError(f"anchor line {index}: not a JSON object")
        anchors.append(item)
    return anchors


def _anchor_signature_message(anchor: Mapping[str, Any]) -> bytes:
    body = {key: value for key, value in anchor.items() if key != "signature"}
    return canonical_json(body).encode("utf-8")


def create_anchor(
    log_path: str | Path,
    anchors_path: str | Path | None = None,
    *,
    seed: bytes | None = None,
    timestamp_utc: str | None = None,
) -> dict[str, Any]:
    """Append an anchor of the log's current tail; returns the anchor record."""
    receipts = load_log_receipts(log_path)
    if not receipts:
        raise AnchorError("cannot anchor an empty receipt log")
    chain_errors = _check_chain(receipts)
    if chain_errors:
        raise AnchorError("refusing to anchor a broken receipt log: " + "; ".join(chain_errors))
    target = Path(anchors_path) if anchors_path is not None else default_anchors_path(log_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    lock_path = target.with_name(f"{target.name}.lock")
    lock_fd = os.open(lock_path, os.O_CREAT | os.O_RDWR | os.O_CLOEXEC, 0o600)
    try:
        fcntl.flock(lock_fd, fcntl.LOCK_EX)
        existing = _parse_anchors(target)
        if existing:
            last = existing[-1]
            last_seq = last.get("seq")
            last_count = last.get("receipt_count")
            if isinstance(last_seq, bool) or not isinstance(last_seq, int):
                raise AnchorError("existing anchors file has a malformed last seq")
            if isinstance(last_count, bool) or not isinstance(last_count, int):
                raise AnchorError("existing anchors file has a malformed last receipt_count")
            if len(receipts) < last_count:
                raise AnchorError(
                    f"refusing to anchor: receipt log has {len(receipts)} receipts, "
                    f"newest anchor expects {last_count} (log truncated?)"
                )
            previous_tail = _prefix_tail_hash(receipts, last_count)
            if previous_tail != last.get("tail_hash"):
                raise AnchorError(
                    "refusing to anchor: receipt log tail no longer matches the newest anchor "
                    "(history rewritten?)"
                )
            next_seq = last_seq + 1
        else:
            next_seq = 1
        anchor: dict[str, Any] = {
            "schema_version": ANCHOR_SCHEMA_VERSION,
            "seq": next_seq,
            "timestamp_utc": timestamp_utc or _utc_now(),
            "receipt_count": len(receipts),
            "tail_hash": str(receipts[-1]["receipt_hash"]),
        }
        if seed is not None:
            public_hex = ed25519.public_key_hex(seed)
            key_id = ed25519_key_id(public_hex)
            signature_hex = ed25519.sign(seed, _anchor_signature_message(anchor)).hex()
            anchor["signature"] = {
                "alg": SIGNATURE_ALG_ED25519,
                "value": signature_hex,
                "key_id": key_id,
                "public_key": public_hex,
            }
        existing_text = target.read_text(encoding="utf-8") if target.exists() else ""
        prefix = "\n" if existing_text and not existing_text.endswith("\n") else ""
        payload = (prefix + canonical_json(anchor) + "\n").encode("utf-8")
        fd = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_APPEND | os.O_CLOEXEC, 0o600)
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
        return anchor
    finally:
        os.close(lock_fd)


def verify_anchors(
    log_path: str | Path,
    anchors_path: str | Path | None = None,
    *,
    public_key: str | None = None,
    require_signature: bool = False,
) -> dict[str, Any]:
    """Verify anchors against the log: prefix tails, truncation and signatures."""
    receipts = load_log_receipts(log_path)
    target = Path(anchors_path) if anchors_path is not None else default_anchors_path(log_path)
    anchors = _parse_anchors(target)
    errors: list[str] = []
    errors.extend(f"log: {message}" for message in _check_chain(receipts))
    pinned: str | None = None
    if public_key is not None:
        candidate = public_key.strip().lower()
        if len(candidate) == 64 and all(ch in "0123456789abcdef" for ch in candidate):
            pinned = candidate
        else:
            errors.append("pinned public key is malformed (expected 64 hex characters)")
    signatures_verified = 0
    if not anchors:
        errors.append("no anchors found")
    last_count = 0
    last_tail: str | None = None
    for index, anchor in enumerate(anchors):
        missing = [field for field in ANCHOR_REQUIRED_FIELDS if field not in anchor]
        if missing:
            errors.append(f"anchor {index}: missing required field(s): {', '.join(missing)}")
            continue
        if anchor.get("schema_version") != ANCHOR_SCHEMA_VERSION:
            errors.append(
                f"anchor {index}: unsupported schema_version {anchor.get('schema_version')!r}"
            )
        seq_value = anchor.get("seq")
        if isinstance(seq_value, bool) or not isinstance(seq_value, int) or seq_value != index + 1:
            errors.append(f"anchor {index}: unexpected seq {seq_value!r} (expected {index + 1})")
        count_value = anchor.get("receipt_count")
        if isinstance(count_value, bool) or not isinstance(count_value, int) or count_value < 1:
            errors.append(f"anchor {index}: receipt_count must be a positive integer")
            continue
        if count_value < last_count:
            errors.append(f"anchor {index}: receipt_count regressed ({count_value} < {last_count})")
        tail_value = anchor.get("tail_hash")
        if not isinstance(tail_value, str) or len(tail_value) != 64:
            errors.append(f"anchor {index}: tail_hash missing or malformed")
        elif count_value <= len(receipts):
            expected_tail = _prefix_tail_hash(receipts, count_value)
            if expected_tail != tail_value:
                errors.append(
                    f"anchor {index} (seq {seq_value}): tail hash mismatch at receipt "
                    f"{count_value} (log truncated or rewritten)"
                )
        last_count = max(last_count, count_value)
        last_tail = tail_value if isinstance(tail_value, str) else last_tail
        signature = anchor.get("signature")
        if signature is None:
            if require_signature:
                errors.append(f"anchor {index}: unsigned anchor (require-signature is set)")
            continue
        if not isinstance(signature, Mapping):
            errors.append(f"anchor {index}: malformed signature field")
            continue
        if signature.get("alg") != SIGNATURE_ALG_ED25519:
            errors.append(f"anchor {index}: unsupported signature algorithm")
            continue
        sig_value = signature.get("value")
        embedded_public = signature.get("public_key")
        if not isinstance(sig_value, str) or not isinstance(embedded_public, str):
            errors.append(f"anchor {index}: malformed Ed25519 signature field")
        elif pinned is None:
            errors.append(
                f"anchor {index}: Ed25519 signature present but no pinned public key "
                "available (--public-key / SILICON_SCHED_RECEIPT_PUBLIC_KEY)"
            )
        elif embedded_public.strip().lower() != pinned:
            errors.append(f"anchor {index}: Ed25519 public key mismatch")
        else:
            try:
                signature_ok = ed25519.verify(
                    bytes.fromhex(pinned),
                    _anchor_signature_message(anchor),
                    bytes.fromhex(sig_value),
                )
            except ValueError:
                signature_ok = False
            if signature_ok:
                signatures_verified += 1
            else:
                errors.append(f"anchor {index}: Ed25519 signature mismatch")
    if anchors:
        if len(receipts) < last_count:
            errors.append(
                f"log truncated: newest anchor expects at least {last_count} receipts, "
                f"found {len(receipts)}"
            )
        unanchored = max(len(receipts) - last_count, 0)
        authenticated = signatures_verified == len(anchors) and bool(anchors)
    else:
        unanchored = len(receipts)
        authenticated = False
    return {
        "ok": not errors,
        "authenticated": authenticated,
        "anchors_checked": len(anchors),
        "signatures_verified": signatures_verified,
        "receipts_checked": len(receipts),
        "anchored_count": last_count,
        "unanchored_receipts": unanchored,
        "last_anchor_tail": last_tail,
        "errors": list(dict.fromkeys(errors)),
    }


def list_anchors(anchors_path: str | Path) -> list[dict[str, Any]]:
    """Return parsed anchor records (raises AnchorError if malformed)."""
    return _parse_anchors(Path(anchors_path))
