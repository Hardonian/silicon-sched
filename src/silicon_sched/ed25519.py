"""Pure-stdlib Ed25519 (RFC 8032) for receipt signing and verification.

This is a compact reference implementation of Ed25519 (extended twisted
Edwards coordinates, SHA-512) used to sign audit receipts and transparency
anchors with a key that can be kept off-host. It is not constant-time and is
not a general-purpose cryptography library: signing happens explicitly in the
local CLI, and verification operates on public data. Correctness is pinned to
the RFC 8032 test vectors in the test suite.
"""

from __future__ import annotations

import hashlib
import os
import secrets
from pathlib import Path

P = 2**255 - 19
L = 2**252 + 27742317777372353535851937790883648493
D = (-121665 * pow(121666, P - 2, P)) % P
SQRT_M1 = pow(2, (P - 1) // 4, P)
Point = tuple[int, int, int, int]


class Ed25519Error(ValueError):
    """Invalid Ed25519 key, seed or signature encoding."""


def _recover_x(y: int, sign: int) -> int | None:
    if y >= P:
        return None
    x2 = (y * y - 1) * pow(D * y * y + 1, P - 2, P) % P
    if x2 == 0:
        return 0 if sign == 0 else None
    x = pow(x2, (P + 3) // 8, P)
    if (x * x - x2) % P != 0:
        x = x * SQRT_M1 % P
    if (x * x - x2) % P != 0:
        return None
    if (x & 1) != sign:
        x = P - x
    return x


_BY = 4 * pow(5, P - 2, P) % P
_BX = _recover_x(_BY, 0)
if _BX is None:  # pragma: no cover - mathematical constant, never fails
    raise Ed25519Error("failed to derive Ed25519 base point")
B: Point = (_BX, _BY, 1, (_BX * _BY) % P)
IDENTITY: Point = (0, 1, 1, 0)


def _point_add(first: Point, second: Point) -> Point:
    x1, y1, z1, t1 = first
    x2, y2, z2, t2 = second
    a = (y1 - x1) * (y2 - x2) % P
    b = (y1 + x1) * (y2 + x2) % P
    c = 2 * t1 * t2 * D % P
    d = 2 * z1 * z2 % P
    e = (b - a) % P
    f = (d - c) % P
    g = (d + c) % P
    h = (b + a) % P
    return (e * f % P, g * h % P, f * g % P, e * h % P)


def _point_mul(scalar: int, point: Point) -> Point:
    result = IDENTITY
    addend = point
    while scalar:
        if scalar & 1:
            result = _point_add(result, addend)
        addend = _point_add(addend, addend)
        scalar >>= 1
    return result


def _point_equal(first: Point, second: Point) -> bool:
    if (first[0] * second[2] - second[0] * first[2]) % P != 0:
        return False
    return (first[1] * second[2] - second[1] * first[2]) % P == 0


def _point_compress(point: Point) -> bytes:
    z_inv = pow(point[2], P - 2, P)
    x = point[0] * z_inv % P
    y = point[1] * z_inv % P
    return int.to_bytes(y | ((x & 1) << 255), 32, "little")


def _point_decompress(data: bytes) -> Point | None:
    if len(data) != 32:
        return None
    raw = int.from_bytes(data, "little")
    sign = raw >> 255
    y = raw & ((1 << 255) - 1)
    x = _recover_x(y, sign)
    if x is None:
        return None
    return (x, y, 1, x * y % P)


def _secret_expand(seed: bytes) -> tuple[int, bytes]:
    digest = hashlib.sha512(seed).digest()
    scalar = int.from_bytes(digest[:32], "little")
    scalar &= (1 << 254) - 8
    scalar |= 1 << 254
    return scalar, digest[32:]


def generate_seed() -> bytes:
    """Return 32 fresh random bytes suitable as an Ed25519 seed."""
    return secrets.token_bytes(32)


def seed_from_hex(text: str) -> bytes:
    raw = text.strip()
    if len(raw) != 64:
        raise Ed25519Error("Ed25519 seed must be 64 hex characters (32 bytes)")
    try:
        seed = bytes.fromhex(raw)
    except ValueError as exc:
        raise Ed25519Error("Ed25519 seed is not valid hex") from exc
    if len(seed) != 32:
        raise Ed25519Error("Ed25519 seed must decode to 32 bytes")
    return seed


def seed_to_hex(seed: bytes) -> str:
    if len(seed) != 32:
        raise Ed25519Error("Ed25519 seed must be 32 bytes")
    return seed.hex()


def public_key_bytes(seed: bytes) -> bytes:
    """Derive the 32-byte Ed25519 public key from a 32-byte seed."""
    if len(seed) != 32:
        raise Ed25519Error("Ed25519 seed must be 32 bytes")
    scalar, _prefix = _secret_expand(seed)
    return _point_compress(_point_mul(scalar, B))


def public_key_hex(seed: bytes) -> str:
    return public_key_bytes(seed).hex()


def sign(seed: bytes, message: bytes) -> bytes:
    """Return the 64-byte RFC 8032 Ed25519 signature of ``message``."""
    if len(seed) != 32:
        raise Ed25519Error("Ed25519 seed must be 32 bytes")
    scalar, prefix = _secret_expand(seed)
    public = _point_compress(_point_mul(scalar, B))
    r = int.from_bytes(hashlib.sha512(prefix + message).digest(), "little") % L
    r_bytes = _point_compress(_point_mul(r, B))
    k = int.from_bytes(hashlib.sha512(r_bytes + public + message).digest(), "little") % L
    s = (r + k * scalar) % L
    return r_bytes + int.to_bytes(s, 32, "little")


def verify(public_key: bytes, message: bytes, signature: bytes) -> bool:
    """Strictly verify an Ed25519 signature (returns False on any malformation)."""
    if len(public_key) != 32 or len(signature) != 64:
        return False
    public_point = _point_decompress(public_key)
    r_point = _point_decompress(signature[:32])
    if public_point is None or r_point is None:
        return False
    s = int.from_bytes(signature[32:], "little")
    if s >= L:
        return False
    k = int.from_bytes(hashlib.sha512(signature[:32] + public_key + message).digest(), "little") % L
    return _point_equal(_point_mul(s, B), _point_add(r_point, _point_mul(k, public_point)))


def load_seed_file(path: str | Path) -> bytes:
    """Load a 32-byte hex seed from a 0600 file; reject loose permissions."""
    key_path = Path(path)
    try:
        mode = key_path.stat().st_mode & 0o777
    except OSError as exc:
        raise Ed25519Error(f"cannot stat Ed25519 key file: {exc}") from exc
    if mode & 0o077:
        raise Ed25519Error(
            f"Ed25519 key file {key_path.name} must not be group/world accessible (chmod 600)"
        )
    try:
        text = key_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise Ed25519Error(f"cannot read Ed25519 key file: {exc}") from exc
    return seed_from_hex(text)


def write_seed_file(path: str | Path, seed: bytes) -> Path:
    """Atomically write a 0600 hex seed file (never overwrites an existing key)."""
    key_path = Path(path)
    key_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        fd = os.open(key_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_CLOEXEC, 0o600)
    except FileExistsError as exc:
        raise Ed25519Error(f"refusing to overwrite existing key file: {key_path.name}") from exc
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(seed_to_hex(seed) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
    except BaseException:
        key_path.unlink(missing_ok=True)
        raise
    return key_path
