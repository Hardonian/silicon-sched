"""HTTP readiness probes for supervised local servers (v0.8).

Loopback-only readiness checks used by ``run --ready-url`` (e.g. a llama-server
``/health`` endpoint). Any HTTP 2xx means ready; non-2xx, connection errors and
timeouts mean not ready yet. The runner enforces the deadline and stops the job
with ``stop_reason=readiness_failed`` if the endpoint never becomes ready.
"""

from __future__ import annotations

import time
import urllib.error
import urllib.request
from collections.abc import Callable
from urllib.parse import urlparse

from .policy import host_is_loopback

DEFAULT_READY_TIMEOUT_S = 30.0


class ReadinessError(ValueError):
    """Invalid readiness URL (non-loopback or non-HTTP scheme)."""


def validate_loopback_http_url(url: str, *, label: str = "url") -> str:
    """Validate an HTTP(S) loopback URL; returns the original string."""
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https"):
        raise ReadinessError(f"{label} must be http:// or https://, got {url!r}")
    if not parsed.hostname or not host_is_loopback(parsed.hostname):
        raise ReadinessError(
            f"{label} must target a loopback host (127.0.0.1/localhost/::1), got {url!r}"
        )
    return url


def llama_health_url(host: str = "127.0.0.1", port: int = 8080) -> str:
    return f"http://{host}:{port}/health"


def http_status(url: str, *, timeout_s: float = 1.0) -> int | None:
    """Return the HTTP status code, or ``None`` on connection error/timeout."""
    try:
        with urllib.request.urlopen(url, timeout=max(min(timeout_s, 5.0), 0.05)) as response:
            return int(response.status)
    except urllib.error.HTTPError as exc:
        return int(exc.code)
    except (urllib.error.URLError, TimeoutError, OSError, ValueError):
        return None


def is_http_ready(url: str, *, timeout_s: float = 1.0) -> bool:
    status = http_status(url, timeout_s=timeout_s)
    return status is not None and 200 <= status < 300


def wait_for_ready(
    url: str,
    *,
    timeout_s: float,
    poll_s: float = 0.1,
    sleep: Callable[[float], None] = time.sleep,
    mono: Callable[[], float] = time.monotonic,
    ready_fn: Callable[[str], bool] = is_http_ready,
) -> bool:
    """Poll ``ready_fn(url)`` until ready or ``timeout_s`` elapses."""
    validate_loopback_http_url(url)
    deadline = mono() + max(timeout_s, 0.0)
    interval = max(poll_s, 0.01)
    while True:
        if ready_fn(url):
            return True
        if mono() >= deadline:
            return False
        sleep(min(interval, max(deadline - mono(), 0.0)))
