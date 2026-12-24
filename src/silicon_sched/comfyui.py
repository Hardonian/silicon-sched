"""Minimal ComfyUI HTTP adapter (submit /prompt, poll /history/:id) (v0.8).

Loopback-only by default. Submits a workflow API-format JSON object to
``POST /prompt``, returns the ``prompt_id``, and can poll
``GET /history/<prompt_id>`` for completion. Thin stdlib client: no websocket,
no upload, no auth; intended for a local ComfyUI instance.
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from .adapters import validate_loopback_http_url

DEFAULT_COMFYUI_URL = "http://127.0.0.1:8188"
DEFAULT_SUBMIT_TIMEOUT_S = 15.0
DEFAULT_WAIT_TIMEOUT_S = 300.0
DEFAULT_POLL_S = 0.5


class ComfyUIError(RuntimeError):
    """ComfyUI adapter error (network, HTTP or malformed response)."""


def _base_url(url: str) -> str:
    return validate_loopback_http_url(url, label="ComfyUI url").rstrip("/")


def load_workflow(path: str | Path) -> dict[str, Any]:
    """Load a ComfyUI API-format workflow JSON object."""
    file_path = Path(path)
    try:
        raw = json.loads(file_path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise ComfyUIError(f"cannot read workflow: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise ComfyUIError(f"workflow is not valid JSON: {exc}") from exc
    if not isinstance(raw, dict) or not raw:
        raise ComfyUIError("workflow must be a non-empty JSON object")
    return raw


def _request_json(
    url: str,
    *,
    payload: Mapping[str, Any] | None = None,
    timeout_s: float,
    opener: Callable[..., Any],
) -> dict[str, Any]:
    data: bytes | None = None
    headers: dict[str, str] = {"Accept": "application/json"}
    if payload is not None:
        data = json.dumps(dict(payload)).encode("utf-8")
        headers["Content-Type"] = "application/json"
    request = urllib.request.Request(
        url, data=data, headers=headers, method="POST" if data else "GET"
    )
    try:
        with opener(request, timeout=timeout_s) as response:
            body = response.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:300] if exc.fp else ""
        raise ComfyUIError(f"ComfyUI HTTP {exc.code} for {url}: {detail}") from exc
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise ComfyUIError(f"ComfyUI request failed for {url}: {exc}") from exc
    try:
        parsed = json.loads(body)
    except json.JSONDecodeError as exc:
        raise ComfyUIError(f"ComfyUI returned non-JSON for {url}") from exc
    if not isinstance(parsed, dict):
        raise ComfyUIError(f"ComfyUI returned a non-object JSON response for {url}")
    return parsed


def submit_prompt(
    workflow: Mapping[str, Any],
    *,
    url: str = DEFAULT_COMFYUI_URL,
    timeout_s: float = DEFAULT_SUBMIT_TIMEOUT_S,
    opener: Callable[..., Any] = urllib.request.urlopen,
    client_id: str | None = None,
) -> str:
    """POST the workflow to /prompt and return the prompt_id."""
    base = _base_url(url)
    if not isinstance(workflow, Mapping) or not workflow:
        raise ComfyUIError("workflow must be a non-empty object")
    payload = {
        "prompt": dict(workflow),
        "client_id": client_id or f"silicon-sched-{uuid.uuid4().hex[:12]}",
    }
    response = _request_json(f"{base}/prompt", payload=payload, timeout_s=timeout_s, opener=opener)
    prompt_id = response.get("prompt_id")
    if not isinstance(prompt_id, str) or not prompt_id.strip():
        error = response.get("error")
        raise ComfyUIError(f"ComfyUI /prompt response missing prompt_id (error={error!r})")
    return prompt_id


def fetch_history(
    prompt_id: str,
    *,
    url: str = DEFAULT_COMFYUI_URL,
    timeout_s: float = DEFAULT_SUBMIT_TIMEOUT_S,
    opener: Callable[..., Any] = urllib.request.urlopen,
) -> dict[str, Any]:
    """GET /history/<prompt_id>; returns the parsed JSON object."""
    base = _base_url(url)
    quoted = urllib.parse.quote(prompt_id, safe="")
    return _request_json(f"{base}/history/{quoted}", timeout_s=timeout_s, opener=opener)


def _entry_result(entry: Any) -> tuple[bool, str]:
    """Return (complete, error_message) for one history entry."""
    if not isinstance(entry, Mapping):
        return False, ""
    status = entry.get("status")
    if isinstance(status, Mapping):
        status_str = status.get("status_str")
        if isinstance(status_str, str) and status_str.lower() == "error":
            return True, "ComfyUI reported status_str=error"
        if status.get("completed") is True:
            return True, ""
    outputs = entry.get("outputs")
    if isinstance(outputs, Mapping) and outputs:
        return True, ""
    return False, ""


def wait_for_result(
    prompt_id: str,
    *,
    url: str = DEFAULT_COMFYUI_URL,
    timeout_s: float = DEFAULT_WAIT_TIMEOUT_S,
    poll_s: float = DEFAULT_POLL_S,
    sleep: Callable[[float], None] = time.sleep,
    mono: Callable[[], float] = time.monotonic,
    fetch_fn: Callable[..., dict[str, Any]] = fetch_history,
) -> dict[str, Any]:
    """Poll /history/<id> until the prompt completes; returns the history entry."""
    base = _base_url(url)
    deadline = mono() + max(timeout_s, 0.0)
    interval = max(poll_s, 0.01)
    while True:
        history = fetch_fn(prompt_id, url=base, timeout_s=min(10.0, max(timeout_s, 1.0)))
        entry = history.get(prompt_id)
        if entry is not None:
            complete, error = _entry_result(entry)
            if error:
                raise ComfyUIError(error)
            if complete:
                if not isinstance(entry, Mapping):
                    raise ComfyUIError("ComfyUI history entry is not an object")
                return dict(entry)
        if mono() >= deadline:
            raise ComfyUIError(f"ComfyUI prompt {prompt_id} did not complete in {timeout_s:.1f}s")
        sleep(min(interval, max(deadline - mono(), 0.0)))
