"""cgroup v2 containment for supervised runs (v0.6).

Two enforcement backends, selected explicitly or by ``auto``:

* ``systemd`` — a transient ``--user`` service unit created with
  ``systemd-run --unit=... --collect --wait --pipe`` and bounded with
  ``MemoryMax`` / ``TasksMax`` / ``AllowedCPUs``; systemd owns the cgroup and
  kills every process in it when the unit stops.
* ``cgroupfs`` — a child cgroup created under a delegated, writable cgroup v2
  subtree; processes are moved into it and termination writes ``cgroup.kill``
  (all-or-nothing) with a signal fallback.

``none`` is honest: no containment, and callers must not claim otherwise.
Detection never mutates host state; creating a scope is the caller's job.
"""

from __future__ import annotations

import contextlib
import json
import os
import secrets
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

BACKENDS: tuple[str, ...] = ("auto", "systemd", "cgroupfs", "none")
CGROUP_MOUNT = Path("/sys/fs/cgroup")
UNIT_PREFIX = "silicon-sched-"
POLL_S = 0.05

#: Runs inside the systemd service unit: read the 0600 env file, delete it,
#: clear the service manager's environment, then exec with exactly the file's
#: variables. Keeps secret values out of argv and the child's environment exact.
ENV_TRAMPOLINE = (
    "import json, os, sys\n"
    "path = sys.argv[1]\n"
    "with open(path, encoding='utf-8') as handle:\n"
    "    payload = json.load(handle)\n"
    "try:\n"
    "    os.unlink(path)\n"
    "except OSError:\n"
    "    pass\n"
    "os.environ.clear()\n"
    "os.environ.update({str(key): str(value) for key, value in payload.items()})\n"
    "command = sys.argv[2:]\n"
    "os.execvpe(command[0], command, os.environ)\n"
)


class ContainmentError(RuntimeError):
    """Explicit containment backend could not be prepared (fail closed)."""


def new_unit_name() -> str:
    return f"{UNIT_PREFIX}{secrets.token_hex(4)}"


def _run_probe(argv: Sequence[str], timeout_s: float = 3.0) -> subprocess.CompletedProcess[str]:
    return subprocess.run(argv, capture_output=True, text=True, timeout=timeout_s)


def probe_systemd_user() -> tuple[bool, str]:
    """Return whether a systemd user manager can create transient units."""
    if shutil.which("systemd-run") is None:
        return False, "systemd-run not found on PATH"
    if shutil.which("systemctl") is None:
        return False, "systemctl not found on PATH"
    try:
        proc = _run_probe(["systemctl", "--user", "show-environment"])
    except (OSError, subprocess.TimeoutExpired) as exc:
        return False, f"systemd --user probe failed: {exc}"
    if proc.returncode != 0:
        return False, "systemd user manager not reachable (systemctl --user failed)"
    return True, "systemd --user transient units available"


def current_cgroup_path() -> Path | None:
    """Path of this process's cgroup v2 directory, or ``None`` if unknown."""
    try:
        lines = Path("/proc/self/cgroup").read_text(encoding="utf-8").splitlines()
    except OSError:
        return None
    rel = next((line.split("::", 1)[1] for line in lines if line.startswith("0::")), None)
    if not rel:
        return None
    path = CGROUP_MOUNT / rel.lstrip("/")
    return path if path.is_dir() else None


def probe_cgroupfs() -> tuple[bool, str, Path | None]:
    """Return whether a writable delegated cgroup v2 subtree is available."""
    if not (CGROUP_MOUNT / "cgroup.controllers").exists():
        return False, "cgroup v2 not mounted at /sys/fs/cgroup", None
    root = current_cgroup_path()
    if root is None:
        return False, "current cgroup v2 path not found", None
    if not os.access(root, os.W_OK):
        return False, f"current cgroup is not writable: {root}", None
    if not (root / "cgroup.kill").exists():
        return False, "cgroup.kill not available in the current cgroup", None
    return True, "delegated writable cgroup v2 subtree", root


@dataclass(frozen=True, slots=True)
class Capabilities:
    systemd_user: bool
    systemd_reason: str
    cgroupfs: bool
    cgroupfs_reason: str
    cgroup_root: str | None
    effective: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "systemd_user": {
                "available": self.systemd_user,
                "reason": self.systemd_reason,
            },
            "cgroupfs": {
                "available": self.cgroupfs,
                "reason": self.cgroupfs_reason,
                "root": self.cgroup_root,
            },
            "effective": self.effective,
        }


def detect_capabilities(
    *,
    systemd_probe: tuple[bool, str] | None = None,
    cgroup_root: str | Path | None = None,
    force_cgroupfs: bool = False,
) -> Capabilities:
    """Detect available containment enforcement without changing host state."""
    sys_ok: bool
    sys_reason: str
    if systemd_probe is not None:
        sys_ok, sys_reason = systemd_probe
    else:
        sys_ok, sys_reason = probe_systemd_user()
    root: Path | None
    cg_ok: bool
    cg_reason: str
    if force_cgroupfs:
        cg_ok, cg_reason, root = True, "test cgroup root", Path(cgroup_root or "/nonexistent")
    elif cgroup_root is not None:
        root_path = Path(cgroup_root)
        cg_ok = root_path.is_dir() and os.access(root_path, os.W_OK)
        cg_reason = (
            f"writable cgroup root {root_path}"
            if cg_ok
            else f"cgroup root not writable: {root_path}"
        )
        root = root_path if cg_ok else None
    else:
        cg_ok, cg_reason, root = probe_cgroupfs()
    effective = "systemd" if sys_ok else ("cgroupfs" if cg_ok else "none")
    return Capabilities(
        systemd_user=sys_ok,
        systemd_reason=sys_reason,
        cgroupfs=cg_ok,
        cgroupfs_reason=cg_reason,
        cgroup_root=str(root) if root is not None else None,
        effective=effective,
    )


def build_systemd_argv(
    unit: str,
    command: Sequence[str],
    *,
    memory_max_mib: int | None = None,
    pids_max: int | None = None,
    cpuset: str | None = None,
    env_file: str | None = None,
    python_executable: str | None = None,
    systemd_run: str = "systemd-run",
) -> list[str]:
    """Build the systemd-run invocation for a transient user service unit."""
    argv = [
        systemd_run,
        "--user",
        f"--unit={unit}",
        "--collect",
        "--wait",
        "--pipe",
        "--quiet",
    ]
    if memory_max_mib is not None and memory_max_mib > 0:
        argv += ["-p", f"MemoryMax={int(memory_max_mib)}M"]
    if pids_max is not None and pids_max > 0:
        argv += ["-p", f"TasksMax={int(pids_max)}"]
    if cpuset:
        argv += ["-p", f"AllowedCPUs={cpuset}"]
    if env_file is not None:
        executable = python_executable or sys.executable
        wrapped = [executable, "-I", "-c", ENV_TRAMPOLINE, env_file, *command]
        argv += ["--", *wrapped]
    else:
        argv += ["--", *command]
    return argv


def _write_env_file(environment: Mapping[str, str]) -> Path:
    fd, raw_path = tempfile.mkstemp(prefix="silicon-sched-env-", suffix=".json")
    path = Path(raw_path)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(dict(sorted(environment.items())), handle)
            handle.flush()
            os.fsync(handle.fileno())
    except BaseException:
        with contextlib.suppress(OSError):
            path.unlink(missing_ok=True)
        raise
    return path


def _read_pids_file(path: Path) -> list[int]:
    try:
        raw = path.read_text(encoding="utf-8")
    except OSError:
        return []
    pids: list[int] = []
    for token in raw.split():
        with contextlib.suppress(ValueError):
            pids.append(int(token))
    return pids


def _pid_running(pid: int) -> bool:
    """True for a live (non-zombie) process."""
    try:
        stat = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8", errors="replace")
    except OSError:
        stat = ""
    if stat:
        with contextlib.suppress(IndexError, ValueError):
            state = stat.rsplit(")", 1)[1].split()[0]
            if state == "Z":
                return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _signal_pids(pids: Sequence[int], sig: int) -> None:
    for pid in pids:
        if pid <= 1 or pid == os.getpid():
            continue
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.kill(pid, sig)


def _enable_controllers(root: Path, controllers: Sequence[str]) -> list[str]:
    warnings: list[str] = []
    subtree = root / "cgroup.subtree_control"
    try:
        current = set(subtree.read_text(encoding="utf-8").split())
        missing = [name for name in controllers if name not in current]
        if missing:
            subtree.write_text(" ".join(f"+{name}" for name in missing), encoding="utf-8")
    except OSError as exc:
        warnings.append(
            f"cgroup controllers not enabled ({exc.strerror or exc}); "
            "cgroup.kill containment still applies"
        )
    return warnings


@dataclass(slots=True)
class Scope:
    """Handle to a live containment scope (or an honest ``none`` marker)."""

    backend: str
    target: str
    argv: list[str]
    warnings: list[str] = field(default_factory=list)
    root: str = ""
    cgroup_path: Path | None = None
    limits: dict[str, Any] = field(default_factory=dict)
    attached: bool = False
    systemctl: str = "systemctl"
    env_file: Path | None = None

    @property
    def active(self) -> bool:
        return self.backend in ("systemd", "cgroupfs")

    def ref(self) -> dict[str, Any] | None:
        if not self.active:
            return None
        ref: dict[str, Any] = {"backend": self.backend, "target": self.target}
        if self.backend == "cgroupfs" and self.root:
            ref["root"] = self.root
        return ref

    def describe(self) -> dict[str, Any]:
        return {
            "backend": self.backend,
            "target": self.target,
            "enforced": self.active,
            "attached": self.attached,
            "limits": dict(self.limits),
            "warnings": list(self.warnings),
        }

    # ------------------------------------------------------------ membership

    def attach(self, pid: int) -> bool:
        """Move the spawned child into the cgroup (cgroupfs backend only)."""
        if self.backend == "none":
            self.attached = False
            return True
        if self.backend == "systemd":
            # systemd-run owns the cgroup and places the service in it.
            self.attached = True
            return True
        if self.cgroup_path is None:
            return False
        try:
            (self.cgroup_path / "cgroup.procs").write_text(f"{int(pid)}\n", encoding="utf-8")
        except OSError as exc:
            self.warnings.append(f"failed to attach pid {pid} to cgroup: {exc}")
            return False
        self.attached = pid in self.pids()
        return self.attached

    def _systemd_cgroup(self) -> Path | None:
        try:
            proc = subprocess.run(
                [self.systemctl, "--user", "show", "-p", "ControlGroup", "--value", self.target],
                capture_output=True,
                text=True,
                timeout=3.0,
            )
        except (OSError, subprocess.TimeoutExpired):
            return None
        rel = proc.stdout.strip()
        if not rel:
            return None
        path = CGROUP_MOUNT / rel.lstrip("/")
        return path if path.is_dir() else None

    def pids(self) -> list[int]:
        if self.backend == "cgroupfs":
            if self.cgroup_path is None:
                return []
            return _read_pids_file(self.cgroup_path / "cgroup.procs")
        if self.backend == "systemd":
            cg = self._systemd_cgroup()
            if cg is None:
                return []
            return _read_pids_file(cg / "cgroup.procs")
        return []

    def alive(self) -> bool:
        if self.backend == "none":
            return False
        live = self.pids()
        if any(_pid_running(pid) for pid in live):
            return True
        if live:
            # PIDs are listed but all are zombies/already gone.
            return False
        if self.backend == "systemd":
            try:
                proc = subprocess.run(
                    [self.systemctl, "--user", "is-active", self.target],
                    capture_output=True,
                    text=True,
                    timeout=3.0,
                )
            except (OSError, subprocess.TimeoutExpired):
                return False
            return proc.stdout.strip() in ("active", "activating", "deactivating", "reloading")
        return False

    # ----------------------------------------------------------- termination

    def signal_all(self, sig: int) -> None:
        if self.backend == "none":
            return
        _signal_pids(self.pids(), sig)
        if self.backend == "systemd":
            with contextlib.suppress(OSError, subprocess.TimeoutExpired):
                subprocess.run(
                    [
                        self.systemctl,
                        "--user",
                        "kill",
                        "--kill-whom=all",
                        f"--signal={sig}",
                        self.target,
                    ],
                    capture_output=True,
                    text=True,
                    timeout=3.0,
                )

    def kill(self) -> None:
        if self.backend == "none":
            return
        if self.backend == "cgroupfs" and self.cgroup_path is not None:
            with contextlib.suppress(OSError):
                (self.cgroup_path / "cgroup.kill").write_text("1\n", encoding="utf-8")
        self.signal_all(signal.SIGKILL)
        if self.backend == "systemd":
            with contextlib.suppress(OSError, subprocess.TimeoutExpired):
                subprocess.run(
                    [self.systemctl, "--user", "stop", self.target],
                    capture_output=True,
                    text=True,
                    timeout=5.0,
                )

    def wait_gone(self, timeout_s: float) -> bool:
        deadline = time.monotonic() + max(timeout_s, 0.0)
        while time.monotonic() < deadline:
            if not self.alive():
                return True
            time.sleep(POLL_S)
        return not self.alive()

    def cleanup(self) -> list[str]:
        """Release the scope directory/unit. Returns cleanup warnings."""
        warnings: list[str] = []
        if self.backend == "cgroupfs" and self.cgroup_path is not None:
            with contextlib.suppress(OSError):
                self.cgroup_path.rmdir()
            if self.cgroup_path.exists():
                warnings.append(
                    f"cgroup directory not removed (not empty): {self.cgroup_path.name}"
                )
        if self.backend == "systemd":
            with contextlib.suppress(OSError, subprocess.TimeoutExpired):
                subprocess.run(
                    [self.systemctl, "--user", "reset-failed", self.target],
                    capture_output=True,
                    text=True,
                    timeout=3.0,
                )
        if self.env_file is not None:
            with contextlib.suppress(OSError):
                self.env_file.unlink(missing_ok=True)
            self.env_file = None
        return warnings


def _open_systemd_scope(
    command: Sequence[str],
    *,
    memory_max_mib: int | None,
    pids_max: int | None,
    cpuset: str | None,
    unit: str | None,
    environment: Mapping[str, str] | None,
) -> Scope:
    if unit:
        target = unit if unit.endswith(".service") else f"{unit}.service"
    else:
        target = f"{new_unit_name()}.service"
    unit_name = target.removesuffix(".service")
    env_file = _write_env_file(environment) if environment is not None else None
    argv = build_systemd_argv(
        unit_name,
        command,
        memory_max_mib=memory_max_mib,
        pids_max=pids_max,
        cpuset=cpuset,
        env_file=str(env_file) if env_file is not None else None,
    )
    limits: dict[str, Any] = {}
    if memory_max_mib:
        limits["memory_max_mib"] = int(memory_max_mib)
    if pids_max:
        limits["pids_max"] = int(pids_max)
    if cpuset:
        limits["cpuset_cpus"] = cpuset
    return Scope(
        backend="systemd",
        target=target,
        argv=argv,
        limits=limits,
        attached=True,
        env_file=env_file,
    )


def _create_cgroupfs_scope(
    command: Sequence[str],
    root: Path,
    *,
    memory_max_mib: int | None,
    pids_max: int | None,
    cpuset: str | None,
) -> Scope:
    leaf = new_unit_name().removesuffix(".scope")
    cgroup_path = root / leaf
    cgroup_path.mkdir(mode=0o755)
    warnings: list[str] = []
    needed: list[str] = []
    if memory_max_mib:
        needed.append("memory")
    if pids_max:
        needed.append("pids")
    if cpuset:
        needed.append("cpuset")
    if needed:
        warnings.extend(_enable_controllers(root, needed))
    limits: dict[str, Any] = {}
    try:
        if memory_max_mib is not None and memory_max_mib > 0:
            (cgroup_path / "memory.max").write_text(
                f"{int(memory_max_mib) * 1024 * 1024}\n", encoding="utf-8"
            )
            limits["memory_max_mib"] = int(memory_max_mib)
        if pids_max is not None and pids_max > 0:
            (cgroup_path / "pids.max").write_text(f"{int(pids_max)}\n", encoding="utf-8")
            limits["pids_max"] = int(pids_max)
        if cpuset:
            (cgroup_path / "cpuset.cpus").write_text(f"{cpuset}\n", encoding="utf-8")
            limits["cpuset_cpus"] = cpuset
    except OSError as exc:
        warnings.append(f"could not write cgroup limits ({exc}); containment without limits")
    if not (cgroup_path / "cgroup.kill").exists() and not (root / "cgroup.kill").exists():
        raise ContainmentError("cgroup.kill is not available in the delegated cgroup")
    return Scope(
        backend="cgroupfs",
        target=leaf,
        argv=list(command),
        warnings=warnings,
        root=str(root),
        cgroup_path=cgroup_path,
        limits=limits,
    )


def open_scope(
    command: Sequence[str],
    *,
    backend: str = "auto",
    memory_max_mib: int | None = None,
    pids_max: int | None = None,
    cpuset: str | None = None,
    environment: Mapping[str, str] | None = None,
    cgroup_root: str | Path | None = None,
    unit: str | None = None,
    caps: Capabilities | None = None,
) -> Scope:
    """Prepare a containment scope for ``command``.

    ``auto`` prefers systemd and falls back to cgroupfs then none, warning on
    each downgrade. Explicit ``systemd``/``cgroupfs`` raise
    :class:`ContainmentError` when unavailable (caller fails closed).
    """
    if backend not in BACKENDS:
        raise ContainmentError(f"unknown containment backend: {backend!r}")
    if backend == "none":
        return Scope(
            backend="none",
            target="",
            argv=list(command),
            warnings=["containment disabled by request (backend=none)"],
        )
    if caps is None:
        caps = detect_capabilities(
            cgroup_root=cgroup_root,
            force_cgroupfs=cgroup_root is not None,
        )
    if backend == "systemd":
        if not caps.systemd_user:
            raise ContainmentError(caps.systemd_reason)
        return _open_systemd_scope(
            command,
            memory_max_mib=memory_max_mib,
            pids_max=pids_max,
            cpuset=cpuset,
            unit=unit,
            environment=environment,
        )
    if backend == "cgroupfs":
        if not caps.cgroupfs or caps.cgroup_root is None:
            raise ContainmentError(caps.cgroupfs_reason)
        try:
            return _create_cgroupfs_scope(
                command,
                Path(caps.cgroup_root),
                memory_max_mib=memory_max_mib,
                pids_max=pids_max,
                cpuset=cpuset,
            )
        except OSError as exc:
            raise ContainmentError(f"could not create cgroup: {exc}") from exc
    # auto
    if caps.systemd_user:
        return _open_systemd_scope(
            command,
            memory_max_mib=memory_max_mib,
            pids_max=pids_max,
            cpuset=cpuset,
            unit=unit,
            environment=environment,
        )
    if caps.cgroupfs and caps.cgroup_root is not None:
        try:
            scope = _create_cgroupfs_scope(
                command,
                Path(caps.cgroup_root),
                memory_max_mib=memory_max_mib,
                pids_max=pids_max,
                cpuset=cpuset,
            )
        except (OSError, ContainmentError) as exc:
            return Scope(
                backend="none",
                target="",
                argv=list(command),
                warnings=[
                    f"containment unavailable ({exc}); running without containment",
                ],
            )
        scope.warnings.insert(0, "systemd --user unavailable; using cgroupfs containment")
        return scope
    return Scope(
        backend="none",
        target="",
        argv=list(command),
        warnings=[
            "containment unavailable (systemd --user and delegated cgroupfs both unavailable); "
            "running without containment"
        ],
    )


def ref_pids(ref: Any) -> list[int]:
    """Return live PIDs for a containment reference dict (empty if unknown)."""
    if not isinstance(ref, dict):
        return []
    backend = ref.get("backend")
    target = ref.get("target")
    if not isinstance(target, str) or not target:
        return []
    if backend == "cgroupfs":
        root = ref.get("root")
        if not isinstance(root, str) or not root:
            return []
        return _read_pids_file(Path(root) / target / "cgroup.procs")
    if backend == "systemd":
        try:
            proc = subprocess.run(
                ["systemctl", "--user", "show", "-p", "ControlGroup", "--value", target],
                capture_output=True,
                text=True,
                timeout=3.0,
            )
        except (OSError, subprocess.TimeoutExpired):
            return []
        rel = proc.stdout.strip()
        if not rel:
            return []
        cg = CGROUP_MOUNT / rel.lstrip("/")
        return _read_pids_file(cg / "cgroup.procs") if cg.is_dir() else []
    return []


def ref_active(ref: Any) -> bool:
    """Whether the containment reference still has live processes."""
    if not isinstance(ref, dict):
        return False
    if ref.get("backend") == "systemd":
        target = ref.get("target")
        if isinstance(target, str) and target:
            if ref_pids(ref):
                return True
            with contextlib.suppress(OSError, subprocess.TimeoutExpired):
                proc = subprocess.run(
                    ["systemctl", "--user", "is-active", target],
                    capture_output=True,
                    text=True,
                    timeout=3.0,
                )
                if proc.stdout.strip() in (
                    "active",
                    "activating",
                    "deactivating",
                    "reloading",
                ):
                    return True
            return False
    return bool(ref_pids(ref))


def kill_ref(ref: Any) -> bool:
    """Terminate every process referenced by a stale lease's containment ref."""
    if not isinstance(ref, dict):
        return True
    backend = ref.get("backend")
    target = ref.get("target")
    if not isinstance(target, str) or not target:
        return True
    if backend == "cgroupfs":
        root = ref.get("root")
        if not isinstance(root, str) or not root:
            return False
        cgroup = Path(root) / target
        with contextlib.suppress(OSError):
            (cgroup / "cgroup.kill").write_text("1\n", encoding="utf-8")
        _signal_pids(_read_pids_file(cgroup / "cgroup.procs"), signal.SIGKILL)
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            if not any(_pid_running(pid) for pid in _read_pids_file(cgroup / "cgroup.procs")):
                return True
            time.sleep(POLL_S)
        return not any(_pid_running(pid) for pid in _read_pids_file(cgroup / "cgroup.procs"))
    if backend == "systemd":
        scope = Scope(backend="systemd", target=target, argv=[])
        scope.signal_all(signal.SIGTERM)
        if not scope.wait_gone(1.0):
            scope.kill()
        return scope.wait_gone(5.0)
    return True
