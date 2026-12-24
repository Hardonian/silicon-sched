"""Package metadata, console-script and release-workflow checks (S17 gate)."""

from __future__ import annotations

import re
import tomllib

import silicon_sched
from conftest import REPO_ROOT


def test_version_consistent_across_metadata() -> None:
    assert silicon_sched.__version__ == "1.0.0"
    pyproject = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert pyproject["project"]["version"] == silicon_sched.__version__
    assert pyproject["project"]["name"] == "silicon-sched"
    assert pyproject["project"]["dependencies"] == []
    assert pyproject["project"]["requires-python"] == ">=3.11"
    assert pyproject["project"]["scripts"] == {"silicon-sched": "silicon_sched.cli:main"}
    citation = (REPO_ROOT / "CITATION.cff").read_text(encoding="utf-8")
    assert "version: 1.0.0" in citation


def test_hatch_wheel_packages_only_runtime_module() -> None:
    pyproject = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    wheel = pyproject["tool"]["hatch"]["build"]["targets"]["wheel"]
    assert wheel["packages"] == ["src/silicon_sched"]
    src = REPO_ROOT / "src" / "silicon_sched"
    for module in (
        "__init__.py",
        "__main__.py",
        "api.py",
        "canonical.py",
        "capabilities.py",
        "cli.py",
        "codegen.py",
        "config.py",
        "demo.py",
        "explain.py",
        "lease.py",
        "mini_yaml.py",
        "models.py",
        "policy.py",
        "probe.py",
        "profiles.py",
        "receipts.py",
        "replay.py",
        "runner.py",
        "scheduler.py",
        "simulate.py",
        "telemetry.py",
        "queue.py",
        "ports.py",
        "adapters.py",
        "comfyui.py",
        "anchors.py",
        "ed25519.py",
        "metrics.py",
        "mcp.py",
    ):
        assert (src / module).is_file(), module


def test_release_workflow_is_hardened_and_tag_only() -> None:
    workflow = (REPO_ROOT / ".github" / "workflows" / "release.yml").read_text(encoding="utf-8")
    assert 'tags:\n      - "v*"' in workflow
    assert "permissions:\n  contents: read" in workflow
    assert "concurrency:" in workflow and "cancel-in-progress: true" in workflow
    assert "timeout-minutes: 15" in workflow
    assert "python -m build" in workflow
    assert "sha256sum * > SHA256SUMS.txt" in workflow
    assert "smoke-venv" in workflow
    assert '"$RUNNER_TEMP/smoke-venv/bin/silicon-sched" demo' in workflow
    assert (
        '"$RUNNER_TEMP/smoke-venv/bin/silicon-sched" verify-receipt smoke-receipt.json' in workflow
    )
    assert "actions/upload-artifact@cf430e030ddbb5b0abf93d22962f4752f3646cd9 # v7.0.2" in workflow
    assert "actions/checkout@3d3c42e5aac5ba805825da76410c181273ba90b1 # v7.0.1" in workflow
    assert "actions/setup-python@6d4fd22b20465ccc0f7354476588e8df7c9ca0e0 # v7.1.0" in workflow
    assert "node24" in workflow
    assert "pypi" not in workflow.lower()
    # Every `uses:` line must be pinned to a full-length commit SHA.
    for match in re.finditer(r"uses:\s*(\S+)", workflow):
        ref = match.group(1)
        assert re.search(r"@[0-9a-f]{40}$", ref), f"unpinned action: {ref}"


def test_package_smoke_script_present_and_executable() -> None:
    script = REPO_ROOT / "scripts" / "verify_package.sh"
    assert script.is_file()
    text = script.read_text(encoding="utf-8")
    assert "ALL SCENARIOS PASS" in text
    assert "--version" in text and "--help" in text
    assert "SHA256SUMS.txt" in text
    assert "verify-receipt" in text and "smoke-receipt.json" in text
    assert hasattr(script.stat(), "st_mode")
    assert script.stat().st_mode & 0o111
