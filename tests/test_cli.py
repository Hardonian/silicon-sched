"""CLI tests (S5 gate): every subcommand, exit codes, no raw tracebacks."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

import silicon_sched.cli as cli
from conftest import EXAMPLES, REPO_ROOT, SRC_DIR
from silicon_sched.cli import main
from silicon_sched.probe import ProbeOutcome

FRANKENSTEIN = str(EXAMPLES / "frankenstein_3gpu_no_p2p.json")
IMAGE_WORKLOAD = str(EXAMPLES / "workloads" / "image-gguf.json")
FP8_WORKLOAD = str(EXAMPLES / "workloads" / "fp8-llm.json")
LLM_64K_WORKLOAD = str(EXAMPLES / "workloads" / "llm-64k.json")


def _run(capsys: pytest.CaptureFixture[str], argv: list[str]) -> tuple[int, str, str]:
    code = main(argv)
    captured = capsys.readouterr()
    return code, captured.out, captured.err


def test_version_and_help(capsys: pytest.CaptureFixture[str]) -> None:
    code, out, err = _run(capsys, ["--version"])
    assert code == 0
    assert "0.5.0" in out
    assert err == ""
    code, out, _err = _run(capsys, ["--help"])
    assert code == 0
    assert "silicon-sched" in out


def test_no_command_is_clean_error(capsys: pytest.CaptureFixture[str]) -> None:
    code, _out, err = _run(capsys, [])
    assert code == 4
    assert err.startswith("error:")
    assert "Traceback" not in err


def test_probe_mock_text_and_json(capsys: pytest.CaptureFixture[str]) -> None:
    code, out, err = _run(capsys, ["probe", "--mock", FRANKENSTEIN])
    assert code == 0
    assert "Tesla P40" in out
    assert "Tesla V100-SXM2-16GB" in out
    assert "avx512=no" in out
    assert "p2p:" in out
    assert "no_p2p" in out
    assert err == ""
    code, out, _err = _run(capsys, ["probe", "--mock", FRANKENSTEIN, "--json"])
    assert code == 0
    payload = json.loads(out)
    assert len(payload["gpus"]) == 3
    assert payload["p2p_matrix"]
    assert payload["host"]["has_avx512"] is False


def test_probe_live_failure_is_clean(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    def explode() -> ProbeOutcome:
        return ProbeOutcome(
            topology=None,
            errors=("nvidia probe failed: nvidia-smi not found on PATH",),
        )

    monkeypatch.setattr(cli, "probe_live_outcome", explode)
    code, _out, err = _run(capsys, ["probe"])
    assert code == 4
    assert "nvidia-smi not found" in err
    assert "Traceback" not in err


def test_plan_image_gguf_routes_to_p40(capsys: pytest.CaptureFixture[str], tmp_path: Path) -> None:
    store = str(tmp_path / "state" / "leases.json")
    code, out, err = _run(
        capsys,
        ["plan", IMAGE_WORKLOAD, "--topology", FRANKENSTEIN, "--store", store],
    )
    assert code == 0
    assert "ADMITTED" in out
    assert "GPU-synth-p40-24g" in out
    assert "CUDA_VISIBLE_DEVICES=GPU-synth-p40-24g" in out
    assert err == ""
    code, out, _err = _run(
        capsys,
        ["plan", IMAGE_WORKLOAD, "--topology", FRANKENSTEIN, "--store", store, "--json"],
    )
    assert code == 0
    payload = json.loads(out)
    assert payload["ok"] is True
    assert payload["selected_uuids"] == ["GPU-synth-p40-24g"]


def test_plan_explain_shows_scores_and_rejections(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    store = str(tmp_path / "state" / "leases.json")
    code, out, _err = _run(
        capsys,
        ["plan", IMAGE_WORKLOAD, "--topology", FRANKENSTEIN, "--store", store, "--explain"],
    )
    assert code == 0
    assert "score breakdown:" in out
    assert "rejected candidates:" in out
    assert "bandwidth=" in out
    assert "lower score" in out


def test_plan_fp8_rejected_exit_2(capsys: pytest.CaptureFixture[str], tmp_path: Path) -> None:
    store = str(tmp_path / "state" / "leases.json")
    code, out, _err = _run(
        capsys, ["plan", FP8_WORKLOAD, "--topology", FRANKENSTEIN, "--store", store]
    )
    assert code == 2
    assert "REJECTED" in out
    assert "Ada" in out
    code, out, _err = _run(
        capsys,
        ["plan", FP8_WORKLOAD, "--topology", FRANKENSTEIN, "--store", store, "--json"],
    )
    assert code == 2
    payload = json.loads(out)
    assert payload["ok"] is False
    assert payload["mode"] == "rejected"
    assert not (tmp_path / "state" / "cooldown.json").exists()


def test_plan_accepts_inline_json_workload(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    store = str(tmp_path / "state" / "leases.json")
    inline = json.dumps(
        {
            "id": "inline",
            "kind": "image",
            "vram_required_mib": 4000,
            "requires_dtypes": ["fp16"],
            "allow_multi_gpu": False,
        }
    )
    code, out, _err = _run(capsys, ["plan", inline, "--topology", FRANKENSTEIN, "--store", store])
    assert code == 0
    assert "inline" in out


def test_plan_bad_workload_is_clean_error(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    store = str(tmp_path / "state" / "leases.json")
    code, _out, err = _run(
        capsys,
        ["plan", str(tmp_path / "missing.json"), "--topology", FRANKENSTEIN, "--store", store],
    )
    assert code == 4
    assert "error:" in err
    assert "Traceback" not in err
    code, _out, err = _run(
        capsys, ["plan", "{not json", "--topology", FRANKENSTEIN, "--store", store]
    )
    assert code == 4
    assert "inline workload is not valid JSON" in err


def test_lease_cli_lifecycle(capsys: pytest.CaptureFixture[str], tmp_path: Path) -> None:
    store = str(tmp_path / "state" / "leases.json")
    code, out, _err = _run(capsys, ["lease", "status", "--store", store])
    assert code == 0
    assert json.loads(out)["total"] == 0

    code, out, _err = _run(
        capsys,
        [
            "lease",
            "acquire",
            IMAGE_WORKLOAD,
            "--topology",
            FRANKENSTEIN,
            "--store",
            store,
            "--json",
            "--pid",
            str(os.getpid()),
        ],
    )
    assert code == 0
    lease = json.loads(out)
    lease_id = lease["lease_id"]
    assert list(lease["uuid_allocations"]) == ["GPU-synth-p40-24g"]
    assert lease["pid"] == os.getpid()

    code, out, _err = _run(capsys, ["lease", "status", "--store", store])
    assert code == 0
    assert json.loads(out)["active_count"] == 1

    heavy = json.dumps(
        {
            "id": "heavy-image",
            "kind": "image",
            "vram_required_mib": 15000,
            "requires_dtypes": ["fp16"],
            "allow_multi_gpu": False,
        }
    )
    code, out, _err = _run(
        capsys,
        [
            "lease",
            "acquire",
            heavy,
            "--topology",
            FRANKENSTEIN,
            "--store",
            store,
            "--pid",
            str(os.getpid()),
        ],
    )
    assert code == 2
    assert "ADMISSION DENIED" in out
    assert not (tmp_path / "state" / "cooldown.json").exists()

    code, out, _err = _run(capsys, ["lease", "release", lease_id, "--store", store])
    assert code == 0
    assert json.loads(out)["released"] == lease_id
    code, _out, err = _run(capsys, ["lease", "release", "lease-missing", "--store", store])
    assert code == 4
    assert "not found" in err
    code, out, _err = _run(capsys, ["lease", "reap", "--store", store])
    assert code == 0
    assert json.loads(out)["count"] == 0


def test_lease_acquire_denied_json(capsys: pytest.CaptureFixture[str], tmp_path: Path) -> None:
    store = str(tmp_path / "state" / "leases.json")
    code, out, _err = _run(
        capsys,
        [
            "lease",
            "acquire",
            FP8_WORKLOAD,
            "--topology",
            FRANKENSTEIN,
            "--store",
            store,
            "--json",
            "--pid",
            str(os.getpid()),
        ],
    )
    assert code == 2
    payload = json.loads(out)
    assert payload["ok"] is False
    assert payload["advice"]
    assert not (tmp_path / "state" / "cooldown.json").exists()


def test_run_dry_run_does_not_lease_or_spawn(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    store = tmp_path / "state" / "leases.json"
    code, out, _err = _run(
        capsys,
        [
            "run",
            IMAGE_WORKLOAD,
            "--topology",
            FRANKENSTEIN,
            "--store",
            str(store),
            "--dry-run",
            "--explain",
        ],
    )
    assert code == 0
    assert "ADMITTED" in out
    assert "score breakdown:" in out
    assert not store.exists()
    code, out, _err = _run(
        capsys,
        ["run", FP8_WORKLOAD, "--topology", FRANKENSTEIN, "--store", str(store), "--dry-run"],
    )
    assert code == 2
    assert "REJECTED" in out


def test_run_executes_command_under_lease(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    store = str(tmp_path / "state" / "leases.json")
    out_file = tmp_path / "child.txt"
    code_str = (
        f"import os; open({str(out_file)!r}, 'w').write(os.environ.get('CUDA_VISIBLE_DEVICES', ''))"
    )
    code, out, _err = _run(
        capsys,
        [
            "run",
            IMAGE_WORKLOAD,
            "--topology",
            FRANKENSTEIN,
            "--store",
            store,
            "--poll-interval",
            "0.05",
            "--json",
            "--",
            sys.executable,
            "-c",
            code_str,
        ],
    )
    assert code == 0
    payload = json.loads(out)
    assert payload["exit_code"] == 0
    assert payload["stop_reason"] == "exited"
    assert payload["released"] is True
    assert payload["selected_uuids"] == ["GPU-synth-p40-24g"]
    assert out_file.read_text(encoding="utf-8") == "GPU-synth-p40-24g"


def test_run_requires_command_after_separator(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    store = str(tmp_path / "state" / "leases.json")
    code, _out, err = _run(
        capsys, ["run", IMAGE_WORKLOAD, "--topology", FRANKENSTEIN, "--store", store]
    )
    assert code == 4
    assert "command after '--'" in err


def test_run_denied_exit_2(capsys: pytest.CaptureFixture[str], tmp_path: Path) -> None:
    store = str(tmp_path / "state" / "leases.json")
    code, out, _err = _run(
        capsys,
        [
            "run",
            FP8_WORKLOAD,
            "--topology",
            FRANKENSTEIN,
            "--store",
            store,
            "--",
            sys.executable,
            "-c",
            "print('nope')",
        ],
    )
    assert code == 2
    assert "ADMISSION DENIED" in out
    assert not (tmp_path / "state" / "cooldown.json").exists()


def test_doctor_cli_clean_stale_and_fix(capsys: pytest.CaptureFixture[str], tmp_path: Path) -> None:
    store = tmp_path / "state" / "leases.json"
    code, out, _err = _run(capsys, ["doctor", "--store", str(store)])
    assert code == 0
    assert "status: OK" in out
    assert "no issues found" in out
    assert not (tmp_path / "state" / "cooldown.json").exists()

    store.parent.mkdir(parents=True, exist_ok=True)
    stale = {
        "version": 1,
        "leases": [
            {
                "lease_id": "lease-stale",
                "workload_id": "w",
                "priority": "background",
                "uuid_allocations": {"GPU-x": 1000},
                "pid": 999999,
                "started_at": 1.0,
                "ttl_s": 10,
                "command": "",
            }
        ],
    }
    store.write_text(json.dumps(stale), encoding="utf-8")
    code, out, _err = _run(capsys, ["doctor", "--store", str(store)])
    assert code == 1
    assert "ATTENTION NEEDED" in out
    assert "stale_lease" in out
    code, out, _err = _run(capsys, ["doctor", "--store", str(store), "--fix", "--json"])
    assert code == 0
    payload = json.loads(out)
    assert payload["ok"] is True
    assert payload["fixed"]
    assert payload["cooldown_markers"] == 0


def test_serve_refuses_non_loopback(capsys: pytest.CaptureFixture[str], tmp_path: Path) -> None:
    code, _out, err = _run(
        capsys,
        [
            "serve",
            "--host",
            "0.0.0.0",
            "--port",
            "0",
            "--topology",
            FRANKENSTEIN,
            "--store",
            str(tmp_path / "leases.json"),
        ],
    )
    assert code == 4
    assert "non-loopback" in err
    assert "Traceback" not in err


def test_serve_loopback_runs_and_stops(
    capsys: pytest.CaptureFixture[str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class _FakeServer:
        def __init__(self) -> None:
            self.server_address = ("127.0.0.1", 8765)
            self.closed = False

        def serve_forever(self) -> None:
            raise KeyboardInterrupt

        def server_close(self) -> None:
            self.closed = True

    fake = _FakeServer()

    def fake_make_server(*args: object, **kwargs: object) -> _FakeServer:
        return fake

    monkeypatch.setattr(cli, "make_server", fake_make_server)
    code, out, err = _run(
        capsys,
        [
            "serve",
            "--port",
            "8765",
            "--topology",
            FRANKENSTEIN,
            "--store",
            str(tmp_path / "leases.json"),
        ],
    )
    assert code == 0
    assert "listening on http://127.0.0.1:8765" in out
    assert "loopback=yes" in out
    assert fake.closed is True
    assert err == ""


def test_module_entrypoint_version() -> None:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(SRC_DIR) + os.pathsep + env.get("PYTHONPATH", "")
    proc = subprocess.run(
        [sys.executable, "-m", "silicon_sched", "--version"],
        capture_output=True,
        text=True,
        env=env,
        cwd=str(REPO_ROOT),
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0
    assert "silicon-sched 0.5.0" in proc.stdout
