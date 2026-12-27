"""Workload profiles, config loader and JSON exit-code contract (S10 gate)."""

from __future__ import annotations

import fcntl
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from conftest import EXAMPLES, REPO_ROOT
from silicon_sched.cli import main
from silicon_sched.config import ConfigError, apply_config, load_config
from silicon_sched.lease import LeaseManager
from silicon_sched.probe import load_topology
from silicon_sched.profiles import PRESET_NAMES, get_preset

FRANKENSTEIN = str(EXAMPLES / "frankenstein_3gpu_no_p2p.json")
IMAGE_WORKLOAD = str(EXAMPLES / "workloads" / "image-gguf.json")
FP8_WORKLOAD = str(EXAMPLES / "workloads" / "fp8-llm.json")


def _run(capsys: pytest.CaptureFixture[str], argv: list[str]) -> tuple[int, str, str]:
    code = main(argv)
    captured = capsys.readouterr()
    return code, captured.out, captured.err


def test_builtin_presets_exist_and_validate() -> None:
    assert PRESET_NAMES == (
        "agent-64k",
        "coding-fast-mtp",
        "image-gguf-safe",
        "moe-ram-offload",
        "moe-hbm-64k",
    )
    agent = get_preset("agent-64k")
    assert agent.ctx_size == 65536
    assert agent.prompt_profile == "long" and "long-prompt" in agent.tags
    coding = get_preset("coding-fast-mtp")
    assert coding.ctx_size == 16384
    assert coding.prompt_profile == "short" and coding.cache_type_k == "q8_0"
    image = get_preset("image-gguf-safe")
    assert image.kind == "image" and image.priority == "image_burst"
    moe = get_preset("moe-ram-offload")
    assert moe.allow_cpu_offload is True and moe.n_cpu_moe == 24
    assert moe.vram_required_mib == 90000
    with pytest.raises(ValueError, match="unknown preset"):
        get_preset("no-such-preset")


def test_cli_plan_accepts_preset_names(capsys: pytest.CaptureFixture[str], tmp_path: Path) -> None:
    store = str(tmp_path / "state" / "leases.json")
    code, out, _err = _run(
        capsys,
        ["plan", "image-gguf-safe", "--topology", FRANKENSTEIN, "--store", store, "--json"],
    )
    assert code == 0
    payload = json.loads(out)
    assert payload["workload_id"] == "image-gguf-safe"
    assert payload["selected_uuids"] == ["GPU-synth-p40-24g"]

    code, out, _err = _run(
        capsys,
        ["plan", "agent-64k", "--topology", FRANKENSTEIN, "--store", store],
    )
    assert code == 0
    assert "GPU-synth-v100-16g" in out


def _write_config(tmp_path: Path, body: str) -> Path:
    path = tmp_path / "config.toml"
    path.write_text(body, encoding="utf-8")
    return path


def test_load_and_apply_config(tmp_path: Path) -> None:
    store = tmp_path / "state" / "leases.json"
    path = _write_config(
        tmp_path,
        f"""
[defaults]
preset = "agent-64k"
store = "{store}"
horizon_min = 5.0
telemetry = "{tmp_path / "telemetry.jsonl"}"

[devices."GPU-synth-v100-16g"]
reserve_mib = 2048
max_temp_c = 70.0
excluded = false

[devices."GPU-synth-rtx3060-12g"]
excluded = true
""",
    )
    config = load_config(path)
    assert config.defaults.preset == "agent-64k"
    assert config.defaults.store == str(store)
    assert config.defaults.horizon_min == 5.0
    assert config.defaults.telemetry is not None
    assert config.devices["GPU-synth-v100-16g"].reserve_mib == 2048
    assert config.devices["GPU-synth-rtx3060-12g"].excluded is True

    topology = load_topology(FRANKENSTEIN)
    updated = apply_config(topology, config)
    assert len(updated.gpus) == 2
    assert updated.gpu("GPU-synth-rtx3060-12g") is None
    v100 = updated.gpu("GPU-synth-v100-16g")
    assert v100 is not None
    assert v100.reserve_mib == 2048
    assert v100.temp_limit_c == 70.0
    p40 = updated.gpu("GPU-synth-p40-24g")
    assert p40 is not None and p40.reserve_mib == 512
    assert len(updated.p2p_matrix) == 1
    # Original topology is untouched (pure transform).
    assert len(topology.gpus) == 3
    assert topology.gpu("GPU-synth-v100-16g").reserve_mib == 512  # type: ignore[union-attr]
    assert any(key.startswith("GPU-synth-rtx3060-12g") for key in topology.p2p_matrix)


def test_example_config_loads_and_applies() -> None:
    config = load_config(REPO_ROOT / "examples" / "config.toml")
    assert config.defaults.preset == "agent-64k"
    assert config.defaults.store is not None
    topology = apply_config(load_topology(FRANKENSTEIN), config)
    v100 = topology.gpu("GPU-synth-v100-16g")
    assert v100 is not None
    assert v100.reserve_mib == 1024
    assert v100.temp_limit_c == 82.0
    assert len(topology.gpus) == 3


def test_apply_config_unknown_device_is_error(tmp_path: Path) -> None:
    path = _write_config(
        tmp_path,
        """
[devices."GPU-does-not-exist"]
excluded = true
""",
    )
    config = load_config(path)
    with pytest.raises(ConfigError, match="unknown device uuid"):
        apply_config(load_topology(FRANKENSTEIN), config)


@pytest.mark.parametrize(
    ("body", "match"),
    [
        ("unknown_key = 1\n", "unknown key"),
        ("[defaults]\nunknown = 1\n", "defaults: unknown key"),
        ('[defaults]\npreset = "nope"\n', "not a built-in preset"),
        ("[defaults]\nhorizon_min = 0\n", "horizon_min must be > 0"),
        ('[defaults]\nstore = ""\n', "store must be a non-empty string"),
        ('[devices."GPU-x"]\nunknown = 1\n', "unknown key"),
        ('[devices."GPU-x"]\nreserve_mib = -1\n', "reserve_mib must be >= 0"),
        ('[devices."GPU-x"]\nmax_temp_c = 0\n', "max_temp_c must be > 0"),
        ('[devices."GPU-x"]\nexcluded = "yes"\n', "excluded must be a boolean"),
        ('devices = "not-a-table"\n', "devices must be a table"),
        ("[defaults]\ntelemetry = 5\n", "telemetry must be a non-empty string"),
        ("[defaults]\npreset = 3\n", "preset must be a non-empty string"),
        ("not = [toml\n", "invalid TOML"),
    ],
)
def test_config_validation_errors(tmp_path: Path, body: str, match: str) -> None:
    path = _write_config(tmp_path, body)
    with pytest.raises(ConfigError, match=match):
        load_config(path)


def test_config_cli_default_preset_store_and_overrides(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    store = tmp_path / "state" / "leases.json"
    path = _write_config(
        tmp_path,
        f"""
[defaults]
preset = "agent-64k"
store = "{store}"

[devices."GPU-synth-v100-16g"]
reserve_mib = 2048
max_temp_c = 70.0

[devices."GPU-synth-rtx3060-12g"]
excluded = true
""",
    )
    code, out, _err = _run(
        capsys,
        ["plan", "--config", str(path), "--topology", FRANKENSTEIN, "--json"],
    )
    assert code == 0
    payload = json.loads(out)
    assert payload["workload_id"] == "agent-64k"
    # V100 is pushed out by the config reserve; P40 wins; excluded 3060 is absent.
    assert payload["selected_uuids"] == ["GPU-synth-p40-24g"]
    rejected = {entry["uuid"] for entry in payload["rejected_candidates"]}
    assert rejected == {"GPU-synth-v100-16g"}

    # Config store is honored: occupy P40 in that store and the plan must reject.
    manager = LeaseManager(store)
    lease = manager.acquire(get_preset("image-gguf-safe"), load_topology(FRANKENSTEIN))
    assert not isinstance(lease, str)
    code, out, _err = _run(
        capsys,
        ["plan", "--config", str(path), "--topology", FRANKENSTEIN, "--json"],
    )
    assert code == 2
    assert json.loads(out)["ok"] is False


def test_config_cli_unknown_device_is_input_error(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    path = _write_config(tmp_path, '[devices."GPU-ghost"]\nexcluded = true\n')
    code, _out, err = _run(
        capsys, ["plan", "image-gguf-safe", "--config", str(path), "--topology", FRANKENSTEIN]
    )
    assert code == 4
    assert "unknown device uuid" in err


def test_cli_without_workload_or_config_is_input_error(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    store = str(tmp_path / "state" / "leases.json")
    code, _out, err = _run(capsys, ["plan", "--topology", FRANKENSTEIN, "--store", store])
    assert code == 4
    assert "no workload given" in err


def test_exit_code_contract_and_json_errors(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    store = str(tmp_path / "state" / "leases.json")
    code, _out, _err = _run(
        capsys,
        ["plan", "image-gguf-safe", "--topology", FRANKENSTEIN, "--store", store],
    )
    assert code == 0
    code, _out, _err = _run(
        capsys, ["plan", FP8_WORKLOAD, "--topology", FRANKENSTEIN, "--store", store]
    )
    assert code == 2

    code, _out, err = _run(
        capsys,
        [
            "plan",
            "missing-workload.json",
            "--topology",
            FRANKENSTEIN,
            "--store",
            store,
            "--json",
        ],
    )
    assert code == 4
    assert "Traceback" not in err
    payload = json.loads(err)
    assert payload["ok"] is False
    assert payload["exit_code"] == 4
    assert "neither a file" in payload["error"]

    code, _out, err = _run(
        capsys,
        ["plan", FP8_WORKLOAD, "--topology", FRANKENSTEIN, "--store", store, "--bogus"],
    )
    assert code == 4
    assert err.startswith("error:")
    assert "Traceback" not in err


def test_lease_busy_exit_3_when_lock_held(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    store = tmp_path / "state" / "leases.json"
    store.parent.mkdir(parents=True, exist_ok=True)
    manager = LeaseManager(store)
    lock_fd = os.open(manager.lock_path, os.O_CREAT | os.O_RDWR, 0o600)
    try:
        fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        code, _out, err = _run(
            capsys,
            [
                "lease",
                "acquire",
                "image-gguf-safe",
                "--topology",
                FRANKENSTEIN,
                "--store",
                str(store),
                "--timeout",
                "0.05",
                "--json",
                "--pid",
                str(os.getpid()),
            ],
        )
    finally:
        os.close(lock_fd)
    assert code == 3
    payload = json.loads(err)
    assert payload["ok"] is False
    assert payload["exit_code"] == 3
    assert "busy" in payload["error"]
    assert not (store.parent / "cooldown.json").exists()


def test_run_timeout_exit_3(capsys: pytest.CaptureFixture[str], tmp_path: Path) -> None:
    store = str(tmp_path / "state" / "leases.json")
    code, out, _err = _run(
        capsys,
        [
            "run",
            "image-gguf-safe",
            "--topology",
            FRANKENSTEIN,
            "--store",
            store,
            "--poll-interval",
            "0.02",
            "--max-seconds",
            "0.3",
            "--grace",
            "0.5",
            "--",
            sys.executable,
            "-c",
            "import time; time.sleep(30)",
        ],
    )
    assert code == 3
    assert "stop_reason=timeout" in out


def test_run_spawn_error_exit_4(capsys: pytest.CaptureFixture[str], tmp_path: Path) -> None:
    store = str(tmp_path / "state" / "leases.json")
    code, out, _err = _run(
        capsys,
        [
            "run",
            "image-gguf-safe",
            "--topology",
            FRANKENSTEIN,
            "--store",
            store,
            "--",
            "/nonexistent-binary-silicon-sched",
        ],
    )
    assert code == 4
    assert "stop_reason=spawn_error" in out


def test_ops_templates_present_and_well_formed(tmp_path: Path) -> None:
    service = (REPO_ROOT / "contrib" / "systemd" / "silicon-sched-reaper.service").read_text(
        encoding="utf-8"
    )
    timer = (REPO_ROOT / "contrib" / "systemd" / "silicon-sched-reaper.timer").read_text(
        encoding="utf-8"
    )
    assert "Type=oneshot" in service
    assert "lease reap" in service
    assert "Ordering note" in service
    assert "Persistent=true" in timer
    assert "OnUnitActiveSec" in timer
    assert "WantedBy=timers.target" in timer

    health_script = REPO_ROOT / "contrib" / "health-check.sh"
    assert health_script.is_file()
    text = health_script.read_text(encoding="utf-8")
    assert "2)" in text and "3)" in text and "4)" in text
    binary = Path(sys.executable).with_name("silicon-sched")
    assert binary.is_file(), "editable install must expose the silicon-sched console script"
    env = os.environ.copy()
    env["SILICON_SCHED_BIN"] = str(binary)
    env["SILICON_SCHED_STORE"] = str(tmp_path / "state" / "leases.json")
    env["SILICON_SCHED_EXTRA_ARGS"] = f"--topology {FRANKENSTEIN}"
    ok_run = subprocess.run(
        ["bash", str(health_script), "image-gguf-safe"],
        capture_output=True,
        text=True,
        env=env,
        timeout=30,
        check=False,
    )
    assert ok_run.returncode == 0, ok_run.stderr
    assert "ok:" in ok_run.stdout
    rejected_run = subprocess.run(
        ["bash", str(health_script), FP8_WORKLOAD],
        capture_output=True,
        text=True,
        env=env,
        timeout=30,
        check=False,
    )
    assert rejected_run.returncode == 2
    assert "degraded:" in rejected_run.stdout
