"""Hard dtype/architecture guards (S1 gate)."""

from __future__ import annotations

import pytest

from conftest import make_gpu, make_workload
from silicon_sched.capabilities import (
    CAPABILITY_TABLE,
    capability_for,
    check_compatibility,
    reference_gpu_spec,
    supported_dtypes,
)
from silicon_sched.models import Workload, normalize_compute_cap


def test_pascal_p40_no_tensor_cores_no_bf16_fp8_has_dp4a() -> None:
    cap = capability_for("6.1")
    assert cap is not None
    assert cap.tensor_cores is False
    assert "bf16" not in cap.dtypes
    assert "fp8" not in cap.dtypes
    assert "int8_dp4a" in cap.dtypes
    assert "fp16" in cap.dtypes
    assert cap.flash_attn is False


def test_volta_v100_fp16_tensor_no_bf16_fp8() -> None:
    cap = capability_for("7.0")
    assert cap is not None
    assert cap.tensor_cores is True
    assert "fp16" in cap.dtypes
    assert "bf16" not in cap.dtypes
    assert "fp8" not in cap.dtypes
    assert cap.flash_attn is False


@pytest.mark.parametrize("compute_cap", ["8.0", "8.6"])
def test_ampere_bf16_yes_fp8_no(compute_cap: str) -> None:
    cap = capability_for(compute_cap)
    assert cap is not None
    assert "bf16" in cap.dtypes
    assert "fp8" not in cap.dtypes
    assert cap.tensor_cores is True
    assert cap.flash_attn is True


@pytest.mark.parametrize("compute_cap", ["8.9", "9.0"])
def test_ada_and_hopper_native_fp8(compute_cap: str) -> None:
    cap = capability_for(compute_cap)
    assert cap is not None
    assert {"fp8", "bf16", "fp16"} <= cap.dtypes
    assert cap.flash_attn is True


def test_normalize_compute_cap() -> None:
    assert normalize_compute_cap("sm_86") == "8.6"
    assert normalize_compute_cap("7.0") == "7.0"
    assert normalize_compute_cap("8") == "8.0"
    assert normalize_compute_cap("sm_90") == "9.0"
    with pytest.raises(ValueError, match="compute_cap"):
        normalize_compute_cap("garbage")
    with pytest.raises(ValueError, match="compute_cap"):
        normalize_compute_cap("")


@pytest.mark.parametrize("compute_cap", ["6.1", "7.0", "8.6"])
def test_fp8_rejected_below_ada_with_advice(compute_cap: str) -> None:
    gpu = make_gpu("GPU-test-fp8", compute_cap=compute_cap)
    ok, reasons = check_compatibility(gpu, make_workload(requires_dtypes=["fp8"]))
    assert ok is False
    assert any("fp8" in reason and "sm_89" in reason for reason in reasons)


def test_fp8_accepted_on_ada() -> None:
    gpu = make_gpu("GPU-test-ada", compute_cap="8.9")
    ok, reasons = check_compatibility(gpu, make_workload(requires_dtypes=["fp8"]))
    assert ok is True
    assert reasons == []


@pytest.mark.parametrize("compute_cap", ["6.1", "7.0"])
def test_bf16_rejected_on_pascal_and_volta(compute_cap: str) -> None:
    gpu = make_gpu("GPU-test-bf16", compute_cap=compute_cap)
    ok, reasons = check_compatibility(gpu, make_workload(requires_dtypes=["bf16"]))
    assert ok is False
    assert any("bf16" in reason for reason in reasons)


def test_bf16_accepted_on_ampere() -> None:
    gpu = make_gpu("GPU-test-bf16", compute_cap="8.6")
    ok, reasons = check_compatibility(gpu, make_workload(requires_dtypes=["bf16"]))
    assert ok is True
    assert reasons == []


@pytest.mark.parametrize("compute_cap", ["6.1", "7.0", "7.5"])
def test_flash_attn_rejected_below_ampere(compute_cap: str) -> None:
    gpu = make_gpu("GPU-test-fa", compute_cap=compute_cap)
    ok, reasons = check_compatibility(gpu, make_workload(requires_flash_attn=True))
    assert ok is False
    assert any("FlashAttention" in reason for reason in reasons)


def test_flash_attn_accepted_on_ampere() -> None:
    gpu = make_gpu("GPU-test-fa", compute_cap="8.0")
    ok, reasons = check_compatibility(gpu, make_workload(requires_flash_attn=True))
    assert ok is True
    assert reasons == []


def test_unknown_compute_cap_fails_closed() -> None:
    gpu = make_gpu("GPU-test-unknown", compute_cap="4.0")
    ok, reasons = check_compatibility(gpu, make_workload())
    assert ok is False
    assert any("unknown compute capability" in reason for reason in reasons)


def test_unknown_dtype_rejected_at_model_construction() -> None:
    with pytest.raises(ValueError, match="unknown dtype"):
        Workload(id="bad", vram_required_mib=100, requires_dtypes=("fp4",))


def test_int8_dp4a_allowed_on_pascal() -> None:
    gpu = make_gpu("GPU-test-p40", compute_cap="6.1")
    ok, reasons = check_compatibility(gpu, make_workload(requires_dtypes=["int8_dp4a"]))
    assert ok is True
    assert reasons == []


def test_reference_gpu_spec() -> None:
    p40 = reference_gpu_spec("Tesla P40")
    assert p40.mem_type == "gddr5"
    assert p40.bandwidth_gbs == 346.0
    v100 = reference_gpu_spec("Tesla V100-SXM2-16GB")
    assert v100.mem_type == "hbm2"
    assert v100.bandwidth_gbs == 900.0
    rtx = reference_gpu_spec("NVIDIA GeForce RTX 3060")
    assert rtx.mem_type == "gddr6"
    unknown = reference_gpu_spec("Mystery Accelerator 9000")
    assert unknown.mem_type == "unknown"
    assert unknown.bandwidth_gbs == 0.0


def test_supported_dtypes_lookup() -> None:
    assert "8.6" in CAPABILITY_TABLE
    assert supported_dtypes("4.0") == frozenset()
    assert supported_dtypes("sm_89") == CAPABILITY_TABLE["8.9"].dtypes
