# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
# Modifications for Volta (sm_70) and Turing (sm_75) support: Copyright 2026 CudaXceed / fitq-Volta contributors
"""CPU-runnable unit tests for FITQ 2.0 Volta (sm_70) and Turing (sm_75) support."""
from __future__ import annotations

import types
from pathlib import Path

import pytest
import torch
import torch.nn as nn

from fitq.convert import cholesky, hf_generic, runner, syrk
from fitq.convert.enc import pmvit
from fitq.convert.runtime import build as cuda_build
from fitq.convert.runtime import compat, gdn_fast


def _mock_nvidia_cc(monkeypatch, cc: tuple[int, int], smem_optin: int | None = None):
    monkeypatch.setattr(torch.version, "hip", None, raising=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev=None: cc)
    props = types.SimpleNamespace(
        major=cc[0],
        minor=cc[1],
        shared_memory_per_block=49152,
        shared_memory_per_block_optin=smem_optin,
    )
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _dev=None: props)


def test_cuda_sources_have_sm7x_reduce_polyfill_and_turing_smem_fallback():
    enc_dir = Path(__file__).resolve().parents[1] / "fitq" / "convert" / "enc"

    common = (enc_dir / "fitq2_common.cuh").read_text(encoding="utf-8")
    assert "FITQ2_SM7X_REDUCE_POLYFILL" in common
    assert "defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 800)" in common
    for fn in ("__reduce_add_sync", "__reduce_min_sync", "__reduce_max_sync", "__reduce_or_sync"):
        assert f"#define {fn}" in common

    for fname in ("fitq2_viterbi.cu", "fitq2_v4_fused.cu", "fitq2_v8_fused.cu", "fitq2_v16_fused.cu"):
        src = (enc_dir / fname).read_text(encoding="utf-8")
        assert (
            "cudaDevAttrMaxSharedMemoryPerBlockOptin" in src or "sharedMemPerBlockOptin" in src
        ), f"{fname} missing runtime opt-in SMEM query"
        assert "ext_cand" in src or "use_ext" in src or "ex_cand" in src, f"{fname} missing 64 KiB Turing candidate fallback"

    fast_src = (enc_dir / "fitq2_fast_cuda.cu").read_text(encoding="utf-8")
    for forbidden in ("__nv_bfloat16", "cp.async", "__reduce_add_sync", "__reduce_min_sync", "__reduce_max_sync"):
        assert forbidden not in fast_src, f"fitq2_fast_cuda.cu unexpectedly contains Ampere+ symbol {forbidden}"


def test_build_arch_support_and_flags_for_sm70_sm75(monkeypatch):
    monkeypatch.setattr(torch.version, "hip", None, raising=False)

    for arch, suf in (((7, 0), "sm70"), ((7, 5), "sm75"), ((8, 0), ""), ((8, 6), "sm86"), ((8, 9), "sm89"), ((12, 0), "sm120")):
        assert cuda_build.is_supported_arch(arch) is True
        assert cuda_build.arch_suffix(arch) == suf
        assert cuda_build.parse_arch(f"sm_{arch[0]}{arch[1]}") == arch

    for bad in ((6, 0), (6, 1), (7, 2), (5, 2)):
        assert cuda_build.is_supported_arch(bad) is False
        with pytest.raises(RuntimeError):
            cuda_build.arch_suffix(bad)
        with pytest.raises(ValueError):
            cuda_build.parse_arch(f"sm_{bad[0]}{bad[1]}")

    for arch in ((7, 0), (7, 5)):
        _host, dev = cuda_build.flags("fitq2_v16_fused", arch, [("/tmp/x", "/home")])
        assert f"-arch=sm_{arch[0]}{arch[1]}" in dev
        assert "-DFITQ2_SM12X" not in dev

    _host, dev120 = cuda_build.flags("fitq2_v16_fused", (12, 0), [("/tmp/x", "/home")])
    assert "-arch=sm_120" in dev120
    assert "-DFITQ2_SM12X" in dev120


def test_compat_smem_dtype_triton_and_grouped_mm_for_sm70_sm75(monkeypatch):
    monkeypatch.delenv("FITQ_COMPUTE_DTYPE", raising=False)
    assert compat._OPTIN_SMEM_BY_CC[(7, 0)] == 98304
    assert compat._OPTIN_SMEM_BY_CC[(7, 5)] == 65536

    # Volta sm_70: 96 KiB opt-in SMEM, FP16 default compute dtype, no Triton/grouped_mm
    _mock_nvidia_cc(monkeypatch, (7, 0), smem_optin=None)
    assert compat.max_smem_optin(0) == 98304
    assert compat.is_volta_cuda(0) is True
    assert compat.is_turing_cuda(0) is False
    assert compat.is_volta_or_turing_cuda(0) is True
    assert compat.supports_triton_cuda(0) is False
    assert compat.supports_grouped_mm(0) is False
    assert compat.default_compute_dtype("cuda") == torch.float16

    # Turing sm_75: 64 KiB opt-in SMEM, FP16 default compute dtype, no Triton/grouped_mm
    _mock_nvidia_cc(monkeypatch, (7, 5), smem_optin=None)
    assert compat.max_smem_optin(0) == 65536
    assert compat.is_volta_cuda(0) is False
    assert compat.is_turing_cuda(0) is True
    assert compat.is_volta_or_turing_cuda(0) is True
    assert compat.supports_triton_cuda(0) is False
    assert compat.supports_grouped_mm(0) is False
    assert compat.default_compute_dtype("cuda") == torch.float16

    # Env override respected
    monkeypatch.setenv("FITQ_COMPUTE_DTYPE", "fp32")
    assert compat.default_compute_dtype("cuda") == torch.float32
    monkeypatch.setenv("FITQ_COMPUTE_DTYPE", "bf16")
    assert compat.default_compute_dtype("cuda") == torch.bfloat16
    monkeypatch.delenv("FITQ_COMPUTE_DTYPE", raising=False)

    # Ampere sm_80: BF16 default, Triton & grouped_mm enabled
    _mock_nvidia_cc(monkeypatch, (8, 0), smem_optin=167936)
    assert compat.is_volta_or_turing_cuda(0) is False
    assert compat.supports_triton_cuda(0) is True
    assert compat.supports_grouped_mm(0) is True
    assert compat.default_compute_dtype("cuda") == torch.bfloat16
    assert compat.default_compute_dtype("cpu") == torch.bfloat16


def test_cholesky_fp64_policy_distinguishes_volta_from_turing(monkeypatch):
    cholesky.clear_cholesky_cache()
    try:
        # Volta sm_70 has 1/2-rate FP64 -> stays on GPU FP64 even for large n >= 4096
        _mock_nvidia_cc(monkeypatch, (7, 0))
        assert cholesky.is_low_fp64_gpu(0) is False
        assert cholesky.should_use_cpu_cholesky(0, 8192, for_async_prefetch=True) is False

        cholesky.clear_cholesky_cache()
        # Turing sm_75 has 1/32-rate FP64 -> uses CPU-BLAS FP64 prefetch for large n >= 4096, keeps small n on GPU
        _mock_nvidia_cc(monkeypatch, (7, 5))
        assert cholesky.is_low_fp64_gpu(0) is True
        assert cholesky.should_use_cpu_cholesky(0, 2048, for_async_prefetch=True) is False
        assert cholesky.should_use_cpu_cholesky(0, 4096, for_async_prefetch=True) is True
    finally:
        cholesky.clear_cholesky_cache()


def test_pmvit_ref_smem_check_allows_cuda_sm70_and_sm75_while_refusing_hip_64k(monkeypatch):
    # Volta sm_70 (96 KiB) passes
    _mock_nvidia_cc(monkeypatch, (7, 0), smem_optin=98304)
    pmvit._check_fitq2_ref_smem(0, "fq4")

    # Turing sm_75 (64 KiB) passes on CUDA via runtime ext_cand64 fallback (27,712 B SMEM)
    _mock_nvidia_cc(monkeypatch, (7, 5), smem_optin=65536)
    pmvit._check_fitq2_ref_smem(0, "fq4")

    # Hypothetical < 27,712 B CUDA device still refuses loudly
    _mock_nvidia_cc(monkeypatch, (7, 5), smem_optin=16384)
    with pytest.raises(RuntimeError, match="27712"):
        pmvit._check_fitq2_ref_smem(0, "fq4")

    # AMD ROCm/HIP 64 KiB LDS still refuses fitq2_enc cleanly (preserving ROCm parity contract)
    monkeypatch.setattr(torch.version, "hip", "7.1.0", raising=False)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _dev=None: types.SimpleNamespace(shared_memory_per_block=65536),
    )
    with pytest.raises(RuntimeError, match="93248.*65536"):
        pmvit._check_fitq2_ref_smem(0, "fq4")


def test_syrk_and_gdn_disable_triton_on_sm70_sm75(monkeypatch):
    class _FakeCuda2D:
        is_cuda = True
        device = torch.device("cuda", 0)
        dtype = torch.float32
        shape = (4096, 2048)

        def dim(self):
            return 2

    class _FakeCuda4D:
        is_cuda = True
        device = torch.device("cuda", 0)
        ndim = 4
        shape = (1, 8, 64, 64)

    monkeypatch.setattr(syrk, "_TRITON_OK", True)
    monkeypatch.setattr(gdn_fast, "_HAS_TRITON", True)

    for cc in ((7, 0), (7, 5)):
        _mock_nvidia_cc(monkeypatch, cc)
        assert syrk._use_triton_for(_FakeCuda2D(), "auto") is False
        assert gdn_fast._can_use_fast_chunk_gdn(_FakeCuda4D(), _FakeCuda4D(), _FakeCuda4D(), 64, {}) is False

    _mock_nvidia_cc(monkeypatch, (8, 0))
    assert syrk._use_triton_for(_FakeCuda2D(), "auto") is True
    assert gdn_fast._can_use_fast_chunk_gdn(_FakeCuda4D(), _FakeCuda4D(), _FakeCuda4D(), 64, {}) is True


def test_quantize_preflight_accepts_sm70_sm75_and_refuses_pascal(monkeypatch, tmp_path):
    from fitq import quantize as fq_quantize
    from fitq.format import header as hx_header

    model_dir = tmp_path / "model"
    model_dir.mkdir()
    (model_dir / "config.json").write_text('{"model_type":"llama"}', encoding="utf-8")
    plan = {
        "model": str(model_dir),
        "out": str(tmp_path / "out"),
        "work": str(tmp_path / "work"),
        "device": "cuda:0",
        "gpus": ["0"],
        "stages": [{"name": "convert"}],
    }
    args = types.SimpleNamespace(device="cuda:0")
    monkeypatch.setattr(hx_header, "source_files_meta", lambda _d: {})
    monkeypatch.setattr(fq_quantize, "_check_out_overwrite_preflight", lambda *_a, **_k: None)
    monkeypatch.setattr(fq_quantize, "_check_thp_advisory", lambda: [])
    monkeypatch.setattr(fq_quantize, "_check_cuda_preflight", lambda **_k: {"ok": True})

    for cc in ((7, 0), (7, 5), (8, 0)):
        monkeypatch.setattr(fq_quantize, "_query_nvidia_smi_gpus", lambda _cc=cc: {"0": ("GPU", _cc)})
        fq_quantize._preflight_checks(plan, args)

    monkeypatch.setattr(fq_quantize, "_query_nvidia_smi_gpus", lambda: {"0": ("GTX 1080", (6, 1))})
    with pytest.raises(fq_quantize.QuantizeError, match=r"sm_61.*Volta \(sm_70\).*Turing \(sm_75\)"):
        fq_quantize._preflight_checks(plan, args)


def test_top_level_experts_resolution_and_hf_generic_detection():
    class _TopLevelExpertsLayer(nn.Module):
        def __init__(self):
            super().__init__()
            self.experts = nn.Module()
            self.experts.gate_up_proj = nn.Parameter(torch.zeros(4, 16, 8))
            self.experts.down_proj = nn.Parameter(torch.zeros(4, 8, 8))

    layer = _TopLevelExpertsLayer()
    down = runner.resolve_unit_params(layer, 0, "model.layers.0.", ("model.layers.0.experts.down_proj",), "experts", "L0.experts.down")
    gu = runner.resolve_unit_params(layer, 0, "model.layers.0.", ("model.layers.0.experts.gate_up_proj",), "experts", "L0.experts.gate_up")
    assert down == [layer.experts.down_proj]
    assert gu == [layer.experts.gate_up_proj]

    cfg = {
        "model_type": "custom_top_moe",
        "architectures": ["CustomTopMoeForCausalLM"],
        "num_hidden_layers": 2,
        "hidden_size": 128,
        "num_attention_heads": 4,
        "num_experts": 8,
    }
    tnames = [
        "model.layers.0.self_attn.q_proj.weight",
        "model.layers.0.experts.gate_up_proj",
        "model.layers.0.experts.down_proj",
        "model.layers.0.router.proj.weight",
    ]
    assert hf_generic.is_standard_hf_transformer(cfg, tnames, model_type="custom_top_moe") is True
