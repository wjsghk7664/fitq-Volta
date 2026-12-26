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
    orig_overwrite = fq_quantize._check_out_overwrite_preflight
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


def test_r1_compute_dtype_signature_and_mixed_gpu_preflight(monkeypatch, tmp_path):
    from fitq import quantize as fq_quantize
    from fitq.format import header as hx_header

    # 1. Invalid FITQ_COMPUTE_DTYPE fails closed in compat & preflight
    monkeypatch.setenv("FITQ_COMPUTE_DTYPE", "fp8")
    with pytest.raises(ValueError, match="unsupported FITQ_COMPUTE_DTYPE"):
        compat.default_compute_dtype("cuda")
    monkeypatch.delenv("FITQ_COMPUTE_DTYPE", raising=False)

    # 2. plan_signature changes whenever compute_dtype changes
    base_plan = {
        "model": str(tmp_path / "m"),
        "out": str(tmp_path / "o"),
        "work": str(tmp_path / "w"),
        "device": "cuda:0",
        "gpus": ["0"],
        "sizing": {"mode": "bpw", "value": 3.0},
        "fitq_format": "2.0",
        "stages": [],
    }
    s_fp16 = fq_quantize.plan_signature({**base_plan, "compute_dtype": "torch.float16"})
    s_bf16 = fq_quantize.plan_signature({**base_plan, "compute_dtype": "torch.bfloat16"})
    s_fp32 = fq_quantize.plan_signature({**base_plan, "compute_dtype": "torch.float32"})
    assert len({s_fp16, s_bf16, s_fp32}) == 3

    # 3. driver.py includes arch.dtype in sig_inputs
    driver_src = (Path(__file__).resolve().parents[1] / "fitq" / "convert" / "driver.py").read_text(encoding="utf-8")
    assert "precision=precision, dtype=str(arch.dtype)" in driver_src

    # 4. Mixed sm_75 + sm_86 multi-GPU refused under auto, accepted when FITQ_COMPUTE_DTYPE=fp16 is pinned
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    (model_dir / "config.json").write_text('{"model_type":"llama"}', encoding="utf-8")
    args = types.SimpleNamespace(device="cuda:0")
    orig_overwrite = fq_quantize._check_out_overwrite_preflight
    monkeypatch.setattr(hx_header, "source_files_meta", lambda _d: {})
    monkeypatch.setattr(fq_quantize, "_check_out_overwrite_preflight", lambda *_a, **_k: None)
    monkeypatch.setattr(fq_quantize, "_check_thp_advisory", lambda: [])
    monkeypatch.setattr(fq_quantize, "_check_cuda_preflight", lambda **_k: {"ok": True})
    monkeypatch.setattr(
        fq_quantize,
        "_query_nvidia_smi_gpus",
        lambda: {"0": ("RTX 2080 Ti", (7, 5)), "1": ("RTX 3090", (8, 6))},
    )
    mix_plan = {
        "model": str(model_dir),
        "out": str(tmp_path / "out"),
        "work": str(tmp_path / "work"),
        "device": "cuda:0",
        "gpus": ["0", "1"],
        "stages": [{"name": "convert"}],
    }
    with pytest.raises(fq_quantize.QuantizeError, match="incompatible default compute dtypes"):
        fq_quantize._preflight_checks(dict(mix_plan), args)

    monkeypatch.setenv("FITQ_COMPUTE_DTYPE", "fp16")
    pinned = dict(mix_plan)
    fq_quantize._preflight_checks(pinned, args)
    assert pinned["compute_dtype"] == "torch.float16"

    # 5. R2 regressions:
    # (a) Explicit single-GPU --device cuda:0 on mixed sm_75 + sm_86 host MUST succeed (selects only GPU 0 -> fp16)
    monkeypatch.delenv("FITQ_COMPUTE_DTYPE", raising=False)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    single_on_mixed = {
        "model": str(model_dir),
        "out": str(tmp_path / "out_single_mixed"),
        "work": str(tmp_path / "work_single_mixed"),
        "device": "cuda:0",
        "gpus": [],
        "stages": [{"name": "convert"}],
    }
    fq_quantize._preflight_checks(single_on_mixed, types.SimpleNamespace(device="cuda:0"))
    assert single_on_mixed["compute_dtype"] == "torch.float16"

    single_gpu1 = {
        k: v for k, v in single_on_mixed.items() if k != "compute_dtype"
    }
    single_gpu1.update(device="cuda:1", out=str(tmp_path / "out_single_mixed1"))
    fq_quantize._preflight_checks(single_gpu1, types.SimpleNamespace(device="cuda:1"))
    assert single_gpu1["compute_dtype"] == "torch.bfloat16"

    # (b) Post-convert resume (convert=done, verify=failed) with existing checkpoint passes overwrite preflight
    import json
    out_res = tmp_path / "out_post_convert_resume"
    work_res = tmp_path / "work_post_convert_resume"
    out_res.mkdir()
    work_res.mkdir()
    (out_res / "fitq_manifest.json").write_text("{}", encoding="utf-8")
    (out_res / "model.safetensors").write_bytes(b"shard")
    monkeypatch.setattr(fq_quantize, "_check_out_overwrite_preflight", orig_overwrite)
    res_plan = {
        "model": str(model_dir),
        "out": str(out_res),
        "work": str(work_res),
        "device": "cuda:0",
        "gpus": ["0"],
        "sizing": {"mode": "bpw", "value": 3.0},
        "fitq_format": "2.0",
        "stages": [{"name": "convert"}, {"name": "verify"}],
    }
    res_plan["compute_dtype"] = fq_quantize._resolve_plan_compute_dtype(res_plan, device_hint="cuda:0")
    assert res_plan["compute_dtype"] == "torch.float16"
    (work_res / "pipeline_state.json").write_text(json.dumps({
        "format": fq_quantize.PIPELINE_STATE_FORMAT,
        "signature": fq_quantize.plan_signature(res_plan),
        "stages": {"convert": {"state": "done", "rc": 0}, "verify": {"state": "failed", "rc": 1}},
    }), encoding="utf-8")
    # Fresh plan dict (as built on resume) MUST pass preflight overwrite check without signature mismatch!
    res_plan_2 = {k: v for k, v in res_plan.items() if k != "compute_dtype"}
    fq_quantize._preflight_checks(res_plan_2, types.SimpleNamespace(device="cuda:0"))
    assert res_plan_2["compute_dtype"] == "torch.float16"

    # 6. R3 regressions:
    # (a) UUID-based mixed GPU allocation (CUDA_VISIBLE_DEVICES / plan['gpus'] with GPU-UUID) catches mixed dtype!
    monkeypatch.setattr(
        fq_quantize,
        "_query_nvidia_smi_uuid_map",
        lambda: {"GPU-aaaa": "0", "gpu-aaaa": "0", "GPU-bbbb": "1", "gpu-bbbb": "1"},
    )
    uuid_mix = {
        "model": str(model_dir),
        "out": str(tmp_path / "out_uuid_mix"),
        "work": str(tmp_path / "work_uuid_mix"),
        "device": "cuda:0",
        "gpus": ["GPU-aaaa", "GPU-bbbb"],
        "stages": [{"name": "convert"}],
    }
    with pytest.raises(fq_quantize.QuantizeError, match="incompatible default compute dtypes"):
        fq_quantize._preflight_checks(dict(uuid_mix), args)

    # (b) pmvit._load_enc sets torch.cuda.device(dev) before loading CUDA extension (multi-GPU mixed arch safety)
    entered: list[object] = []

    class _RecDev:
        def __init__(self, d):
            self.d = d

        def __enter__(self):
            entered.append(self.d)

        def __exit__(self, *_a):
            return False

    monkeypatch.setattr(pmvit, "_use_metal_backend", lambda _d=None: False)
    monkeypatch.setattr(torch.cuda, "device", lambda d: _RecDev(d))
    monkeypatch.setattr(pmvit, "load", lambda name: f"loaded:{name}")
    got = pmvit._load_enc("fitq2_v4_fused", torch.device("cuda:1"))
    assert got == "loaded:fitq2_v4_fused"
    assert entered == [torch.device("cuda:1")]


def test_r1_fp16_guard_overflow_and_long_stream_isolation(monkeypatch):
    from contextlib import contextmanager
    from fitq.convert import capture_accel
    from fitq.convert.runtime import streamio

    written: list[tuple[int, torch.Tensor]] = []

    class _FakeWriter:
        dtype = torch.float16
        digest = None
        end_row = 0

        def put(self, i_b: int, y: torch.Tensor) -> None:
            written.append((i_b, y.clone()))

    class _FakeStream:
        def __init__(self, name: str, ids: torch.Tensor):
            self.name = name
            self.ids = ids
            self.valid_mask = None

        @property
        def N(self) -> int:
            return int(self.ids.shape[0])

    @contextmanager
    def _fake_writer(*_a, **_k):
        yield _FakeWriter()

    monkeypatch.setattr(streamio, "stream_writer", _fake_writer)

    # Case A: batch 0 of base overflows FP16 intermediate, FP32 result > 65504 -> MUST fail BEFORE out.put()
    class _BigLayer(nn.Module):
        def __init__(self):
            super().__init__()
            self.lin = nn.Linear(4, 4, bias=False)
            with torch.no_grad():
                self.lin.weight.copy_(torch.eye(4))

    class _BigArch:
        dtype = torch.float16

        def experts(self, _layer):
            return None

        def embed(self, ids):
            return torch.full((ids.shape[0], ids.shape[1], 4), 40000.0, dtype=torch.float16)

        def run_layer(self, layer, _l, x_in, _ids):
            return layer.lin(x_in) * 2.0

    written.clear()
    st_base = _FakeStream("base", torch.zeros((2, 2), dtype=torch.long))
    with pytest.raises(RuntimeError, match="FITQ_FP16_OVERFLOW"):
        capture_accel.run_serial_capture_stream(
            arch=_BigArch(), layer=_BigLayer().half(), l=0, ai=0, par=0, st=st_base, bs=1,
            dev=torch.device("cpu"), streams={"base": st_base}, hooks=None, recd=None, utap={},
            comp_input=lambda *_a: None, app_kw={}, low_disk_reclaim=False,
        )
    assert written == [], "overflowing FP32 output must never be written to FP16 stream"

    # Case B: long stream batch 0 overflow MUST NOT clear already-accumulated base HessianHooks
    from fitq.convert.capture import HessianHooks

    class _LongOverflowArch(_BigArch):
        def embed(self, ids):
            return torch.full((ids.shape[0], ids.shape[1], 4), 1.0, dtype=torch.float16)

        def run_layer(self, layer, _l, x_in, _ids):
            y = layer.lin(x_in)
            return torch.full_like(y, float("inf")) if x_in.dtype == torch.float16 else y

    layer_b = _BigLayer().half()
    hooks = HessianHooks(layer_b)
    hooks.H["lin"] = torch.eye(4, dtype=torch.float64)
    hooks.n["lin"] = 8
    hooks.leader["lin"] = "lin"
    hooks.n_tok = 8
    st_long = _FakeStream("long", torch.zeros((1, 2), dtype=torch.long))
    with pytest.raises(RuntimeError, match="FITQ_FP16_OVERFLOW"):
        capture_accel.run_serial_capture_stream(
            arch=_LongOverflowArch(), layer=layer_b, l=0, ai=0, par=0, st=st_long, bs=1,
            dev=torch.device("cpu"), streams={"base": st_base, "long": st_long}, hooks=hooks, recd=None, utap={},
            comp_input=lambda *_a: None, app_kw={}, low_disk_reclaim=False,
        )
    assert hooks.n["lin"] >= 8 and hooks.n_tok == 8 and "lin" in hooks.H
    hooks.remove()


def test_r1_probe_math_fp16_preserves_fp16_without_bf16_rounding(monkeypatch):
    from fitq.budget import probe_math as pm

    # Force native=True on CPU to exercise the exact transfers.native store branch
    orig_init = pm._ExpertTransfers.__init__

    def _force_native_init(self, source, dev, step, single):
        orig_init(self, source, dev, step, single)
        self.native = True

    monkeypatch.setattr(pm._ExpertTransfers, "__init__", _force_native_init)
    w = torch.full((2, 8, 8), 1.0009765625, dtype=torch.float16)
    out = pm._expert_weights(w, [(127.0, None)], seed=7, rot_out=False, compute_dev=torch.device("cpu"))[0]
    assert out.dtype == torch.float16
    # 1.0009765625 is exact in FP16 but would round to 1.0 if bounced through BF16
    assert float(out.mean().item()) == pytest.approx(1.0009765625, rel=0, abs=1e-6)


def test_r1_build_arch_all_filters_nvcc_supported_archs(monkeypatch, capsys):
    monkeypatch.setattr(torch.version, "hip", None, raising=False)
    monkeypatch.setattr(cuda_build, "nvcc_supported_archs", lambda: {(8, 0), (8, 6), (8, 9), (9, 0), (10, 0), (12, 0)})
    monkeypatch.setattr(cuda_build, "runtime_kernels", lambda: ["fitq2_enc"])
    monkeypatch.setattr(cuda_build, "arch_kernels", lambda _a: [])
    monkeypatch.setattr(cuda_build, "prebuild_missing", lambda *_a, **_k: None)
    monkeypatch.setattr(cuda_build, "kernel_sha", lambda _n: "0" * 64)
    built: list[tuple[int, int]] = []
    monkeypatch.setattr(cuda_build, "load", lambda _n, arch: built.append(arch))

    cuda_build.main(["--arch", "all", "--jobs", "1"])
    out = capsys.readouterr().out
    assert (7, 0) not in built and (7, 5) not in built
    assert built == [(8, 0), (8, 6), (8, 9), (9, 0), (10, 0), (12, 0)]
    assert "skipping unsupported nvcc arch(s)" in out and "sm_70" in out

    # Explicit --arch sm_70 must NOT be silently skipped
    built.clear()
    cuda_build.main(["--arch", "sm_70", "--jobs", "1"])
    assert built == [(7, 0)]


def test_r1_plain8_rounding_fast_without_triton_raises_runtime_error(monkeypatch):
    from contextlib import nullcontext
    from fitq.convert import rounding_fast
    from fitq.convert.quantizers import Plain8Quantizer

    monkeypatch.setattr(rounding_fast, "_HAS_TRITON", False)
    monkeypatch.setattr(cuda_build, "cuda_fast_ops", lambda _dev: None)
    monkeypatch.setattr(torch.cuda, "device", lambda _dev: nullcontext())
    W = torch.randn(8, 16)
    H = torch.eye(16)
    q = Plain8Quantizer(fp32_scales=True)
    with pytest.raises(RuntimeError, match="Triton is not installed"):
        rounding_fast.ldlq_plain_triton(W, H, q, 0.01, 16, "plain8")
