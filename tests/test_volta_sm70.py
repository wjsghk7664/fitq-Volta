# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 wjsghk7664
"""Regression tests for NVIDIA Volta (sm_70 / Tesla V100) support and multi-GPU Dense LPT bin-packing."""
from __future__ import annotations

import os
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
ENC_DIR = ROOT / "fitq" / "convert" / "enc"


def test_volta_sm70_cuda_kernels_have_hip_safe_polyfill():
    """All 6 CUDA trellis encoders include the Volta sm_70 warp-reduce polyfill guarded against HIP."""
    expected_guard = "#if !defined(__HIP_PLATFORM_AMD__) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 800)"
    for cu_name in (
        "pm_viterbi.cu",
        "pmfast32.cu",
        "pmsplit.cu",
        "pmsplit_q2_fused.cu",
        "pmsplit_sm12x.cu",
        "syav_fused.cu",
    ):
        src = (ENC_DIR / cu_name).read_text(encoding="utf-8")
        assert "FITQ_SM70_VOLTA_POLYFILL" in src, f"missing Volta polyfill in {cu_name}"
        assert expected_guard in src, f"missing HIP-safe guard in {cu_name}"
    sm12x_src = (ENC_DIR / "pmsplit_sm12x.cu").read_text(encoding="utf-8")
    assert "di.cc_major == 7" in sm12x_src, "missing Volta 96 KiB spill-free dispatch in pmsplit_sm12x.cu"


def test_volta_sm70_build_and_compat_contracts(monkeypatch):
    torch = pytest.importorskip("torch")
    from fitq.convert.runtime import build as cb
    from fitq.convert.runtime import compat

    assert cb.is_supported_arch((7, 0)) is True
    assert cb.is_supported_arch((8, 0)) is True
    assert cb.is_supported_arch((8, 6)) is True
    assert cb.is_supported_arch((12, 0)) is True
    assert cb.is_supported_arch((6, 1)) is False
    assert cb.is_supported_arch((7, 5)) is False
    assert cb.arch_suffix((7, 0)) == "sm70"
    assert cb.arch_suffix((8, 0)) == ""
    assert "hx_pmsplit_sm12x" in cb.arch_kernels((7, 0))
    assert compat._OPTIN_SMEM_BY_CC[(7, 0)] == 98304

    monkeypatch.setenv("FITQ_COMPUTE_DTYPE", "fp16")
    assert compat.default_compute_dtype("cpu") == torch.float16
    monkeypatch.setenv("FITQ_COMPUTE_DTYPE", "bf16")
    assert compat.default_compute_dtype("cpu") == torch.bfloat16
    monkeypatch.setenv("FITQ_COMPUTE_DTYPE", "fp32")
    assert compat.default_compute_dtype("cpu") == torch.float32
    monkeypatch.delenv("FITQ_COMPUTE_DTYPE", raising=False)
    monkeypatch.setattr(compat, "is_volta_cuda", lambda dev=None: True)
    assert compat.default_compute_dtype("cuda") == torch.float16
    monkeypatch.setattr(compat, "is_volta_cuda", lambda dev=None: False)
    assert compat.default_compute_dtype("cuda") == torch.bfloat16


def test_call_causal_mask_fn_transformers_4x_and_5x_compat():
    torch = pytest.importorskip("torch")
    from fitq.convert.runtime.compat import call_causal_mask_fn

    seen_4x = {}
    def fn_4x(config, input_embeds, attention_mask, cache_position):
        seen_4x["shape"] = tuple(input_embeds.shape)
        seen_4x["cp_len"] = int(cache_position.shape[0])
        return "ok4"

    x = torch.zeros(2, 5, 8)
    assert call_causal_mask_fn(fn_4x, config=None, inputs_embeds=x, attention_mask=None, past_key_values=None) == "ok4"
    assert seen_4x == {"shape": (2, 5, 8), "cp_len": 5}

    seen_5x = {}
    def fn_5x(config, inputs_embeds, attention_mask, past_key_values=None):
        seen_5x["shape"] = tuple(inputs_embeds.shape)
        return "ok5"

    assert call_causal_mask_fn(fn_5x, config=None, inputs_embeds=x, attention_mask=None, past_key_values=None) == "ok5"
    assert seen_5x == {"shape": (2, 5, 8)}


def test_plan_dense_tasks_multi_gpu_lpt_bins_and_zero_copy_lead_bin0(monkeypatch):
    torch = pytest.importorskip("torch")
    import torch.nn as nn
    from fitq.convert import layer as fq_layer

    class _DenseLayer(nn.Module):
        def __init__(self):
            super().__init__()
            self.self_attn = nn.Module()
            self.self_attn.q_proj = nn.Linear(64, 64, bias=False)
            self.self_attn.k_proj = nn.Linear(64, 32, bias=False)
            self.self_attn.v_proj = nn.Linear(64, 32, bias=False)
            self.self_attn.o_proj = nn.Linear(64, 64, bias=False)
            self.mlp = nn.Module()
            self.mlp.gate_proj = nn.Linear(64, 192, bias=False)
            self.mlp.up_proj = nn.Linear(64, 192, bias=False)
            self.mlp.down_proj = nn.Linear(192, 64, bias=False)
            for m in self.modules():
                if isinstance(m, nn.Linear):
                    nn.init.ones_(m.weight)

    lyr = _DenseLayer()
    hres = {
        "leader": {
            "self_attn.q_proj": "self_attn.q_proj",
            "self_attn.k_proj": "self_attn.q_proj",
            "self_attn.v_proj": "self_attn.q_proj",
            "self_attn.o_proj": "self_attn.o_proj",
            "mlp.gate_proj": "mlp.gate_proj",
            "mlp.up_proj": "mlp.gate_proj",
            "mlp.down_proj": "mlp.down_proj",
        },
        "H": {
            "self_attn.q_proj": torch.eye(64),
            "self_attn.o_proj": torch.eye(64),
            "mlp.gate_proj": torch.eye(64),
            "mlp.down_proj": torch.eye(192),
        },
        "n": {
            "self_attn.q_proj": 100,
            "self_attn.o_proj": 100,
            "mlp.gate_proj": 100,
            "mlp.down_proj": 100,
        },
        "n_tok": 100,
    }
    ctx = types.SimpleNamespace(
        settings=types.SimpleNamespace(linear_role=lambda name, l: "mlp" if "mlp." in name else "attn",
                                       checkpoint_local=lambda name: name),
        attn_plain8=False,
        choice_of=lambda role, unit: types.SimpleNamespace(name="t4", describe=lambda: {"code": "t4"}),
        protect=None,
        width_choice={},
        twosided=False,
        dense_twosided=False,
        onesided=set(),
        shared_expert_inputs=set(),
        experts_module="mlp.experts",
        in_rot_shared=False,
        sign_groups={},
    )
    monkeypatch.delenv("FITQ_DENSE_LEGACY_SHARDS", raising=False)
    planned = fq_layer.plan_dense_tasks(lyr, 0, "model.layers.0.", "L0", hres, None, ctx, lambda *_: None, n_shards=3)
    tasks = planned["tasks"]
    assert len(tasks) == 3
    # Slot 0 must carry the largest Hessian (mlp.down_proj: 192x192) for zero-copy lead execution!
    assert "mlp.down_proj" in tasks[0]["names"]
    all_names = [n for t in tasks for n in t["names"]]
    assert sorted(all_names) == sorted(planned["order"])
