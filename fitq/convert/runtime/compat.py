# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""PyTorch version compatibility helpers (PyTorch 2.3–2.15+).

Centralises the three APIs that changed across PyTorch 2.7–2.9:
  1. ``max_smem_optin(dev)`` — ``DeviceProperties.shared_memory_per_block_optin`` (added in PyTorch 2.7),
     with an architecture-aware compute-capability fallback on PyTorch < 2.7 (never silently swallowing
     ``AttributeError``).
  2. ``set_ieee_fp32`` / ``set_tf32_fp32`` / ``save_fp32_state`` / ``restore_fp32_state`` — unified
     ``fp32_precision`` API on PyTorch >= 2.9, falling back cleanly to ``allow_tf32`` on PyTorch < 2.9
     without ever mixing the two APIs on PyTorch >= 2.9.
  3. ``mm_f32`` / ``bmm_f32`` — fused ``out_dtype=torch.float32`` GEMM on PyTorch >= 2.8 CUDA, cleanly
     cached and falling back to ``torch.mm(a.float(), b.float())`` / ``torch.bmm(a.float(), b.float())``
     on PyTorch < 2.8 (or non-CUDA / non-bf16/fp16 inputs).
"""
from __future__ import annotations

import os
from typing import TYPE_CHECKING, Any

from fitq._lazy import lazy_torch

if TYPE_CHECKING:
    import torch
else:
    torch: Any = lazy_torch()

# Architecture-aware opt-in SMEM per block (bytes) for PyTorch < 2.7 where
# DeviceProperties.shared_memory_per_block_optin is unavailable.
_OPTIN_SMEM_BY_CC: dict[tuple[int, int], int] = {
    (7, 0): 98304,    # Tesla V100 / Volta (96 KiB opt-in SMEM)
    (7, 5): 65536,    # RTX 20xx / T4 / RTX 6000 / Turing (64 KiB opt-in SMEM)
    (8, 0): 167936,   # A100 / CMP 170HX (164 KiB; opt-in 166,912..167,936 B)
    (8, 6): 101376,   # RTX 3090 / GA102 (99 KiB)
    (8, 7): 167936,   # Orin (164 KiB)
    (8, 9): 101376,   # RTX 4090 / L40S / Ada (99 KiB)
    (9, 0): 233472,   # H100 / H200 / Hopper (228 KiB)
    (10, 0): 233472,  # B200 / Blackwell datacenter (228 KiB)
    (12, 0): 101376,  # RTX 5090 / RTX PRO 6000 Blackwell (99 KiB)
    (12, 1): 101376,  # GB10 / Blackwell workstation (99 KiB)
}

_MM_OUT_DTYPE_OK: bool | None = None
_BMM_OUT_DTYPE_OK: bool | None = None
_UNIFIED_MEM_CACHE: dict[int, bool] = {}


def clear_unified_memory_cache() -> None:
    """Clear cached unified-memory device detection results (primarily for tests)."""
    _UNIFIED_MEM_CACHE.clear()


def is_unified_memory_device(dev=None) -> bool:
    """True when CUDA device ``dev`` shares unified system memory (e.g. NVIDIA GB10 / DGX Spark, Orin, Thor)."""
    from fitq.convert.runtime.subprocess_orch import is_unified_memory_gpu_name

    if dev is None:
        idx = int(torch.cuda.current_device())
    elif isinstance(dev, int):
        idx = int(dev)
    else:
        d = torch.device(dev)
        if d.type != "cuda":
            return False
        idx = int(torch.cuda.current_device()) if d.index is None else int(d.index)
    cached = _UNIFIED_MEM_CACHE.get(idx)
    if cached is not None:
        return cached
    is_uni = False
    try:
        props = torch.cuda.get_device_properties(idx)
        if bool(getattr(props, "is_integrated", False)):
            is_uni = True
        elif is_unified_memory_gpu_name(str(getattr(props, "name", ""))):
            is_uni = True
    except Exception:
        is_uni = False
    _UNIFIED_MEM_CACHE[idx] = is_uni
    return is_uni


def max_smem_optin(dev=None) -> int:
    """Return the CUDA device's opt-in dynamic shared memory limit per block (bytes).

    Uses ``torch.cuda.get_device_properties(dev).shared_memory_per_block_optin`` on PyTorch >= 2.7,
    and falls back to an architecture-aware lookup by compute capability on PyTorch < 2.7.
    """
    d = torch.cuda.current_device() if dev is None else dev
    props = torch.cuda.get_device_properties(d)
    if getattr(torch.version, "hip", None):
        base = getattr(props, "shared_memory_per_block", None)
        return int(base) if base is not None and int(base) > 0 else 65536
    optin = getattr(props, "shared_memory_per_block_optin", None)
    if optin is not None and int(optin) > 0:
        return int(optin)
    major = getattr(props, "major", None)
    minor = getattr(props, "minor", None)
    if isinstance(major, int) and isinstance(minor, int):
        cc = (major, minor)
    else:
        cc = tuple(int(x) for x in torch.cuda.get_device_capability(d))
    if cc in _OPTIN_SMEM_BY_CC:
        return _OPTIN_SMEM_BY_CC[cc]
    if cc[0] >= 8:
        return 101376
    base = getattr(props, "shared_memory_per_block", None)
    return int(base) if base is not None and int(base) > 0 else 49152


def _has_fp32_precision_api() -> bool:
    """True when PyTorch exposes the >= 2.9 ``fp32_precision`` API across cuBLAS and cuDNN."""
    matmul = getattr(torch.backends.cuda, "matmul", None)
    cudnn = getattr(torch.backends, "cudnn", None)
    conv = getattr(cudnn, "conv", None)
    rnn = getattr(cudnn, "rnn", None)
    return (
        matmul is not None
        and conv is not None
        and rnn is not None
        and hasattr(matmul, "fp32_precision")
        and hasattr(conv, "fp32_precision")
        and hasattr(rnn, "fp32_precision")
    )


def _fp32_mods():
    return (
        ("cuda.matmul", torch.backends.cuda.matmul),
        ("cudnn.conv", torch.backends.cudnn.conv),
        ("cudnn.rnn", torch.backends.cudnn.rnn),
    )


def disable_matmul_tf32() -> None:
    """Request IEEE FP32 matmuls without changing cuDNN convolution or RNN settings."""
    # The public setter synchronizes both generations of cuBLAS precision flags.
    if hasattr(torch, "set_float32_matmul_precision"):
        torch.set_float32_matmul_precision("highest")
    else:
        torch.backends.cuda.matmul.allow_tf32 = False


def set_ieee_fp32(set_: bool = True) -> dict[str, str]:
    """Set (if ``set_``) and read IEEE FP32 precision state (TF32 off everywhere).

    Uses PyTorch >= 2.9's ``fp32_precision`` API exclusively when available, and cleanly falls back
    to ``allow_tf32`` on PyTorch < 2.9. Always returns ``{"cuda.matmul", "cudnn.conv", "cudnn.rnn"}``
    mapped to ``"ieee"`` (or the live non-IEEE setting).
    """
    if _has_fp32_precision_api():
        mods = _fp32_mods()
        if set_:
            for _, m in mods:
                m.fp32_precision = "ieee"
        return {n: str(m.fp32_precision) for n, m in mods}
    if set_:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    mm_p = "tf32" if bool(torch.backends.cuda.matmul.allow_tf32) else "ieee"
    cd_p = "tf32" if bool(torch.backends.cudnn.allow_tf32) else "ieee"
    return {"cuda.matmul": mm_p, "cudnn.conv": cd_p, "cudnn.rnn": cd_p}


def save_fp32_state() -> dict[str, object]:
    """Capture current cuBLAS/cuDNN FP32 precision settings using the active PyTorch API."""
    if _has_fp32_precision_api():
        return {"_api": "fp32_precision", **{n: m.fp32_precision for n, m in _fp32_mods()}}
    return {
        "_api": "allow_tf32",
        "cuda.matmul": bool(torch.backends.cuda.matmul.allow_tf32),
        "cudnn": bool(torch.backends.cudnn.allow_tf32),
    }


def set_tf32_fp32() -> dict[str, object]:
    """Enable TF32 for FP32 GEMMs/convs using the active PyTorch API; return saved state for restore."""
    saved = save_fp32_state()
    if getattr(torch.version, "hip", None):
        return saved
    if saved["_api"] == "fp32_precision":
        for _, m in _fp32_mods():
            m.fp32_precision = "tf32"
    else:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    return saved


def restore_fp32_state(saved: dict[str, object]) -> None:
    """Restore cuBLAS/cuDNN FP32 precision settings captured by ``save_fp32_state()``."""
    if saved.get("_api") == "fp32_precision":
        for n, m in _fp32_mods():
            m.fp32_precision = saved[n]
    else:
        torch.backends.cuda.matmul.allow_tf32 = bool(saved["cuda.matmul"])
        torch.backends.cudnn.allow_tf32 = bool(saved["cudnn"])


# FITQ_SM7X_FP16_COMPAT
import ctypes as _ctypes
import glob as _glob
import threading as _threading

_CUBLAS_LIB = None
_CUBLAS_LOAD_TRIED = False
_CUBLAS_HANDLES: dict[int, _ctypes.c_void_p] = {}
_CUBLAS_LOCKS: dict[int, _threading.Lock] = {}
_CUBLAS_INIT_LOCK = _threading.Lock()

# cuBLAS constants (CUDA 11/12/13 ABI)
_CUDA_R_32F = 0
_CUDA_R_16F = 2
_CUBLAS_OP_N = 0
_CUBLAS_OP_T = 1
_CUBLAS_COMPUTE_32F = 68
_CUBLAS_GEMM_DEFAULT_TENSOR_OP = 99


def _cuda_device_cc(device=None) -> tuple[int, int] | None:
    """Return NVIDIA CUDA ``(major, minor)`` for ``device``, or ``None`` for CPU / MPS / HIP / unavailable."""
    if getattr(torch.version, "hip", None):
        return None
    try:
        if device is None:
            if not torch.cuda.is_available():
                return None
            dev = torch.cuda.current_device()
        elif isinstance(device, int):
            dev = device
        else:
            d = torch.device(device)
            if d.type != "cuda":
                return None
            if d.index is None:
                if not torch.cuda.is_available():
                    return None
                dev = torch.cuda.current_device()
            else:
                dev = d
        cc = torch.cuda.get_device_capability(dev)
        return (int(cc[0]), int(cc[1]))
    except Exception:
        return None


def is_volta_cuda(device=None) -> bool:
    """Return True when ``device`` resolves to an NVIDIA Volta (sm_70) CUDA GPU."""
    return _cuda_device_cc(device) == (7, 0)


def is_turing_cuda(device=None) -> bool:
    """Return True when ``device`` resolves to an NVIDIA Turing (sm_75) CUDA GPU."""
    return _cuda_device_cc(device) == (7, 5)


def is_volta_or_turing_cuda(device=None) -> bool:
    """Return True when ``device`` resolves to an NVIDIA Volta (sm_70) or Turing (sm_75) CUDA GPU."""
    return _cuda_device_cc(device) in ((7, 0), (7, 5))


def supports_triton_cuda(device=None) -> bool:
    """Return True when device supports FITQ's Triton kernels (AMD ROCm/HIP or NVIDIA sm_80+)."""
    if getattr(torch.version, "hip", None):
        return True
    cc = _cuda_device_cc(device)
    return cc is not None and cc[0] >= 8


def supports_grouped_mm(device=None) -> bool:
    """Return True when CUDA device supports PyTorch grouped_mm (NVIDIA sm_80+ only)."""
    if getattr(torch.version, "hip", None):
        return False
    cc = _cuda_device_cc(device)
    return cc is not None and cc[0] >= 8


def default_compute_dtype(device="cuda") -> torch.dtype:
    """Select default model forward/capture compute dtype.

    Respects ``FITQ_COMPUTE_DTYPE`` (``auto`` | ``bf16`` | ``fp16`` | ``fp32``).
    In ``auto`` mode:
      - Ampere+ (``sm_80+``), ROCm, and CPU keep upstream ``torch.bfloat16`` unchanged.
      - Volta (``sm_70``) and Turing (``sm_75``) lack BF16 Tensor Cores and default to ``torch.float16``
        so forward, capture, sensitivity, and H_out run on native HMMA FP16 Tensor Cores.
    """
    override = os.environ.get("FITQ_COMPUTE_DTYPE", "auto").strip().lower()
    if override in ("bf16", "bfloat16"):
        return torch.bfloat16
    if override in ("fp16", "float16", "half"):
        return torch.float16
    if override in ("fp32", "float32", "float"):
        return torch.float32
    if override not in ("", "auto"):
        raise ValueError(f"unsupported FITQ_COMPUTE_DTYPE={override!r}; expected auto, bf16, fp16, or fp32")
    if is_volta_or_turing_cuda(device):
        return torch.float16
    return torch.bfloat16


def _get_cublas_lib():
    global _CUBLAS_LIB, _CUBLAS_LOAD_TRIED
    if _CUBLAS_LOAD_TRIED:
        return _CUBLAS_LIB
    with _CUBLAS_INIT_LOCK:
        if _CUBLAS_LOAD_TRIED:
            return _CUBLAS_LIB
        _CUBLAS_LOAD_TRIED = True
        candidates: list[str] = []
        torch_root = os.path.dirname(torch.__file__)
        for pat in (
            os.path.join(torch_root, "..", "nvidia", "cublas", "lib", "libcublas.so.12*"),
            os.path.join(torch_root, "..", "nvidia", "cublas", "lib", "libcublas.so*"),
            os.path.join(torch_root, "lib", "libcublas.so*"),
        ):
            candidates.extend(sorted(_glob.glob(pat)))
        candidates.extend(["libcublas.so.12", "libcublas.so.11", "libcublas.so"])
        for path in candidates:
            try:
                lib = _ctypes.CDLL(path)
                if hasattr(lib, "cublasGemmEx") and hasattr(lib, "cublasGemmStridedBatchedEx"):
                    _CUBLAS_LIB = lib
                    break
            except OSError:
                continue
        return _CUBLAS_LIB


def _get_cublas_handle_and_lock(dev_index: int):
    lib = _get_cublas_lib()
    if lib is None:
        return None, None, None
    h = _CUBLAS_HANDLES.get(dev_index)
    lk = _CUBLAS_LOCKS.get(dev_index)
    if h is not None and lk is not None:
        return lib, h, lk
    with _CUBLAS_INIT_LOCK:
        h = _CUBLAS_HANDLES.get(dev_index)
        lk = _CUBLAS_LOCKS.get(dev_index)
        if h is not None and lk is not None:
            return lib, h, lk
        prev = torch.cuda.current_device()
        try:
            torch.cuda.set_device(dev_index)
            handle = _ctypes.c_void_p()
            if lib.cublasCreate_v2(_ctypes.byref(handle)) != 0:
                return None, None, None
            lk = _threading.Lock()
            _CUBLAS_HANDLES[dev_index] = handle
            _CUBLAS_LOCKS[dev_index] = lk
            return lib, handle, lk
        finally:
            torch.cuda.set_device(prev)


def _prepare_2d_colmajor(t: torch.Tensor) -> tuple[torch.Tensor, int, int]:
    """Return ``(tensor_ref, cublas_op, ld)`` so col-major ``op(tensor_ref)`` equals ``t^T``."""
    rows, cols = int(t.shape[0]), int(t.shape[1])
    s0, s1 = int(t.stride(0)), int(t.stride(1))
    if s1 == 1 and s0 >= max(1, cols):
        return t, _CUBLAS_OP_N, s0
    if s0 == 1 and s1 >= max(1, rows):
        return t, _CUBLAS_OP_T, s1
    tc = t.contiguous()
    return tc, _CUBLAS_OP_N, int(tc.stride(0))


def _cublas_fp16_mm_f32(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor | None:
    """Compute ``a @ b`` (CUDA FP16 x FP16 -> FP32) via cuBLAS HMMA Tensor Cores on PyTorch < 2.8."""
    if a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[0]:
        return None
    m, k = int(a.shape[0]), int(a.shape[1])
    n = int(b.shape[1])
    if m == 0 or n == 0 or k == 0:
        return torch.zeros((m, n), device=a.device, dtype=torch.float32)
    dev_idx = a.device.index if a.device.index is not None else torch.cuda.current_device()
    lib, handle, lk = _get_cublas_handle_and_lock(dev_idx)
    if lib is None or handle is None or lk is None:
        return None
    a_ref, op_a, lda = _prepare_2d_colmajor(a)
    b_ref, op_b, ldb = _prepare_2d_colmajor(b)
    out = torch.empty((m, n), device=a.device, dtype=torch.float32)
    alpha = _ctypes.c_float(1.0)
    beta = _ctypes.c_float(0.0)
    stream_ptr = int(torch.cuda.current_stream(a.device).cuda_stream)
    with lk:
        st_s = lib.cublasSetStream_v2(handle, _ctypes.c_void_p(stream_ptr))
        if st_s != 0:
            return None
        st = lib.cublasGemmEx(
            handle,
            _ctypes.c_int(op_b),
            _ctypes.c_int(op_a),
            _ctypes.c_int(n),
            _ctypes.c_int(m),
            _ctypes.c_int(k),
            _ctypes.byref(alpha),
            _ctypes.c_void_p(b_ref.data_ptr()),
            _ctypes.c_int(_CUDA_R_16F),
            _ctypes.c_int(ldb),
            _ctypes.c_void_p(a_ref.data_ptr()),
            _ctypes.c_int(_CUDA_R_16F),
            _ctypes.c_int(lda),
            _ctypes.byref(beta),
            _ctypes.c_void_p(out.data_ptr()),
            _ctypes.c_int(_CUDA_R_32F),
            _ctypes.c_int(max(1, n)),
            _ctypes.c_int(_CUBLAS_COMPUTE_32F),
            _ctypes.c_int(_CUBLAS_GEMM_DEFAULT_TENSOR_OP),
        )
    if st != 0:
        return None
    return out


def _prepare_3d_colmajor(t: torch.Tensor) -> tuple[torch.Tensor, int, int, int]:
    """Return ``(tensor_ref, cublas_op, ld, batch_stride)`` for 3D ``[B, R, C]``."""
    rows, cols = int(t.shape[1]), int(t.shape[2])
    sb, s1, s2 = int(t.stride(0)), int(t.stride(1)), int(t.stride(2))
    if s2 == 1 and s1 >= max(1, cols) and sb >= rows * s1:
        return t, _CUBLAS_OP_N, s1, sb
    if s1 == 1 and s2 >= max(1, rows) and sb >= cols * s2:
        return t, _CUBLAS_OP_T, s2, sb
    tc = t.contiguous()
    return tc, _CUBLAS_OP_N, int(tc.stride(1)), int(tc.stride(0))


def _cublas_fp16_bmm_f32(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor | None:
    """Compute batched ``a @ b`` (CUDA FP16 x FP16 -> FP32) via cuBLAS HMMA Tensor Cores on PyTorch < 2.8."""
    if a.ndim != 3 or b.ndim != 3 or a.shape[0] != b.shape[0] or a.shape[2] != b.shape[1]:
        return None
    batch, m, k = int(a.shape[0]), int(a.shape[1]), int(a.shape[2])
    n = int(b.shape[2])
    if batch == 0 or m == 0 or n == 0 or k == 0:
        return torch.zeros((batch, m, n), device=a.device, dtype=torch.float32)
    dev_idx = a.device.index if a.device.index is not None else torch.cuda.current_device()
    lib, handle, lk = _get_cublas_handle_and_lock(dev_idx)
    if lib is None or handle is None or lk is None:
        return None
    a_ref, op_a, lda, stride_a = _prepare_3d_colmajor(a)
    b_ref, op_b, ldb, stride_b = _prepare_3d_colmajor(b)
    out = torch.empty((batch, m, n), device=a.device, dtype=torch.float32)
    alpha = _ctypes.c_float(1.0)
    beta = _ctypes.c_float(0.0)
    stream_ptr = int(torch.cuda.current_stream(a.device).cuda_stream)
    with lk:
        st_s = lib.cublasSetStream_v2(handle, _ctypes.c_void_p(stream_ptr))
        if st_s != 0:
            return None
        st = lib.cublasGemmStridedBatchedEx(
            handle,
            _ctypes.c_int(op_b),
            _ctypes.c_int(op_a),
            _ctypes.c_int(n),
            _ctypes.c_int(m),
            _ctypes.c_int(k),
            _ctypes.byref(alpha),
            _ctypes.c_void_p(b_ref.data_ptr()),
            _ctypes.c_int(_CUDA_R_16F),
            _ctypes.c_int(ldb),
            _ctypes.c_longlong(stride_b),
            _ctypes.c_void_p(a_ref.data_ptr()),
            _ctypes.c_int(_CUDA_R_16F),
            _ctypes.c_int(lda),
            _ctypes.c_longlong(stride_a),
            _ctypes.byref(beta),
            _ctypes.c_void_p(out.data_ptr()),
            _ctypes.c_int(_CUDA_R_32F),
            _ctypes.c_int(max(1, n)),
            _ctypes.c_longlong(m * n),
            _ctypes.c_int(batch),
            _ctypes.c_int(_CUBLAS_COMPUTE_32F),
            _ctypes.c_int(_CUBLAS_GEMM_DEFAULT_TENSOR_OP),
        )
    if st != 0:
        return None
    return out


def call_causal_mask_fn(fn, **kwargs):
    """Call transformers 4.x (`input_embeds`, `cache_position`) or 5.x (`inputs_embeds`) mask helpers portably."""
    import inspect as _inspect
    params = _inspect.signature(fn).parameters
    call_kw = dict(kwargs)
    if "inputs_embeds" in call_kw and "inputs_embeds" not in params and "input_embeds" in params:
        call_kw["input_embeds"] = call_kw.pop("inputs_embeds")
    if "cache_position" in params and "cache_position" not in call_kw:
        emb = call_kw.get("inputs_embeds")
        if emb is None:
            emb = call_kw.get("input_embeds")
        if emb is not None:
            call_kw["cache_position"] = torch.arange(int(emb.shape[1]), device=emb.device)
    if not any(p.kind == _inspect.Parameter.VAR_KEYWORD for p in params.values()):
        call_kw = {k: v for k, v in call_kw.items() if k in params}
    return fn(**call_kw)


def mm_f32(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Compute ``a @ b`` with FP32 output.

    Uses fused ``torch.mm(a, b, out_dtype=torch.float32)`` on CUDA fp16/bf16 when supported
    (PyTorch >= 2.8), caching support once and cleanly falling back to ``torch.mm(a.float(), b.float())``
    on PyTorch < 2.8 (or non-CUDA / non-half inputs).
    """
    global _MM_OUT_DTYPE_OK
    if a.dtype == torch.float32 and b.dtype == torch.float32:
        return torch.mm(a, b)
    if a.is_cuda and b.is_cuda and a.dtype == b.dtype and a.dtype in (torch.bfloat16, torch.float16):
        if _MM_OUT_DTYPE_OK is not False:
            try:
                out = torch.mm(a, b, out_dtype=torch.float32)
                _MM_OUT_DTYPE_OK = True
                return out
            except TypeError as exc:
                if "out_dtype" not in str(exc):
                    raise
                _MM_OUT_DTYPE_OK = False
        if a.dtype == torch.float16 and not getattr(torch.version, "hip", None):
            fast = _cublas_fp16_mm_f32(a, b)
            if fast is not None:
                return fast
    return torch.mm(a.float(), b.float())


def bmm_f32(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Compute batched ``a @ b`` with FP32 output.

    Uses fused ``torch.bmm(a, b, out_dtype=torch.float32)`` on CUDA fp16/bf16 when supported
    (PyTorch >= 2.8), caching support once and cleanly falling back to ``torch.bmm(a.float(), b.float())``
    on PyTorch < 2.8 (or non-CUDA / non-half inputs).
    """
    global _BMM_OUT_DTYPE_OK
    if a.dtype == torch.float32 and b.dtype == torch.float32:
        return torch.bmm(a, b)
    if a.is_cuda and b.is_cuda and a.dtype == b.dtype and a.dtype in (torch.bfloat16, torch.float16):
        if _BMM_OUT_DTYPE_OK is not False:
            try:
                out = torch.bmm(a, b, out_dtype=torch.float32)
                _BMM_OUT_DTYPE_OK = True
                return out
            except TypeError as exc:
                if "out_dtype" not in str(exc):
                    raise
                _BMM_OUT_DTYPE_OK = False
        if a.dtype == torch.float16 and not getattr(torch.version, "hip", None):
            fast = _cublas_fp16_bmm_f32(a, b)
            if fast is not None:
                return fast
    return torch.bmm(a.float(), b.float())


def _amdgpu_card_free(d, hip_total: int | None = None) -> int | None:
    """Free VRAM of the whole card from the amdgpu driver (sysfs), on ROCm; None elsewhere or when unreadable.

    On ROCm (e.g. ROCm 7.2 / gfx1101), hipMemGetInfo counts only this process's allocations and ignores
    VRAM held by other processes (such as a desktop compositor). The driver's mem_info_vram_used counts
    every process on the card."""
    if getattr(torch.version, "hip", None) is None:
        return None
    try:
        pr = torch.cuda.get_device_properties(d)
        base = f"/sys/bus/pci/devices/{int(pr.pci_domain_id):04x}:{int(pr.pci_bus_id):02x}:{int(pr.pci_device_id):02x}.0"
        with open(base + "/mem_info_vram_total") as f:
            tot = int(f.read())
        if hip_total is not None and tot < int(hip_total * 0.9):
            return None
        with open(base + "/mem_info_vram_used") as f:
            used = int(f.read())
        return max(0, tot - used)
    except (AttributeError, OSError, ValueError, RuntimeError):
        return None


def unified_available_bytes() -> int | None:
    """Memory a unified-memory GPU can still get: ``MemAvailable`` minus ``FITQ_UNIFIED_RESERVE_GIB`` (default 0).

    Deliberately not the cgroup headroom: GPU allocations there are not charged to the process's cgroup, so a
    container's memory limit bounds its host memory only. None when ``/proc/meminfo`` cannot be read."""
    from fitq.convert import runner

    try:
        with open(runner._PROC_MEMINFO_PATH, encoding="utf-8") as f:
            avail = next(int(ln.split()[1]) * 1024 for ln in f if ln.startswith("MemAvailable:"))
    except (OSError, StopIteration, ValueError, IndexError):
        return None
    try:
        reserve = max(0, int(float(os.environ.get("FITQ_UNIFIED_RESERVE_GIB", "")) * (1 << 30)))
    except (ValueError, OverflowError):
        reserve = 0
    return max(0, avail - reserve)


def mem_get_info(dev=None) -> tuple[int, int]:
    """torch.cuda.mem_get_info, honouring unified-memory ``MemAvailable`` and per-process memory-fraction caps.

    On unified-memory CUDA GPUs (such as NVIDIA GB10 / DGX Spark), ``torch.cuda.mem_get_info`` excludes
    reclaimable Linux page cache (often reporting only a few GiB free when >100 GiB is actually available).
    On those devices this queries ``/proc/meminfo`` ``MemAvailable`` (see ``unified_available_bytes``) so host + GPU
    share one accurate memory budget.

    When a caller sets ``torch.cuda.set_per_process_memory_fraction(f)``, PyTorch refuses to allocate past
    ``f * total``, so ``total = f * total`` and ``free = min(free, f * total - memory_reserved)``.
    On ROCm ``free`` is also capped by the card's free VRAM from ``amdgpu`` sysfs (see ``_amdgpu_card_free``).
    """
    if dev is None:
        d = torch.device("cuda", torch.cuda.current_device())
    elif isinstance(dev, int):
        d = torch.device("cuda", dev)
    else:
        d = torch.device(dev)
        if d.type == "cuda" and d.index is None:
            d = torch.device("cuda", torch.cuda.current_device())
    if is_unified_memory_device(d):
        cuda_free, cuda_total = 0, 0
        try:
            cuda_free, cuda_total = torch.cuda.mem_get_info(d)
        except Exception:
            try:
                cuda_total = int(torch.cuda.get_device_properties(d).total_memory)
            except Exception:
                cuda_total = 0
        host_tot: int | None = None
        host_avail: int | None = None
        try:
            from fitq.convert.runner import host_ram_status_bytes

            _, host_tot, host_avail = host_ram_status_bytes()
        except Exception:
            pass
        unified_avail = unified_available_bytes()
        if unified_avail is not None:
            host_avail = unified_avail
        total = int(cuda_total) if int(cuda_total) > 0 else int(host_tot or 0)
        if host_avail is not None:
            free = min(int(host_avail), total) if total > 0 else int(host_avail)
        else:
            free = int(cuda_free)
    else:
        free, total = torch.cuda.mem_get_info(d)
        card_free = _amdgpu_card_free(d, hip_total=total)
        if card_free is not None:
            free = min(free, card_free)
    try:
        frac = float(torch.cuda.get_per_process_memory_fraction(d))
    except (AssertionError, AttributeError, RuntimeError, TypeError):
        frac = 1.0
    if not (0.0 < frac < 1.0):
        return int(free), int(total)
    cap = int(total * frac)
    return int(max(0, min(free, cap - torch.cuda.memory_reserved(d)))), cap

