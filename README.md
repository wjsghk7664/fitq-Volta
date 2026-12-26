# fitq-Volta (FITQ 2.0 for Volta `sm_70` & Turing `sm_75`)

<p align="center">
  <strong>English</strong> &nbsp;|&nbsp; <a href="README.ko.md">한국어</a> &nbsp;|&nbsp; <a href="README.zh-CN.md">简体中文</a> &nbsp;|&nbsp; <a href="README.ja.md">日本語</a>
</p>

<p align="center">
  <a href="#whats-added-for-volta-sm_70--turing-sm_75"><img src="https://img.shields.io/badge/Target-Volta%20sm__70%20%7C%20Turing%20sm__75%20%7C%20sm__80%2B-76B900.svg" alt="Target Architectures" /></a>
  <a href="FORMAT.md"><img src="https://img.shields.io/badge/FITQ%202.0%20Spec-CC%20BY%204.0-2563EB.svg" alt="FITQ 2.0 Specification" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/Code%20License-Apache--2.0-yellow.svg" alt="Apache-2.0 License" /></a>
</p>

**NVIDIA Volta (`sm_70`: Tesla V100 16 GB / 32 GB) and Turing (`sm_75`: RTX 20xx, T4, Quadro RTX 6000 / 8000) port of [`Morrowmake/fitq`](https://github.com/Morrowmake/fitq) v2.0**, preserving **100% FITQ 2.0 format conformance**, all **21 model family plugins (30 built-in profiles)**, `+0 B` healing (`fitq heal`), `--personalize`, and full upstream support for NVIDIA `sm_80`–`sm_121`, AMD ROCm/HIP (`RDNA3`/`RDNA4` Wave32), and Apple Silicon (`Metal` MPS).

**Jump to:** [Quick Start](#quick-start) · [Volta & Turing Port Details](#whats-added-for-volta-sm_70--turing-sm_75) · [Supported Models](#supported-model-architectures) · [Verification & 6-Arch Audit](#verification--6-architecture-compile-audit) · [Legacy FITQ 1.0](#legacy-fitq-10) · [Licenses & Attribution](#licenses--attribution)

> [!NOTE]
> **Upstream Attribution & License Notice**
>
> - Public fork of [**Morrowmake/fitq**](https://github.com/Morrowmake/fitq) (`Copyright 2026 Morrowmake`).
> - Original FITQ 2.0 format design, codebooks, C99/Python reference verifiers, quantizer, and model family plugins are by **Morrowmake** and upstream contributors (including T.J. Purtell / `@tpurtell` and all contributors listed in [`NOTICE`](NOTICE), [`CITATION.cff`](CITATION.cff), and [`UPSTREAM_README.md`](UPSTREAM_README.md)).
> - [`FORMAT.md`](FORMAT.md) and [`vectors_v2/`](vectors_v2/) remain **unmodified** under [**CC BY 4.0**](LICENSE-CC-BY-4.0); all Volta (`sm_70`) and Turing (`sm_75`) code modifications are licensed under [**Apache-2.0**](LICENSE).

---

## FITQ 2.0 Overview

This repository preserves both upstream components unchanged in format semantics:

1. **FITQ 2.0 Weight Format ([`FORMAT.md`](FORMAT.md), [`check_spec_20.py`](check_spec_20.py), [`reader2/`](reader2/), [`vectors_v2/`](vectors_v2/)):** Open, engine-agnostic `version = 2` specification (`CC BY 4.0`) with a unified 15-code mixed-precision ladder (`0.50–6.00 bpw` + `8-bit`: `fq0p5`..`fq6`, `plain8`, `int8row`, `packedrow`, `exact`, `signs`), lookup-table-free 32-bit integer decoding directly to unsigned 8-bit integers for native `INT8` matrix units, block-128 dynamic `INT8` activations (`A8`), unconditional FP32 row scales (`s_row`), and standard Hugging Face sharded `safetensors` + canonical `fitq_manifest.json` (`input_major` tile layout, `256`-byte tensor alignment, `16 KiB` shard padding).
2. **`fitq` Reference Quantizer ([`fitq/`](fitq/), [`SKILL.md`](SKILL.md), [`docs/CONVERTING.md`](docs/CONVERTING.md)):** Open-source (`Apache-2.0`) end-to-end pipeline featuring 1-Backward-Pass Fisher sensitivity + fused two-sided `H_out`, `--fast-conversion`, `--personalize` (`fitq collect`), `+0 B` forward-KL row-scale healing (`fitq heal` / `--heal`), speculative drafter conversion (`fitq drafter`), cryptographic crash-resume, `fitq verify`, `fitq eval`, and `fitq eval-compare`.

---

## What's Added for Volta (`sm_70`) & Turing (`sm_75`)

Upstream `Morrowmake/fitq` v2.0 gates CUDA execution to Ampere+ (`sm_80+`). This port adds full `sm_70` and `sm_75` support while keeping `sm_80+`, ROCm/HIP, and Metal MPS code paths untouched:

| Area | Volta (`sm_70`, V100) | Turing (`sm_75`, RTX 20xx / T4 / RTX 6000) | Ampere+ (`sm_80`–`sm_121`) |
| :--- | :--- | :--- | :--- |
| **Warp Reductions (`fitq2_common.cuh`)** | `__shfl_xor_sync` / `__shfl_sync` polyfill (`__CUDA_ARCH__ < 800`) | `__shfl_xor_sync` / `__shfl_sync` polyfill (`__CUDA_ARCH__ < 800`) | Native `redux.sync` (`__reduce_*_sync`, unchanged) |
| **Dynamic Shared Memory** | `96 KiB` opt-in (`98,304 B`): all 4 reference/fallback kernels stay in SMEM (`86,080`–`93,248 B`) | `64 KiB` opt-in (`65,536 B`): fast kernels `<= 40,704 B` in SMEM; exact/fallback kernels auto-switch candidate scratch to global workspace (`20,544`–`27,712 B` SMEM) | `99`–`228 KiB` opt-in: in-SMEM (unchanged) |
| **FP64 Cholesky (`cholesky.py`)** | `1/2`-rate FP64: stays on GPU FP64 | `1/32`-rate FP64: auto CPU-BLAS FP64 prefetch for `D >= 4096` (small/MoE stays on GPU) | `1/2`-rate (`sm_80/90/100`) on GPU; `1/64`-rate (`sm_86/89/120/121`) CPU prefetch |
| **Default Compute Dtype (`compat.py`)** | `torch.float16` (native HMMA FP16 Tensor Cores; override via `FITQ_COMPUTE_DTYPE`) | `torch.float16` (native HMMA FP16 Tensor Cores; override via `FITQ_COMPUTE_DTYPE`) | `torch.bfloat16` (unchanged) |
| **PyTorch `< 2.8` FP16→FP32 GEMM** | `cublasGemmEx` / `cublasGemmStridedBatchedEx` HMMA path in `mm_f32` / `bmm_f32` | `cublasGemmEx` / `cublasGemmStridedBatchedEx` HMMA path in `mm_f32` / `bmm_f32` | `torch.mm(..., out_dtype=fp32)` / cuBLAS |
| **Triton / `grouped_mm` Guards** | Auto-disabled (`supports_triton_cuda=False`, `supports_grouped_mm=False`); routes to cuBLAS, `fitq2_fast_cuda`, and exact PyTorch fallbacks | Auto-disabled (`supports_triton_cuda=False`, `supports_grouped_mm=False`); routes to cuBLAS, `fitq2_fast_cuda`, and exact PyTorch fallbacks | Enabled as upstream |
| **FP16 Overflow Guard (`capture_accel.py`)** | Auto-promotes overflowing capture layers to FP32 on batch 0 (`FITQ_SM7X_FP16_GUARD`) | Auto-promotes overflowing capture layers to FP32 on batch 0 (`FITQ_SM7X_FP16_GUARD`) | N/A (BF16 default) |

Additional engineering updates included:
- All 5 FITQ 2.0 CUDA extensions (`fitq2_enc`, `fitq2_v4_fused`, `fitq2_v8_fused`, `fitq2_v16_fused`, `fitq2_fast_cuda`) accept `sm_70` and `sm_75` in `build.py` and `quantize.py` preflight, while still refusing Pascal (`sm_61`) and older.
- `fitq/heal/kernels.py` guards `tl.bfloat16` Triton kernels and `torch._grouped_mm` on `< sm_80` so `fitq heal` falls back cleanly to exact PyTorch/cuBLAS paths on Volta and Turing.
- `fitq/convert/runner.py` and `fitq/convert/hf_generic.py` include generic top-level `layers.<l>.experts.*` / `layers.<l>.router.*` parameter resolution and auto-detection.

---

## Quick Start

### 1. Requirements & Install

- **Python 3.10+** and **PyTorch 2.3+**.
- **CUDA Toolkit & PyTorch Wheel Compatibility:**
  - **Volta (`sm_70`):** **CUDA Toolkit 12.4–12.9** (`nvcc` + `g++` + `ninja`) and a **`sm_70`-enabled PyTorch wheel** (e.g., PyTorch `2.6`–`2.10` `cu124`/`cu126`) — *CUDA 13+ dropped offline `sm_70` compilation, and PyTorch `2.11+` Linux PyPI CUDA wheels dropped `sm_70` support*.
  - **Turing (`sm_75`) & Ampere+ (`sm_80`–`sm_121`):** CUDA Toolkit `12.x`+.
  - **AMD ROCm / HIP** (Wave32 `RDNA3`/`RDNA4`) and **Apple Silicon (`Metal` MPS)** remain supported as upstream.

```bash
git clone https://github.com/wjsghk7664/fitq-Volta.git
cd fitq-Volta

# Volta (V100, sm_70): install a sm_70-capable PyTorch wheel first (e.g. CUDA 12.6), then verify sm_70:
pip install "torch>=2.6,<2.11" --index-url https://download.pytorch.org/whl/cu126
python3 -c "import torch; archs = torch.cuda.get_arch_list(); print(archs); assert 'sm_70' in archs"

# Install fitq-Volta (on Turing / Ampere+ you can start directly here):
pip install -e ".[cuda]"

# Optional: prebuild all 5 FITQ 2.0 CUDA extensions on a CPU build host
CUDA_VISIBLE_DEVICES="" python3 -m fitq.convert.runtime.build --arch sm_70   # Volta (V100)
CUDA_VISIBLE_DEVICES="" python3 -m fitq.convert.runtime.build --arch sm_75   # Turing (RTX 20xx / T4 / RTX 6000)
```

### 2. Convert, Heal, Verify & Evaluate

```bash
# 1. Inspect GPUs, RAM, /dev/shm, and disk (CPU-only)
fitq probe

# 2. Preview FITQ 2.0 bitrate menu and memory footprint (header-only)
fitq plan Qwen/Qwen3-8B
fitq plan Qwen/Qwen3-30B-A3B --size 14G

# 3. Convert end-to-end (universal multi-node TP default; add --single-node for 1-GPU uncapped rotation)
fitq convert Qwen/Qwen3-8B ./Qwen3-8B-FITQ-3.5bpw --bpw 3.5

# Fast conversion (lighter 128x2 fused Fisher + 2-sided H_out)
fitq convert /models/My-MoE ./My-MoE-FITQ-14G --size 14G --fast-conversion -y

# Personalized quantization + standalone or integrated +0 B healing
fitq collect -o sessions.jsonl
fitq convert /models/My-MoE ./My-MoE-FITQ-3.2bpw --bpw 3.2 --personalize sessions.jsonl --heal -y
fitq heal /models/My-MoE ./My-MoE-FITQ-2.5bpw --in-place

# 4. Verify & evaluate
fitq verify ./Qwen3-8B-FITQ-3.5bpw
fitq eval Qwen/Qwen3-8B ./Qwen3-8B-FITQ-3.5bpw --gpus auto --out ./eval_report.json
fitq eval-compare ./eval_a.json ./eval_b.json --out ./compare.json
```

### 3. Key Environment Variables for `sm_70` / `sm_75`

| Variable | Default | Description |
| :--- | :--- | :--- |
| `FITQ_COMPUTE_DTYPE` | `auto` | Uses `torch.float16` on Volta (`sm_70`) & Turing (`sm_75`), `torch.bfloat16` on `sm_80+` / ROCm / CPU (override: `fp16` / `fp32` / `bf16`). |
| `FITQ_CHOLESKY_DEVICE` | `auto` | Keeps Volta (`sm_70`, `1/2` FP64) on GPU FP64 and enables CPU-BLAS FP64 prefetch (`D >= 4096`) on Turing (`sm_75`, `1/32` FP64) and `1/64`-FP64 consumer GPUs (override: `gpu` / `cpu`). |
| `FITQ_SYRK` | `auto` | Automatically disables Triton SYRK on `< sm_80` and routes to cuBLAS / `compat.mm_f32` (override: `torch` / `triton`). |

---

## Supported Model Architectures

All **21 model family plugins** and **30 built-in profiles** from upstream FITQ 2.0 are preserved, alongside zero-config Hugging Face dense & MoE auto-detection:

- **Standard HF dense & MoE (zero config):** `llama`, `qwen2`, `qwen3`, `qwen3_moe`, `mistral`, `mixtral`, `gemma`, `gemma2`, `gemma3`, `phi3`, `olmoe`, `deepseek_v2`/`v3`, and standard `transformers` CausalLM checkpoints (`--trust-remote-code` for custom modeling code).
- **30 built-in JSON profiles (`fitq/format/models/`):**
  `deepseek_v41`, `deepseek_v4_pro`, `ergo`, `ernie55_flash`, `gemma`, `glm5`, `glm5_next`, `glm_loop`, `hy_v4_flash`, `hy_v4_vl`, `inkling2_loop`, `inkling2_small`, `kimi_k3`, `kolibri1`, `ling3`, `llama`, `mimo_v2`, `minimax_m3`, `mistral_large4`, `mixtral`, `muse_glimmer`, `muse_spark`, `nanbeige43_33b`, `olmoe`, `phi3`, `qwen3_5`, `qwen3_5_moe`, `qwen3_8_27b`, `qwen4_exp`, `step5`.

---

## Verification & 6-Architecture Compile Audit

### 1. FITQ 2.0 Format Conformance (CPU-Only)

```bash
python3 check_spec_20.py                                # PASS: 19 vectors + signed-i8 + A8 ties + Container v2
python3 check_spec_20.py --plant-fault                  # RED (rc=1): fq5p5/256 planted 1-bit fault caught
python3 reader2/fitq_read.py --check vectors_v2/EXPECTED.json  # PASS: 33/33 sharded + 33/33 single, 0 failures
python3 reader2/fitq_golden.py --e2e-256x512            # PASS: 15/15 codes checked, 0 failures
```

### 2. 6-Architecture `nvcc` Compile & `ptxas` Spill Audit (`CUDA 12.9 V12.9.86`)

All **5 FITQ 2.0 CUDA extensions × 6 architectures (30/30 builds)** compiled with **0 errors and 0 warnings** (`-O3 -std=c++17` + PyTorch `COMMON_NVCC_FLAGS`, `-DFITQ2_SM12X` for `v8`/`v16` on `sm_120`, `-Wno-deprecated-gpu-targets` on `sm_70`):

| Extension | `sm_70` (Volta) | `sm_75` (Turing) | `sm_80` (Ampere) | `sm_86` (Ampere) | `sm_89` (Ada) | `sm_120` (Blackwell) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`fitq2_enc`** (`fitq2_viterbi.cu`, 3 funcs) | OK · 104 reg · **0/0 B spill** · 0 warn | OK · 62 reg · **0/0 B spill** · 0 warn | OK · 48 reg · **0/0 B spill** · 0 warn | OK · 48 reg · **0/0 B spill** · 0 warn | OK · 48 reg · **0/0 B spill** · 0 warn | OK · 46 reg · 8/4 B spill · 0 warn |
| **`fitq2_fast_cuda`** (35 funcs) | OK · 48 reg · **0/0 B spill** · 0 warn | OK · 66 reg · **0/0 B spill** · 0 warn | OK · 48 reg · **0/0 B spill** · 0 warn | OK · 48 reg · **0/0 B spill** · 0 warn | OK · 48 reg · **0/0 B spill** · 0 warn | OK · 60 reg · **0/0 B spill** · 0 warn |
| **`fitq2_v4_fused`** (39 funcs) | OK · 80 reg · 48/104 B spill · 0 warn | OK · 64 reg · 24/56 B spill · 0 warn | OK · 64 reg · 32/56 B spill · 0 warn | OK · 64 reg · 24/56 B spill · 0 warn | OK · 64 reg · 24/56 B spill · 0 warn | OK · 64 reg · 32/52 B spill · 0 warn |
| **`fitq2_v8_fused`** (19 funcs) | OK · 128 reg · 280/504 B spill · 0 warn | OK · 128 reg · 244/460 B spill · 0 warn | OK · 128 reg · 68/112 B spill · 0 warn | OK · 128 reg · 68/112 B spill · 0 warn | OK · 128 reg · 68/112 B spill · 0 warn | OK · 127 reg · 20/36 B spill · 0 warn |
| **`fitq2_v16_fused`** (9 funcs) | OK · 119 reg · 64/104 B spill · 0 warn | OK · 80 reg · 32/72 B spill · 0 warn | OK · 80 reg · 32/72 B spill · 0 warn | OK · 80 reg · 32/72 B spill · 0 warn | OK · 80 reg · 32/72 B spill · 0 warn | OK · 80 reg · 52/64 B spill · 0 warn |

*(Note: The table above reports static `nvcc`/`ptxas` compilation and register/spill audits across all 6 target architectures. End-to-end FITQ 2.0 runtime throughput benchmarks on physical `sm_70` and `sm_75` hardware are not yet measured and will be published separately once captured.)*

---

## Legacy FITQ 1.0

For legacy **FITQ 1.0** checkpoints (`.fitq` v1 format, `q1`–`q5` codes), see the **`v1-maintenance`** branch (or upstream [`Morrowmake/fitq` `v1`](https://github.com/Morrowmake/fitq/tree/v1)), which preserves the FITQ 1.0 Volta `sm_70` converter with backported MoE path-resolution and saved-`hout` pruning-protection fixes.

---

## Licenses & Attribution

- **FITQ 2.0 Format Specification (`FORMAT.md`) and conformance vectors (`vectors_v2/`):** [CC BY 4.0](LICENSE-CC-BY-4.0), `Copyright 2026 Morrowmake` (unmodified).
- **Reference Quantizer (`fitq/`), C99 checker (`check_spec_20.py`), `SKILL.md`, and `reader2/`:** [Apache-2.0](LICENSE), `Copyright 2026 Morrowmake`; Volta (`sm_70`) & Turing (`sm_75`) modifications under [Apache-2.0](LICENSE).
- **Bundled default corpora (`fitq/text/*.jsonl.gz`):** Full provenance and third-party dataset notices in [`fitq/text/NOTICE.md`](fitq/text/NOTICE.md).
- **Original upstream documentation:** [`UPSTREAM_README.md`](UPSTREAM_README.md), [`NOTICE`](NOTICE), and [`CITATION.cff`](CITATION.cff).

> `Includes or derived from FITQ by Morrowmake (https://github.com/Morrowmake/fitq), Apache-2.0 / CC-BY-4.0.`
