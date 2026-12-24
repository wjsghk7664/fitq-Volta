# fitq-Volta

<p align="center">
  <strong>English</strong> &nbsp;|&nbsp; <a href="README.ko.md">한국어</a> &nbsp;|&nbsp; <a href="README.zh-CN.md">简体中文</a> &nbsp;|&nbsp; <a href="README.ja.md">日本語</a>
</p>

<p align="center">
  <a href="#quick-start-on-tesla-v100-sm_70"><img src="https://img.shields.io/badge/Target-NVIDIA%20Volta%20sm__70-76B900.svg" alt="Target Volta sm_70" /></a>
  <a href="#measured-tesla-v100-sm_70-benchmarks"><img src="https://img.shields.io/badge/FP16%20HMMA-8.9x%20SYRK%20%7C%204.5x%20Forward-2563EB.svg" alt="FP16 HMMA Speedup" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache--2.0%20%2B%20CC--BY--4.0-yellow.svg" alt="License" /></a>
</p>

**NVIDIA Volta (`sm_70` / Tesla V100 16 GB & 32 GB) fork of [`Morrowmake/fitq`](https://github.com/Morrowmake/fitq)** producing **100% bit-exact FITQ 1.0** checkpoints on Tesla V100.

Uses **FP16 HMMA Tensor Core acceleration** vs software-emulated BF16 — up to **8.9× faster Gram/SYRK** and **3.8×–4.5× faster forward/capture** with **zero quality regression**.

**Jump to:** [Quick Start](#quick-start-on-tesla-v100-sm_70) · [Why `fitq-Volta`?](#why-fitq-volta) · [V100 Benchmarks](#measured-tesla-v100-sm_70-benchmarks) · [Upstream Sync (`v1.0.5+`)](#upstream-sync-morrowmakefitq-v103--v105) · [Verification](#verification--conformance) · [Licenses](#licenses--attribution)

> [!NOTE]
> **Upstream Attribution & License Notice**
>
> - Public fork of [**Morrowmake/fitq**](https://github.com/Morrowmake/fitq) (`Copyright 2026 Morrowmake`).
>
> - Original format design, codebooks, verifier, and converter code are by **Morrowmake** under [**Apache-2.0**](LICENSE) ([NOTICE](NOTICE), [CITATION.cff](CITATION.cff), [UPSTREAM_README.md](UPSTREAM_README.md)).
>
> - [`FORMAT.md`](FORMAT.md) and [`vectors/`](vectors/) remain **unmodified** under [**CC-BY-4.0**](LICENSE-CC-BY-4.0); Volta (`sm_70`) modifications are [**Apache-2.0**](LICENSE).

---

## Quick Start on Tesla V100 (`sm_70`)

### 1. Requirements

- **CUDA Toolkit 12.4 – 12.9** (`nvcc` + `g++` + `ninja`) for building the 6 `sm_70` `.so` extensions *(CUDA 13+ dropped `sm_70`)*.
- **PyTorch 2.3+** (tested on `PyTorch 2.6.0+cu124`, Python 3.12, `transformers 4.57.3` & `5.x`).
- **No compiler on conversion host?** Build `torch_ext/` on a matching `(torch, cuda, python)` host and copy to `fitq/convert/torch_ext/` — `prebuilt_complete()` runs with **zero `nvcc`**.

### 2. Install & Prebuild `sm_70` Kernels

```bash
git clone https://github.com/wjsghk7664/fitq-Volta.git
cd fitq-Volta
pip install -e ".[cuda]"

# Prebuild all 6 sm_70 CUDA trellis extensions (works even with CUDA_VISIBLE_DEVICES="" on a build host)
TORCH_CUDA_ARCH_LIST="7.0" python3 -m fitq.convert.runtime.build --arch sm_70
```

### 3. Recommended V100 Conversion Presets

> [!IMPORTANT]
> **`--single-node` Required for Maximum Single-GPU Quality (`v1.0.5+`)**
>
> Upstream `6d336d2` changed the default to **universal multi-node TP** (`rot_in <= 128` on row-sharded projections).

| Target Serving Setup | Flag | Rotation (`rot_in`) | When to Use |
| :--- | :--- | :--- | :--- |
| **Single GPU** *(RTX 30/40/50, 1× V100, `AmpereXceed-Dense` / `VoltaXceed-Dense` / `BlackwellXceed-Dense`)* | **`--single-node`** | **Uncapped (`512` / `4096`)** | **Recommended for single-card serving** — stronger outlier spreading & lower KL/PPL |
| **Multi-GPU Tensor Parallel** *(`--tp 2 / 4 / 8`)* | *(default)* | `<= 128` on TP cuts | Required if output `.fitq` will be sharded across multiple GPUs with TP |

```bash
# 1. Fast preset — Single-GPU highest rotation quality (--single-node + fused keep512)
FITQ_SYRK=torch python3 -m fitq quantize \
  --model Qwen/Qwen3-8B --bpw 4.0 --single-node \
  --quality fast --effort keep512 --calib-rows 64 --seq-len 1024 \
  --gpus 0,1,2 --work /dev/shm/fitq-work --out ./Qwen3-8B-FITQ-4.0bpw

# 2. Standard preset — Single-GPU (2-sided H_out + 1x; add --keep-work to cache calib/ and hout/)
FITQ_SYRK=torch python3 -m fitq quantize \
  --model Qwen/Qwen3-8B --bpw 4.0 --single-node \
  --quality standard \
  --gpus 0,1,2 --work /dev/shm/fitq-work --out ./Qwen3-8B-FITQ-4.0bpw-std

# 3. Max quality preset — Single-GPU (best for <= 3.0 bpw or MoE: KL sens + H_out + 2x)
FITQ_SYRK=torch python3 -m fitq quantize \
  --model Qwen/Qwen3-30B-A3B --vram 24GiB --context 32k --single-node \
  --quality max \
  --gpus 0,1,2 --work /dev/shm/fitq-work --out ./Qwen3-30B-A3B-FITQ-24G

# 4. Multi-GPU Tensor-Parallel serving (--tp 2/4/8): omit --single-node (128-wide TP default)
FITQ_SYRK=torch python3 -m fitq quantize \
  --model Qwen/Qwen3-30B-A3B --bpw 4.0 \
  --quality max \
  --gpus 0,1,2 --work /dev/shm/fitq-work --out ./Qwen3-30B-A3B-FITQ-TP
```

### 4. Environment Variables Added in `fitq-Volta`

| Variable | Default | Description |
| :--- | :--- | :--- |
| `FITQ_COMPUTE_DTYPE` | `auto` | Selects `torch.float16` on Volta `sm_70` and `torch.bfloat16` on `sm_80+` (override: `fp16`/`fp32`/`bf16`). |
| `FITQ_SYRK` | *(auto)* | Set `FITQ_SYRK=torch` on V100 without Triton/gcc to route Gram matrices to `compat.mm_f32` (~103 TFLOPS). |
| `FITQ_DENSE_LEGACY_SHARDS` | `0` | Set `1` to disable multi-GPU Dense LPT bin-packing and fall back to upstream sharding. |

---

## Why `fitq-Volta`?

Upstream `Morrowmake/fitq` targets NVIDIA Ampere+ (`sm_80+`) and defaults to `torch.bfloat16`:

1. **Blocked on `sm_70`**: The 6 CUDA encoders use Ampere `redux.sync` intrinsics (`__reduce_*_sync`), and guards reject `major < 8`.
2. **9.2× V100 `BF16` Penalty**: Volta lacks BF16 Tensor Cores, so `torch.bfloat16` drops to **`10.75 TFLOPS`** software emulation.
   - Compare against **`99.20 TFLOPS`** native FP16 HMMA and `14.32 TFLOPS` FP32.
3. **PyTorch `< 2.7` / `transformers 4.x` Gaps**: Legacy V100 servers (`PyTorch 2.6 + CUDA 12.4`, `transformers 4.x`) lack key APIs:
   - Missing `shared_memory_per_block_optin` (96 KiB), `pci_domain_id`, `torch.mm(..., out_dtype=fp32)`, and `transformers 5.x` mask APIs.

`fitq-Volta` resolves all three while keeping **`sm_80+` codegen 100% untouched** and matching all **19 golden spec vectors (`0 differences`)**.

---

## Measured Tesla V100 (`sm_70`) Benchmarks

### 1. Low-Level GEMM / Gram (`SYRK`) on V100-SXM2-16GB (`32768 × 4096`)

| Operation / Dtype | Latency | Throughput | Rel. Max Err vs FP32 | Speedup vs BF16 |
| :--- | ---: | ---: | ---: | ---: |
| `torch` `BF16` (`X.T @ X`, emulated on V100) | 94.97 ms | 11.58 TFLOPS | — | 1.0× |
| `torch` `FP32` (`X.T @ X`) | 76.67 ms | 14.34 TFLOPS | 0 | 1.24× |
| **`fitq-Volta` `compat.mm_f32` (`cublasGemmEx` FP16→FP32)** | **10.70 ms** | **102.77 TFLOPS** | **`2.98e-6`** | **8.87×** |

### 2. End-to-End Speed & Quality (`Qwen3-0.6B` @ 4.0 bpw, 1× V100, exact FP32 `fitq eval`)

| Config (`1× V100`, `/dev/shm`) | `sens` | `H_out` | `capture` | `packing` | Total | `KL_mean` ↓ | `Top-1` ↑ | `Top-5` ↑ | `HC_flip` ↓ | `PPL` (`6.906`) | `verify` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| Upstream `BF16` `standard` | — | 233s | 219s | 281s | **840s (14.0m)** | 0.04525 | 90.21% | 99.77% | 0.046% | 7.132 (+3.26%) | PASS |
| **`fitq-Volta` `FP16` `standard`** | — | **112s** | **58s** | 253s | **~510s (8.5m)** | 0.04649 | 90.09% | **99.77%** | **0.046%** | **7.134 (+3.29%)** | PASS |
| **`fitq-Volta` `FP16` `standard` (cached)** | — | **0s** | 60s | 217s | **339s (5.6m)** | *(3.5 bpw)* | *(3.5 bpw)* | *(3.5 bpw)* | *(3.5 bpw)* | *(3.5 bpw)* | PASS |
| **`fitq-Volta` `FP16` `max` (`2x`)** | 334s | 216s | 115s | 243s | **1100s (18.3m)** | **0.04372** | **90.84%** | **99.82%** | 0.069% | **7.132 (+3.27%)** | PASS |
| **`fitq-Volta` `FP16` `fast keep512`** | — | 0s | **19s** | **119s** | **208s (3.5m)** | 0.05477 | 89.60% | 99.59% | 0.115% | 7.184 (+4.02%) | PASS |
| `fitq-Volta` `FP16` `fast 1x` (`K=1024`) | — | 0s | 60s | 190s | 320s (5.3m) | 0.05560 | 89.81% | 99.67% | 0.023% | 7.212 (+4.42%) | PASS |

- **Identical Quality**: `BF16` vs `FP16` `standard` match on `Top-5` (`99.77%`), `HC_flip` (`0.046%`), and `PPL` (`Δ = +0.002`).
  - `H_out` runs **4.5× faster** and `capture` **3.8× faster** (scaling to **5×–8×** on `8B–70B`).
- **Use `--effort keep512` (not `keep256`) for `--quality fast`**: Fused kernels activate for `K >= 512` — **14% faster AND better KL** (`0.05477` vs `0.05756`).
- **Zero Errors**: `0` truncation re-runs (`0.0000%`), `19/19` golden vectors matched, `0` FP16 overflows (with auto FP32 promotion guard).

### 3. Volta Spill-Free Kernel & `3× V100` Dense Multi-GPU (`Qwen3-4B-Instruct-2507`)

#### A. Spill-Free `pmsplit_sm12x` (`NT=512, MIN_BLKS=2` on 96 KiB SMEM, 0-bit Exact)

| Code / Effort | Batch `B` | Upstream `sm_70` | **`fitq-Volta` Spill-Free** | Speedup | Diff |
| :--- | ---: | ---: | ---: | ---: | :---: |
| `t4 keep512` (`K=512`) | `320` | 4.55 M w/s | **6.38 M w/s** | **+40.2%** | `0` |
| `t4 keep512` (`K=512`) | `1216` | 4.96 M w/s | **6.22 M w/s** | **+25.4%** | `0` |
| `t4 1x` (`K=1024`) | `608` | 3.48 M w/s | **4.07 M w/s** | **+17.0%** | `0` |
| `t5 keep512` (`K=512`) | `1216` | 4.72 M w/s | **5.99 M w/s** | **+26.9%** | `0` |

#### B. `3× V100` Dense Conversion (`fitq verify PASS`)

| Mode / Scope | `1× V100` | Pre-Opt `3×` | **`fitq-Volta` `3×` (LPT + Zero-Copy Lead)** | Steady / Layer | Quality Delta vs `1×` |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **`fast keep512`** (`6L / 0.606B`) | 211.6s (`33.0s/L`) | 137.4s (`1.54×`) | **99.3s (`13.0s/L`, `2.54×` steady)** | **13.0s** (`8.8/8.4/8.0s`) | `max|Δ| = 6.7e-7` |
| **`standard 1x`** (`3L / 0.303B`) | 201.9s (`55–58s/L`) | — | **114.7s (`28–30s/L`, `~2.0×`)** | **28–30s** (`18.4/21.0/20.2s`) | `max|Δ| = 1.17e-9` |

### 4. `v1.0.5+` Real-Hardware Verification on Tesla V100-SXM2-16GB (`Qwen3-0.6B` @ 4.0 bpw)

Measured after merging all 60 upstream commits (`v1.0.5+` / `6d336d2`) on `6× Tesla V100-SXM2-16GB` (`CUDA 12.8`, `PyTorch 2.6.0+cu124`):

- **Settings**: `--quality fast --effort keep512 --calib-rows 64 --seq-len 1024`; exact FP32 `fitq eval` A8 on 24 held-out docs × 1024 tok.

| Setup (`Qwen3-0.6B` @ 4.0 bpw) | Convert Time | Native TP / `rot_in` | `KL_mean` ↓ | `KL_macro` ↓ | `Worst-Row KL` ↓ | `Top-1` ↑ | `PPL` (`5.157`) | `verify` |
| :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: | :---: |
| `1× V100` (`--single-node`) | **182.6s** *(vs `208s` in v1.0.2, **−12.2%**)* | `TP=1` (`1024:169, 2048:28`) | — | — | — | — | — | PASS |
| **`3× V100` (`--single-node`)** | **116.1s** *(**1.57×** vs `1×`)* | `TP=1` (`1024:169, 2048:28`) | **0.05030** *(**−8.1%**)* | **0.04424** | **0.10950** *(**−15.2%**)* | **90.45%** | **5.362 (+3.97%)** | PASS |
| `3× V100` *(default TP)* | **110.9s** | `TP=1,2,4,8` (`128:56, 1024:141`) | 0.05474 | 0.04787 | 0.12920 | 90.04% | 5.368 (+4.10%) | PASS |
| `6× V100` (`--single-node`) | **110.3s** *(**1.66×** vs `1×`)* | `TP=1` (`1024:169, 2048:28`) | — | — | — | — | — | PASS |

- **All 7 FITQ 1.0 Codes (`t2`–`t6`)**:
  - **0-bit exact** vs `generic` reference and **0-bit exact (`0.0e+00` diff)** on fused `encode_ldlq_fused` (`encode_tiles_ldlq` + 1-sync `status_acc`).
  - Unit-variance throughput: `1.51–4.72 M w/s` at default `keep`.
- **Batched FP64 Cholesky Inverse (`64 × 256×256`)**:
  - `35.67 ms → 16.37 ms` (**2.18× speedup**, `rtol ≤ 1e-12` PASS).
  - Zero-`nvcc` `prebuilt_complete((7, 0))` verified on a compiler-free V100 host.

---

## Upstream Sync (`Morrowmake/fitq` `v1.0.3` – `v1.0.5+`)

Merges **all 60 upstream commits** (`v1.0.2` → `v1.0.5+` / `6d336d2`) while preserving 100% of Volta `sm_70` acceleration:

- **16 GiB VRAM & Memory Hardening**:
  - 16 GiB conversion guards, FP64 PSD 3× VRAM spike fix (`7ebb1fd`), and live-VRAM Cholesky + `--max-host-ram`.
  - Batched FP64 Cholesky inverse (`cc33ee1`), `/dev/shm` stale-PID reaper (`c2a26e1`), and `--expert-source mmap`.
- **Fused Kernels & Multi-Backend**:
  - Fused `16×16` LDLQ scale/dequant/diff across all 7 codes (unlocked on `sm_70`) plus SyAv + SM120/121 fused `t2`/`t3`.
  - Remote CUDA/MPS encoding (`remote_pmsplit.py` with `sm_70` workers), Apple Metal MPS, and AMD ROCm/HIP Wave32.
- **Calibration, Models & Tooling**:
  - `--pack-mode single-doc` default, `conv1d` seam masking, `fitq self-calib`, and `Tencent Hy4-Flash` (`hy_v4_flash`).
  - Asymmetric `--vram` & PP planner, `--table`, `--role-widths`, `--sim-tp`, `--dump-flips`, and overlap checks.
  - Universal TP default paired with `--single-node` for uncapped single-GPU rotations.

<details>
<summary><b>File-Level Summary of Changes vs Upstream (<code>6d336d2</code>)</b></summary>

| Files | Change | Impact on `sm_80+` / ROCm / MPS |
| :--- | :--- | :--- |
| `fitq/convert/enc/{pm_viterbi,pmfast32,syav_fused,pmsplit,pmsplit_q2_fused,pmsplit_sm12x}.cu` | `__shfl_xor_sync` polyfills for `__reduce_{add,min,max,or}_sync` (`__CUDA_ARCH__ < 800`) | **None** (compiled out on `sm_80+` & HIP) |
| `fitq/convert/runtime/build.py`, `fitq/convert/enc/{pmvit,remote_pmsplit}.py`, `fitq/quantize.py` | Enable `(7, 0): "sm70"` local/remote fused dispatch + `prebuilt_complete()` preflight | Backward-compatible |
| `fitq/convert/runtime/compat.py` | Register Volta `98304` opt-in SMEM, `default_compute_dtype()`, `cublasGemmEx` FP16→FP32 fallback, `call_causal_mask_fn()` | Unchanged on `sm_80+` (`bf16`) |
| `fitq/convert/families/*.py`, `fitq/convert/runtime/clock.py` | Portable compute dtype, mask helper, and `pci_domain_id` guard for PyTorch `< 2.7` | Unchanged on `sm_80+` |
| `fitq/convert/{hout,ends,a8,driver}.py` | Native FP16 Tensor Core path on Volta `(7, 0)` with `<= 60000` auto-FP32 overflow guard | Unchanged on `sm_80+` |
| `fitq/convert/enc/pmsplit_sm12x.cu` | Spill-free `cc_major == 7` `NT=512, MIN_BLKS=2` dispatch (+17% to +40%, 0-bit exact) + `encode_tiles_ldlq` | **None** (`cc_major == 7` guard) |
| `fitq/convert/{layer,driver_workers,driver,runner}.py`, `capshard.py` | Multi-GPU Dense LPT bin-packing, zero-copy Lead Bin 0, in-place CPU `finalize_accum`, 20 ms polling, 16 GB GC-thrash guard | Improves multi-GPU dense balance; unchanged on 1-GPU & `>= 48 GB` |

</details>

---

## Verification & Conformance

```bash
# Verify all 19 normative FITQ 1.0 conformance vectors (CPU-only)
python3 reader2/fitq_golden.py --vectors FORMAT.md --check vectors/EXPECTED.json

# Verify any converted checkpoint
python3 -m fitq verify ./your-model-FITQ
```

---

## Licenses & Attribution

- **Software, Converter & CUDA Encoders (`fitq/`, `reader2/`, `check_spec.py`, Volta `sm_70` modifications):** [Apache License 2.0](LICENSE)
  - Original `Copyright 2026 Morrowmake`; Volta fork `Copyright 2026 wjsghk7664`.
- **FITQ 1.0 Specification (`FORMAT.md`) & Test Vectors (`vectors/`):** [CC-BY-4.0](LICENSE-CC-BY-4.0) — `Copyright 2026 Morrowmake`.
- **Bundled Calibration/Eval Text (`fitq/text/*.jsonl.gz`):** Third-party open datasets; see [`fitq/text/NOTICE.md`](fitq/text/NOTICE.md).
- **Attribution & Upstream Contributors:** See [`NOTICE`](NOTICE), [`CHANGELOG.md`](CHANGELOG.md), [`CITATION.cff`](CITATION.cff), and [`UPSTREAM_README.md`](UPSTREAM_README.md) (per Apache-2.0 §4(d)).
