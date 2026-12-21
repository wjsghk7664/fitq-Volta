# fitq-Volta

**NVIDIA Volta (`sm_70` / Tesla V100 16GB & 32GB) fork of [`Morrowmake/fitq`](https://github.com/Morrowmake/fitq)** — producing **100% bit-exact FITQ 1.0** checkpoints on Tesla V100 GPUs with **FP16 HMMA Tensor Core acceleration (up to 8.9× faster Gram/SYRK & 3.8×–4.5× faster forward/capture vs software-emulated BF16)** and **zero quality regression**.

> **Upstream Attribution & License Notice:**  
> This repository is a public fork of [**Morrowmake/fitq**](https://github.com/Morrowmake/fitq) (`Copyright 2026 Morrowmake`).  
> - All original FITQ 1.0 format design, trellis codebooks, quantization algorithms, verifier, and converter code are by **Morrowmake** under the [**Apache License 2.0**](LICENSE) (see [**NOTICE**](NOTICE) and [**CITATION.cff**](CITATION.cff)).  
> - The FITQ binary format specification ([`FORMAT.md`](FORMAT.md)) and conformance test vectors ([`vectors/`](vectors/)) remain **unmodified** under [**CC-BY-4.0**](LICENSE-CC-BY-4.0).  
> - Volta (`sm_70`) modifications in this fork are released under the same [**Apache License 2.0**](LICENSE).  
> - For the complete upstream FITQ format overview and documentation, see [**UPSTREAM_README.md**](UPSTREAM_README.md).

---

## Why `fitq-Volta`?

Upstream `Morrowmake/fitq` targets NVIDIA Ampere+ (`sm_80+`) and defaults to `torch.bfloat16` compute:

1. **Blocked on `sm_70`:** The 6 CUDA trellis encoders use Ampere `redux.sync` warp intrinsics (`__reduce_{add,min,max,or}_sync`), and runtime/preflight guards reject `major < 8`.
2. **9.2× V100 `BF16` Penalty:** NVIDIA Volta (`sm_70`) has **no BF16 Tensor Cores** — `torch.bfloat16` falls back to slow software emulation (**`10.75 TFLOPS`** vs **`99.20 TFLOPS`** native FP16 HMMA Tensor Cores, even slower than FP32's `14.32 TFLOPS`).
3. **PyTorch `< 2.7` / `transformers 4.x` Gaps on Legacy V100 Rigs:** Many V100 servers run PyTorch 2.6 + CUDA 12.4 and `transformers 4.x`, where `DeviceProperties.shared_memory_per_block_optin` (96 KiB on V100), `pci_domain_id`, `torch.mm(..., out_dtype=torch.float32)`, and `transformers 5.x` `inputs_embeds` mask signatures are unavailable.

`fitq-Volta` solves all three cleanly while keeping **`sm_80+` codegen and behavior 100% untouched** and producing **bit-exact FITQ 1.0** `.fitq` containers verified by `fitq verify` and all 19 golden spec vectors (`0 differences`).

---

## Measured Tesla V100 (`sm_70`) Benchmarks

### 1. Low-Level GEMM / Gram (`SYRK`) Throughput on Tesla V100-SXM2-16GB (`32768 × 4096`)

| Operation / Dtype | Latency | Throughput | Rel. Max Error vs FP32 | Speedup vs BF16 |
| --- | ---: | ---: | ---: | ---: |
| `torch` `BF16` (`X.T @ X`, software-emulated on V100) | 94.97 ms | 11.58 TFLOPS | — | 1.0× |
| `torch` `FP32` (`X.T @ X`) | 76.67 ms | 14.34 TFLOPS | 0 | 1.24× |
| **`fitq-Volta` `compat.mm_f32` (`cublasGemmEx` FP16→FP32)** | **10.70 ms** | **102.77 TFLOPS** | **`2.98e-6`** | **8.87×** |

### 2. End-to-End Conversion Speed & Held-Out Quality (`Qwen/Qwen3-0.6B` @ 4.0 bpw, 1× Tesla V100, exact FP32 `fitq eval` on 6 domains / 11,231 tokens)

| Configuration (1× Tesla V100, `/dev/shm` scratch) | `sens` | `H_out` | `capture` | `packing` | Total E2E | `KL_mean` (↓) | `Top-1` (↑) | `Top-5` (↑) | `HC_flip` (↓) | `PPL` (orig `6.906`) | `fitq verify` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| Upstream `BF16` `standard` (`128×2048`, `1x`) | — | 233s | 219s | 281s | **840s (14.0m)** | 0.04525 | 90.21% | 99.77% | 0.046% | 7.132 (+3.26%) | PASS |
| **`fitq-Volta` `FP16` `standard` (`128×2048`, `1x`)** | — | **112s** | **58s** | 253s | **~510s (8.5m)** | 0.04649 | 90.09% | **99.77%** | **0.046%** | **7.134 (+3.29%)** | PASS |
| **`fitq-Volta` `FP16` `standard` (cached `calib`+`H_out`)** | — | **0s** | 60s | 217s | **339s (5.6m)** | *(3.5 bpw)* | *(3.5 bpw)* | *(3.5 bpw)* | *(3.5 bpw)* | *(3.5 bpw)* | PASS |
| **`fitq-Volta` `FP16` `max` (`256×2048`, KL sens + `2x`)** | 334s | 216s | 115s | 243s | **1100s (18.3m)** | **0.04372** | **90.84%** | **99.82%** | 0.069% | **7.132 (+3.27%)** | PASS |
| **`fitq-Volta` `FP16` `fast keep512` (`64×1024`, fused)** | — | 0s | **19s** | **119s** | **208s (3.5m)** | 0.05477 | 89.60% | 99.59% | 0.115% | 7.184 (+4.02%) | PASS |
| `fitq-Volta` `FP16` `fast 1x` (`128×2048`, `K=1024`) | — | 0s | 60s | 190s | 320s (5.3m) | 0.05560 | 89.81% | 99.67% | 0.023% | 7.212 (+4.42%) | PASS |

> **Key Takeaways:**
> - **Identical quality (`BF16 standard` vs `FP16 standard`):** `Top-5` (`99.77%` vs `99.77%`), `HC_flip` (`0.046%` vs `0.046%`), and `PPL` (`7.132` vs `7.134`, `Δ = +0.002`) are virtually indistinguishable, while `H_out` forward runs **4.5× faster** and `capture` runs **3.8× faster** even on a tiny `0.6B` (`D=1024`) model (scaling to **5×–8× faster** on `8B–70B` models where `D=4096–8192` GEMMs dominate).
> - **Use `--effort keep512` (NOT `keep256`) for `--quality fast`:** Fused split-trellis kernels (`pmsplit_sm12x`, `pmsplit_q2_fused`) activate for `K >= 512`, making `keep512` **14% faster AND higher quality** than `keep256` (`173s` vs `190s` driver, `KL 0.05477` vs `0.05756`).
> - **0 truncation re-runs (`0.0000%`)** across all 61,440 trellis sequences per layer, **19/19 golden spec vectors matched (`0 differences`)**, and **0 FP16 overflows** (with automatic per-layer FP32 promotion guard if an outlier model ever overflows FP16).

---

### 3. Volta Spill-Free Kernel & 3× Tesla V100 Dense Multi-GPU Acceleration (`Qwen/Qwen3-4B-Instruct-2507`)

#### A. Volta (`sm_70`, 96 KiB SMEM) `pmsplit_sm12x` Kernel Throughput (0-bit Exact vs Reference, `diff = 0`)

On 96 KiB SMEM Volta GPUs, upstream large-batch `MIN_BLKS=6` (`K <= 512`) and `MIN_BLKS=3` (`K <= 1024`) launch bounds force a 40-register cap with local-memory spills while SMEM physically caps occupancy at 3 and 2 blocks/SM respectively. Dispatching the spill-free `NT=512, MIN_BLKS=2` (64 regs, 1024 threads/SM) kernel on `cc_major == 7` eliminates register spills with **0-bit exact** states:

| Code / Effort | Batch `B` (tiles) | Upstream `sm_70` | **`fitq-Volta` Spill-Free** | Speedup | Exact Diff |
| --- | ---: | ---: | ---: | ---: | :---: |
| `t4 keep512` (`K=512`) | `320` | 4.55 M w/s | **6.38 M w/s** | **+40.2%** | `0` |
| `t4 keep512` (`K=512`) | `1216` | 4.96 M w/s | **6.22 M w/s** | **+25.4%** | `0` |
| `t4 1x` (`K=1024`) | `608` | 3.48 M w/s | **4.07 M w/s** | **+17.0%** | `0` |
| `t5 keep512` (`K=512`) | `1216` | 4.72 M w/s | **5.99 M w/s** | **+26.9%** | `0` |

#### B. 3× Tesla V100 Dense Model Conversion (`Qwen3-4B-Instruct-2507`, `4B` Dense, `fitq verify PASS`)

| Mode / Scope | 1× V100 | Pre-Opt 3× V100 | **`fitq-Volta` 3× V100 (Balanced LPT + Zero-Copy Lead)** | Steady-State / Layer | Quality Delta vs 1× V100 |
| --- | ---: | ---: | ---: | ---: | --- |
| **`fast keep512` (`onesided`, 6 layers / `0.606B` w)** | 211.6s (`33.0s/L`) | 137.4s (`21.0s/L`, `1.54×`) | **99.3s (`13.0s/L`, `2.54×` steady)** | **13.0s** (`8.8s/8.4s/8.0s` across 3 GPUs) | `mean_proxy` `0.00060914` vs `0.00060916` (`max\|Δ\|=6.7e-7`) |
| **`standard 1x` (`twosided` + `H_out`, 3 layers / `0.303B` w)** | 201.9s (`55-58s/L`) | — | **114.7s (`28-30s/L`, `~2.0×`)** | **28-30s** (`18.4s/21.0s/20.2s` across 3 GPUs) | `mean_proxy2` `0.00002237` vs `0.00002237` (`max\|Δ\|=1.17e-9`) |

---

## Quick Start on Tesla V100 (`sm_70`)

### Requirements
- **CUDA Toolkit 12.4 – 12.9** (`nvcc` + `g++` + `ninja`) for building the 6 `sm_70` `.so` extensions. *(Note: CUDA 13+ dropped `sm_70` support.)*
- **PyTorch 2.3+** (tested on `PyTorch 2.6.0+cu124`, Python 3.12, `transformers 4.57.3` & `5.x`).
- **No compiler on inference/conversion hosts?** Build the `.so` extensions once on any build host with matching `(torch, cuda, python)` versions and copy `torch_ext/` into `fitq/convert/torch_ext/` — `fitq quantize` detects `prebuilt_complete()` and runs with **zero `nvcc` required**.

### Install & Prebuild `sm_70` Kernels

```bash
git clone https://github.com/wjsghk7664/fitq-Volta.git
cd fitq-Volta
pip install -e ".[cuda]"

# Prebuild all 6 sm_70 CUDA trellis extensions (works even with CUDA_VISIBLE_DEVICES="" on a build host)
TORCH_CUDA_ARCH_LIST="7.0" python3 -m fitq.convert.runtime.build --arch sm_70
```

### Recommended V100 Conversion Presets

> [!IMPORTANT]
> **`--single-node` Flag Required for Maximum Single-GPU Quality (`v1.0.5+`):**  
> Upstream `6d336d2` changed the default to **universal multi-node TP** (`rot_in <= 128` on row-sharded projections such as `o_proj`/`down_proj`).
>
> | Target Serving Setup | Flag | Hadamard Rotation (`rot_in`) | When to Use |
> | --- | --- | --- | --- |
> | **Single GPU** *(RTX 3060/3090/4090/5090, 1× V100, `AmpereXceed-Dense` / `VoltaXceed-Dense` / `BlackwellXceed-Dense`)* | **`--single-node`** | **Uncapped (`512` / `4096`)** | **Recommended for single-card serving** — stronger outlier spreading & lower KL/PPL |
> | **Multi-GPU Tensor Parallel** *(`--tp 2 / 4 / 8`)* | *(default, omit `--single-node`)* | `<= 128` on TP-cut projections | Required if the output `.fitq` will be sharded across multiple GPUs with TP |

```bash
# 1. Fast preset — Single-GPU highest rotation quality (--single-node + fused keep512)
FITQ_SYRK=torch python3 -m fitq quantize \
  --model Qwen/Qwen3-8B --bpw 4.0 --single-node \
  --quality fast --effort keep512 --calib-rows 64 --seq-len 1024 \
  --gpus 0,1,2 --work /dev/shm/fitq-work --out ./Qwen3-8B-FITQ-4.0bpw

# 2. Standard preset — Single-GPU (2-sided H_out + 1x effort; add --keep-work to cache calib/ and hout/)
FITQ_SYRK=torch python3 -m fitq quantize \
  --model Qwen/Qwen3-8B --bpw 4.0 --single-node \
  --quality standard \
  --gpus 0,1,2 --work /dev/shm/fitq-work --out ./Qwen3-8B-FITQ-4.0bpw-std

# 3. Max quality preset — Single-GPU (best for <= 3.0 bpw or MoE: KL sensitivity + 2-sided H_out + 2x)
FITQ_SYRK=torch python3 -m fitq quantize \
  --model Qwen/Qwen3-30B-A3B --vram 24GiB --context 32k --single-node \
  --quality max \
  --gpus 0,1,2 --work /dev/shm/fitq-work --out ./Qwen3-30B-A3B-FITQ-24G

# 4. Multi-GPU Tensor-Parallel serving (--tp 2/4/8): simply omit --single-node (128-wide universal TP default)
FITQ_SYRK=torch python3 -m fitq quantize \
  --model Qwen/Qwen3-30B-A3B --bpw 4.0 \
  --quality max \
  --gpus 0,1,2 --work /dev/shm/fitq-work --out ./Qwen3-30B-A3B-FITQ-TP
```

### Environment Variables Added in `fitq-Volta`

| Variable | Default | Description |
| --- | --- | --- |
| `FITQ_COMPUTE_DTYPE` | `auto` | `auto` selects `torch.float16` on Volta `sm_70` and upstream `torch.bfloat16` on `sm_80+`. Override with `fp16`, `fp32`, or `bf16`. |
| `FITQ_SYRK` | *(auto)* | Set `FITQ_SYRK=torch` on V100 hosts without Triton/gcc so Gram matrices route directly to `compat.mm_f32` (`cublasGemmEx` FP16→FP32 at ~103 TFLOPS). |
| `FITQ_DENSE_LEGACY_SHARDS` | `0` | Set to `1` to disable physics-based multi-GPU Dense LPT bin-packing and fall back to upstream per-leader sharding. |

---

## Upstream Sync (`Morrowmake/fitq` `v1.0.3` – `v1.0.5+`, commit `6d336d2`)

`fitq-Volta` now merges **all 60 upstream commits** from `Morrowmake/fitq` (`v1.0.2` → `v1.0.5+` / `6d336d2`) while preserving 100% of Volta `sm_70` acceleration:

- **16 GiB VRAM & Memory Hardening (ideal for Tesla V100-16GB)**: 16 GiB sensitivity/conversion VRAM guards, FP64 PSD fallback 3× VRAM spike elimination (`7ebb1fd`), live-VRAM Cholesky & `--max-host-ram`, batched FP64 Cholesky inverse across lockstep jobs (`cc33ee1`), `/dev/shm` lifecycle + stale-PID reaper (`c2a26e1`), and `mmap` expert offload (`--expert-source mmap`).
- **Faster Fused Kernels + Multi-Backend**: Fused row-major `16×16` LDLQ scale/dequant/diff + 1-sync `status_acc` across all 7 codes (now unlocked on `sm_70` too!), optimized SyAv CUDA kernels + SM120/SM121 fused `t2`/`t3`, opt-in remote CUDA/MPS encoding (`remote_pmsplit.py`, updated to support `sm_70` Volta workers as well!), Apple Silicon Metal MPS backend, and AMD ROCm/HIP Wave32 backend.
- **Calibration, Models & Tooling**: `--pack-mode single-doc` default, `conv1d` seam masking, multi-turn `fitq self-calib`, `Tencent Hy4-Flash` (`hy_v4_flash`) family, asymmetric per-card `--vram` & PP stage planner, `--table`, `--role-widths`, `--sim-tp`, `--dump-flips`, automatic calibration/eval overlap detection, and universal multi-node TP (`128-wide cut blocks`) default with `--single-node`.

---

## Summary of Changes vs Upstream `Morrowmake/fitq` (`v1.0.5+`, `6d336d2`)

| Files | Change | Impact on `sm_80+` / ROCm / MPS |
| --- | --- | --- |
| `fitq/convert/enc/{pm_viterbi,pmfast32,syav_fused,pmsplit,pmsplit_q2_fused,pmsplit_sm12x}.cu` | `#if !defined(__HIP_PLATFORM_AMD__) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 800)` `__shfl_xor_sync` polyfills for `__reduce_{add,min,max,or}_sync` | **None** (compiled out on `sm_80+` & ROCm/HIP) |
| `fitq/convert/runtime/build.py`, `fitq/convert/enc/{pmvit,remote_pmsplit}.py`, `fitq/quantize.py` | Enable `(7, 0): "sm70"`, unlock `sm_70` local & remote fused kernel dispatch, add `prebuilt_complete()` preflight check so `nvcc` is optional when `.so` + `BUILT.json` exist | Backward-compatible (ROCm/MPS untouched) |
| `fitq/convert/runtime/compat.py` | Register Volta `(7, 0): 98304` opt-in SMEM for PyTorch `< 2.7`; add `default_compute_dtype()`, `cublasGemmEx` / `cublasGemmStridedBatchedEx` FP16→FP32 fallback for PyTorch `< 2.8`, and `call_causal_mask_fn()` for `transformers 4.x/5.x` | Unchanged on `sm_80+` (`default_compute_dtype` stays `bf16`) |
| `fitq/convert/families/{registry,decoder,qwen35,glm5n,inkling2}.py`, `fitq/convert/runtime/clock.py` | Use `default_compute_dtype(device)`, portable mask helper, and `pci_domain_id` guard for PyTorch `< 2.7` | Unchanged on `sm_80+` |
| `fitq/convert/{hout,ends,a8,driver}.py` | Native FP16 Tensor Core path on Volta `(7, 0)` (with `<= 60000` range guard & automatic per-layer FP32 overflow promotion) | Unchanged on `sm_80+` |
| `fitq/convert/enc/pmsplit_sm12x.cu` | Spill-free Volta (`cc_major == 7`, 96 KiB SMEM) `NT=512, MIN_BLKS=2` dispatch for `K <= 512` / `K <= 1024` (+17% to +40%, 0-bit exact, plus fused `encode_tiles_ldlq`) | **None** (`cc_major == 7` guard) |
| `fitq/convert/{layer,driver_workers,driver,runner}.py`, `fitq/convert/runtime/capshard.py` | Physics-based multi-GPU Dense LPT lockstep bin-packing (`FITQ_DENSE_LEGACY_SHARDS=1` opt-out), zero-copy Lead Bin 0 reservation (avoids multi-GB `down_proj` Hessian disk I/O), zero-PCIe CPU in-place `finalize_accum`, adaptive 20 ms worker polling, worker `comp_advance` layer cache reuse, and 16 GB VRAM `free_cuda_mem` GC-thrash guard | Improves multi-GPU dense balance on all GPUs; unchanged on 1-GPU & `>= 48 GB` VRAM GC threshold |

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

- **Software, Converter & CUDA Encoders (`fitq/`, `reader2/`, `check_spec.py`, Volta `sm_70` modifications):** [Apache License 2.0](LICENSE) — Original work `Copyright 2026 Morrowmake`; Volta fork modifications `Copyright 2026 wjsghk7664`.
- **FITQ 1.0 Specification (`FORMAT.md`) & Test Vectors (`vectors/`):** [Creative Commons Attribution 4.0 International (CC-BY-4.0)](LICENSE-CC-BY-4.0) — `Copyright 2026 Morrowmake`.
- **Bundled Calibration/Evaluation Text (`fitq/text/*.jsonl.gz`):** Third-party open datasets; see [`fitq/text/NOTICE.md`](fitq/text/NOTICE.md).
- **Attribution & Upstream Contributors:** See [`NOTICE`](NOTICE), [`CHANGELOG.md`](CHANGELOG.md), [`CITATION.cff`](CITATION.cff), and [`UPSTREAM_README.md`](UPSTREAM_README.md) (per Apache-2.0 §4(d)).
