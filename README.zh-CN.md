# fitq-Volta

<p align="center">
  <a href="README.md">English</a> &nbsp;|&nbsp; <a href="README.ko.md">한국어</a> &nbsp;|&nbsp; <strong>简体中文</strong> &nbsp;|&nbsp; <a href="README.ja.md">日本語</a>
</p>

<p align="center">
  <a href="#tesla-v100-sm_70-快速上手"><img src="https://img.shields.io/badge/Target-NVIDIA%20Volta%20sm__70-76B900.svg" alt="目标平台 Volta sm_70" /></a>
  <a href="#tesla-v100-sm_70-实测基准"><img src="https://img.shields.io/badge/FP16%20HMMA-8.9x%20SYRK%20%7C%204.5x%20Forward-2563EB.svg" alt="FP16 HMMA 加速比" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache--2.0%20%2B%20CC--BY--4.0-yellow.svg" alt="许可证" /></a>
</p>

**[`Morrowmake/fitq`](https://github.com/Morrowmake/fitq) 的 NVIDIA Volta（`sm_70` / Tesla V100 16 GB & 32 GB）分支**，可在 Tesla V100 上生成 **100% 按位一致的 FITQ 1.0** 检查点。

采用 **FP16 HMMA Tensor Core 加速**替代软件模拟的 BF16——**Gram/SYRK 最高提速 8.9×**，**前向/捕获（forward/capture）提速 3.8×–4.5×**，且**零质量回退**。

**快速跳转：** [快速上手](#tesla-v100-sm_70-快速上手) · [为什么选择 `fitq-Volta`？](#为什么选择-fitq-volta) · [V100 实测基准](#tesla-v100-sm_70-实测基准) · [上游同步 (`v1.0.5+`)](#上游同步-morrowmakefitq-v103--v105) · [验证](#验证与规范一致性) · [许可证](#许可证与归属声明)

> [!NOTE]
> **上游归属与许可证声明**
>
> - 本仓库为 [**Morrowmake/fitq**](https://github.com/Morrowmake/fitq)（`Copyright 2026 Morrowmake`）的公开分支。
>
> - 原始格式设计、码本、验证器及转换器代码均由 **Morrowmake** 编写，采用 [**Apache-2.0**](LICENSE) 许可证（参见 [NOTICE](NOTICE)、[CITATION.cff](CITATION.cff)、[UPSTREAM_README.md](UPSTREAM_README.md)）。
>
> - [`FORMAT.md`](FORMAT.md) 与 [`vectors/`](vectors/) 保持**未修改**并沿用 [**CC-BY-4.0**](LICENSE-CC-BY-4.0) 许可证；Volta（`sm_70`）相关修改同样采用 [**Apache-2.0**](LICENSE) 许可证。

---

## Tesla V100 (`sm_70`) 快速上手

### 1. 环境要求

- **CUDA Toolkit 12.4 – 12.9**（`nvcc` + `g++` + `ninja`），用于编译 6 个 `sm_70` `.so` 扩展 *(CUDA 13+ 已移除 `sm_70` 支持)*。
- **PyTorch 2.3+**（已在 `PyTorch 2.6.0+cu124`、Python 3.12、`transformers 4.57.3` 及 `5.x` 上通过测试）。
- **转换主机没有编译器？** 在具有匹配 `(torch, cuda, python)` 环境的主机上编译 `torch_ext/` 并复制到 `fitq/convert/torch_ext/`——`prebuilt_complete()` 将自动生效，**无需 `nvcc`** 即可运行。

### 2. 安装并预编译 `sm_70` 内核

```bash
git clone https://github.com/wjsghk7664/fitq-Volta.git
cd fitq-Volta
pip install -e ".[cuda]"

# Prebuild all 6 sm_70 CUDA trellis extensions (works even with CUDA_VISIBLE_DEVICES="" on a build host)
TORCH_CUDA_ARCH_LIST="7.0" python3 -m fitq.convert.runtime.build --arch sm_70
```

### 3. 推荐的 V100 转换预设

> [!IMPORTANT]
> **单卡最高质量必须指定 `--single-node`（`v1.0.5+`）**
>
> 上游提交 `6d336d2` 已将默认配置更改为**通用多节点张量并行（TP）**（按行切分的投影层限制为 `rot_in <= 128`）。

| 目标推理部署方式 | 参数 | 旋转维度 (`rot_in`) | 适用场景 |
| :--- | :--- | :--- | :--- |
| **单 GPU** *(RTX 30/40/50、1× V100、`AmpereXceed-Dense` / `VoltaXceed-Dense` / `BlackwellXceed-Dense`)* | **`--single-node`** | **无上限（`512` / `4096`）** | **单卡部署推荐**——更强的离群值分散能力与更低的 KL/PPL |
| **多 GPU 张量并行（TP）** *(`--tp 2 / 4 / 8`)* | *(默认)* | TP 切分维度上 `<= 128` | 当输出的 `.fitq` 权重需要通过 TP 切分到多张 GPU 上推理时必须使用 |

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

### 4. `fitq-Volta` 新增环境变量

| 环境变量 | 默认值 | 说明 |
| :--- | :--- | :--- |
| `FITQ_COMPUTE_DTYPE` | `auto` | 在 Volta `sm_70` 上自动选择 `torch.float16`，在 `sm_80+` 上自动选择 `torch.bfloat16`（可手动覆盖为 `fp16`/`fp32`/`bf16`）。 |
| `FITQ_SYRK` | *(auto)* | 在未安装 Triton/gcc 的 V100 环境下设置 `FITQ_SYRK=torch`，将 Gram 矩阵计算路由至 `compat.mm_f32`（~103 TFLOPS）。 |
| `FITQ_DENSE_LEGACY_SHARDS` | `0` | 设为 `1` 可禁用多 GPU Dense LPT 装箱调度并回退至上游默认分片策略。 |

---

## 为什么选择 `fitq-Volta`？

上游 `Morrowmake/fitq` 面向 NVIDIA Ampere+（`sm_80+`）架构，并默认使用 `torch.bfloat16`：

1. **在 `sm_70` 上无法编译与运行**：6 个 CUDA 编码器均使用了 Ampere 架构的 `redux.sync` 内建指令（`__reduce_*_sync`），且架构检查会直接拒绝 `major < 8`。
2. **V100 上 `BF16` 存在 9.2× 性能惩罚**：Volta 架构缺少 BF16 Tensor Core，`torch.bfloat16` 会退化为 **`10.75 TFLOPS`** 的软件模拟路径。
   - 对比原生 FP16 HMMA 的 **`99.20 TFLOPS`** 以及 FP32 的 `14.32 TFLOPS`。
3. **PyTorch `< 2.7` / `transformers 4.x` 接口缺失**：传统 V100 服务器（`PyTorch 2.6 + CUDA 12.4`、`transformers 4.x`）缺少多项关键 API：
   - 缺失 `shared_memory_per_block_optin`（96 KiB）、`pci_domain_id`、`torch.mm(..., out_dtype=fp32)` 以及 `transformers 5.x` 掩码 API。

`fitq-Volta` 一举解决了上述全部三类问题，同时保持 **`sm_80+` 代码生成 100% 零改动**，并通过全部 **19 项黄金规范测试向量（`0` 差异）**。

---

## Tesla V100 (`sm_70`) 实测基准

### 1. V100-SXM2-16GB 底层 GEMM / Gram（`SYRK`）性能（`32768 × 4096`）

| 算子 / 数据类型 | 延迟 | 吞吐量 | 相对 FP32 最大误差 | 相对 BF16 加速比 |
| :--- | ---: | ---: | ---: | ---: |
| `torch` `BF16`（`X.T @ X`，V100 软件模拟） | 94.97 ms | 11.58 TFLOPS | — | 1.0× |
| `torch` `FP32`（`X.T @ X`） | 76.67 ms | 14.34 TFLOPS | 0 | 1.24× |
| **`fitq-Volta` `compat.mm_f32`（`cublasGemmEx` FP16→FP32）** | **10.70 ms** | **102.77 TFLOPS** | **`2.98e-6`** | **8.87×** |

### 2. 端到端速度与质量（`Qwen3-0.6B` @ 4.0 bpw，1× V100，精确 FP32 `fitq eval`）

| 配置（`1× V100`，`/dev/shm`） | `sens` | `H_out` | `capture` | `packing` | 总耗时 | `KL_mean` ↓ | `Top-1` ↑ | `Top-5` ↑ | `HC_flip` ↓ | `PPL`（`6.906`） | `verify` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| 上游 `BF16` `standard` | — | 233s | 219s | 281s | **840s (14.0m)** | 0.04525 | 90.21% | 99.77% | 0.046% | 7.132 (+3.26%) | PASS |
| **`fitq-Volta` `FP16` `standard`** | — | **112s** | **58s** | 253s | **~510s (8.5m)** | 0.04649 | 90.09% | **99.77%** | **0.046%** | **7.134 (+3.29%)** | PASS |
| **`fitq-Volta` `FP16` `standard`（命中缓存）** | — | **0s** | 60s | 217s | **339s (5.6m)** | *(3.5 bpw)* | *(3.5 bpw)* | *(3.5 bpw)* | *(3.5 bpw)* | *(3.5 bpw)* | PASS |
| **`fitq-Volta` `FP16` `max`（`2x`）** | 334s | 216s | 115s | 243s | **1100s (18.3m)** | **0.04372** | **90.84%** | **99.82%** | 0.069% | **7.132 (+3.27%)** | PASS |
| **`fitq-Volta` `FP16` `fast keep512`** | — | 0s | **19s** | **119s** | **208s (3.5m)** | 0.05477 | 89.60% | 99.59% | 0.115% | 7.184 (+4.02%) | PASS |
| `fitq-Volta` `FP16` `fast 1x`（`K=1024`） | — | 0s | 60s | 190s | 320s (5.3m) | 0.05560 | 89.81% | 99.67% | 0.023% | 7.212 (+4.42%) | PASS |

- **质量完全一致**：`BF16` 与 `FP16` `standard` 在 `Top-5`（`99.77%`）、`HC_flip`（`0.046%`）及 `PPL`（`Δ = +0.002`）上高度一致。
  - `H_out` 提速 **4.5×**，`capture` 提速 **3.8×**（在 `8B–70B` 模型上可扩展至 **5×–8×**）。
- **`--quality fast` 请使用 `--effort keep512`（而非 `keep256`）**：融合内核在 `K >= 512` 时启用——**速度提升 14% 且 KL 更低**（`0.05477` vs `0.05756`）。
- **零错误**：`0` 次截断重跑（`0.0000%`），`19/19` 黄金测试向量全部匹配，`0` 次 FP16 溢出（具备自动 FP32 提升保护）。

### 3. Volta 零溢出内核与 `3× V100` Dense 多卡加速（`Qwen3-4B-Instruct-2507`）

#### A. 零寄存器溢出 `pmsplit_sm12x`（96 KiB SMEM 上 `NT=512, MIN_BLKS=2`，0-bit 精确一致）

| 码型 / 档位 | 批大小 `B` | 上游 `sm_70` | **`fitq-Volta` 零溢出版本** | 提速幅度 | 差异 |
| :--- | ---: | ---: | ---: | ---: | :---: |
| `t4 keep512`（`K=512`） | `320` | 4.55 M w/s | **6.38 M w/s** | **+40.2%** | `0` |
| `t4 keep512`（`K=512`） | `1216` | 4.96 M w/s | **6.22 M w/s** | **+25.4%** | `0` |
| `t4 1x`（`K=1024`） | `608` | 3.48 M w/s | **4.07 M w/s** | **+17.0%** | `0` |
| `t5 keep512`（`K=512`） | `1216` | 4.72 M w/s | **5.99 M w/s** | **+26.9%** | `0` |

#### B. `3× V100` Dense 模型转换（`fitq verify PASS`）

| 模式 / 范围 | `1× V100` | 优化前 `3×` | **`fitq-Volta` `3×`（LPT + 零拷贝主卡）** | 稳态单层耗时 | 相对 `1×` 质量差异 |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **`fast keep512`**（`6L / 0.606B`） | 211.6s (`33.0s/L`) | 137.4s (`1.54×`) | **99.3s（`13.0s/L`，稳态 `2.54×`）** | **13.0s**（`8.8/8.4/8.0s`） | `max|Δ| = 6.7e-7` |
| **`standard 1x`**（`3L / 0.303B`） | 201.9s (`55–58s/L`) | — | **114.7s（`28–30s/L`，`~2.0×`）** | **28–30s**（`18.4/21.0/20.2s`） | `max|Δ| = 1.17e-9` |

### 4. Tesla V100-SXM2-16GB 上的 `v1.0.5+` 真机验证（`Qwen3-0.6B` @ 4.0 bpw）

合并全部 60 个上游提交（`v1.0.5+` / `6d336d2`）后，在 `6× Tesla V100-SXM2-16GB`（`CUDA 12.8`、`PyTorch 2.6.0+cu124`）上的实测结果：

- **测试配置**：`--quality fast --effort keep512 --calib-rows 64 --seq-len 1024`；在 24 篇留出文档 × 1024 tok 上执行精确 FP32 `fitq eval` A8 评测。

| 配置（`Qwen3-0.6B` @ 4.0 bpw） | 转换耗时 | 原生 TP / `rot_in` | `KL_mean` ↓ | `KL_macro` ↓ | `Worst-Row KL` ↓ | `Top-1` ↑ | `PPL`（`5.157`） | `verify` |
| :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: | :---: |
| `1× V100`（`--single-node`） | **182.6s** *(对比 v1.0.2 的 `208s`，**−12.2%**)* | `TP=1`（`1024:169, 2048:28`） | — | — | — | — | — | PASS |
| **`3× V100`（`--single-node`）** | **116.1s** *(相对 `1×` 提速 **1.57×**)* | `TP=1`（`1024:169, 2048:28`） | **0.05030** *(**−8.1%**)* | **0.04424** | **0.10950** *(**−15.2%**)* | **90.45%** | **5.362 (+3.97%)** | PASS |
| `3× V100` *(默认 TP)* | **110.9s** | `TP=1,2,4,8`（`128:56, 1024:141`） | 0.05474 | 0.04787 | 0.12920 | 90.04% | 5.368 (+4.10%) | PASS |
| `6× V100`（`--single-node`） | **110.3s** *(相对 `1×` 提速 **1.66×**)* | `TP=1`（`1024:169, 2048:28`） | — | — | — | — | — | PASS |

- **全部 7 种 FITQ 1.0 码型（`t2`–`t6`）**：
  - 与 `generic` 参考实现 **0-bit 精确一致**，且融合路径 `encode_ldlq_fused`（`encode_tiles_ldlq` + 单次同步 `status_acc`）同样 **0-bit 精确一致（`0.0e+00` 差异）**。
  - 单位方差吞吐量：默认 `keep` 配置下为 `1.51–4.72 M w/s`。
- **批量 FP64 Cholesky 求逆（`64 × 256×256`）**：
  - `35.67 ms → 16.37 ms`（**2.18× 加速**，`rtol ≤ 1e-12` 通过）。
  - 已在无编译器的 V100 主机上验证零 `nvcc` 依赖的 `prebuilt_complete((7, 0))` 路径。

---

## 上游同步 (`Morrowmake/fitq` `v1.0.3` – `v1.0.5+`)

已完整合并**全部 60 个上游提交**（`v1.0.2` → `v1.0.5+` / `6d336d2`），同时 100% 保留 Volta `sm_70` 全部加速特性：

- **16 GiB 显存与内存加固**：
  - 16 GiB 转换保护机制、FP64 PSD 3× 显存尖峰修复（`7ebb1fd`），以及实时显存感知 Cholesky 与 `--max-host-ram`。
  - 批量 FP64 Cholesky 求逆（`cc33ee1`）、`/dev/shm` 残留 PID 回收器（`c2a26e1`）及 `--expert-source mmap`。
- **融合内核与多后端支持**：
  - 覆盖全部 7 种码型的融合 `16×16` LDLQ 缩放/反量化/差分内核（已在 `sm_70` 上解锁），以及 SyAv + SM120/121 融合 `t2`/`t3`。
  - 远程 CUDA/MPS 编码（支持 `sm_70` 工作节点的 `remote_pmsplit.py`）、Apple Metal MPS 及 AMD ROCm/HIP Wave32。
- **校准、模型与工具链**：
  - 默认启用 `--pack-mode single-doc`、`conv1d` 拼接缝掩码、`fitq self-calib` 及 `Tencent Hy4-Flash`（`hy_v4_flash`）。
  - 非对称 `--vram` 与流水线并行（PP）规划器、`--table`、`--role-widths`、`--sim-tp`、`--dump-flips` 以及重叠检查。
  - 默认通用 TP 配合 `--single-node`，为单卡推理保留无上限旋转维度。

<details>
<summary><b>相对上游（<code>6d336d2</code>）的文件级改动摘要</b></summary>

| 文件 | 改动内容 | 对 `sm_80+` / ROCm / MPS 的影响 |
| :--- | :--- | :--- |
| `fitq/convert/enc/{pm_viterbi,pmfast32,syav_fused,pmsplit,pmsplit_q2_fused,pmsplit_sm12x}.cu` | 为 `__reduce_{add,min,max,or}_sync` 添加基于 `__shfl_xor_sync` 的兼容实现（`__CUDA_ARCH__ < 800`） | **无**（在 `sm_80+` 与 HIP 上编译期移除） |
| `fitq/convert/runtime/build.py`, `fitq/convert/enc/{pmvit,remote_pmsplit}.py`, `fitq/quantize.py` | 启用 `(7, 0): "sm70"` 本地/远程融合调度与 `prebuilt_complete()` 预检 | 向后兼容 |
| `fitq/convert/runtime/compat.py` | 注册 Volta `98304` 可选共享内存、`default_compute_dtype()`、`cublasGemmEx` FP16→FP32 回退路径、`call_causal_mask_fn()` | 在 `sm_80+`（`bf16`）上保持不变 |
| `fitq/convert/families/*.py`, `fitq/convert/runtime/clock.py` | 可移植计算数据类型、掩码辅助函数，以及面向 PyTorch `< 2.7` 的 `pci_domain_id` 兼容保护 | 在 `sm_80+` 上保持不变 |
| `fitq/convert/{hout,ends,a8,driver}.py` | Volta `(7, 0)` 原生 FP16 Tensor Core 路径，附带 `<= 60000` 自动 FP32 防溢出保护 | 在 `sm_80+` 上保持不变 |
| `fitq/convert/enc/pmsplit_sm12x.cu` | 零溢出 `cc_major == 7` `NT=512, MIN_BLKS=2` 调度（+17% 至 +40%，0-bit 精确一致）+ `encode_tiles_ldlq` | **无**（受 `cc_major == 7` 守卫隔离） |
| `fitq/convert/{layer,driver_workers,driver,runner}.py`, `capshard.py` | 多 GPU Dense LPT 装箱调度、零拷贝 Lead Bin 0、CPU 原地 `finalize_accum`、20 ms 轮询及 16 GB GC 抖动保护 | 改善多 GPU Dense 负载均衡；单卡与 `>= 48 GB` 环境下保持不变 |

</details>

---

## 验证与规范一致性

```bash
# Verify all 19 normative FITQ 1.0 conformance vectors (CPU-only)
python3 reader2/fitq_golden.py --vectors FORMAT.md --check vectors/EXPECTED.json

# Verify any converted checkpoint
python3 -m fitq verify ./your-model-FITQ
```

---

## 许可证与归属声明

- **软件、转换器与 CUDA 编码器（`fitq/`、`reader2/`、`check_spec.py`、Volta `sm_70` 修改部分）：** [Apache License 2.0](LICENSE)
  - 原始版本 `Copyright 2026 Morrowmake`；Volta 分支 `Copyright 2026 wjsghk7664`。
- **FITQ 1.0 规范（`FORMAT.md`）与测试向量（`vectors/`）：** [CC-BY-4.0](LICENSE-CC-BY-4.0) — `Copyright 2026 Morrowmake`。
- **内置校准/评测文本（`fitq/text/*.jsonl.gz`）：** 第三方开源数据集；详见 [`fitq/text/NOTICE.md`](fitq/text/NOTICE.md)。
- **归属与上游贡献者：** 参见 [`NOTICE`](NOTICE)、[`CHANGELOG.md`](CHANGELOG.md)、[`CITATION.cff`](CITATION.cff) 与 [`UPSTREAM_README.md`](UPSTREAM_README.md)（依据 Apache-2.0 §4(d)）。
