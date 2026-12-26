# fitq-Volta（面向 Volta `sm_70` 与 Turing `sm_75` 的 FITQ 2.0）

<p align="center">
  <a href="README.md">English</a> &nbsp;|&nbsp; <a href="README.ko.md">한국어</a> &nbsp;|&nbsp; <strong>简体中文</strong> &nbsp;|&nbsp; <a href="README.ja.md">日本語</a>
</p>

<p align="center">
  <a href="#volta-sm_70-与-turing-sm_75-新增支持"><img src="https://img.shields.io/badge/Target-Volta%20sm__70%20%7C%20Turing%20sm__75%20%7C%20sm__80%2B-76B900.svg" alt="支持架构" /></a>
  <a href="FORMAT.md"><img src="https://img.shields.io/badge/FITQ%202.0%20Spec-CC%20BY%204.0-2563EB.svg" alt="FITQ 2.0 规范" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/Code%20License-Apache--2.0-yellow.svg" alt="Apache-2.0 许可证" /></a>
</p>

**[`Morrowmake/fitq`](https://github.com/Morrowmake/fitq) v2.0 的 NVIDIA Volta（`sm_70`：Tesla V100 16 GB / 32 GB）与 Turing（`sm_75`：RTX 20xx、T4、Quadro RTX 6000 / 8000）移植版本**。完整保留 **100% FITQ 2.0 格式一致性**、全部 **21 个模型家族插件（30 个内置配置）**、`+0 B` 修复（`fitq heal`）、`--personalize`，以及上游对 NVIDIA `sm_80`–`sm_121`、AMD ROCm/HIP（`RDNA3`/`RDNA4` Wave32）和 Apple Silicon（`Metal` MPS）的支持。

**快速导航：** [快速开始](#快速开始) · [Volta 与 Turing 移植详情](#volta-sm_70-与-turing-sm_75-新增支持) · [支持的模型架构](#支持的模型架构) · [验证与 6 架构编译审计](#验证与-6-架构编译审计) · [旧版 FITQ 1.0](#旧版-fitq-10) · [许可证与署名](#许可证与署名)

> [!NOTE]
> **上游署名与许可证说明**
>
> - 本仓库为 [**Morrowmake/fitq**](https://github.com/Morrowmake/fitq)（`Copyright 2026 Morrowmake`）的公开分支。
> - 原始 FITQ 2.0 格式设计、码本、C99/Python 参考验证器、量化器及模型家族插件归 **Morrowmake** 与上游贡献者所有（包括 T.J. Purtell / `@tpurtell` 以及 [`NOTICE`](NOTICE)、[`CITATION.cff`](CITATION.cff)、[`UPSTREAM_README.md`](UPSTREAM_README.md) 中列出的全部贡献者）。
> - [`FORMAT.md`](FORMAT.md) 与 [`vectors_v2/`](vectors_v2/) 依据 [**CC BY 4.0**](LICENSE-CC-BY-4.0) 保持**原样未修改**；全部 Volta（`sm_70`）与 Turing（`sm_75`）代码修改均采用 [**Apache-2.0**](LICENSE) 许可。

---

## FITQ 2.0 概览

本仓库完整保留上游两大核心组件且不改变任何格式语义：

1. **FITQ 2.0 权重格式（[`FORMAT.md`](FORMAT.md)、[`check_spec_20.py`](check_spec_20.py)、[`reader2/`](reader2/)、[`vectors_v2/`](vectors_v2/)）：** 开放且引擎无关的 `version = 2` 规范（`CC BY 4.0`），提供统一的 15 档混合精度阶梯（`0.50–6.00 bpw` + `8-bit`：`fq0p5`..`fq6`、`plain8`、`int8row`、`packedrow`、`exact`、`signs`）、面向原生 `INT8` 矩阵单元的无查表 32 位整数解码（直接输出 `uint8`）、128 块动态 `INT8` 激活（`A8`）、无条件 FP32 行缩放因子（`s_row`），以及标准 Hugging Face 分片 `safetensors` + 规范 `fitq_manifest.json`（`input_major` 瓦片布局、`256` 字节张量对齐、`16 KiB` 分片填充）。
2. **`fitq` 参考量化器（[`fitq/`](fitq/)、[`SKILL.md`](SKILL.md)、[`docs/CONVERTING.md`](docs/CONVERTING.md)）：** 开源（`Apache-2.0`）端到端流水线，支持单次反向传播 Fisher 敏感度 + 融合双侧 `H_out`、`--fast-conversion`、`--personalize`（`fitq collect`）、`+0 B` 前向 KL 行缩放修复（`fitq heal` / `--heal`）、投机解码草稿模型转换（`fitq drafter`）、加密级断点续传、`fitq verify`、`fitq eval` 与 `fitq eval-compare`。

---

## Volta (`sm_70`) 与 Turing (`sm_75`) 新增支持

上游 `Morrowmake/fitq` v2.0 将 CUDA 执行限制在 Ampere 及以上架构（`sm_80+`）。本移植在不改动 `sm_80+`、ROCm/HIP 与 Metal MPS 路径的前提下，完整增加了 `sm_70` 与 `sm_75` 支持：

| 模块 | Volta (`sm_70`, V100) | Turing (`sm_75`, RTX 20xx / T4 / RTX 6000) | Ampere+ (`sm_80`–`sm_121`) |
| :--- | :--- | :--- | :--- |
| **Warp 归约（`fitq2_common.cuh`）** | `__shfl_xor_sync` / `__shfl_sync` 兼容实现（`__CUDA_ARCH__ < 800`） | `__shfl_xor_sync` / `__shfl_sync` 兼容实现（`__CUDA_ARCH__ < 800`） | 原生 `redux.sync`（`__reduce_*_sync`，保持不变） |
| **动态共享内存（SMEM）** | `96 KiB` opt-in（`98,304 B`）：4 个参考/回退内核全部保留在 SMEM 内（`86,080`–`93,248 B`） | `64 KiB` opt-in（`65,536 B`）：高速内核 `<= 40,704 B` 留在 SMEM；精确/回退内核自动将候选缓存切至全局工作区（`20,544`–`27,712 B` SMEM） | `99`–`228 KiB` opt-in：SMEM 内执行（保持不变） |
| **FP64 Cholesky（`cholesky.py`）** | `1/2` 速率 FP64：保持在 GPU FP64 执行 | `1/32` 速率 FP64：`D >= 4096` 大型稠密 Hessian 自动启用 CPU-BLAS FP64 预取（小型/MoE 留在 GPU） | `1/2` 速率（`sm_80/90/100`）走 GPU；`1/64` 速率（`sm_86/89/120/121`）走 CPU 预取 |
| **默认计算精度（`compat.py`）** | `torch.float16`（原生 HMMA FP16 Tensor Core；可通过 `FITQ_COMPUTE_DTYPE` 覆盖） | `torch.float16`（原生 HMMA FP16 Tensor Core；可通过 `FITQ_COMPUTE_DTYPE` 覆盖） | `torch.bfloat16`（保持不变） |
| **PyTorch `< 2.8` FP16→FP32 GEMM** | `mm_f32` / `bmm_f32` 内置 `cublasGemmEx` / `cublasGemmStridedBatchedEx` HMMA 路径 | `mm_f32` / `bmm_f32` 内置 `cublasGemmEx` / `cublasGemmStridedBatchedEx` HMMA 路径 | `torch.mm(..., out_dtype=fp32)` / cuBLAS |
| **Triton / `grouped_mm` 保护** | 自动禁用（`supports_triton_cuda=False`、`supports_grouped_mm=False`）；路由至 cuBLAS、`fitq2_fast_cuda` 与精确 PyTorch 回退 | 自动禁用（`supports_triton_cuda=False`、`supports_grouped_mm=False`）；路由至 cuBLAS、`fitq2_fast_cuda` 与精确 PyTorch 回退 | 与上游一致启用 |
| **FP16 溢出保护（`capture_accel.py`）** | batch 0 发生溢出时自动将该层提升为 FP32（`FITQ_SM7X_FP16_GUARD`） | batch 0 发生溢出时自动将该层提升为 FP32（`FITQ_SM7X_FP16_GUARD`） | 不适用（默认 BF16） |

同时包含以下工程改进：
- 全部 5 个 FITQ 2.0 CUDA 扩展（`fitq2_enc`、`fitq2_v4_fused`、`fitq2_v8_fused`、`fitq2_v16_fused`、`fitq2_fast_cuda`）均在 `build.py` 与 `quantize.py` 预检中接受 `sm_70` 与 `sm_75`，同时继续拒绝 Pascal（`sm_61`）及更早架构。
- `fitq/heal/kernels.py` 在 `< sm_80` 设备上保护 `tl.bfloat16` Triton 内核与 `torch._grouped_mm`，使 `fitq heal` 在 Volta 与 Turing 上平滑回退至精确 PyTorch/cuBLAS 路径。
- `fitq/convert/runner.py` 与 `fitq/convert/hf_generic.py` 加入了通用的顶层 `layers.<l>.experts.*` / `layers.<l>.router.*` 参数解析与自动检测。

---

## 快速开始

### 1. 环境要求与安装

- **Python 3.10+** 与 **PyTorch 2.3+**。
- **CUDA Toolkit 与 PyTorch 预编译包兼容性：**
  - **Volta（`sm_70`）：** **CUDA Toolkit 12.4–12.9**（`nvcc` + `g++` + `ninja`）及**支持 `sm_70` 的 PyTorch wheel**（例如 PyTorch `2.6`–`2.10` `cu124`/`cu126`）——*CUDA 13+ 已移除 `sm_70` 离线编译支持，PyTorch `2.11+` 的 Linux PyPI CUDA wheel 也不再包含 `sm_70`*。
  - **Turing（`sm_75`）与 Ampere+（`sm_80`–`sm_121`）：** CUDA Toolkit `12.x`+。
  - **AMD ROCm / HIP**（Wave32 `RDNA3`/`RDNA4`）与 **Apple Silicon（`Metal` MPS）** 与上游保持一致。

```bash
git clone https://github.com/wjsghk7664/fitq-Volta.git
cd fitq-Volta

# Volta (V100, sm_70)：先安装支持 sm_70 的 PyTorch wheel（如 CUDA 12.6），并验证 sm_70：
pip install "torch>=2.6,<2.11" --index-url https://download.pytorch.org/whl/cu126
python3 -c "import torch; archs = torch.cuda.get_arch_list(); print(archs); assert 'sm_70' in archs"

# 安装 fitq-Volta（Turing / Ampere+ 可直接从此步开始）：
pip install -e ".[cuda]"

# 可选：在 CPU 构建机上预编译全部 5 个 FITQ 2.0 CUDA 扩展
CUDA_VISIBLE_DEVICES="" python3 -m fitq.convert.runtime.build --arch sm_70   # Volta (V100)
CUDA_VISIBLE_DEVICES="" python3 -m fitq.convert.runtime.build --arch sm_75   # Turing (RTX 20xx / T4 / RTX 6000)
```

### 2. 转换、修复、校验与评估

```bash
# 1. 检测 GPU、内存、/dev/shm 与磁盘空间（纯 CPU）
fitq probe

# 2. 预览 FITQ 2.0 比特率方案与显存/内存占用（仅读取头文件）
fitq plan Qwen/Qwen3-8B
fitq plan Qwen/Qwen3-30B-A3B --size 14G

# 3. 端到端转换（默认通用多节点 TP；单卡推理可加 --single-node 解除旋转块上限）
fitq convert Qwen/Qwen3-8B ./Qwen3-8B-FITQ-3.5bpw --bpw 3.5

# 快速转换（轻量 128x2 融合 Fisher + 双侧 H_out）
fitq convert /models/My-MoE ./My-MoE-FITQ-14G --size 14G --fast-conversion -y

# 个性化量化 + 独立或集成 +0 B 修复
fitq collect -o sessions.jsonl
fitq convert /models/My-MoE ./My-MoE-FITQ-3.2bpw --bpw 3.2 --personalize sessions.jsonl --heal -y
fitq heal /models/My-MoE ./My-MoE-FITQ-2.5bpw --in-place

# 4. 完整性校验与质量评估
fitq verify ./Qwen3-8B-FITQ-3.5bpw
fitq eval Qwen/Qwen3-8B ./Qwen3-8B-FITQ-3.5bpw --gpus auto --out ./eval_report.json
fitq eval-compare ./eval_a.json ./eval_b.json --out ./compare.json
```

### 3. `sm_70` / `sm_75` 常用环境变量

| 环境变量 | 默认值 | 说明 |
| :--- | :--- | :--- |
| `FITQ_COMPUTE_DTYPE` | `auto` | 在 Volta（`sm_70`）与 Turing（`sm_75`）上使用 `torch.float16`，在 `sm_80+` / ROCm / CPU 上使用 `torch.bfloat16`（可覆盖为 `fp16` / `fp32` / `bf16`）。 |
| `FITQ_CHOLESKY_DEVICE` | `auto` | Volta（`sm_70`，`1/2` FP64）保持 GPU FP64；Turing（`sm_75`，`1/32` FP64）与 `1/64` FP64 消费级 GPU 对 `D >= 4096` 启用 CPU-BLAS FP64 预取（可覆盖为 `gpu` / `cpu`）。 |
| `FITQ_SYRK` | `auto` | 在 `< sm_80` 上自动禁用 Triton SYRK 并路由至 cuBLAS / `compat.mm_f32`（可覆盖为 `torch` / `triton`）。 |

---

## 支持的模型架构

完整保留上游 FITQ 2.0 的全部 **21 个模型家族插件**、**30 个内置配置**，以及零配置 Hugging Face 稠密与 MoE 自动检测：

- **标准 HF 稠密与 MoE（零配置）：** `llama`、`qwen2`、`qwen3`、`qwen3_moe`、`mistral`、`mixtral`、`gemma`、`gemma2`、`gemma3`、`phi3`、`olmoe`、`deepseek_v2`/`v3` 以及标准 `transformers` CausalLM 权重（自定义建模代码需传 `--trust-remote-code`）。
- **30 个内置 JSON 配置（`fitq/format/models/`）：**
  `deepseek_v41`、`deepseek_v4_pro`、`ergo`、`ernie55_flash`、`gemma`、`glm5`、`glm5_next`、`glm_loop`、`hy_v4_flash`、`hy_v4_vl`、`inkling2_loop`、`inkling2_small`、`kimi_k3`、`kolibri1`、`ling3`、`llama`、`mimo_v2`、`minimax_m3`、`mistral_large4`、`mixtral`、`muse_glimmer`、`muse_spark`、`nanbeige43_33b`、`olmoe`、`phi3`、`qwen3_5`、`qwen3_5_moe`、`qwen3_8_27b`、`qwen4_exp`、`step5`。

---

## 验证与 6 架构编译审计

### 1. FITQ 2.0 格式一致性校验（纯 CPU）

```bash
python3 check_spec_20.py                                # PASS：19 组向量 + signed-i8 + A8 平局 + Container v2
python3 check_spec_20.py --plant-fault                  # RED (rc=1)：成功捕获 fq5p5/256 注入的 1-bit 错误
python3 reader2/fitq_read.py --check vectors_v2/EXPECTED.json  # PASS：分片 33/33 + 单文件 33/33，0 失败
python3 reader2/fitq_golden.py --e2e-256x512            # PASS：15/15 码型校验通过，0 失败
```

### 2. 6 架构 `nvcc` 编译与 `ptxas` 溢出审计（`CUDA 12.9 V12.9.86`）

全部 **5 个 FITQ 2.0 CUDA 扩展 × 6 个架构（共 30/30 次构建）** 均以 **0 错误、0 警告** 编译通过（`-O3 -std=c++17` + PyTorch `COMMON_NVCC_FLAGS`，`sm_120` 的 `v8`/`v16` 启用 `-DFITQ2_SM12X`，`sm_70` 启用 `-Wno-deprecated-gpu-targets`）：

| 扩展模块 | `sm_70` (Volta) | `sm_75` (Turing) | `sm_80` (Ampere) | `sm_86` (Ampere) | `sm_89` (Ada) | `sm_120` (Blackwell) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`fitq2_enc`**（`fitq2_viterbi.cu`，3 函数） | OK · 104 reg · **0/0 B spill** · 0 warn | OK · 62 reg · **0/0 B spill** · 0 warn | OK · 48 reg · **0/0 B spill** · 0 warn | OK · 48 reg · **0/0 B spill** · 0 warn | OK · 48 reg · **0/0 B spill** · 0 warn | OK · 46 reg · 8/4 B spill · 0 warn |
| **`fitq2_fast_cuda`**（35 函数） | OK · 48 reg · **0/0 B spill** · 0 warn | OK · 66 reg · **0/0 B spill** · 0 warn | OK · 48 reg · **0/0 B spill** · 0 warn | OK · 48 reg · **0/0 B spill** · 0 warn | OK · 48 reg · **0/0 B spill** · 0 warn | OK · 60 reg · **0/0 B spill** · 0 warn |
| **`fitq2_v4_fused`**（39 函数） | OK · 80 reg · 48/104 B spill · 0 warn | OK · 64 reg · 24/56 B spill · 0 warn | OK · 64 reg · 32/56 B spill · 0 warn | OK · 64 reg · 24/56 B spill · 0 warn | OK · 64 reg · 24/56 B spill · 0 warn | OK · 64 reg · 32/52 B spill · 0 warn |
| **`fitq2_v8_fused`**（19 函数） | OK · 128 reg · 280/504 B spill · 0 warn | OK · 128 reg · 244/460 B spill · 0 warn | OK · 128 reg · 68/112 B spill · 0 warn | OK · 128 reg · 68/112 B spill · 0 warn | OK · 128 reg · 68/112 B spill · 0 warn | OK · 127 reg · 20/36 B spill · 0 warn |
| **`fitq2_v16_fused`**（9 函数） | OK · 119 reg · 64/104 B spill · 0 warn | OK · 80 reg · 32/72 B spill · 0 warn | OK · 80 reg · 32/72 B spill · 0 warn | OK · 80 reg · 32/72 B spill · 0 warn | OK · 80 reg · 32/72 B spill · 0 warn | OK · 80 reg · 52/64 B spill · 0 warn |

*（说明：上表为 6 个目标架构的静态 `nvcc`/`ptxas` 编译与寄存器/溢出审计结果。在真实 `sm_70` 与 `sm_75` 硬件上的端到端 FITQ 2.0 运行时吞吐基准尚未实测，将在完成实测后另行公布。）*

---

## 旧版 FITQ 1.0

如需处理旧版 **FITQ 1.0** 权重（`.fitq` v1 格式、`q1`–`q5` 码型），请查看 **`v1-maintenance`** 分支（或上游 [`Morrowmake/fitq` `v1`](https://github.com/Morrowmake/fitq/tree/v1)），其中保留了 FITQ 1.0 Volta `sm_70` 转换器以及回移的 MoE 路径解析和已保存 `hout` 裁剪保护修复。

---

## 许可证与署名

- **FITQ 2.0 格式规范（`FORMAT.md`）与一致性测试向量（`vectors_v2/`）：** [CC BY 4.0](LICENSE-CC-BY-4.0)，`Copyright 2026 Morrowmake`（未作修改）。
- **参考量化器（`fitq/`）、C99 验证器（`check_spec_20.py`）、`SKILL.md` 与 `reader2/`：** [Apache-2.0](LICENSE)，`Copyright 2026 Morrowmake`；Volta（`sm_70`）与 Turing（`sm_75`）修改同样采用 [Apache-2.0](LICENSE)。
- **内置默认语料（`fitq/text/*.jsonl.gz`）：** 完整来源与第三方数据集声明见 [`fitq/text/NOTICE.md`](fitq/text/NOTICE.md)。
- **原始上游文档：** [`UPSTREAM_README.md`](UPSTREAM_README.md)、[`NOTICE`](NOTICE) 与 [`CITATION.cff`](CITATION.cff)。

> `Includes or derived from FITQ by Morrowmake (https://github.com/Morrowmake/fitq), Apache-2.0 / CC-BY-4.0.`
