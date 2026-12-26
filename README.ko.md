# fitq-Volta (Volta `sm_70` 및 Turing `sm_75`용 FITQ 2.0)

<p align="center">
  <a href="README.md">English</a> &nbsp;|&nbsp; <strong>한국어</strong> &nbsp;|&nbsp; <a href="README.zh-CN.md">简体中文</a> &nbsp;|&nbsp; <a href="README.ja.md">日本語</a>
</p>

<p align="center">
  <a href="#volta-sm_70-및-turing-sm_75-추가-지원-사항"><img src="https://img.shields.io/badge/Target-Volta%20sm__70%20%7C%20Turing%20sm__75%20%7C%20sm__80%2B-76B900.svg" alt="지원 아키텍처" /></a>
  <a href="FORMAT.md"><img src="https://img.shields.io/badge/FITQ%202.0%20Spec-CC%20BY%204.0-2563EB.svg" alt="FITQ 2.0 규격" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/Code%20License-Apache--2.0-yellow.svg" alt="Apache-2.0 라이선스" /></a>
</p>

**[`Morrowmake/fitq`](https://github.com/Morrowmake/fitq) v2.0의 NVIDIA Volta (`sm_70`: Tesla V100 16 GB / 32 GB) 및 Turing (`sm_75`: RTX 20xx, T4, Quadro RTX 6000 / 8000) 포트**입니다. **100% FITQ 2.0 포맷 규격 준수**, **21개 모델 패밀리 플러그인(내장 프로파일 30개)**, `+0 B` 힐링(`fitq heal`), `--personalize`는 물론 업스트림의 NVIDIA `sm_80`–`sm_121`, AMD ROCm/HIP (`RDNA3`/`RDNA4` Wave32), Apple Silicon (`Metal` MPS) 지원을 그대로 유지합니다.

**바로가기:** [빠른 시작](#빠른-시작) · [Volta & Turing 포트 상세](#volta-sm_70-및-turing-sm_75-추가-지원-사항) · [지원 모델 아키텍처](#지원-모델-아키텍처) · [검증 및 6-아키텍처 컴파일 감사](#검증-및-6-아키텍처-컴파일-감사) · [레거시 FITQ 1.0](#레거시-fitq-10) · [라이선스 및 출처 표기](#라이선스-및-출처-표기)

> [!NOTE]
> **업스트림 출처 및 라이선스 고지**
>
> - [**Morrowmake/fitq**](https://github.com/Morrowmake/fitq) (`Copyright 2026 Morrowmake`)의 공개 포크입니다.
> - 원본 FITQ 2.0 포맷 설계, 코드북, C99/Python 참조 검증기, 양자화기 및 모델 패밀리 플러그인의 저작권은 **Morrowmake**와 업스트림 기여자(T.J. Purtell / `@tpurtell` 및 [`NOTICE`](NOTICE), [`CITATION.cff`](CITATION.cff), [`UPSTREAM_README.md`](UPSTREAM_README.md)에 명시된 모든 기여자)에게 있습니다.
> - [`FORMAT.md`](FORMAT.md)와 [`vectors_v2/`](vectors_v2/)는 [**CC BY 4.0**](LICENSE-CC-BY-4.0) 하에 **원본 그대로 수정 없이 유지**되며, 모든 Volta (`sm_70`) 및 Turing (`sm_75`) 코드 수정 사항은 [**Apache-2.0**](LICENSE)으로 배포됩니다.

---

## FITQ 2.0 개요

이 저장소는 업스트림의 두 핵심 구성 요소를 포맷 의미 변경 없이 그대로 유지합니다:

1. **FITQ 2.0 가중치 포맷 ([`FORMAT.md`](FORMAT.md), [`check_spec_20.py`](check_spec_20.py), [`reader2/`](reader2/), [`vectors_v2/`](vectors_v2/)):** 엔진 비종속적 오픈 `version = 2` 규격(`CC BY 4.0`)으로, 통합 15-코드 혼합 정밀도 사다리(`0.50–6.00 bpw` + `8-bit`: `fq0p5`..`fq6`, `plain8`, `int8row`, `packedrow`, `exact`, `signs`), 네이티브 `INT8` 행렬 연산기용 룩업 테이블 없는 32비트 정수 디코딩(`uint8` 직접 출력), 블록-128 동적 `INT8` 활성화(`A8`), 무조건 FP32 행 스케일(`s_row`), 표준 Hugging Face 샤드 `safetensors` + 정규 `fitq_manifest.json`(`input_major` 타일 배치, `256`바이트 텐서 정렬, `16 KiB` 샤드 패딩)을 제공합니다.
2. **`fitq` 참조 양자화기 ([`fitq/`](fitq/), [`SKILL.md`](SKILL.md), [`docs/CONVERTING.md`](docs/CONVERTING.md)):** 1-Backward-Pass Fisher 민감도 + 융합 양면 `H_out`, `--fast-conversion`, `--personalize` (`fitq collect`), `+0 B` forward-KL 행 스케일 힐링(`fitq heal` / `--heal`), 투기적 드래프터 변환(`fitq drafter`), 암호학적 크래시 재개, `fitq verify`, `fitq eval`, `fitq eval-compare`를 포함하는 오픈소스(`Apache-2.0`) 종단간 파이프라인입니다.

---

## Volta (`sm_70`) 및 Turing (`sm_75`) 추가 지원 사항

업스트림 `Morrowmake/fitq` v2.0은 CUDA 실행을 Ampere 이상(`sm_80+`)으로 제한합니다. 이 포트는 `sm_80+`, ROCm/HIP, Metal MPS 코드 경로를 건드리지 않으면서 `sm_70`과 `sm_75`를 완전 지원합니다:

| 영역 | Volta (`sm_70`, V100) | Turing (`sm_75`, RTX 20xx / T4 / RTX 6000) | Ampere+ (`sm_80`–`sm_121`) |
| :--- | :--- | :--- | :--- |
| **워프 리덕션 (`fitq2_common.cuh`)** | `__shfl_xor_sync` / `__shfl_sync` 폴리필 (`__CUDA_ARCH__ < 800`) | `__shfl_xor_sync` / `__shfl_sync` 폴리필 (`__CUDA_ARCH__ < 800`) | 네이티브 `redux.sync` (`__reduce_*_sync`, 변경 없음) |
| **동적 공유 메모리 (SMEM)** | `96 KiB` opt-in (`98,304 B`): 참조/폴백 커널 4종 모두 SMEM 내부 실행 (`86,080`–`93,248 B`) | `64 KiB` opt-in (`65,536 B`): 고속 커널은 `<= 40,704 B` SMEM 유지; 정확/폴백 커널은 후보 스크래치를 전역 워크스페이스로 자동 전환 (`20,544`–`27,712 B` SMEM) | `99`–`228 KiB` opt-in: SMEM 내부 실행 (변경 없음) |
| **FP64 촐레스키 (`cholesky.py`)** | `1/2` 속도 FP64: GPU FP64 유지 | `1/32` 속도 FP64: `D >= 4096` 대형 밀집 헤시안은 CPU-BLAS FP64 프리페치 자동 사용 (소형/MoE는 GPU 유지) | `1/2` 속도(`sm_80/90/100`)는 GPU; `1/64` 속도(`sm_86/89/120/121`)는 CPU 프리페치 |
| **기본 연산 정밀도 (`compat.py`)** | `torch.float16` (네이티브 HMMA FP16 Tensor Core; `FITQ_COMPUTE_DTYPE`으로 재정의 가능) | `torch.float16` (네이티브 HMMA FP16 Tensor Core; `FITQ_COMPUTE_DTYPE`으로 재정의 가능) | `torch.bfloat16` (변경 없음) |
| **PyTorch `< 2.8` FP16→FP32 GEMM** | `mm_f32` / `bmm_f32` 내 `cublasGemmEx` / `cublasGemmStridedBatchedEx` HMMA 경로 | `mm_f32` / `bmm_f32` 내 `cublasGemmEx` / `cublasGemmStridedBatchedEx` HMMA 경로 | `torch.mm(..., out_dtype=fp32)` / cuBLAS |
| **Triton / `grouped_mm` 가드** | 자동 비활성화 (`supports_triton_cuda=False`, `supports_grouped_mm=False`); cuBLAS, `fitq2_fast_cuda`, 정확 PyTorch 폴백으로 라우팅 | 자동 비활성화 (`supports_triton_cuda=False`, `supports_grouped_mm=False`); cuBLAS, `fitq2_fast_cuda`, 정확 PyTorch 폴백으로 라우팅 | 업스트림과 동일하게 활성화 |
| **FP16 오버플로 가드 (`capture_accel.py`)** | 배치 0에서 오버플로 발생 시 해당 레이어를 FP32로 자동 승격 (`FITQ_SM7X_FP16_GUARD`) | 배치 0에서 오버플로 발생 시 해당 레이어를 FP32로 자동 승격 (`FITQ_SM7X_FP16_GUARD`) | 해당 없음 (기본 BF16) |

함께 반영된 추가 엔지니어링 개선 사항:
- 5개 FITQ 2.0 CUDA 확장(`fitq2_enc`, `fitq2_v4_fused`, `fitq2_v8_fused`, `fitq2_v16_fused`, `fitq2_fast_cuda`) 모두가 `build.py` 및 `quantize.py` 사전 점검에서 `sm_70`과 `sm_75`를 허용하며, Pascal (`sm_61`) 이하는 계속 명시적으로 거부합니다.
- `fitq/heal/kernels.py`에서 `< sm_80` 장치의 `tl.bfloat16` Triton 커널 및 `torch._grouped_mm` 호출을 가드해, `fitq heal`이 Volta/Turing에서도 정확한 PyTorch/cuBLAS 경로로 안전하게 폴백합니다.
- `fitq/convert/runner.py` 및 `fitq/convert/hf_generic.py`에 최상위 `layers.<l>.experts.*` / `layers.<l>.router.*` 범용 파라미터 해석 및 자동 감지 로직을 반영했습니다.

---

## 빠른 시작

### 1. 요구 사항 및 설치

- **Python 3.10+** 및 **PyTorch 2.3+**.
- **CUDA Toolkit 및 PyTorch 휠 호환성:**
  - **Volta (`sm_70`):** **CUDA Toolkit 12.4–12.9** (`nvcc` + `g++` + `ninja`) 및 **`sm_70` 지원 PyTorch 휠**(예: PyTorch `2.6`–`2.10` `cu124`/`cu126`) — *CUDA 13+부터 `sm_70` 오프라인 컴파일이 제거되었으며, PyTorch `2.11+` Linux PyPI CUDA 휠에서도 `sm_70` 지원이 제외되었습니다*.
  - **Turing (`sm_75`) 및 Ampere+ (`sm_80`–`sm_121`):** CUDA Toolkit `12.x`+.
  - **AMD ROCm / HIP** (Wave32 `RDNA3`/`RDNA4`) 및 **Apple Silicon (`Metal` MPS)** 역시 업스트림과 동일하게 지원합니다.

```bash
git clone https://github.com/wjsghk7664/fitq-Volta.git
cd fitq-Volta

# Volta (V100, sm_70): sm_70 지원 PyTorch 휠(예: CUDA 12.6)을 먼저 설치하고 sm_70 포함 여부를 확인:
pip install "torch>=2.6,<2.11" --index-url https://download.pytorch.org/whl/cu126
python3 -c "import torch; archs = torch.cuda.get_arch_list(); print(archs); assert 'sm_70' in archs"

# fitq-Volta 설치 (Turing / Ampere+ 환경에서는 이 단계부터 바로 시작 가능):
pip install -e ".[cuda]"

# 선택 사항: CPU 빌드 호스트에서 5개 FITQ 2.0 CUDA 확장을 사전 빌드
CUDA_VISIBLE_DEVICES="" python3 -m fitq.convert.runtime.build --arch sm_70   # Volta (V100)
CUDA_VISIBLE_DEVICES="" python3 -m fitq.convert.runtime.build --arch sm_75   # Turing (RTX 20xx / T4 / RTX 6000)
```

### 2. 변환, 힐링, 검증 및 평가

```bash
# 1. GPU, RAM, /dev/shm 및 디스크 점검 (CPU 전용)
fitq probe

# 2. FITQ 2.0 비트레이트 메뉴 및 메모리 사용량 미리보기 (헤더만 읽음)
fitq plan Qwen/Qwen3-8B
fitq plan Qwen/Qwen3-30B-A3B --size 14G

# 3. 종단간 변환 (기본 범용 멀티노드 TP; 단일 GPU 무제한 회전은 --single-node 추가)
fitq convert Qwen/Qwen3-8B ./Qwen3-8B-FITQ-3.5bpw --bpw 3.5

# 빠른 변환 (경량 128x2 융합 Fisher + 양면 H_out)
fitq convert /models/My-MoE ./My-MoE-FITQ-14G --size 14G --fast-conversion -y

# 개인화 양자화 + 단독 또는 통합 +0 B 힐링
fitq collect -o sessions.jsonl
fitq convert /models/My-MoE ./My-MoE-FITQ-3.2bpw --bpw 3.2 --personalize sessions.jsonl --heal -y
fitq heal /models/My-MoE ./My-MoE-FITQ-2.5bpw --in-place

# 4. 무결성 검증 및 품질 평가
fitq verify ./Qwen3-8B-FITQ-3.5bpw
fitq eval Qwen/Qwen3-8B ./Qwen3-8B-FITQ-3.5bpw --gpus auto --out ./eval_report.json
fitq eval-compare ./eval_a.json ./eval_b.json --out ./compare.json
```

### 3. `sm_70` / `sm_75` 주요 환경 변수

| 변수 | 기본값 | 설명 |
| :--- | :--- | :--- |
| `FITQ_COMPUTE_DTYPE` | `auto` | Volta (`sm_70`) 및 Turing (`sm_75`)에서는 `torch.float16`, `sm_80+` / ROCm / CPU에서는 `torch.bfloat16` 선택 (`fp16` / `fp32` / `bf16`으로 재정의 가능). |
| `FITQ_CHOLESKY_DEVICE` | `auto` | Volta (`sm_70`, `1/2` FP64)는 GPU FP64 유지; Turing (`sm_75`, `1/32` FP64) 및 `1/64` FP64 소비자 GPU에서는 `D >= 4096`에 CPU-BLAS FP64 프리페치 활성화 (`gpu` / `cpu`로 재정의 가능). |
| `FITQ_SYRK` | `auto` | `< sm_80`에서 Triton SYRK를 자동 비활성화하고 cuBLAS / `compat.mm_f32`로 라우팅 (`torch` / `triton`으로 재정의 가능). |

---

## 지원 모델 아키텍처

업스트림 FITQ 2.0의 **21개 모델 패밀리 플러그인**과 **30개 내장 프로파일** 전체, 그리고 무설정 Hugging Face 밀집/MoE 자동 감지를 모두 유지합니다:

- **표준 HF 밀집 & MoE (무설정):** `llama`, `qwen2`, `qwen3`, `qwen3_moe`, `mistral`, `mixtral`, `gemma`, `gemma2`, `gemma3`, `phi3`, `olmoe`, `deepseek_v2`/`v3` 및 표준 `transformers` CausalLM 체크포인트(커스텀 모델링 코드는 `--trust-remote-code` 전달).
- **30개 내장 JSON 프로파일 (`fitq/format/models/`):**
  `deepseek_v41`, `deepseek_v4_pro`, `ergo`, `ernie55_flash`, `gemma`, `glm5`, `glm5_next`, `glm_loop`, `hy_v4_flash`, `hy_v4_vl`, `inkling2_loop`, `inkling2_small`, `kimi_k3`, `kolibri1`, `ling3`, `llama`, `mimo_v2`, `minimax_m3`, `mistral_large4`, `mixtral`, `muse_glimmer`, `muse_spark`, `nanbeige43_33b`, `olmoe`, `phi3`, `qwen3_5`, `qwen3_5_moe`, `qwen3_8_27b`, `qwen4_exp`, `step5`.

---

## 검증 및 6-아키텍처 컴파일 감사

### 1. FITQ 2.0 포맷 규격 적합성 (CPU 전용)

```bash
python3 check_spec_20.py                                # PASS: 19개 벡터 + signed-i8 + A8 타이 + Container v2
python3 check_spec_20.py --plant-fault                  # RED (rc=1): fq5p5/256 1비트 주입 오류 정상 검출
python3 reader2/fitq_read.py --check vectors_v2/EXPECTED.json  # PASS: 샤드 33/33 + 단일 33/33, 실패 0건
python3 reader2/fitq_golden.py --e2e-256x512            # PASS: 15/15 코드 검증 완료, 실패 0건
```

### 2. 6-아키텍처 `nvcc` 컴파일 및 `ptxas` 스필 감사 (`CUDA 12.9 V12.9.86`)

**5개 FITQ 2.0 CUDA 확장 × 6개 아키텍처(총 30/30 빌드)** 모두 **오류 0건, 경고 0건**으로 컴파일되었습니다 (`-O3 -std=c++17` + PyTorch `COMMON_NVCC_FLAGS`, `sm_120`의 `v8`/`v16`에 `-DFITQ2_SM12X`, `sm_70`에 `-Wno-deprecated-gpu-targets` 적용):

| 확장 모듈 | `sm_70` (Volta) | `sm_75` (Turing) | `sm_80` (Ampere) | `sm_86` (Ampere) | `sm_89` (Ada) | `sm_120` (Blackwell) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`fitq2_enc`** (`fitq2_viterbi.cu`, 3개 함수) | OK · 104 reg · **0/0 B spill** · 0 warn | OK · 62 reg · **0/0 B spill** · 0 warn | OK · 48 reg · **0/0 B spill** · 0 warn | OK · 48 reg · **0/0 B spill** · 0 warn | OK · 48 reg · **0/0 B spill** · 0 warn | OK · 46 reg · 8/4 B spill · 0 warn |
| **`fitq2_fast_cuda`** (35개 함수) | OK · 48 reg · **0/0 B spill** · 0 warn | OK · 66 reg · **0/0 B spill** · 0 warn | OK · 48 reg · **0/0 B spill** · 0 warn | OK · 48 reg · **0/0 B spill** · 0 warn | OK · 48 reg · **0/0 B spill** · 0 warn | OK · 60 reg · **0/0 B spill** · 0 warn |
| **`fitq2_v4_fused`** (39개 함수) | OK · 80 reg · 48/104 B spill · 0 warn | OK · 64 reg · 24/56 B spill · 0 warn | OK · 64 reg · 32/56 B spill · 0 warn | OK · 64 reg · 24/56 B spill · 0 warn | OK · 64 reg · 24/56 B spill · 0 warn | OK · 64 reg · 32/52 B spill · 0 warn |
| **`fitq2_v8_fused`** (19개 함수) | OK · 128 reg · 280/504 B spill · 0 warn | OK · 128 reg · 244/460 B spill · 0 warn | OK · 128 reg · 68/112 B spill · 0 warn | OK · 128 reg · 68/112 B spill · 0 warn | OK · 128 reg · 68/112 B spill · 0 warn | OK · 127 reg · 20/36 B spill · 0 warn |
| **`fitq2_v16_fused`** (9개 함수) | OK · 119 reg · 64/104 B spill · 0 warn | OK · 80 reg · 32/72 B spill · 0 warn | OK · 80 reg · 32/72 B spill · 0 warn | OK · 80 reg · 32/72 B spill · 0 warn | OK · 80 reg · 32/72 B spill · 0 warn | OK · 80 reg · 52/64 B spill · 0 warn |

*(참고: 위 표는 6개 대상 아키텍처에 대한 정적 `nvcc`/`ptxas` 컴파일 및 레지스터/스필 감사 결과입니다. 실제 `sm_70` 및 `sm_75` 하드웨어에서의 종단간 FITQ 2.0 런타임 처리량 벤치마크는 아직 미측정 상태이며, 실측 확보 후 별도로 공개할 예정입니다.)*

---

## 레거시 FITQ 1.0

레거시 **FITQ 1.0** 체크포인트(`.fitq` v1 포맷, `q1`–`q5` 코드)가 필요한 경우 **`v1-maintenance`** 브랜치(또는 업스트림 [`Morrowmake/fitq` `v1`](https://github.com/Morrowmake/fitq/tree/v1))를 참조하세요. `v1-maintenance` 브랜치에는 FITQ 1.0 Volta `sm_70` 변환기와 백포트된 MoE 경로 해석 및 저장된 `hout` 프루닝 보호 수정 사항이 유지됩니다.

---

## 라이선스 및 출처 표기

- **FITQ 2.0 포맷 규격 (`FORMAT.md`) 및 적합성 벡터 (`vectors_v2/`):** [CC BY 4.0](LICENSE-CC-BY-4.0), `Copyright 2026 Morrowmake` (원본 무수정).
- **참조 양자화기 (`fitq/`), C99 검증기 (`check_spec_20.py`), `SKILL.md`, `reader2/`:** [Apache-2.0](LICENSE), `Copyright 2026 Morrowmake`; Volta (`sm_70`) 및 Turing (`sm_75`) 수정 사항 역시 [Apache-2.0](LICENSE).
- **내장 기본 코퍼스 (`fitq/text/*.jsonl.gz`):** 전체 출처 및 서드파티 데이터셋 고지는 [`fitq/text/NOTICE.md`](fitq/text/NOTICE.md)에 기록되어 있습니다.
- **업스트림 원본 문서:** [`UPSTREAM_README.md`](UPSTREAM_README.md), [`NOTICE`](NOTICE), [`CITATION.cff`](CITATION.cff).

> `Includes or derived from FITQ by Morrowmake (https://github.com/Morrowmake/fitq), Apache-2.0 / CC-BY-4.0.`
