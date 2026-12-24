# fitq-Volta

<p align="center">
  <a href="README.md">English</a> &nbsp;|&nbsp; <strong>한국어</strong> &nbsp;|&nbsp; <a href="README.zh-CN.md">简体中文</a> &nbsp;|&nbsp; <a href="README.ja.md">日本語</a>
</p>

<p align="center">
  <a href="#tesla-v100-sm_70-빠른-시작"><img src="https://img.shields.io/badge/Target-NVIDIA%20Volta%20sm__70-76B900.svg" alt="Target Volta sm_70" /></a>
  <a href="#tesla-v100-sm_70-실측-벤치마크"><img src="https://img.shields.io/badge/FP16%20HMMA-8.9x%20SYRK%20%7C%204.5x%20Forward-2563EB.svg" alt="FP16 HMMA Speedup" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache--2.0%20%2B%20CC--BY--4.0-yellow.svg" alt="License" /></a>
</p>

**[`Morrowmake/fitq`](https://github.com/Morrowmake/fitq)의 NVIDIA Volta (`sm_70` / Tesla V100 16 GB · 32 GB) 포크**입니다.

Tesla V100에서 **FP16 HMMA 텐서 코어 가속**(에뮬레이션 BF16 대비 Gram/SYRK 최대 **8.9×**, Forward/Capture **3.8×~4.5×**)과 **품질 저하 0**으로 **100% 비트 일치 FITQ 1.0** 체크포인트를 생성합니다.

**빠른 이동:** [빠른 시작](#tesla-v100-sm_70-빠른-시작) · [왜 `fitq-Volta`인가?](#왜-fitq-volta인가) · [V100 실측 벤치마크](#tesla-v100-sm_70-실측-벤치마크) · [업스트림 동기화 (`v1.0.5+`)](#업스트림-동기화-morrowmakefitq-v103--v105) · [검증](#규격-준수-및-검증) · [라이선스 · 출처](#라이선스-및-출처-고지)

> [!NOTE]
> **업스트림 출처 및 라이선스 고지**
>
> - 본 저장소는 [**Morrowmake/fitq**](https://github.com/Morrowmake/fitq)(`Copyright 2026 Morrowmake`)의 퍼블릭 포크입니다.
>
> - 원본 FITQ 1.0 설계, 코드북, 검증기 및 변환 코드는 [**Apache-2.0**](LICENSE) 하에 **Morrowmake**에 귀속됩니다([NOTICE](NOTICE), [CITATION.cff](CITATION.cff), [UPSTREAM_README.md](UPSTREAM_README.md)).
>
> - [`FORMAT.md`](FORMAT.md)와 [`vectors/`](vectors/)는 **수정 없이** [**CC-BY-4.0**](LICENSE-CC-BY-4.0)을 유지하며, Volta (`sm_70`) 수정 사항도 [**Apache-2.0**](LICENSE)으로 배포됩니다.

---

## Tesla V100 (`sm_70`) 빠른 시작

### 1. 요구 사양

- **CUDA Toolkit 12.4 – 12.9** (`nvcc` + `g++` + `ninja`) — 6개 `sm_70` `.so` 확장 빌드용 *(CUDA 13+에서 `sm_70` 제거)*.
- **PyTorch 2.3+** (`PyTorch 2.6.0+cu124`, Python 3.12, `transformers 4.57.3` 및 `5.x` 검증 완료).
- **양자화 서버에 컴파일러가 없다면?** 동일한 `(torch, cuda, python)` 환경에서 `torch_ext/`를 한 번 빌드해 `fitq/convert/torch_ext/`에 복사하면 `prebuilt_complete()`가 감지되어 **`nvcc` 없이 실행**됩니다.

### 2. 설치 및 `sm_70` 커널 사전 빌드

```bash
git clone https://github.com/wjsghk7664/fitq-Volta.git
cd fitq-Volta
pip install -e ".[cuda]"

# 6개 sm_70 CUDA 트렐리스 확장 사전 빌드 (빌드 호스트에서 CUDA_VISIBLE_DEVICES="" 가능)
TORCH_CUDA_ARCH_LIST="7.0" python3 -m fitq.convert.runtime.build --arch sm_70
```

### 3. 권장 V100 양자화 프리셋

> [!IMPORTANT]
> **단일 GPU 최고 품질을 위한 `--single-node` 필수 안내 (`v1.0.5+`)**
>
> 업스트림 `6d336d2`부터 기본값이 **범용 멀티노드 TP**(`rot_in <= 128`)로 변경되었습니다.

| 타깃 서빙 환경 | 플래그 | 회전 차원 (`rot_in`) | 권장 용도 |
| :--- | :--- | :--- | :--- |
| **단일 GPU** *(RTX 30/40/50, 1× V100, `AmpereXceed-Dense` / `VoltaXceed-Dense` / `BlackwellXceed-Dense`)* | **`--single-node`** | **제한 없음 (`512` / `4096`)** | **단일 카드 서빙 강력 권장** — 이상치 분산 극대화 및 더 낮은 KL/PPL |
| **멀티 GPU 텐서 병렬** *(`--tp 2 / 4 / 8`)* | *(기본값)* | TP 분할 축 `<= 128` | 결과 `.fitq`를 여러 GPU에 TP로 분할 서빙할 때 필요 |

```bash
# 1. Fast 프리셋 — 단일 GPU 최고 회전 품질 (--single-node + 퓨전 keep512)
FITQ_SYRK=torch python3 -m fitq quantize \
  --model Qwen/Qwen3-8B --bpw 4.0 --single-node \
  --quality fast --effort keep512 --calib-rows 64 --seq-len 1024 \
  --gpus 0,1,2 --work /dev/shm/fitq-work --out ./Qwen3-8B-FITQ-4.0bpw

# 2. Standard 프리셋 — 단일 GPU (양방향 H_out + 1x; --keep-work로 calib/hout 캐시 가능)
FITQ_SYRK=torch python3 -m fitq quantize \
  --model Qwen/Qwen3-8B --bpw 4.0 --single-node \
  --quality standard \
  --gpus 0,1,2 --work /dev/shm/fitq-work --out ./Qwen3-8B-FITQ-4.0bpw-std

# 3. Max 품질 프리셋 — 단일 GPU (<= 3.0 bpw 또는 MoE 최적: KL 민감도 + H_out + 2x)
FITQ_SYRK=torch python3 -m fitq quantize \
  --model Qwen/Qwen3-30B-A3B --vram 24GiB --context 32k --single-node \
  --quality max \
  --gpus 0,1,2 --work /dev/shm/fitq-work --out ./Qwen3-30B-A3B-FITQ-24G

# 4. 멀티 GPU TP 서빙용 (--tp 2/4/8): --single-node 생략 (128-wide 범용 TP 기본값)
FITQ_SYRK=torch python3 -m fitq quantize \
  --model Qwen/Qwen3-30B-A3B --bpw 4.0 \
  --quality max \
  --gpus 0,1,2 --work /dev/shm/fitq-work --out ./Qwen3-30B-A3B-FITQ-TP
```

### 4. `fitq-Volta` 전용 환경 변수

| 환경 변수 | 기본값 | 설명 |
| :--- | :--- | :--- |
| `FITQ_COMPUTE_DTYPE` | `auto` | Volta `sm_70`에서 `torch.float16`, `sm_80+`에서 `torch.bfloat16` 자동 선택(`fp16`/`fp32`/`bf16` 지정 가능). |
| `FITQ_SYRK` | *(자동)* | Triton/gcc 없는 V100에서 `FITQ_SYRK=torch` 지정 시 Gram 행렬을 `compat.mm_f32`(~103 TFLOPS)로 직결. |
| `FITQ_DENSE_LEGACY_SHARDS` | `0` | `1` 설정 시 멀티 GPU Dense LPT 빈패킹을 끄고 업스트림 샤딩으로 폴백. |

---

## 왜 `fitq-Volta`인가?

업스트림 `Morrowmake/fitq`는 NVIDIA Ampere+ (`sm_80+`)와 `torch.bfloat16`을 전제로 합니다.

1. **`sm_70` 차단**: 6개 CUDA 인코더가 Ampere 전용 `redux.sync` 명령(`__reduce_*_sync`)을 사용하고, 런타임 가드가 `major < 8`을 거부합니다.
2. **V100 `BF16` 9.2× 성능 저하**: Volta는 BF16 텐서 코어가 없어 `torch.bfloat16`이 **`10.75 TFLOPS`** 소프트웨어 에뮬레이션으로 떨어집니다.
   - 네이티브 FP16 HMMA **`99.20 TFLOPS`**, FP32 `14.32 TFLOPS`와 대비됩니다.
3. **PyTorch `< 2.7` / `transformers 4.x` 호환성 공백**: 기존 V100 서버(`PyTorch 2.6 + CUDA 12.4`, `transformers 4.x`)에는 주요 API가 누락되어 있습니다.
   - `shared_memory_per_block_optin`(96 KiB), `pci_domain_id`, `torch.mm(..., out_dtype=fp32)` 및 `transformers 5.x` 마스크 API.

`fitq-Volta`는 **`sm_80+` 동작을 100% 그대로 유지**하면서 위 3가지를 해결하고 **19개 공식 테스트 벡터와 0비트 차이로 일치**합니다.

---

## Tesla V100 (`sm_70`) 실측 벤치마크

### 1. 저수준 GEMM / Gram (`SYRK`) 처리량 (`V100-SXM2-16GB`, `32768 × 4096`)

| 연산 / 데이터 타입 | 지연 시간 | 처리량 | FP32 대비 최대 상대오차 | BF16 대비 가속 |
| :--- | ---: | ---: | ---: | ---: |
| `torch` `BF16` (`X.T @ X`, V100 에뮬레이션) | 94.97 ms | 11.58 TFLOPS | — | 1.0× |
| `torch` `FP32` (`X.T @ X`) | 76.67 ms | 14.34 TFLOPS | 0 | 1.24× |
| **`fitq-Volta` `compat.mm_f32` (`cublasGemmEx` FP16→FP32)** | **10.70 ms** | **102.77 TFLOPS** | **`2.98e-6`** | **8.87×** |

### 2. 엔드투엔드 변환 속도 및 품질 (`Qwen3-0.6B` @ 4.0 bpw, 1× V100, 정확 FP32 `fitq eval`)

| 구성 (`1× V100`, `/dev/shm`) | `sens` | `H_out` | `capture` | `packing` | 총 시간 | `KL_mean` ↓ | `Top-1` ↑ | `Top-5` ↑ | `HC_flip` ↓ | `PPL` (`6.906`) | `verify` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| 업스트림 `BF16` `standard` | — | 233s | 219s | 281s | **840s (14.0분)** | 0.04525 | 90.21% | 99.77% | 0.046% | 7.132 (+3.26%) | PASS |
| **`fitq-Volta` `FP16` `standard`** | — | **112s** | **58s** | 253s | **~510s (8.5분)** | 0.04649 | 90.09% | **99.77%** | **0.046%** | **7.134 (+3.29%)** | PASS |
| **`fitq-Volta` `FP16` `standard` (캐시)** | — | **0s** | 60s | 217s | **339s (5.6분)** | *(3.5 bpw)* | *(3.5 bpw)* | *(3.5 bpw)* | *(3.5 bpw)* | *(3.5 bpw)* | PASS |
| **`fitq-Volta` `FP16` `max` (`2x`)** | 334s | 216s | 115s | 243s | **1100s (18.3분)** | **0.04372** | **90.84%** | **99.82%** | 0.069% | **7.132 (+3.27%)** | PASS |
| **`fitq-Volta` `FP16` `fast keep512`** | — | 0s | **19s** | **119s** | **208s (3.5분)** | 0.05477 | 89.60% | 99.59% | 0.115% | 7.184 (+4.02%) | PASS |
| `fitq-Volta` `FP16` `fast 1x` (`K=1024`) | — | 0s | 60s | 190s | 320s (5.3분) | 0.05560 | 89.81% | 99.67% | 0.023% | 7.212 (+4.42%) | PASS |

- **동일한 품질**: `BF16` vs `FP16` `standard`는 `Top-5`(`99.77%`), `HC_flip`(`0.046%`), `PPL`(`Δ=+0.002`)이 사실상 동일합니다.
  - `H_out` **4.5×**, `capture` **3.8×** 가속(`8B–70B`에서는 **5×~8×**).
- **`--quality fast`에는 반드시 `--effort keep512` 사용**: `K >= 512`에서 퓨전 커널이 활성화되어 `keep256` 대비 **14% 더 빠르고 KL도 우수**(`0.05477` vs `0.05756`).
- **무오류 검증**: 절단 재실행 `0건`, 19/19 골든 벡터 일치, FP16 오버플로 `0건`(자동 FP32 승격 가드 포함).

### 3. Volta 무스필 커널 & `3× V100` Dense 멀티 GPU (`Qwen3-4B-Instruct-2507`)

#### A. 무스필 `pmsplit_sm12x` (`NT=512, MIN_BLKS=2`, 96 KiB SMEM, 0비트 오차)

| 코드 / 노력도 | 배치 `B` | 업스트림 `sm_70` | **`fitq-Volta` 무스필** | 가속폭 | 오차 |
| :--- | ---: | ---: | ---: | ---: | :---: |
| `t4 keep512` (`K=512`) | `320` | 4.55 M w/s | **6.38 M w/s** | **+40.2%** | `0` |
| `t4 keep512` (`K=512`) | `1216` | 4.96 M w/s | **6.22 M w/s** | **+25.4%** | `0` |
| `t4 1x` (`K=1024`) | `608` | 3.48 M w/s | **4.07 M w/s** | **+17.0%** | `0` |
| `t5 keep512` (`K=512`) | `1216` | 4.72 M w/s | **5.99 M w/s** | **+26.9%** | `0` |

#### B. `3× V100` Dense 모델 변환 (`fitq verify PASS`)

| 모드 / 범위 | `1× V100` | 최적화 전 `3×` | **`fitq-Volta` `3×` (LPT + 제로카피 리드)** | 정상상태 / 층 | `1×` 대비 품질차 |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **`fast keep512`** (`6L / 0.606B`) | 211.6s (`33.0s/L`) | 137.4s (`1.54×`) | **99.3s (`13.0s/L`, `2.54×`)** | **13.0s** (`8.8/8.4/8.0s`) | `max|Δ| = 6.7e-7` |
| **`standard 1x`** (`3L / 0.303B`) | 201.9s (`55–58s/L`) | — | **114.7s (`28–30s/L`, `~2.0×`)** | **28–30s** (`18.4/21.0/20.2s`) | `max|Δ| = 1.17e-9` |

### 4. `v1.0.5+` Tesla V100-SXM2-16GB 실기 검증 (`Qwen3-0.6B` @ 4.0 bpw)

업스트림 60개 커밋(`v1.0.5+` / `6d336d2`) 병합 직후 `6× Tesla V100-SXM2-16GB` (`CUDA 12.8`, `PyTorch 2.6.0+cu124`)에서 실측한 결과입니다:

- **측정 설정**: `--quality fast --effort keep512 --calib-rows 64 --seq-len 1024`, 정확 FP32 `fitq eval` A8 (24문서×1024토큰).

| 구성 (`Qwen3-0.6B` @ 4.0 bpw) | 변환 시간 | 네이티브 TP / `rot_in` | `KL_mean` ↓ | `KL_macro` ↓ | `최악 행 KL` ↓ | `Top-1` ↑ | `PPL` (`5.157`) | `verify` |
| :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: | :---: |
| `1× V100` (`--single-node`) | **182.6s** *(기존 v1.0.2 `208s` 대비 **−12.2%**)* | `TP=1` (`1024:169, 2048:28`) | — | — | — | — | — | PASS |
| **`3× V100` (`--single-node`)** | **116.1s** *(`1×` 대비 **1.57×**)* | `TP=1` (`1024:169, 2048:28`) | **0.05030** *(**−8.1%**)* | **0.04424** | **0.10950** *(**−15.2%**)* | **90.45%** | **5.362 (+3.97%)** | PASS |
| `3× V100` *(기본 TP)* | **110.9s** | `TP=1,2,4,8` (`128:56, 1024:141`) | 0.05474 | 0.04787 | 0.12920 | 90.04% | 5.368 (+4.10%) | PASS |
| `6× V100` (`--single-node`) | **110.3s** *(`1×` 대비 **1.66×**)* | `TP=1` (`1024:169, 2048:28`) | — | — | — | — | — | PASS |

- **FITQ 1.0 전체 7개 코드 (`t2`~`t6`)**:
  - `generic` 레퍼런스 및 신설 퓨전 `encode_ldlq_fused`(`encode_tiles_ldlq` + 1-sync `status_acc`) 모두 **0-bit exact (`0.0e+00` 오차)** 확인.
  - 단위 분산 기준 처리량: 기본 `keep`에서 `1.51~4.72 M w/s`.
- **배치 FP64 Cholesky 역행렬 (`64 × 256×256`)**:
  - `35.67 ms → 16.37 ms` (**2.18× 가속**, `rtol ≤ 1e-12` PASS).
  - `nvcc` 미설치 V100 호스트에서 `prebuilt_complete((7, 0))` 무컴파일 로드 실증 완료.

---

## 업스트림 동기화 (`Morrowmake/fitq` `v1.0.3` – `v1.0.5+`)

Volta `sm_70` 최적화를 100% 유지하면서 `Morrowmake/fitq` **최신 60개 커밋**(`v1.0.2` → `v1.0.5+` / `6d336d2`)을 모두 병합했습니다.

- **16 GiB VRAM 및 메모리 안정화**:
  - 16 GiB 변환 가드, FP64 PSD 3× VRAM 스파이크 제거(`7ebb1fd`), 라이브 VRAM Cholesky + `--max-host-ram`.
  - 배치 FP64 Cholesky 역행렬(`cc33ee1`), `/dev/shm` 유령 PID 정리(`c2a26e1`), `--expert-source mmap`.
- **고속 퓨전 커널 & 멀티 백엔드**:
  - 7개 코드 전량 퓨전 `16×16` LDLQ(`sm_70` 해금), SyAv + SM120/121 `t2`/`t3`.
  - 원격 CUDA/MPS 인코딩(`remote_pmsplit.py` `sm_70` 워커 지원), Apple Metal MPS, AMD ROCm/HIP Wave32.
- **캘리브레이션 · 모델 · 도구**:
  - `--pack-mode single-doc` 기본값, `conv1d` 경계 마스킹, `fitq self-calib`, `Tencent Hy4-Flash`.
  - 비대칭 `--vram` & PP 플래너, `--table`, `--role-widths`, `--sim-tp`, `--dump-flips`, 중복 검사.
  - 범용 TP 기본값과 단일 GPU용 `--single-node` 옵션.

<details>
<summary><b>업스트림 (<code>6d336d2</code>) 대비 파일별 변경 요약</b></summary>

| 파일 | 변경 내용 | `sm_80+` / ROCm / MPS 영향 |
| :--- | :--- | :--- |
| `fitq/convert/enc/{pm_viterbi,pmfast32,syav_fused,pmsplit,pmsplit_q2_fused,pmsplit_sm12x}.cu` | `__CUDA_ARCH__ < 800`용 `__shfl_xor_sync` 기반 `__reduce_*_sync` 폴리필 | **없음** (`sm_80+` 및 HIP 제외) |
| `fitq/convert/runtime/build.py`, `fitq/convert/enc/{pmvit,remote_pmsplit}.py`, `fitq/quantize.py` | `(7, 0): "sm70"` 로컬/원격 퓨전 커널 해금 및 `prebuilt_complete()` 추가 | 하위 호환 |
| `fitq/convert/runtime/compat.py` | Volta `98304` opt-in SMEM, `default_compute_dtype()`, `cublasGemmEx` FP16→FP32, `call_causal_mask_fn()` | `sm_80+` 무변경 (`bf16`) |
| `fitq/convert/families/*.py`, `fitq/convert/runtime/clock.py` | 이식성 연산 dtype, 마스크 헬퍼 및 PyTorch `< 2.7` `pci_domain_id` 가드 | `sm_80+` 무변경 |
| `fitq/convert/{hout,ends,a8,driver}.py` | Volta `(7, 0)` 네이티브 FP16 텐서 코어 경로(`<= 60000` 자동 FP32 승격 가드) | `sm_80+` 무변경 |
| `fitq/convert/enc/pmsplit_sm12x.cu` | `cc_major == 7` 무스필 `NT=512, MIN_BLKS=2` 디스패치(+17~40%, 0비트 오차) + `encode_tiles_ldlq` | **없음** (`cc_major == 7` 전용) |
| `fitq/convert/{layer,driver_workers,driver,runner}.py`, `capshard.py` | 멀티 GPU Dense LPT 빈패킹, 제로카피 Lead Bin 0 예약, 인플레이스 `finalize_accum`, 20 ms 폴링, 16 GB GC 가드 | 멀티 GPU 균형 개선(1-GPU 및 `>= 48 GB` 무변경) |

</details>

---

## 규격 준수 및 검증

```bash
# 19개 공식 FITQ 1.0 규격 벡터 검증 (CPU 전용)
python3 reader2/fitq_golden.py --vectors FORMAT.md --check vectors/EXPECTED.json

# 변환된 체크포인트 무결성 검증
python3 -m fitq verify ./your-model-FITQ
```

---

## 라이선스 및 출처 고지

- **소프트웨어 · 변환기 · CUDA 인코더 (`fitq/`, `reader2/`, `check_spec.py`, Volta 수정분):** [Apache License 2.0](LICENSE)
  - 원작 `Copyright 2026 Morrowmake`; Volta 포크 `Copyright 2026 wjsghk7664`.
- **FITQ 1.0 포맷 명세 (`FORMAT.md`) 및 테스트 벡터 (`vectors/`):** [CC-BY-4.0](LICENSE-CC-BY-4.0) — `Copyright 2026 Morrowmake`.
- **내장 캘리브레이션/평가 텍스트 (`fitq/text/*.jsonl.gz`):** 서드파티 오픈 데이터셋 — [`fitq/text/NOTICE.md`](fitq/text/NOTICE.md) 참고.
- **출처 및 업스트림 기여자:** [`NOTICE`](NOTICE), [`CHANGELOG.md`](CHANGELOG.md), [`CITATION.cff`](CITATION.cff), [`UPSTREAM_README.md`](UPSTREAM_README.md) (Apache-2.0 §4(d)).
