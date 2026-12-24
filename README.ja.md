# fitq-Volta

<p align="center">
  <a href="README.md">English</a> &nbsp;|&nbsp; <a href="README.ko.md">한국어</a> &nbsp;|&nbsp; <a href="README.zh-CN.md">简体中文</a> &nbsp;|&nbsp; <strong>日本語</strong>
</p>

<p align="center">
  <a href="#tesla-v100-sm_70-クイックスタート"><img src="https://img.shields.io/badge/Target-NVIDIA%20Volta%20sm__70-76B900.svg" alt="Target Volta sm_70" /></a>
  <a href="#tesla-v100-sm_70-実測ベンチマーク"><img src="https://img.shields.io/badge/FP16%20HMMA-8.9x%20SYRK%20%7C%204.5x%20Forward-2563EB.svg" alt="FP16 HMMA Speedup" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache--2.0%20%2B%20CC--BY--4.0-yellow.svg" alt="License" /></a>
</p>

[`Morrowmake/fitq`](https://github.com/Morrowmake/fitq) の **NVIDIA Volta（`sm_70` / Tesla V100 16 GB・32 GB）向けフォーク**です。Tesla V100 上で **100% ビット完全一致の FITQ 1.0** チェックポイントを生成します。

ソフトウェアエミュレーションの BF16 に代えて **FP16 HMMA Tensor Core アクセラレーション**を活用し、**品質劣化ゼロ**のまま **Gram/SYRK を最大 8.9× 高速化**、**forward/capture を 3.8×–4.5× 高速化**します。

**目次:** [クイックスタート](#tesla-v100-sm_70-クイックスタート) · [なぜ `fitq-Volta` が必要なのか](#なぜ-fitq-volta-が必要なのか) · [V100 ベンチマーク](#tesla-v100-sm_70-実測ベンチマーク) · [アップストリーム同期 (`v1.0.5+`)](#アップストリーム同期-morrowmakefitq-v103--v105) · [検証](#検証と仕様準拠) · [ライセンス](#ライセンスと帰属表示)

> [!NOTE]
> **アップストリーム帰属表示およびライセンスに関する注記**
>
> - 本リポジトリは [**Morrowmake/fitq**](https://github.com/Morrowmake/fitq)（`Copyright 2026 Morrowmake`）の公開フォークです。
>
> - オリジナルのフォーマット設計、コードブック、検証ツール、コンバータ実装は **Morrowmake** により [**Apache-2.0**](LICENSE) ライセンスで提供されています（[NOTICE](NOTICE)、[CITATION.cff](CITATION.cff)、[UPSTREAM_README.md](UPSTREAM_README.md)）。
>
> - [`FORMAT.md`](FORMAT.md) および [`vectors/`](vectors/) は [**CC-BY-4.0**](LICENSE-CC-BY-4.0) のもと**無改変**のまま保持しており、Volta（`sm_70`）向けの変更箇所は [**Apache-2.0**](LICENSE) で提供します。

---

## Tesla V100 (`sm_70`) クイックスタート

### 1. 動作要件

- **CUDA Toolkit 12.4 – 12.9**（`nvcc` + `g++` + `ninja`）：6 本の `sm_70` 用 `.so` 拡張をビルドするために必要です *(CUDA 13 以降では `sm_70` サポートが廃止されています)*。
- **PyTorch 2.3 以上**（`PyTorch 2.6.0+cu124`、Python 3.12、`transformers 4.57.3` および `5.x` で動作確認済み）。
- **変換ホストにコンパイラがない場合**：同一の `(torch, cuda, python)` 環境を持つビルドホストで `torch_ext/` をビルドし、`fitq/convert/torch_ext/` へコピーしてください。`prebuilt_complete()` により **`nvcc` なし**で実行できます。

### 2. インストールと `sm_70` カーネルの事前ビルド

```bash
git clone https://github.com/wjsghk7664/fitq-Volta.git
cd fitq-Volta
pip install -e ".[cuda]"

# 全 6 本の sm_70 CUDA トレリス拡張を事前ビルド（ビルドホスト上で CUDA_VISIBLE_DEVICES="" でも実行可能）
TORCH_CUDA_ARCH_LIST="7.0" python3 -m fitq.convert.runtime.build --arch sm_70
```

### 3. V100 向け推奨変換プリセット

> [!IMPORTANT]
> **シングル GPU で最高品質を得るには `--single-node` の指定が必要です（`v1.0.5+`）**
>
> アップストリーム `6d336d2` より、デフォルト設定が **汎用マルチノード TP**（行分割プロジェクションで `rot_in <= 128`）に変更されました。

| 対象サービング構成 | フラグ | 回転幅 (`rot_in`) | 使い分けの目安 |
| :--- | :--- | :--- | :--- |
| **シングル GPU** *(RTX 30/40/50、1× V100、`AmpereXceed-Dense` / `VoltaXceed-Dense` / `BlackwellXceed-Dense`)* | **`--single-node`** | **上限なし（`512` / `4096`）** | **単体 GPU サービングで推奨**（外れ値分散が強化され、より低い KL / PPL を達成） |
| **マルチ GPU テンソル並列** *(`--tp 2 / 4 / 8`)* | *(デフォルト)* | TP 分割面で `<= 128` | 出力 `.fitq` を TP で複数 GPU にシャードして推論する場合に必須 |

```bash
# 1. Fast プリセット: シングル GPU 最高回転品質（--single-node + fused keep512）
FITQ_SYRK=torch python3 -m fitq quantize \
  --model Qwen/Qwen3-8B --bpw 4.0 --single-node \
  --quality fast --effort keep512 --calib-rows 64 --seq-len 1024 \
  --gpus 0,1,2 --work /dev/shm/fitq-work --out ./Qwen3-8B-FITQ-4.0bpw

# 2. Standard プリセット: シングル GPU（両側 H_out + 1x。--keep-work 追加で calib/ と hout/ をキャッシュ可能）
FITQ_SYRK=torch python3 -m fitq quantize \
  --model Qwen/Qwen3-8B --bpw 4.0 --single-node \
  --quality standard \
  --gpus 0,1,2 --work /dev/shm/fitq-work --out ./Qwen3-8B-FITQ-4.0bpw-std

# 3. Max 品質プリセット: シングル GPU（<= 3.0 bpw や MoE に最適: KL 感度解析 + H_out + 2x）
FITQ_SYRK=torch python3 -m fitq quantize \
  --model Qwen/Qwen3-30B-A3B --vram 24GiB --context 32k --single-node \
  --quality max \
  --gpus 0,1,2 --work /dev/shm/fitq-work --out ./Qwen3-30B-A3B-FITQ-24G

# 4. マルチ GPU テンソル並列サービング（--tp 2/4/8）: --single-node を省略（128 幅 TP デフォルト）
FITQ_SYRK=torch python3 -m fitq quantize \
  --model Qwen/Qwen3-30B-A3B --bpw 4.0 \
  --quality max \
  --gpus 0,1,2 --work /dev/shm/fitq-work --out ./Qwen3-30B-A3B-FITQ-TP
```

### 4. `fitq-Volta` で追加された環境変数

| 環境変数 | デフォルト | 説明 |
| :--- | :--- | :--- |
| `FITQ_COMPUTE_DTYPE` | `auto` | Volta `sm_70` では `torch.float16`、`sm_80+` では `torch.bfloat16` を自動選択（明示指定: `fp16`/`fp32`/`bf16`）。 |
| `FITQ_SYRK` | *(自動)* | Triton/gcc がない V100 環境で `FITQ_SYRK=torch` を指定すると、Gram 行列計算を `compat.mm_f32`（~103 TFLOPS）へルーティングします。 |
| `FITQ_DENSE_LEGACY_SHARDS` | `0` | `1` を指定するとマルチ GPU 向け Dense LPT ビンパッキングを無効化し、アップストリームのシャーディング方式にフォールバックします。 |

---

## なぜ `fitq-Volta` が必要なのか

アップストリームの `Morrowmake/fitq` は NVIDIA Ampere 以降（`sm_80+`）を前提としており、デフォルトで `torch.bfloat16` を使用します。そのため Tesla V100 では次の 3 つの障壁があります。

1. **`sm_70` でのビルド・実行不可**：6 本の CUDA エンコーダが Ampere の `redux.sync` 組み込み命令（`__reduce_*_sync`）を使用しており、さらにガード条件により `major < 8` が弾かれます。
2. **V100 における 9.2× の `BF16` ペナルティ**：Volta には BF16 Tensor Core が搭載されていないため、`torch.bfloat16` は **`10.75 TFLOPS`** のソフトウェアエミュレーションへフォールバックします。
   - ネイティブ FP16 HMMA の **`99.20 TFLOPS`**、さらには FP32 の `14.32 TFLOPS` よりも低速になります。
3. **PyTorch `< 2.7` / `transformers 4.x` との API ギャップ**：既存の V100 サーバ環境（`PyTorch 2.6 + CUDA 12.4`、`transformers 4.x`）では以下の主要 API が利用できません。
   - `shared_memory_per_block_optin`（96 KiB）、`pci_domain_id`、`torch.mm(..., out_dtype=fp32)`、および `transformers 5.x` のマスク API が未実装です。

`fitq-Volta` は **`sm_80+` 向けコード生成を 100% 無改変のまま維持**しつつ、上記 3 点すべてを解決し、全 **19 本のゴールデン仕様ベクタ**（`0 differences`）と完全一致します。

---

## Tesla V100 (`sm_70`) 実測ベンチマーク

### 1. V100-SXM2-16GB における低レベル GEMM / Gram (`SYRK`)（`32768 × 4096`）

| 演算 / データ型 | レイテンシ | スループット | FP32 比 相対最大誤差 | BF16 比 高速化率 |
| :--- | ---: | ---: | ---: | ---: |
| `torch` `BF16`（`X.T @ X`、V100 上でエミュレーション） | 94.97 ms | 11.58 TFLOPS | — | 1.0× |
| `torch` `FP32`（`X.T @ X`） | 76.67 ms | 14.34 TFLOPS | 0 | 1.24× |
| **`fitq-Volta` `compat.mm_f32`（`cublasGemmEx` FP16→FP32）** | **10.70 ms** | **102.77 TFLOPS** | **`2.98e-6`** | **8.87×** |

### 2. エンドツーエンドの速度と品質（`Qwen3-0.6B` @ 4.0 bpw、1× V100、厳密 FP32 `fitq eval`）

| 設定（`1× V100`、`/dev/shm`） | `sens` | `H_out` | `capture` | `packing` | 合計 | `KL_mean` ↓ | `Top-1` ↑ | `Top-5` ↑ | `HC_flip` ↓ | `PPL` (`6.906`) | `verify` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| アップストリーム `BF16` `standard` | — | 233s | 219s | 281s | **840s (14.0m)** | 0.04525 | 90.21% | 99.77% | 0.046% | 7.132 (+3.26%) | PASS |
| **`fitq-Volta` `FP16` `standard`** | — | **112s** | **58s** | 253s | **~510s (8.5m)** | 0.04649 | 90.09% | **99.77%** | **0.046%** | **7.134 (+3.29%)** | PASS |
| **`fitq-Volta` `FP16` `standard`（キャッシュ利用）** | — | **0s** | 60s | 217s | **339s (5.6m)** | *(3.5 bpw)* | *(3.5 bpw)* | *(3.5 bpw)* | *(3.5 bpw)* | *(3.5 bpw)* | PASS |
| **`fitq-Volta` `FP16` `max` (`2x`)** | 334s | 216s | 115s | 243s | **1100s (18.3m)** | **0.04372** | **90.84%** | **99.82%** | 0.069% | **7.132 (+3.27%)** | PASS |
| **`fitq-Volta` `FP16` `fast keep512`** | — | 0s | **19s** | **119s** | **208s (3.5m)** | 0.05477 | 89.60% | 99.59% | 0.115% | 7.184 (+4.02%) | PASS |
| `fitq-Volta` `FP16` `fast 1x` (`K=1024`) | — | 0s | 60s | 190s | 320s (5.3m) | 0.05560 | 89.81% | 99.67% | 0.023% | 7.212 (+4.42%) | PASS |

- **同等の品質**：`BF16` と `FP16` の `standard` は `Top-5`（`99.77%`）、`HC_flip`（`0.046%`）、`PPL`（`Δ = +0.002`）が一致しています。
  - `H_out` は **4.5× 高速**、`capture` は **3.8× 高速**で動作します（`8B–70B` 規模では **5×–8×** までスケール）。
- **`--quality fast` では `keep256` ではなく `--effort keep512` を使用**：`K >= 512` で fused カーネルが有効化され、**14% 高速かつ KL も改善**（`0.05477` vs `0.05756`）します。
- **エラーゼロ**：切り詰め再実行 `0` 件（`0.0000%`）、ゴールデンベクタ `19/19` 一致、FP16 オーバーフロー `0` 件（自動 FP32 昇格ガード付き）。

### 3. Volta スピルフリーカーネルと `3× V100` Dense マルチ GPU（`Qwen3-4B-Instruct-2507`）

#### A. スピルフリー `pmsplit_sm12x`（96 KiB SMEM 上で `NT=512, MIN_BLKS=2`、0 ビット完全一致）

| コード / Effort | バッチ `B` | アップストリーム `sm_70` | **`fitq-Volta` スピルフリー** | 高速化率 | 差分 |
| :--- | ---: | ---: | ---: | ---: | :---: |
| `t4 keep512` (`K=512`) | `320` | 4.55 M w/s | **6.38 M w/s** | **+40.2%** | `0` |
| `t4 keep512` (`K=512`) | `1216` | 4.96 M w/s | **6.22 M w/s** | **+25.4%** | `0` |
| `t4 1x` (`K=1024`) | `608` | 3.48 M w/s | **4.07 M w/s** | **+17.0%** | `0` |
| `t5 keep512` (`K=512`) | `1216` | 4.72 M w/s | **5.99 M w/s** | **+26.9%** | `0` |

#### B. `3× V100` Dense 変換（`fitq verify PASS`）

| モード / 対象範囲 | `1× V100` | 最適化前 `3×` | **`fitq-Volta` `3×`（LPT + ゼロコピー Lead）** | 定常 / レイヤー | `1×` 比の品質差分 |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **`fast keep512`** (`6L / 0.606B`) | 211.6s (`33.0s/L`) | 137.4s (`1.54×`) | **99.3s（`13.0s/L`、定常 `2.54×`）** | **13.0s** (`8.8/8.4/8.0s`) | `max|Δ| = 6.7e-7` |
| **`standard 1x`** (`3L / 0.303B`) | 201.9s (`55–58s/L`) | — | **114.7s（`28–30s/L`、`~2.0×`）** | **28–30s** (`18.4/21.0/20.2s`) | `max|Δ| = 1.17e-9` |

### 4. Tesla V100-SXM2-16GB での `v1.0.5+` 実機検証（`Qwen3-0.6B` @ 4.0 bpw）

アップストリームの全 60 コミット（`v1.0.5+` / `6d336d2`）をマージ後、`6× Tesla V100-SXM2-16GB`（`CUDA 12.8`、`PyTorch 2.6.0+cu124`）で実測した検証結果です。

- **測定条件**：`--quality fast --effort keep512 --calib-rows 64 --seq-len 1024`、ホールドアウト 24 ドキュメント × 1024 tok に対する厳密 FP32 `fitq eval` A8 評価。

| 構成（`Qwen3-0.6B` @ 4.0 bpw） | 変換時間 | ネイティブ TP / `rot_in` | `KL_mean` ↓ | `KL_macro` ↓ | `Worst-Row KL` ↓ | `Top-1` ↑ | `PPL` (`5.157`) | `verify` |
| :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: | :---: |
| `1× V100` (`--single-node`) | **182.6s** *(v1.0.2 の `208s` 比 **−12.2%**)* | `TP=1` (`1024:169, 2048:28`) | — | — | — | — | — | PASS |
| **`3× V100` (`--single-node`)** | **116.1s** *(`1×` 比 **1.57×**)* | `TP=1` (`1024:169, 2048:28`) | **0.05030** *(**−8.1%**)* | **0.04424** | **0.10950** *(**−15.2%**)* | **90.45%** | **5.362 (+3.97%)** | PASS |
| `3× V100` *(デフォルト TP)* | **110.9s** | `TP=1,2,4,8` (`128:56, 1024:141`) | 0.05474 | 0.04787 | 0.12920 | 90.04% | 5.368 (+4.10%) | PASS |
| `6× V100` (`--single-node`) | **110.3s** *(`1×` 比 **1.66×**)* | `TP=1` (`1024:169, 2048:28`) | — | — | — | — | — | PASS |

- **全 7 種の FITQ 1.0 コード（`t2`–`t6`）**：
  - `generic` リファレンス実装と **0 ビット完全一致**、さらに fused `encode_ldlq_fused`（`encode_tiles_ldlq` + 1-sync `status_acc`）でも **0 ビット完全一致**（差分 `0.0e+00`）を確認。
  - 単位分散入力でのスループット：デフォルト `keep` で `1.51–4.72 M w/s`。
- **バッチ化 FP64 コレスキー逆行列（`64 × 256×256`）**：
  - `35.67 ms → 16.37 ms`（**2.18× 高速化**、`rtol ≤ 1e-12` PASS）。
  - コンパイラ未導入の V100 ホスト上で、`nvcc` 不要の `prebuilt_complete((7, 0))` 動作を検証済み。

---

## アップストリーム同期 (`Morrowmake/fitq` `v1.0.3` – `v1.0.5+`)

Volta `sm_70` 高速化機能を 100% 維持したまま、**アップストリームの全 60 コミット**（`v1.0.2` → `v1.0.5+` / `6d336d2`）をマージしています。

- **16 GiB VRAM 対応およびメモリ堅牢化**：
  - 16 GiB 環境向け変換ガード、FP64 PSD の 3× VRAM スパイク修正（`7ebb1fd`）、実測空き VRAM ベースのコレスキー分解および `--max-host-ram`。
  - バッチ化 FP64 コレスキー逆行列（`cc33ee1`）、`/dev/shm` の残留 PID クリーンアップ（`c2a26e1`）、`--expert-source mmap`。
- **Fused カーネルおよびマルチバックエンド**：
  - 全 7 コード共通の fused `16×16` LDLQ scale/dequant/diff（`sm_70` で有効化済み）に加え、SyAv および SM120/121 向け fused `t2`/`t3`。
  - リモート CUDA/MPS エンコーディング（`sm_70` ワーカー対応の `remote_pmsplit.py`）、Apple Metal MPS、AMD ROCm/HIP Wave32。
- **キャリブレーション・対応モデル・ツール群**：
  - `--pack-mode single-doc` のデフォルト化、`conv1d` 境界マスキング、`fitq self-calib`、および `Tencent Hy4-Flash`（`hy_v4_flash`）。
  - 非対称 `--vram`・PP プランナー、`--table`、`--role-widths`、`--sim-tp`、`--dump-flips`、およびオーバーラップ検証。
  - 汎用 TP デフォルト化と、シングル GPU の上限なし回転を有効にする `--single-node` の併用。

<details>
<summary><b>アップストリーム（<code>6d336d2</code>）に対するファイル別変更一覧</b></summary>

| 対象ファイル | 変更内容 | `sm_80+` / ROCm / MPS への影響 |
| :--- | :--- | :--- |
| `fitq/convert/enc/{pm_viterbi,pmfast32,syav_fused,pmsplit,pmsplit_q2_fused,pmsplit_sm12x}.cu` | `__reduce_{add,min,max,or}_sync` に対する `__shfl_xor_sync` ポリフィルを追加（`__CUDA_ARCH__ < 800`） | **なし**（`sm_80+` および HIP ではコンパイル除外） |
| `fitq/convert/runtime/build.py`, `fitq/convert/enc/{pmvit,remote_pmsplit}.py`, `fitq/quantize.py` | `(7, 0): "sm70"` のローカル／リモート fused ディスパッチおよび `prebuilt_complete()` 事前チェックを有効化 | 後方互換あり |
| `fitq/convert/runtime/compat.py` | Volta の `98304` opt-in SMEM 登録、`default_compute_dtype()`、`cublasGemmEx` FP16→FP32 フォールバック、`call_causal_mask_fn()` を実装 | `sm_80+`（`bf16`）では変更なし |
| `fitq/convert/families/*.py`, `fitq/convert/runtime/clock.py` | ポータブルな演算 dtype、マスクヘルパー、および PyTorch `< 2.7` 向け `pci_domain_id` ガードを追加 | `sm_80+` では変更なし |
| `fitq/convert/{hout,ends,a8,driver}.py` | Volta `(7, 0)` 向けネイティブ FP16 Tensor Core パスと `<= 60000` 自動 FP32 オーバーフローガードを追加 | `sm_80+` では変更なし |
| `fitq/convert/enc/pmsplit_sm12x.cu` | スピルフリー `cc_major == 7` `NT=512, MIN_BLKS=2` ディスパッチ（+17%〜+40%、0 ビット完全一致）および `encode_tiles_ldlq` を追加 | **なし**（`cc_major == 7` ガード） |
| `fitq/convert/{layer,driver_workers,driver,runner}.py`, `capshard.py` | マルチ GPU Dense LPT ビンパッキング、ゼロコピー Lead Bin 0、インプレース CPU `finalize_accum`、20 ms ポーリング、16 GB GC スラッシングガードを追加 | マルチ GPU Dense の負荷分散を改善（1 GPU および `>= 48 GB` 環境では変更なし） |

</details>

---

## 検証と仕様準拠

```bash
# FITQ 1.0 仕様準拠の全 19 規定ベクタを検証（CPU のみで実行可能）
python3 reader2/fitq_golden.py --vectors FORMAT.md --check vectors/EXPECTED.json

# 変換済みチェックポイントを検証
python3 -m fitq verify ./your-model-FITQ
```

---

## ライセンスと帰属表示

- **ソフトウェア・コンバータ・CUDA エンコーダ（`fitq/`、`reader2/`、`check_spec.py`、Volta `sm_70` 向け変更箇所）：** [Apache License 2.0](LICENSE)
  - オリジナル：`Copyright 2026 Morrowmake` / Volta フォーク：`Copyright 2026 wjsghk7664`。
- **FITQ 1.0 仕様書（`FORMAT.md`）およびテストベクタ（`vectors/`）：** [CC-BY-4.0](LICENSE-CC-BY-4.0)（`Copyright 2026 Morrowmake`）。
- **同梱のキャリブレーション／評価用テキスト（`fitq/text/*.jsonl.gz`）：** サードパーティのオープンデータセットです。詳細は [`fitq/text/NOTICE.md`](fitq/text/NOTICE.md) を参照してください。
- **帰属表示およびアップストリーム貢献者：** Apache-2.0 §4(d) に基づき、[`NOTICE`](NOTICE)、[`CHANGELOG.md`](CHANGELOG.md)、[`CITATION.cff`](CITATION.cff)、および [`UPSTREAM_README.md`](UPSTREAM_README.md) を参照してください。
