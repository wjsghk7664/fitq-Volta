# fitq-Volta（Volta `sm_70`・Turing `sm_75` 向け FITQ 2.0）

<p align="center">
  <a href="README.md">English</a> &nbsp;|&nbsp; <a href="README.ko.md">한국어</a> &nbsp;|&nbsp; <a href="README.zh-CN.md">简体中文</a> &nbsp;|&nbsp; <strong>日本語</strong>
</p>

<p align="center">
  <a href="#volta-sm_70--turing-sm_75-向けの追加サポート"><img src="https://img.shields.io/badge/Target-Volta%20sm__70%20%7C%20Turing%20sm__75%20%7C%20sm__80%2B-76B900.svg" alt="対応アーキテクチャ" /></a>
  <a href="FORMAT.md"><img src="https://img.shields.io/badge/FITQ%202.0%20Spec-CC%20BY%204.0-2563EB.svg" alt="FITQ 2.0 仕様" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/Code%20License-Apache--2.0-yellow.svg" alt="Apache-2.0 ライセンス" /></a>
</p>

**[`Morrowmake/fitq`](https://github.com/Morrowmake/fitq) v2.0 の NVIDIA Volta（`sm_70`: Tesla V100 16 GB / 32 GB）および Turing（`sm_75`: RTX 20xx、T4、Quadro RTX 6000 / 8000）移植版**です。**100% の FITQ 2.0 フォーマット準拠**、全 **21 モデルファミリープラグイン（内蔵プロファイル 30 種）**、`+0 B` ヒーリング（`fitq heal`）、`--personalize`、さらにアップストリームの NVIDIA `sm_80`–`sm_121`、AMD ROCm/HIP（`RDNA3`/`RDNA4` Wave32）、Apple Silicon（`Metal` MPS）サポートをすべて維持しています。

**目次:** [クイックスタート](#クイックスタート) · [Volta・Turing 移植の詳細](#volta-sm_70--turing-sm_75-向けの追加サポート) · [対応モデルアーキテクチャ](#対応モデルアーキテクチャ) · [検証および 6 アーキテクチャ監査](#検証および-6-アーキテクチャコンパイル監査) · [レガシー FITQ 1.0](#レガシー-fitq-10) · [ライセンスと帰属表記](#ライセンスと帰属表記)

> [!NOTE]
> **アップストリーム帰属およびライセンス通知**
>
> - [**Morrowmake/fitq**](https://github.com/Morrowmake/fitq)（`Copyright 2026 Morrowmake`）の公開フォークです。
> - オリジナルの FITQ 2.0 フォーマット設計、コードブック、C99/Python リファレンス検証器、量子化器、およびモデルファミリープラグインは **Morrowmake** およびアップストリーム貢献者（T.J. Purtell / `@tpurtell` ならびに [`NOTICE`](NOTICE)、[`CITATION.cff`](CITATION.cff)、[`UPSTREAM_README.md`](UPSTREAM_README.md) 記載の全貢献者）によるものです。
> - [`FORMAT.md`](FORMAT.md) と [`vectors_v2/`](vectors_v2/) は [**CC BY 4.0**](LICENSE-CC-BY-4.0) のもとで**無改変のまま維持**され、すべての Volta（`sm_70`）・Turing（`sm_75`）向けコード変更は [**Apache-2.0**](LICENSE) で提供されます。

---

## FITQ 2.0 概要

本リポジトリは、アップストリームの 2 つの主要コンポーネントをフォーマット仕様の変更なく維持しています:

1. **FITQ 2.0 重みフォーマット（[`FORMAT.md`](FORMAT.md)、[`check_spec_20.py`](check_spec_20.py)、[`reader2/`](reader2/)、[`vectors_v2/`](vectors_v2/)）:** 推論エンジン非依存のオープン `version = 2` 仕様（`CC BY 4.0`）。統合 15 コード混合精度ラダー（`0.50–6.00 bpw` + `8-bit`: `fq0p5`..`fq6`、`plain8`、`int8row`、`packedrow`、`exact`、`signs`）、ネイティブ `INT8` 行列演算器向けルックアップテーブル不要 32 ビット整数デコード（`uint8` 直接出力）、ブロック 128 動的 `INT8` アクティベーション（`A8`）、無条件 FP32 行スケール（`s_row`）、標準 Hugging Face シャード `safetensors` + 正規 `fitq_manifest.json`（`input_major` タイル配置、`256` バイトテンソルアライメント、`16 KiB` シャードパディング）を規定します。
2. **`fitq` リファレンス量子化器（[`fitq/`](fitq/)、[`SKILL.md`](SKILL.md)、[`docs/CONVERTING.md`](docs/CONVERTING.md)）:** 1-Backward-Pass Fisher 感度推定 + 融合両側 `H_out`、`--fast-conversion`、`--personalize`（`fitq collect`）、`+0 B` forward-KL 行スケールヒーリング（`fitq heal` / `--heal`）、投機的ドラフター変換（`fitq drafter`）、暗号学的クラッシュ再開、`fitq verify`、`fitq eval`、`fitq eval-compare` を備えたオープンソース（`Apache-2.0`）エンドツーエンドパイプラインです。

---

## Volta (`sm_70`)・Turing (`sm_75`) 向けの追加サポート

アップストリームの `Morrowmake/fitq` v2.0 は CUDA 実行を Ampere 以降（`sm_80+`）に限定しています。本移植では `sm_80+`・ROCm/HIP・Metal MPS の既存パスに一切触れず、`sm_70` と `sm_75` を完全サポートします:

| 項目 | Volta (`sm_70`, V100) | Turing (`sm_75`, RTX 20xx / T4 / RTX 6000) | Ampere+ (`sm_80`–`sm_121`) |
| :--- | :--- | :--- | :--- |
| **ワープリダクション (`fitq2_common.cuh`)** | `__shfl_xor_sync` / `__shfl_sync` ポリフィル（`__CUDA_ARCH__ < 800`） | `__shfl_xor_sync` / `__shfl_sync` ポリフィル（`__CUDA_ARCH__ < 800`） | ネイティブ `redux.sync`（`__reduce_*_sync`、変更なし） |
| **動的共有メモリ (SMEM)** | `96 KiB` opt-in（`98,304 B`）: 4 種すべてのリファレンス／フォールバックカーネルが SMEM 内で実行（`86,080`–`93,248 B`） | `64 KiB` opt-in（`65,536 B`）: 高速カーネルは `<= 40,704 B` SMEM 維持; 厳密／フォールバックカーネルは候補スクラッチをグローバルワークスペースへ自動切替（`20,544`–`27,712 B` SMEM） | `99`–`228 KiB` opt-in: SMEM 内実行（変更なし） |
| **FP64 コレスキー (`cholesky.py`)** | `1/2` レート FP64: GPU FP64 を維持 | `1/32` レート FP64: `D >= 4096` の大規模密ヘシアンは CPU-BLAS FP64 プリフェッチへ自動ルーティング（小規模／MoE は GPU 維持） | `1/2` レート（`sm_80/90/100`）は GPU; `1/64` レート（`sm_86/89/120/121`）は CPU プリフェッチ |
| **既定計算精度 (`compat.py`)** | `torch.float16`（ネイティブ HMMA FP16 Tensor Core; `FITQ_COMPUTE_DTYPE` で上書き可） | `torch.float16`（ネイティブ HMMA FP16 Tensor Core; `FITQ_COMPUTE_DTYPE` で上書き可） | `torch.bfloat16`（変更なし） |
| **PyTorch `< 2.8` FP16→FP32 GEMM** | `mm_f32` / `bmm_f32` に `cublasGemmEx` / `cublasGemmStridedBatchedEx` HMMA パスを実装 | `mm_f32` / `bmm_f32` に `cublasGemmEx` / `cublasGemmStridedBatchedEx` HMMA パスを実装 | `torch.mm(..., out_dtype=fp32)` / cuBLAS |
| **Triton / `grouped_mm` ガード** | 自動無効化（`supports_triton_cuda=False`、`supports_grouped_mm=False`）; cuBLAS・`fitq2_fast_cuda`・厳密 PyTorch フォールバックへルーティング | 自動無効化（`supports_triton_cuda=False`、`supports_grouped_mm=False`）; cuBLAS・`fitq2_fast_cuda`・厳密 PyTorch フォールバックへルーティング | アップストリーム同様に有効 |
| **FP16 オーバーフロー保護 (`capture_accel.py`)** | バッチ 0 でオーバーフロー検出時に該当レイヤーを FP32 へ自動昇格（`FITQ_SM7X_FP16_GUARD`） | バッチ 0 でオーバーフロー検出時に該当レイヤーを FP32 へ自動昇格（`FITQ_SM7X_FP16_GUARD`） | 該当なし（既定 BF16） |

その他の主なエンジニアリング更新:
- 全 5 種の FITQ 2.0 CUDA 拡張（`fitq2_enc`、`fitq2_v4_fused`、`fitq2_v8_fused`、`fitq2_v16_fused`、`fitq2_fast_cuda`）が `build.py` および `quantize.py` プリフライトで `sm_70`・`sm_75` を受理し、Pascal（`sm_61`）以前は引き続き明示的に拒否します。
- `fitq/heal/kernels.py` で `< sm_80` における `tl.bfloat16` Triton カーネルおよび `torch._grouped_mm` をガードし、`fitq heal` が Volta・Turing でも厳密な PyTorch/cuBLAS パスへ安全にフォールバックします。
- `fitq/convert/runner.py` および `fitq/convert/hf_generic.py` にトップレベル `layers.<l>.experts.*` / `layers.<l>.router.*` 汎用パラメータ解決と自動検出を追加しました。

---

## クイックスタート

### 1. 要件とインストール

- **Python 3.10+** および **PyTorch 2.3+**。
- **CUDA Toolkit と PyTorch ホイール互換性:**
  - **Volta (`sm_70`):** **CUDA Toolkit 12.4–12.9**（`nvcc` + `g++` + `ninja`）および **`sm_70` 対応 PyTorch ホイール**（例: PyTorch `2.6`–`2.10` `cu124`/`cu126`）— *CUDA 13+ では `sm_70` のオフラインコンパイルが削除され、PyTorch `2.11+` の Linux PyPI CUDA ホイールでも `sm_70` サポートが除外されています*。
  - **Turing (`sm_75`)・Ampere+ (`sm_80`–`sm_121`):** CUDA Toolkit `12.x`+。
  - **AMD ROCm / HIP**（Wave32 `RDNA3`/`RDNA4`）および **Apple Silicon（`Metal` MPS）** もアップストリーム同様に利用可能です。

```bash
git clone https://github.com/wjsghk7664/fitq-Volta.git
cd fitq-Volta

# Volta (V100, sm_70): 先に sm_70 対応 PyTorch ホイール（例: CUDA 12.6）をインストールし sm_70 を確認:
pip install "torch>=2.6,<2.11" --index-url https://download.pytorch.org/whl/cu126
python3 -c "import torch; archs = torch.cuda.get_arch_list(); print(archs); assert 'sm_70' in archs"

# fitq-Volta のインストール（Turing / Ampere+ 環境ではここから直接開始可能）:
pip install -e ".[cuda]"

# 任意: CPU ビルドホスト上で全 5 種の FITQ 2.0 CUDA 拡張を事前ビルド
CUDA_VISIBLE_DEVICES="" python3 -m fitq.convert.runtime.build --arch sm_70   # Volta (V100)
CUDA_VISIBLE_DEVICES="" python3 -m fitq.convert.runtime.build --arch sm_75   # Turing (RTX 20xx / T4 / RTX 6000)
```

### 2. 変換・ヒーリング・検証・評価

```bash
# 1. GPU・RAM・/dev/shm・ディスク容量の確認（CPU 専用）
fitq probe

# 2. FITQ 2.0 ビットレート候補とメモリ見積もりを表示（ヘッダーのみ読み込み）
fitq plan Qwen/Qwen3-8B
fitq plan Qwen/Qwen3-30B-A3B --size 14G

# 3. エンドツーエンド変換（既定は汎用マルチノード TP; 単一 GPU で回転上限なしにする場合は --single-node を指定）
fitq convert Qwen/Qwen3-8B ./Qwen3-8B-FITQ-3.5bpw --bpw 3.5

# 高速変換（軽量 128x2 融合 Fisher + 両側 H_out）
fitq convert /models/My-MoE ./My-MoE-FITQ-14G --size 14G --fast-conversion -y

# パーソナライズ量子化 + 単体または統合 +0 B ヒーリング
fitq collect -o sessions.jsonl
fitq convert /models/My-MoE ./My-MoE-FITQ-3.2bpw --bpw 3.2 --personalize sessions.jsonl --heal -y
fitq heal /models/My-MoE ./My-MoE-FITQ-2.5bpw --in-place

# 4. 整合性検証と品質評価
fitq verify ./Qwen3-8B-FITQ-3.5bpw
fitq eval Qwen/Qwen3-8B ./Qwen3-8B-FITQ-3.5bpw --gpus auto --out ./eval_report.json
fitq eval-compare ./eval_a.json ./eval_b.json --out ./compare.json
```

### 3. `sm_70` / `sm_75` 向け主な環境変数

| 変数 | 既定値 | 説明 |
| :--- | :--- | :--- |
| `FITQ_COMPUTE_DTYPE` | `auto` | Volta（`sm_70`）・Turing（`sm_75`）で `torch.float16`、`sm_80+`・ROCm・CPU で `torch.bfloat16` を選択（`fp16` / `fp32` / `bf16` で上書き可）。 |
| `FITQ_CHOLESKY_DEVICE` | `auto` | Volta（`sm_70`、`1/2` FP64）は GPU FP64 を維持し、Turing（`sm_75`、`1/32` FP64）および `1/64` FP64 コンシューマー GPU では `D >= 4096` に CPU-BLAS FP64 プリフェッチを有効化（`gpu` / `cpu` で上書き可）。 |
| `FITQ_SYRK` | `auto` | `< sm_80` で Triton SYRK を自動無効化し、cuBLAS / `compat.mm_f32` へルーティング（`torch` / `triton` で上書き可）。 |

---

## 対応モデルアーキテクチャ

アップストリーム FITQ 2.0 の全 **21 モデルファミリープラグイン**・**30 内蔵プロファイル**およびゼロ設定 Hugging Face 密／MoE 自動検出をすべて維持しています:

- **標準 HF 密・MoE（設定不要）:** `llama`、`qwen2`、`qwen3`、`qwen3_moe`、`mistral`、`mixtral`、`gemma`、`gemma2`、`gemma3`、`phi3`、`olmoe`、`deepseek_v2`/`v3` および標準 `transformers` CausalLM チェックポイント（カスタムモデリングコードには `--trust-remote-code` を指定）。
- **30 内蔵 JSON プロファイル（`fitq/format/models/`）:**
  `deepseek_v41`、`deepseek_v4_pro`、`ergo`、`ernie55_flash`、`gemma`、`glm5`、`glm5_next`、`glm_loop`、`hy_v4_flash`、`hy_v4_vl`、`inkling2_loop`、`inkling2_small`、`kimi_k3`、`kolibri1`、`ling3`、`llama`、`mimo_v2`、`minimax_m3`、`mistral_large4`、`mixtral`、`muse_glimmer`、`muse_spark`、`nanbeige43_33b`、`olmoe`、`phi3`、`qwen3_5`、`qwen3_5_moe`、`qwen3_8_27b`、`qwen4_exp`、`step5`。

---

## 検証および 6 アーキテクチャコンパイル監査

### 1. FITQ 2.0 フォーマット適合性検証（CPU 専用）

```bash
python3 check_spec_20.py                                # PASS: 19 ベクタ + signed-i8 + A8 タイ + Container v2
python3 check_spec_20.py --plant-fault                  # RED (rc=1): fq5p5/256 の 1 ビット注入フォールトを正常検出
python3 reader2/fitq_read.py --check vectors_v2/EXPECTED.json  # PASS: シャード 33/33 + 単一 33/33、失敗 0 件
python3 reader2/fitq_golden.py --e2e-256x512            # PASS: 15/15 コード検証完了、失敗 0 件
```

### 2. 6 アーキテクチャ `nvcc` コンパイル・`ptxas` スピル監査（`CUDA 12.9 V12.9.86`）

全 **5 種の FITQ 2.0 CUDA 拡張 × 6 アーキテクチャ（計 30/30 ビルド）** すべてが **エラー 0 件・警告 0 件** でコンパイル完了しました（`-O3 -std=c++17` + PyTorch `COMMON_NVCC_FLAGS`、`sm_120` の `v8`/`v16` に `-DFITQ2_SM12X`、`sm_70` に `-Wno-deprecated-gpu-targets` を適用）:

| 拡張モジュール | `sm_70` (Volta) | `sm_75` (Turing) | `sm_80` (Ampere) | `sm_86` (Ampere) | `sm_89` (Ada) | `sm_120` (Blackwell) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`fitq2_enc`**（`fitq2_viterbi.cu`、3 関数） | OK · 104 reg · **0/0 B spill** · 0 warn | OK · 62 reg · **0/0 B spill** · 0 warn | OK · 48 reg · **0/0 B spill** · 0 warn | OK · 48 reg · **0/0 B spill** · 0 warn | OK · 48 reg · **0/0 B spill** · 0 warn | OK · 46 reg · 8/4 B spill · 0 warn |
| **`fitq2_fast_cuda`**（35 関数） | OK · 48 reg · **0/0 B spill** · 0 warn | OK · 66 reg · **0/0 B spill** · 0 warn | OK · 48 reg · **0/0 B spill** · 0 warn | OK · 48 reg · **0/0 B spill** · 0 warn | OK · 48 reg · **0/0 B spill** · 0 warn | OK · 60 reg · **0/0 B spill** · 0 warn |
| **`fitq2_v4_fused`**（39 関数） | OK · 80 reg · 48/104 B spill · 0 warn | OK · 64 reg · 24/56 B spill · 0 warn | OK · 64 reg · 32/56 B spill · 0 warn | OK · 64 reg · 24/56 B spill · 0 warn | OK · 64 reg · 24/56 B spill · 0 warn | OK · 64 reg · 32/52 B spill · 0 warn |
| **`fitq2_v8_fused`**（19 関数） | OK · 128 reg · 280/504 B spill · 0 warn | OK · 128 reg · 244/460 B spill · 0 warn | OK · 128 reg · 68/112 B spill · 0 warn | OK · 128 reg · 68/112 B spill · 0 warn | OK · 128 reg · 68/112 B spill · 0 warn | OK · 127 reg · 20/36 B spill · 0 warn |
| **`fitq2_v16_fused`**（9 関数） | OK · 119 reg · 64/104 B spill · 0 warn | OK · 80 reg · 32/72 B spill · 0 warn | OK · 80 reg · 32/72 B spill · 0 warn | OK · 80 reg · 32/72 B spill · 0 warn | OK · 80 reg · 32/72 B spill · 0 warn | OK · 80 reg · 52/64 B spill · 0 warn |

*（注記: 上表は 6 対象アーキテクチャに対する静的 `nvcc`/`ptxas` コンパイルおよびレジスタ／スピル監査の結果です。実機 `sm_70`・`sm_75` ハードウェアでのエンドツーエンド FITQ 2.0 ランタイムスループットベンチマークは未計測であり、実測完了後に別途公開予定です。）*

---

## レガシー FITQ 1.0

レガシーな **FITQ 1.0** チェックポイント（`.fitq` v1 フォーマット、`q1`–`q5` コード）が必要な場合は **`v1-maintenance`** ブランチ（またはアップストリームの [`Morrowmake/fitq` `v1`](https://github.com/Morrowmake/fitq/tree/v1)）を参照してください。`v1-maintenance` ブランチには FITQ 1.0 Volta `sm_70` コンバーターおよびバックポート済みの MoE パス解決・保存済み `hout` 刈り込み保護修正が含まれています。

---

## ライセンスと帰属表記

- **FITQ 2.0 フォーマット仕様（`FORMAT.md`）および適合性ベクタ（`vectors_v2/`）:** [CC BY 4.0](LICENSE-CC-BY-4.0)、`Copyright 2026 Morrowmake`（無改変）。
- **リファレンス量子化器（`fitq/`）、C99 検証器（`check_spec_20.py`）、`SKILL.md`、`reader2/`:** [Apache-2.0](LICENSE)、`Copyright 2026 Morrowmake`; Volta（`sm_70`）・Turing（`sm_75`）向け変更も [Apache-2.0](LICENSE)。
- **同梱既定コーパス（`fitq/text/*.jsonl.gz`）:** 完全な出典およびサードパーティデータセット通知は [`fitq/text/NOTICE.md`](fitq/text/NOTICE.md) に記載されています。
- **アップストリーム原文ドキュメント:** [`UPSTREAM_README.md`](UPSTREAM_README.md)、[`NOTICE`](NOTICE)、[`CITATION.cff`](CITATION.cff)。

> `Includes or derived from FITQ by Morrowmake (https://github.com/Morrowmake/fitq), Apache-2.0 / CC-BY-4.0.`
