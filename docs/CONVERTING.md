# FITQ Converter — End-to-End User Guide

This guide explains how the **FITQ** converter works from start to finish in plain English.

It walks through every common scenario — from a quick 5-minute test on a small dense model to multi-GPU, sensitivity-guided conversion of large MoE or brand-new models.

---

## 1. How FITQ Conversion Works (No Background Needed)

### What goes in, what comes out

- **Input:** A standard Hugging Face model (local folder with `config.json` + `.safetensors` weights, or a Hub repo ID like `Qwen/Qwen3-8B`), plus calibration text.
- **Output:** A self-contained FITQ model folder containing:
  - `model.fitq` — the single compressed weight file (with built-in SHA-256 integrity hashes for every tensor)
  - `model.fitq.sha256` — whole-file checksum sidecar
  - `fitq_stats.json` — per-tensor compression summary and provenance metadata
  - Byte-exact copies of `config.json`, tokenizer files, chat template, and `LICENSE` (integrity-checked against the `.fitq` header on load)

### Why FITQ preserves quality at low bit-widths

Instead of rounding each weight independently on a coarse grid, the converter combines four techniques automatically:

1. **Hadamard rotations:**
   - Before quantizing a weight matrix, FITQ rotates its rows and columns with randomized Hadamard transforms.
   - This spreads outlier channels evenly across the matrix so extreme weights don't destroy precision for the rest of the row.
2. **Trellis coding (`t2`–`t6`):**
   - Weights are packed in `16×16` tiles using 7 lookup-table-free trellis codes (`2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0` bits per weight).
   - Every code decodes directly to `INT8` for fast inference.
3. **Calibration-guided error feedback (block LDLQ with `H_in` and `H_out`):**
   - Real text runs through the unquantized model to measure which directions in every weight matrix matter most:
   - **`H_in` (input activations):** Measures which *input* channels to a layer are most active during real text. Using only `H_in` is called **one-sided** rounding (`--quality fast`).
   - **`H_out` (output sensitivity, via a backward pass):** Measures which *output* channels most affect final next-token predictions.
     - Using both `H_in` and `H_out` is **two-sided** rounding (`--quality standard` and `max`) — slower to prepare, noticeably sharper quality.
   - **LDLQ (block error feedback):** Like GPTQ, after quantizing each 16-column block, FITQ adjusts remaining columns to cancel rounding error along high-importance directions.
4. **Mixed precision:**
   - Sensitive layers (first/last layers, attention projections, shared experts, `lm_head`, embeddings) automatically receive more bits (`t5`, `t6`, `plain8`, `int8row`, or `exact`).
   - Bulk MLP or less-sensitive routed experts use tighter codes (`t3`, `t3p5`, `t4`).

### Why you don't need huge VRAM to convert a huge model

The converter streams **one decoder layer on GPU at a time**, saving calibration activations on host disk between layers.

As a result, a `70B` dense model or a `200B+` MoE model can be quantized on a single `24–48 GB` GPU (or faster across multiple GPUs with `--gpus auto`).

### The 7 CLI Commands at a Glance

| Command | GPU needed? | Purpose |
|---|---:|---|
| `fitq plan` | No | Inspect headers and preview exact file size, per-GPU VRAM, KV cache headroom, and bit breakdown in seconds. |
| `fitq self-calib` | Optional (API) | Generate on-policy 7-domain calibration corpora from an OpenAI-compatible server running the unquantized original model. |
| `fitq quantize` | Yes (CUDA / ROCm Wave32 / Apple MPS) | Run the full pipeline: ingest → plan → (optional) sensitivity → stats → quantize → assemble & verify `model.fitq`. |
| `fitq verify` | No | Independently verify header signature, `meta.source_files`, every tensor SHA-256, finite FP16 scales, and `--tp` alignment. |
| `fitq eval` | Recommended | Compare `.fitq` vs. original BF16 on held-out text (forward/reverse KL, top-1/top-5 match, high-confidence flips, perplexity, BF16 floor). |
| `fitq eval-compare` | No | Run paired statistical comparisons (paired bootstrap CIs + Wilcoxon signed-rank test) between two `fitq eval` JSON reports. |
| `fitq drafter` | Optional | Convert a standalone speculative drafter (e.g. DFlash2) that pairs generically with any FITQ bit-width of the same base model. |

---

## 2. Installation & Hardware Requirements

### Install

```bash
git clone https://github.com/Morrowmake/fitq.git
cd fitq

# Full GPU converter (Linux + NVIDIA sm_80+ CUDA, or AMD ROCm/HIP Wave32 with ROCm PyTorch)
pip install -e ".[cuda]"

# Apple Silicon macOS (bit-exact Metal MPS trellis encoder)
pip install -e ".[mps]"

# Or CPU-only (fitq plan, fitq verify, reader2, spec checks — no PyTorch/GPU required)
pip install -e .
```

> **First-run encoder compile:** On the first GPU conversion, FITQ automatically JIT-compiles its CUDA/HIP trellis encoder kernels via `nvcc`/`hipcc` + `ninja` (or Metal shaders on macOS).
>
> Compiled extensions are cached in `~/.cache/fitq/torch_ext` (~30–60 seconds once, then instant on subsequent runs).

> **Optional fast kernels for hybrid linear-attention / DeltaNet / Mamba models:** Conversion works out of the box via PyTorch's reference fallback.
>
> Installing `pip install flash-linear-attention causal-conv1d` speeds up linear-attention/SSM layers during `H_out` backward passes, sensitivity probing, and activation capture.
>
> `fitq quantize` automatically checks for both packages and prints an advisory if either is missing.

### Hardware Sizing Matrix

| Model Class | Minimum GPU VRAM | Host RAM | Fast Scratch Disk (`<out>.work`) | Multi-GPU Scaling |
|---|---:|---:|---:|---|
| **Dense `0.6B–14B`** | `12–16 GB` | `32 GB` | `10–30 GB` | Optional (`--gpus 0,1`) |
| **Dense `32B–70B`** | `24 GB` | `64 GB` | `50–120 GB` | Yes (`--gpus auto`) |
| **MoE `30B–120B`** | `24–48 GB` | `64–128 GB` | `100–250 GB` | Yes (lead + expert workers via `--gpus auto`) |
| **Large MoE `200B–600B+`** | `48–80 GB` | `128–256 GB` | `250–600 GB` | Yes (`--gpus 0,1,2,3,...`) |

- **Supported conversion GPUs:**
  - **NVIDIA CUDA:** Ampere (`sm_80`/`sm_86`: RTX 3090, A100, CMP 170HX), Ada (`sm_89`: RTX 4090), Hopper (`sm_90`: H100/H200), and Blackwell (`sm_120`/`sm_121`: RTX 5090, B200, GB10).
  - **AMD ROCm / HIP:** Wave32 GPUs (`RDNA3` / `RDNA4`) with ROCm PyTorch + `hipcc` (CDNA Wave64 GPUs are not supported and are refused explicitly).
  - **Apple Silicon (`MPS`):** Bit-exact Metal trellis encoder via `pip install -e ".[mps]"`.
- **Disk tip (`<out>.work`):**
  - Holds temporary hidden states and per-layer checkpoints during conversion; put `--work` on a fast local SSD.
  - `fitq quantize` deletes `<out>.work` automatically once final verification passes (pass `--keep-work` to inspect or reuse it).
  - On tight storage, pass `--low-disk` to delete each `work/layers/*.pt` immediately after copying into `model.fitq` (disables crash-resume during final assembly).
- **Giant MoE layers (`> 64 GB/layer`):**
  - `--offload-experts auto` *(default)* keeps routed MoE expert weights in host RAM whenever a layer's experts exceed GPU VRAM headroom, with zero overhead when a layer fits on GPU.
  - Uses shared memory-mapped reads on POSIX (`--expert-source auto|mmap|copy`, eliminating per-worker private RAM duplication).
  - Streams bounded chunks (`<= 4 GiB` per chunk, customizable via `--offload-expert-chunk N`) to GPU.
  - Pass `--offload-experts always` to force CPU offload or `--offload-experts never` to disable it.

---

## 3. End-to-End Walkthroughs (Every Common Scenario)

Always start with **`fitq plan`** before spending GPU time.

It runs on CPU in seconds, reads only `config.json` and safetensors headers, and confirms architecture support, final size, and VRAM fit.

---

### Scenario 1 — Quick First Conversion (Small/Medium Dense Model)

**When to use:** You want a fast result to test a model or verify your setup (`--quality fast` skips the backward `H_out` pass and uses one-sided input-Hessian LDLQ).

```bash
# 1. Preview the 4.0 bpw plan (CPU only — downloads config/headers only)
fitq plan --model Qwen/Qwen3-8B --bpw 4.0

# 2. Quantize (omitting --text uses the bundled offline 7-domain calibration corpus)
fitq quantize \
  --model Qwen/Qwen3-8B \
  --bpw 4.0 \
  --quality fast \
  --out ./Qwen3-8B-FITQ-4.0bpw

# 3. Verify integrity (already run at the end of quantize; can be re-run any time)
fitq verify ./Qwen3-8B-FITQ-4.0bpw

# 4. Measure quality on held-out text (omitting --text uses the bundled strictly disjoint 7-domain eval set)
fitq eval \
  --orig Qwen/Qwen3-8B \
  --quant ./Qwen3-8B-FITQ-4.0bpw \
  --rows 32 --seq-len 2048 \
  --out ./eval_fast.json
```

---

### Scenario 2 — Careful Production Conversion (Dense Model, Custom Calibration)

**When to use:** You want high accuracy for daily use or publishing.

- Default `--quality max` runs sensitivity-guided mixed-width allocation, two-sided block LDLQ with `H_out`, `2x` search effort, and `256` dense calibration rows.
- Pass `--quality standard` explicitly for a quicker two-sided run (`128` rows, `1x` effort, no sensitivity scan).

```bash
# 1. Plan with exact size target (or --bpw)
fitq plan --model /models/Llama-3.3-70B-Instruct --bpw 4.0

# 2. Quantize with domain-weighted calibration across GPUs
#    (uses --quality max by default; pass --quality standard for a quicker 1x/128-row run)
fitq quantize \
  --model /models/Llama-3.3-70B-Instruct \
  --text code=./calib/code.jsonl \
  --text chat=./calib/chat.jsonl \
  --text math=./calib/math.jsonl \
  --domain-weights code=0.4,chat=0.35,math=0.25 \
  --bpw 4.0 \
  --gpus auto \
  --out ./Llama-3.3-70B-FITQ-4.0bpw

# 3. Evaluate on strictly held-out data
fitq eval \
  --orig /models/Llama-3.3-70B-Instruct \
  --quant ./Llama-3.3-70B-FITQ-4.0bpw \
  --text ./heldout/eval_mix.jsonl \
  --rows 32 --seq-len 2048 \
  --out ./eval_max.json
```

---

### Scenario 3 — Fitting a Specific GPU VRAM & Context Window

**When to use:** You want the highest-quality checkpoint that fits on your exact GPU(s) at your desired context length and user concurrency rather than picking an abstract `bpw`.

```bash
# 1. Omit --context first to print a Context Tradeoff Menu (32K..256K) for your hardware
fitq plan --model Qwen/Qwen3-30B-A3B --vram 24G --cards 1 --users 1 --kv-dtype q8

# 2. Lock a context length (e.g. 64K) and inspect the exact mixed-width breakdown
fitq plan --model Qwen/Qwen3-30B-A3B --vram 24G --cards 1 --context 64k --kv-dtype q8

# 3. Quantize directly to that VRAM + context target
#    (uses --quality max by default; pass --quality standard or --quality fast for quicker runs)
fitq quantize \
  --model Qwen/Qwen3-30B-A3B \
  --text ./calib.jsonl \
  --vram 24G --cards 1 --context 64k --kv-dtype q8 \
  --out ./Qwen3-30B-A3B-FITQ-24G-64K
```

- **Multi-card & multi-node serving (default out of the box):**
  - Cut/row-parallel input Hadamard blocks (`o_proj`, `out_proj`, `down_proj`, expert `down`) cap at `128` by default while replicated inputs stay wide (`2048`/`4096`).
  - Every checkpoint supports multi-node tensor parallelism (`TP=1, 2, 3, 4, 8` and `384`-wide slices) with zero flags.
  - Pass `--single-node` if you only deploy on `1–2` nodes and want uncapped wide blocks on cut inputs.
- **Mixed-GPU & Pipeline-Parallel planning (`--vram 32G,24G` / `--parallel pp`):**
  - Pass comma-separated per-card capacities (e.g. `--vram 32G,24G` or `--vram 96G,64G,64G,64G,64G`) to auto-plan a Pipeline-Parallel (`--parallel pp`) stage split.
  - Models Stage 0 embeddings/vision, final-stage `lm_head`/drafter, and per-card KV/scratch/reserve headroom, outputting the exact `VLLM_PP_LAYER_PARTITION` split.
  - You can also pass `--parallel pp` explicitly with symmetric cards (`--vram 24G --cards 2 --parallel pp`).
- **Optional drafter reservation:** Pass `--drafter t6` (or `--drafter 1.2GiB`) to reserve VRAM for a speculative drafter when computing your budget.
- **Prompt / prefix caches (`--reserve`):**
  - `--vram` budgets active KV cache (`--context` × `--users`), runtime scratch, and a default `2.0 GiB` safety reserve per card (assuming secondary prefix caches spill to host RAM).
  - Raise `--reserve` (for example, `--reserve 6GiB`) to keep extra GPU VRAM open for an on-GPU prompt or prefix cache.

---

### Scenario 4 — Maximum Quality on a Mixture-of-Experts (MoE) or Hybrid Model

**When to use:** **`--quality max` is now the default** for `fitq plan` and `fitq quantize`.

- Gives every MoE and hybrid (linear-attention/SSM + full-attention) model sensitivity-guided mixed-width allocation, two-sided Hessians, and `2x` search effort automatically.
- Especially valuable at `2.8–4.5 bpw`, where every bit lands where it reduces output distortion most (pass `--quality standard` or `--quality fast` to opt down for quicker runs).

`--quality max` automatically inserts a split **sensitivity scan** before conversion:

- **Fast `32`-row FP32 KL probe:**
  - Measures real per-layer and per-sublayer sensitivity across your calibration domains.
  - Separates attention/linear-attention from MLP/MoE blocks so hybrid layers never distort each other's bit budgets.
- **Adaptive clean MoE routing pass (`--route-rows auto`):**
  - Streams clean routing batches up to an architecture-scaled ceiling until low-hit tail fraction stabilizes (`<= 5%`) and expert rankings converge (`Spearman >= 0.99`).
  - Captures reliable per-expert routing usage and routed energy without slowing down KL probes.
- **Per-expert bit widths:**
  - Assigns heavily-used or sensitive experts to `t4`/`t5`/`t6`, while rarely-triggered or insensitive experts drop to `t3`/`t3p5`.
- **Automatic coverage pool (`--coverage auto`):**
  - Because rare MoE experts barely see tokens in a short calibration batch, `fitq quantize` streams extra rows per layer until every expert sees enough tokens for stable statistics.

```bash
# 1. Plan for 2x 64 GB GPUs (multi-node TP compatible out of the box)
fitq plan \
  --model /models/My-Large-MoE \
  --target-gb 114 \
  --cards 2 \
  --quality max

# 2. Quantize across all GPUs (lead card captures layers; worker cards quantize expert chunks in parallel)
fitq quantize \
  --model /models/My-Large-MoE \
  --text code=./calib/code.jsonl \
  --text chat=./calib/chat.jsonl \
  --text tools=./calib/tools.jsonl \
  --target-gb 114 \
  --cards 2 \
  --quality max \
  --gpus auto \
  --out ./My-Large-MoE-FITQ-114GB

# 3. Held-out evaluation (streams 1 layer at a time — fits on 1 GPU)
fitq eval \
  --orig /models/My-Large-MoE \
  --quant ./My-Large-MoE-FITQ-114GB \
  --text ./heldout/eval_mix.jsonl \
  --rows 32 --seq-len 2048 \
  --out ./eval_moe.json
```

- **Speed-tuned MoE option:** Add `--prefer-speed` on MoE models to cap always-read non-expert layers at `t6` with mild active-read weighting (faster decode, minimal quality trade-off).
- **Disable per-expert splits if an engine requires uniform expert widths per layer:** Pass `--no-per-expert`.

---

### Scenario 5 — Aggressive Low-Bit Compression (`< 3.0 bpw`)

**When to use:** Squeezing a 25–35B MoE onto a single `24 GB` card (e.g. `2.89 bpw`) or testing extreme compression (`t2` / `t2p5`).

Because `2.0` and `2.5`-bit quantization is more sensitive to calibration quality and takes longer per tile to search:

- FITQ refuses to place more than `1B` weights at `t2`/`t2p5` unless you explicitly opt in with **`--allow-lowbit`**.

```bash
fitq quantize \
  --model /models/My-26B-MoE \
  --text ./calib_multi_domain.jsonl \
  --vram 24G --cards 1 --context 64k --kv-dtype q8 \
  --quality max \
  --allow-lowbit \
  --out ./My-26B-MoE-FITQ-24G
```

**Best practices below `3.5 bpw`:**

- Always use `--quality max` (sensitivity allocation matters far more at `2.5–3.5 bpw` than at `4.5+ bpw`).
- Always supply multi-domain calibration text (not just WikiText).
- Always run `fitq eval` on held-out text to verify high-confidence flips stay tiny.

---

### Scenario 6 — Vision-Language Models (VLMs)

**When to use:** Your checkpoint contains a vision encoder (`visual.*` / `vision_tower.*` / `multi_modal_projector.*`).

FITQ detects vision towers automatically and gives you three modes via `--vision`:

- `--vision int8` *(default)* — Stores 2D vision projection matrices as `int8row` (~2× smaller than BF16, virtually lossless) and keeps 1D norms/biases/convolutions exact.
- `--vision exact` — Keeps the entire vision tower unmodified in original BF16/FP16.
- `--vision omit` — Drops all vision-tower tensors for a smaller text-only checkpoint.

```bash
# Keep vision tower in compact int8row and include its size in the GPU VRAM budget
fitq quantize \
  --model /models/My-VLM \
  --text ./calib.jsonl \
  --vram 24G --cards 1 --context 64k \
  --vision int8 \
  --include-vision-vram \
  --out ./My-VLM-FITQ
```

---

### Scenario 7 — Converting a Speculative Drafter (`fitq drafter`)

**When to use:** You have a standalone speculative draft model (such as DFlash2) to pair with your quantized target model.

FITQ drafters pair **generically** by `(model_type, config_sha256)`, so one drafter file works across every bit-width (`2.89 bpw`, `3.90 bpw`, `4.70 bpw`, etc.) of the same base model:

```bash
fitq drafter \
  --model /models/My-Model-DFlash2 \
  --target ./My-Model-FITQ-4.0bpw \
  --linear t6 \
  --out ./My-Model-DFlash2-FITQ-6.00bpw

# Verify the drafter folder too
fitq verify ./My-Model-DFlash2-FITQ-6.00bpw
```

- `--linear` supports `plain8` *(default, unrotated — best acceptance rate)*, `t6`, `t5`, or `t4`.
- Pass `--pin-target-weights` only if you want to lock the drafter to one specific target `.fitq` file's `weights_sha256`.

---

### Scenario 8 — Brand-New or Unfamiliar Models (The 4 Support Tiers)

What happens if a model launched yesterday and FITQ has never seen it before? **Run `fitq plan --model <MODEL>` first.** FITQ follows a strict, fail-loud 4-tier ladder:

| Tier | What kind of model? | What you do |
|---|---|---|
| **Tier 1: Built-in profiles & plugins** | Dedicated profiles (`fitq/format/models/*.json`) + plugins (`fitq/convert/families/*.py`) | **Nothing extra.** Auto-matched from `config.json`'s `model_type`. |
| **Tier 2: Standard HF dense & MoE** | Standard `transformers` CausalLM dense & MoE architectures | **Nothing extra.** Auto-detected via `fitq/convert/settings.py` (add `--trust-remote-code` for custom Hub modeling files). |
| **Tier 3: Renamed tensors / custom prefixes** | Standard `transformers` decoder layers & known MoE router under custom prefixes or tensor names | **Write a small JSON file** adjusting `prefix`, `roles`, or `checkpoint_renames` and pass `--model-settings ./my_model.json`. |
| **Tier 4: Novel architecture primitives** | New MoE routing formula, linear-attention/SSM recurrence, cross-layer KV sharing, or looped visits | **Drop-in 2-file plugin** (`models/<family>.json` + `families/<family>.py`); see [`CONTRIBUTING.md`](../CONTRIBUTING.md). |

**Tier details:**

- **Tier 1 built-in profiles:** `qwen3_5`, `qwen3_5_moe`, `qwen4_moe`, `qwen4_exp`, `glm5_next`, `inkling2_loop`, `olmoe`, `phi3`, and `nanbeige43_33b`.
  - Also includes **`ergo`** (`Amazon-FMR/Ergo` BF16/MXFP8/MXFP4) and **`deepseek_v41`** (`DeepSeek-V4.1-Flash` FP8/FP4) — verified on real HF headers + synthetic GPU runs (full-scale pending).
- **Tier 2 auto-detected families:** `llama`, `qwen2`, `qwen3`, `qwen3_moe`, `mistral`, `mixtral`, `gemma`, `gemma2`, `gemma3`, `gemma3_text`, `deepseek_v2`/`v3`, `cohere`, `internlm`, etc.
- **Tier 3 custom JSON:** Copy the closest file in `fitq/format/models/*.json` and edit `prefix`, `roles`, or `checkpoint_renames` — no Python edits required.
- **Tier 4 fail-loud plugin contract:**
  - FITQ refuses loudly with an explicit error (for example, `router class FooTopKRouter is not known to the model settings`) rather than silently producing broken weights.
  - Add `fitq/format/models/<family>.json` + `fitq/convert/families/<family>.py` decorated with `@register_family` / `@register_router`.

> **Important design rule — zero silent fallbacks:** FITQ never guesses an unknown router tie-break or silently drops unrecognized tensors.
>
> Whenever `fitq plan` and `fitq quantize` accept a model, every checkpoint tensor is accounted for and every router is numerically verified against `transformers` before quantization.

---

## 4. What Happens Inside `fitq quantize` (Stages & Resuming)

When you run `fitq quantize`, it executes up to 6 resumable stages inside `<out>.work`:

1. **`ingest`:**
   - Tokenizes your `--text` sources using the model's own tokenizer (and chat template for `messages` JSONL).
   - Packs fixed-length rows (`--calib-rows` × `--seq-len`) and saves `calib/tokens.pt` + `manifest.json`.
2. **`plan`:** Reads headers and builds the mixed-width map (`widthmap.json`).
3. **`sensitivity`:**
   - Enabled by default via `--quality max` on mixed-width targets; skipped with `--quality standard` / `--quality fast`, precomputed `--sensitivity DIR`, or fixed `--bits`/`--width-map`.
   - Runs a fast `32`-row layer-by-layer KL probe over your calibration text paired with an automatic clean MoE routing pass (`--route-rows auto`).
   - Measures per-layer, per-sublayer, and per-expert damage, then re-solves the mixed-width map using real measured sensitivity.
4. **`hout`** *(skipped with `--quality fast`)*:
   - Runs chunked backward passes on the unquantized model to compute output-sensitivity matrices (`H_out`, measuring how each layer's outputs affect next-token probabilities).
   - Automatically scales across `--gpus` if multiple cards are provided.
5. **`convert`:**
   - Streams each decoder layer onto GPU one at a time, collecting input-activation matrices (`H_in`) and MoE coverage activations.
   - Runs CUDA trellis search + error-feedback LDLQ rounding, quantizes `lm_head` and `embed_tokens`, copies exact tensors (norms, routers, biases), and assembles `<out>/model.fitq`.
6. **`verify`:** Runs full `fitq verify` on `<out>`. Only after **every** hash, scale, and format check passes does `fitq quantize` write `model.fitq.sha256` and delete `<out>.work`.

### Previewing before running (`--dry-run`)

Pass `--dry-run` to `fitq quantize` to validate all inputs and print the exact stage-by-stage execution plan JSON without touching a GPU.

### Resuming an interrupted run

Every layer and stage saves atomically into `<out>.work`. If a machine reboots or a job is stopped:

- **Re-run the exact same `fitq quantize` command:** Completed stages and layers are verified by cryptographic signature and skipped automatically.
- **Safety guard:**
  - If you change a quantization option, bit budget, or calibration text while pointing at an existing `<out>.work`, FITQ refuses loudly instead of mixing incompatible partial layers.
  - Use a fresh `--work` / `--out` path if you intentionally change settings.

---

## 5. Calibration Text — Formats & Best Practices

### Built-in Offline Defaults (Zero Flags Needed)

If you omit `--text`:

- **`fitq quantize` — bundled offline v4 7-domain calibration corpus (`fitq/text/default_calib.jsonl.gz`):**
  - `6,947` permissive-license records across `7` domains and `21` sub-domains with `sub_lang`-stratified packing and zero-stitch MoE coverage out of the box.
  - Domain mix: `agentic` `20%` (SWE + single/parallel/multi-step/no-call OpenAI tool schemas), `code` `16%`, `chat` `15%`, `multilingual` `14%`, `stem` `13%`, `long_context` `12%`, `structured` `10%`.
- **`fitq eval` — bundled strictly disjoint v4 7-domain held-out eval set (`fitq/text/default_eval.jsonl.gz`):**
  - `1,131` records across `7` domains and `21` sub-domains, audited for zero overlap with `default_calib.jsonl.gz`, `self_calib_seeds.jsonl.gz`, and legacy `default_eval_v2`.
  - Also audited for zero overlap with 7 public benchmarks: HumanEval, MBPP, LiveCodeBench, SWE-bench Verified, Multi-SWE-bench, BFCL, and GSM8K-test.

### Accepted `--text` Inputs (Repeatable)

| Format | Example | Notes |
|---|---|---|
| **Bundled default (omitted)** | *(omit `--text`)* | Offline v4 7-domain calibration (`fitq quantize`) or strictly disjoint v4 7-domain eval (`fitq eval`). |
| **JSONL (plain text / code)** | `--text ./docs.jsonl` or `./docs.jsonl.gz` | Auto-detects `"text"`, `"content"`, `"code"`, or `"prompt"` + `"completion"` (`.gz` supported transparently). |
| **JSONL (chat / tools / reasoning / ShareGPT)** | `--text ./chats.jsonl` | Auto-detects `"messages"`, `"conversations"`, Q&A/instruction pairs, `tool_calls`, and reasoning fields (details below). |
| **Plain `.txt` / `.txt.gz` or directory** | `--text ./my_corpus/` | Recursively reads `.jsonl`/`.txt` (and `.gz`). Continuous `.txt` files stay unbroken so long context remains coherent. |
| **Weighted categories** | `--text code=./code.jsonl --text chat=./chat.jsonl --domain-weights code=0.6,chat=0.4` | Controls exact row mix across domains (also used per-domain during `--quality max` sensitivity). |
| **Hugging Face dataset** | `--text hf:Salesforce/wikitext:wikitext-2-raw-v1` or `hf:org/ds:subset:split` | Streams from HF Hub using the same column auto-detection (`split` defaults to `train`; details below). |
| **Pre-packed directory** | `--text ./packed_calib/` | Reuses an existing `tokens.pt` + `manifest.json` directly without re-tokenizing (warns on stitched rows). |

**Format-specific ingestion details:**

- **Chat / tools / reasoning / ShareGPT JSONL:**
  - Auto-detects `"messages"` (taking precedence over preview `"text"` fields) and `"conversations"` (ShareGPT `from`/`value`).
  - Also detects `"instruction"` (+ `"input"`) + `"output"`, `"question"` + `"answer"`, `"problem"` + `"solution"`, or `"prompt"` + `"response"`/`"code"`.
  - Preserves `tool_calls` (normalizing OpenAI stringified JSON arguments to dicts), `name`, `tool_call_id`, and reasoning fields (`reasoning_content`, `thinking`, `reasoning`, `<think>`, `<|begin_of_thought|>`).
  - Automatically aligns `enable_thinking` with the tokenizer's `chat_template`.
- **Plain `.txt` directories:** Recursively reads `.jsonl`, `.jsonl.gz`, `.txt`, and `.txt.gz` files; continuous `.txt` files are never shattered on `\n\n` or shuffled.
- **Hugging Face dataset syntax:** Use `hf:org/ds::split` when there is no subset, and use `:test` or `:validation` for held-out evaluation.
- **Pre-packed directory check:** Warns if `manifest.json` records stitched rows.

### Single-Document Calibration Packing (`--pack-mode single-doc` Default) & `--pack-mode pack`

- **`--pack-mode single-doc` *(default)*:**
  - Places **one document per calibration row** (right-padded and masked via `valid_mask.pt` across sensitivity, `H_out`, and Hessian capture).
  - Guarantees `0` cross-document seam contamination — especially helpful for recurrent/DeltaNet/SSM layers and own-model `self-calib` corpora.
  - Automatically scales sensitivity rows whenever active token density is below `90%`.
- **`--pack-mode pack` *(opt-in faster packing)*:**
  - Runs two-pass document-diverse packing that selects unbroken `seq_len` windows first, falling back to EOS-stitched rows with `conv1d` seam masking when needed.
  - Pass **`--no-stitch`** to refuse stitched rows outright.

### Public Multi-Domain Example (Custom Hugging Face Datasets)

To customize beyond the bundled offline defaults, stream standard public Hugging Face datasets directly.

Use `train` splits for calibration and separate `test` splits for held-out evaluation:

```bash
# 1. Quantize using public train splits across prose, chat, math, and code
fitq quantize \
  --model Qwen/Qwen3-30B-A3B \
  --text prose=hf:Salesforce/wikitext:wikitext-2-raw-v1:train \
  --text chat=hf:HuggingFaceH4/ultrachat_200k::train_sft \
  --text math=hf:openai/gsm8k:main:train \
  --text code=hf:google-research-datasets/mbpp:sanitized:train \
  --vram 24G --cards 1 --context 64k --kv-dtype q8 \
  --quality max \
  --out ./Qwen3-30B-A3B-FITQ-24G

# 2. Evaluate on the matching held-out test splits (prints Overall + By Domain)
fitq eval \
  --orig Qwen/Qwen3-30B-A3B \
  --quant ./Qwen3-30B-A3B-FITQ-24G \
  --text prose=hf:Salesforce/wikitext:wikitext-2-raw-v1:test \
  --text chat=hf:HuggingFaceH4/ultrachat_200k::test_sft \
  --text math=hf:openai/gsm8k:main:test \
  --text code=hf:google-research-datasets/mbpp:sanitized:test \
  --rows 64 --seq-len 2048 \
  --out ./eval_public_multidomain.json
```

### How Much Calibration Text Do You Need?

- **Auto sizing (omit `--calib-rows`, default):**
  - `256` rows for dense default `--quality max`.
  - `128` rows × `2,048` tokens (`262,144` tokens) for dense `--quality standard`/`fast` and MoE base rows (pass `--calib-rows N` to override).
- **Automatic MoE coverage pool (`--coverage auto` + auto-sized coverage rows + automatic top-up):**
  - Calculates extra coverage rows from `(num_experts, top_k, hidden_size)` (override with `--coverage-rows N`) so rarely-routed experts in `128–512`-expert models get clean Hessian stats.
  - If a custom `--text` file (e.g. a `600`-prompt `fitq self-calib` output) supplies your `128` base rows but runs short on extra coverage rows:
    - FITQ keeps **100% of base rows** (`H_out`, sensitivity, dense `H_in`) from your `--text` and consumes all remaining `--text` rows first.
    - Only missing extra coverage rows are topped up from bundled `default_calib.jsonl.gz` (deduplicated against `--text`, logging `coverage_padded_rows` in `manifest.json`).
  - Pass **`--no-coverage-pad`** to refuse instead of padding from bundled `default_calib` (for example when using `fitq self-calib --preset large`).
- **On-policy self-calibration (`fitq self-calib`):**
  - The bundled v4 7-domain default already matches strong multi-domain baselines out of the box.
  - For specialized production workloads, aggressive low bitrates (`< 3.5 bpw`), or heavy reasoning (`<think>`) models, generate on-policy replies from the bundled leak-disjoint **`2,091`-prompt seed bank**.
    - Covers `7` domains, `19` sub-domains, `10` multilingual languages, and native OpenAI `tools` schemas.
  - Volume presets (mutually exclusive with `--count N`): **`--preset standard`** (`600`, default), **`--preset fast`** (`300`), and **`--preset large`** (`1200`; legacy `max`/`moe` aliases accepted).
  - Defaults: **`--external-anchor 0.35`** (per-domain sub-domain water-filling), **`--turns 1|2`** (`1` default), and **`--max-think-chars 4800`** with same-domain spare-seed backfill.
  - Thinking default: **`--thinking-mix 0,0,50,50`** (`low:50,off:50`), forcing thinking OFF on multilingual prompts and capping general-chat thinking at `<= 15%`.
- **Golden rule:** Never evaluate a model on the same text you calibrated it on. Keep a separate held-out file (or use the bundled disjoint default) for `fitq eval`.

> **Important — UNQUANTIZED original model only:** Always point `fitq self-calib` at the **UNQUANTIZED original model (`BF16` / `FP16`)** served with its model-card sampling settings.
>
> **Never** run `fitq self-calib` against an already-quantized checkpoint.

---

## 6. Measuring Quality with `fitq eval`

`fitq verify` proves your `.fitq` file is mathematically intact and uncorrupted, while **`fitq eval`** measures how close next-token predictions stay to the original BF16 model.

By default, `fitq eval` uses **`--kl-mask auto`**, scoring assistant tokens only on chat rows and all tokens on raw prose/code (pass `--kl-mask off` for full-sequence comparison).

```bash
# Zero-flag default: evaluates on the bundled strictly disjoint 7-domain held-out set (Overall + By Domain;
# pass --gpus auto on multi-GPU machines for bit-exact multi-GPU row sharding)
fitq eval \
  --orig Qwen/Qwen3-0.6B \
  --quant ./Qwen3-0.6B-FITQ-4.0bpw \
  --gpus auto \
  --out ./eval_report.json

# Custom multi-domain evaluation (auto-balances rows evenly across named domains and prints a By Domain table)
fitq eval \
  --orig /models/My-MoE \
  --quant ./My-MoE-FITQ-3.9bpw \
  --text code=./heldout/code.jsonl \
  --text math=./heldout/math.jsonl \
  --text chat=./heldout/chat.jsonl \
  --text tools=./heldout/tools.jsonl \
  --rows 64 --seq-len 2048 \
  --out ./eval_by_domain.json
```

### Example Output (Real Measured Run on `Qwen/Qwen3-0.6B` at `4.0 bpw`)

```text
FITQ Held-Out Evaluation Report
========================================================================
  Original model:     .../Qwen3-0.6B
  Quantized model:    .../qwen3_0p6b_fitq/model.fitq
  Evaluation text:    hf:Salesforce/wikitext:wikitext-2-raw-v1:test (8 rows x 512 tok = 4,088 predictions)
  Tensors applied:    198 across 28 layer pass(es) (20.2s)
------------------------------------------------------------------------
  Forward KL (mean):  0.042141 nats/tok  (p95=0.1384, p99=0.3654, max=2.0963)
  Top-1 agreement:    89.68%  (top-5: 99.61%)
  HC flips (p>=0.90): 0.0000%  (0 / 606)
  Perplexity:         38.866 vs. 38.031 orig  (+0.834 / +2.19%)
========================================================================
```

**Automatic breakdown tables:**

- When 2 or more domains are provided, `fitq eval` prints a **By Domain** breakdown table.
- When `--seq-len > 2048`, it also prints a **By Position Bucket** table (`0-2K`, `2K-8K`, `8K-16K`, `16K-32K`, `32K-64K`, `64K+`) so late-context drift stands out immediately.

### How Much Evaluation Text to Use

| Goal | Recommended Volume | Notes |
|---|---|---|
| **Default zero-flag bundled eval** | **`72` rows @ `4,096` + `12` rows @ `16,384` (`84` rows total)** | Runs automatically when `--text` is omitted (`6` standard domains at `4K` + `long_context` at `16K`; details below). |
| **Tight A/B comparison / publishing receipts (`--preset full`)** | **`340` rows @ `4,096` + `80` rows @ `16,384` (`420` rows total)** | Exact `20` docs per sub-domain across all `21` bundled sub-domains (`sub_lang`-stratified) for tight CIs. |
| **Custom `--text` single-pass** | **`16–64+` rows × `4,096` tok** (explicit `--rows` / `--seq-len`) | Named domains (`code=`, `math=`, etc.) balance evenly by default (`--domain-weights` overrides; flags `< 8,192` tok). |

**Evaluation volume details:**

- **Default zero-flag split:**
  - Evaluates `12`/domain across the `6` pure-4K standard domains (`17` sub-domains) at `4K` (identical with or without `--no-long`).
  - Adds `3`/sub-domain across the `4` `long_context` sub-domains (`long_agentic_swe`, `long_code_trees`, `long_papers`, `long_qa_synthesis`) at `16K`.
- **OOM fallback & sharding:** Pass `--no-long` to skip the `16K` pass (or let CUDA OOM fall back cleanly to `4K`), and pass `--gpus auto` to shard across multiple GPUs bit-exactly.
- **Why `--preset full` matters:** High-confidence flips are rare on strong quants (`< 1` in `10,000` confident tokens), so `--preset full` gives tight per-sub-domain CIs.

### Unpacked Single-Doc Scoring, Token Masking, and Teacher BF16 Noise Floor

- **Unpacked single-document rows (no cross-document stitching):**
  - `fitq eval` never stitches unrelated documents into one sequence.
  - Each row holds a single document or conversation, right-padded and attention-masked cleanly so recurrent/DeltaNet/SSM and attention states never bleed across unrelated prompts.
- **Assistant-only token masking (`--kl-mask {auto,off}` & `--score-tokens {auto,assistant,all}`, both default `auto`):**
  - On chat, tool-use, and reasoning rows (`messages` / `conversations` / Q&A), `auto` masks user/system prompts and scores **assistant reply tokens only**.
  - Includes thinking traces and aligns `enable_thinking` to whether the record contains reasoning.
  - On plain prose/code rows, scores all valid tokens; pass `--kl-mask off` (or `--score-tokens all`) to score every token for apples-to-apples comparison against older receipts.
- **8-bit rotated activations by default (`--activation a8`):**
  - Defaults to FITQ's reference **`a8`** route (`FORMAT.md` §9.2): applies stored input Hadamard rotations and per-token symmetric `INT8` activations across dense, MoE, and `lm_head`.
  - Pass `--activation a16` to evaluate weights alone with 16-bit activations and isolate activation vs. weight error.
- **Opt-out Teacher BF16 noise floor (on by default; `--no-teacher-noise` to skip):**
  - While each original BF16 layer is loaded on GPU (zero extra disk reads), `fitq eval` compares the **unquantized BF16 model against itself** at `bs=1` vs. the eval batch size.
  - Uses a domain-stratified subset (`--teacher-noise-rows 12` on the `4K` pass plus `4` long rows when the `16K` pass runs with `bs >= 2`, configurable).
  - Prints both raw KL and the **`quant / floor` ratio** overall and per domain so intrinsic BF16 batch-ordering drift is never misread as quantization error.
  - Dense transformers show a tiny BF16 floor (`~0.001–0.002` KL); deep recurrent / Gated-DeltaNet + hyper-connection models can show `4×–10×` higher floor (`~0.006–0.023` KL).
- **Use genuinely long documents for `--seq-len > 2048`:** Supply full source repositories, books, or long transcripts when testing at `8K–64K`.
- **GPU-accelerated decode & VRAM-aware batch scaling:**
  - Unpacks trellis weights and MoE expert batches on GPU, prefetches the next layer in the background, and caches repeated physical layers on looped models within a host-RAM budget.
  - Keeps hidden states on GPU when VRAM allows and prints position-bucketed KL (`0-2K`, `2K-8K`, `8K-16K`, etc.).
  - Auto-scales `--batch-size` by free VRAM (up to `32K` tokens/step on `>= 48 GiB`, `16K` on `>= 24 GiB`, `8K` below, with automatic OOM halve-and-retry).
  - For tight A/B comparisons across different GPU sizes, pass an explicit `--batch-size` (e.g. `--batch-size 4`) so BF16 GEMM tiling matches exactly.
- **Practical ceiling (`2K–64K` vs. `128K–1M`):**
  - Because `fitq eval` runs stateless PyTorch layers without a KV cache, standard attention typically reaches `32K–64K` on 1 GPU (`S × S` masks or eager attention cap lower).
  - For **true `128K–1M` long-context evaluation** (needle-in-a-haystack, long-document recall), evaluate through your serving engine (such as TensorFold).
  - Use a serving engine as well for **live serving checks** (quantized KV caches, engine kernel correctness, multi-turn generation, or coding benchmarks).

### How to Read the Metrics (Plain English)

- **Forward KL divergence (mean, nats/token) & `quant / BF16 floor` ratio:**
  - Gold-standard measure of distribution drift from the original model (`0.0000` = identical; lower is better). Always read raw KL alongside the Teacher BF16 floor:
  - **Strong high-bit quant (`4.5–5.0+ bpw`):** Typically **`~1.2×–2.5×`** of the model's BF16 floor.
    - Raw KL is `~0.004–0.015` on standard attention models, or `~0.025–0.045` on deep recurrent / DeltaNet + hyper-connection models (whose BF16 floor is itself `~0.015–0.023`).
  - **Balanced mid-bit quant (`3.5–4.0 bpw`):** Typically **`~2.5×–5×`** of the BF16 floor (very strong daily-driver quality).
  - **Small models (`0.6B–3B`) or aggressive `< 3.0 bpw` budgets:** Naturally carry higher KL because each weight holds more capacity.
- **Row KL spread (`median` / `worst_row`):** Shows whether error is uniform across documents or concentrated in one outlier row or domain.
- **Top-1 / Top-5 agreement:** How often the quantized #1 next-token choice matches the original #1 choice (and how often the original's #1 stays in the quantized top-5).
- **High-confidence flips (`p ≥ 0.90`):**
  - Practical sanity check: when the original model is `≥ 90%` confident (syntax, variable names, facts, JSON punctuation), how often does the quantized model disagree?
  - Strong quants stay very low relative to the model's BF16 floor (often `< 0.05%–0.15%`, and `0.00%–0.03%` on code/math/structured domains).
- **Perplexity (`orig` vs. `quant`):**
  - Lower is better; `+0.2%` to `+2%` relative delta is typical for strong quants, while a sudden `+10%+` jump signals broken calibration or an overly aggressive bit budget.
- **In-sample overlap warning:**
  - FITQ records compact hashes of whitespace-normalized calibration documents in `manifest.json` and `fitq_stats.json` (zero binary format change).
  - On any document overlap — or if the same packed calibration file SHA-256 is passed to `fitq eval` — FITQ sets `in_sample_warning: true`, logs overlap count/domains, and warns loudly.

---

## 7. Quick Reference & Troubleshooting

### Most-Used `fitq quantize` Flags

| Flag | Default | Meaning |
|---|---|---|
| `--model` | *(required)* | Local HF model dir or Hub repo ID |
| `--out` | *(required)* | Output FITQ model folder |
| `--bpw` / `--target-gb` / `--vram` / `--bits` | *(pick one)* | Size or hardware target (`--vram` needs `--context`; supports comma-separated lists like `--vram 32G,24G`) |
| `--parallel` | auto (`tp` scalar, `pp` comma-list) | Multi-card layout for `--vram` planning: `tp` (tensor parallel) \| `pp` (prints `VLLM_PP_LAYER_PARTITION`) |
| `--text` | Bundled 7-domain corpus (offline) | Calibration source (repeatable; `.jsonl`/`.jsonl.gz`, `.txt`/`.txt.gz`, dir, `cat=path`, `hf:...`) |
| `--quality` | `max` | Quality preset: `max` *(default, two-sided + 2x + sensitivity)* \| `standard` *(two-sided + 1x)* \| `fast` *(one-sided)* |
| `--effort` | `2x` (`max`), `1x` (`standard`/`fast`) | Trellis search effort override: `1x`, `2x` (asymmetric per-code max effort), or `keep<N>` |
| `--gpus` | single `cuda` | `auto` (all visible GPUs) or comma-separated IDs (e.g. `0,1,2,3`) |
| `--cards` | `1` | Serving GPU count (for VRAM planning; checkpoints are multi-node TP safe by default) |
| `--single-node` | off | Opt-in uncapped wide input Hadamard blocks on row-parallel inputs for 1–2 node deployments |
| `--context` / `--users` / `--kv-dtype` | `None` / `1` / `bf16` | Serving context window, concurrency, and KV cache dtype (`bf16` or `q8`) |
| `--reserve` | `2.0GiB` | Per-card VRAM safety reserve (raise to leave extra room for on-GPU prompt/prefix caches) |
| `--vision` | `int8` | VLM vision tower mode: `int8` \| `exact` \| `omit` |
| `--embedding` | `int8row` | Token embedding storage: `int8row` *(default, per-row int8)* \| `exact` *(uncompressed as shipped)* |
| `--table` | `int8row` | Host-side lookup table width (e.g. PLE/Engram tables): `int8row` *(default)* \| `t4` \| `t6` \| `exact` |
| `--role-widths` | *(none)* | Constrain allowed FITQ codes per tensor role (e.g. `lm_head=plain8,experts_down=t3..t4`; also on `fitq plan`) |
| `--mtp` | `keep` | Built-in Multi-Token Prediction (MTP) drafting block: `keep` (default, packed4) \| `omit` |
| `--pack-mode` | `single-doc` | Calibration row packing: `single-doc` *(default, zero cross-doc seams)* \| `pack` *(faster stitched packing)* |
| `--calib-rows` / `--seq-len` | auto (omit) / `2048` | Calibration shape (`--seq-len auto` & `--sensitivity-max-tokens auto` expand for sparse-attention models; details below) |
| `--preserve-thinking` | auto | Control reasoning/thinking rendering during text ingest |
| `--coverage-rows` | auto (omit) | Explicit extra MoE coverage pool rows (omitting auto-scales from expert count, `top_k`, and hidden size) |
| `--no-coverage-pad` | off (auto-pad ON) | MoE only: refuse instead of topping up missing coverage rows from bundled `default_calib` when `--text` is short |
| `--no-stitch` | off | With `--pack-mode pack`: refuse stitched multi-doc rows (require 100% unbroken single-document windows) |
| `--allow-lowbit` | off | Required to place `> 1B` weights at `2.0` or `2.5` bits (also on `fitq plan`, default off to match `fitq quantize`) |
| `--trust-remote-code` | off | Allow custom Hub modeling/tokenizer code |
| `--model-settings` | auto | Explicit custom model settings JSON path |
| `--work` / `--keep-work` | `<out>.work` / off | Scratch directory location and retention toggle |
| `--low-disk` | off | Delete each `work/layers/*.pt` right after copying into `model.fitq` (incompatible with `--keep-work`) |
| `--offload-experts` | `auto` | Within-layer MoE expert CPU offload: `auto` (when routed experts exceed GPU headroom) \| `always` \| `never` |
| `--expert-source` | `auto` | Offloaded expert host storage on POSIX: `auto` *(uses shared `mmap` when offloading)* \| `mmap` \| `copy` |
| `--offload-expert-chunk` | auto (`<= 4 GiB`) | Routed experts per GPU transfer chunk when `--offload-experts` is active |
| `--dry-run` | off | Validate inputs and print stage plan JSON without running |

**Detailed `fitq quantize` flag notes:**

- **`--quality` modes:**
  - `max` *(default)*: Two-sided `H_in` + `H_out`, asymmetric `2x` effort, fast 32-row KL sensitivity & auto-scaled MoE routing pass.
    - Resolves cleanly to fixed-width two-sided + `2x` effort with `--bits`/`--width-map`.
  - `standard`: Two-sided `H_in` + `H_out`, `1x` effort, no sensitivity scan.
  - `fast`: One-sided `H_in` only, `1x` effort.
- **`--effort 2x` per-code beam sizes:** `t2=2048`, `t2p5=1024`, `t3=512` (constrained), `t3p5`–`t6=1024` (dense) / `512` (routed).
- **`--calib-rows` auto-selection:** Omitting `--calib-rows` auto-selects `256` for dense `max` *(default)*, and `128` for dense `standard`/`fast` and MoE base rows.
- **`--low-disk` caveat:** Disables crash-resume during final assembly and is incompatible with `--keep-work`.

### Most-Used `fitq eval` Flags

| Flag | Default | Meaning |
|---|---|---|
| `--orig` / `--quant` | *(required)* | Original BF16 HF model and quantized FITQ model folder |
| `--text` | Bundled v4 7-domain eval set | Held-out eval text (repeatable; unpacked single-doc rows) |
| `--preset` | *(none)* | Eval preset (mutually exclusive with `--rows`): `full` (`420` rows: `340@4K + 80@16K`, `20`/sub-domain; default `84` rows) |
| `--rows` / `--seq-len` | dual-pass `72@4K + 12@16K` (bundled) / `72@4096` (custom) | Explicit `--rows` or `--seq-len` runs a single pass with the specified row count / max token length |
| `--no-long` | off | Skip `16K` `long_context` pass (runs `6` pure-4K domains / `17` sub-domains: `72` rows default, `340` with `--preset full`) |
| `--gpus` | single device | Bit-exact multi-GPU row sharding: `auto` (all visible GPUs) or comma-separated IDs (e.g. `0,1,2,3`) |
| `--kl-mask` | `auto` | `auto` (assistant-only KL on chat rows, all tokens on raw prose/code) \| `off` (score all tokens) |
| `--score-tokens` | `auto` | `auto` (assistant tokens on chats, all tokens on raw text) \| `assistant` \| `all` |
| `--activation` | `a8` | `a8` (FITQ rotated INT8 activations, default) \| `a16` (weights only, 16-bit activations) |
| `--sim-tp` | `1` | Simulate serving-faithful `TP=N` per-rank `a8` activation quantization across row-parallel projections (`1` = single-rank) |
| `--no-teacher-noise` | off (floor ON) | Skip the unquantized BF16 `bs=1` vs. batch noise-floor reference pass |
| `--teacher-noise-rows` | `12` | Domain-stratified row count for Teacher BF16 noise-floor check (`+4` long rows when `16K` runs with `bs >= 2`) |
| `--batch-size` | auto | Explicit batch size for exact cross-GPU A/B reproducibility |
| `--domain-weights` | equal | Domain sampling weights (e.g. `chat=1,code=1,math=1,...`) |
| `--dump-flips` | *(optional)* | Write per-flip JSONL (`doc_id`, `domain`, `sub_domain`, `pos`, margins, KL, top-1 IDs) for every high-confidence flip |
| `--out` | *(optional)* | Save full machine-readable `fitq-eval/1` JSON report to a file |
| `--json` | off | Print the JSON report to stdout instead of the formatted table |

**Detailed `fitq eval` flag notes:**

- **`--preset full` breakdown:** `340` rows @ `4K` + `80` rows @ `16K` = `420` rows (`20`/sub-domain across all `21` sub-domains); omitting `--preset` defaults to `72` @ `4K` + `12` @ `16K` = `84` rows.
- **`--gpus` single-GPU behavior:** Single-GPU specs run in-process with zero subprocess overhead.

### Common Issues & Fixes

| Symptom | Cause | Fix |
|---|---|---|
| `refused: >1B weights at 2/2.5 bits` | Safety guard for aggressive low-bit plans | Add `--allow-lowbit` (and prefer `--quality max` + custom `--text`). |
| `router class ... is not known` | Brand-new MoE router not yet in `ROUTER_FUNCTIONS` | See [Scenario 8 (Tier 4)](#scenario-8--brand-new-or-unfamiliar-models-the-4-support-tiers) & [`CONTRIBUTING.md`](../CONTRIBUTING.md); register via `@register_router` in `fitq/convert/families/`. |
| `ninja is required to load C++ extensions` | `ninja` binary not on `PATH` | Reinstall with `pip install -e ".[cuda]"` (FITQ auto-discovers `ninja.BIN_DIR` when installed). |
| Resume refused (`signature mismatch`) | Changed flags, bit budget, or `--text` with an existing `<out>.work` | Re-run with the exact original arguments to resume, or point `--out` / `--work` to a new directory. |
| Out of host RAM during `hout` (output-sensitivity pass) | Too many calibration rows buffered on CPU | Reduce `--calib-rows` (e.g. `64`) or `--seq-len` (e.g. `1024`), or use `--quality fast`. |
| High KL or high-confidence flips on `fitq eval` | Too few bits for model size, or mismatched calibration text | Increase `--bpw` by `0.3–0.5`, ensure `--quality max` (default) is active, and supply domain-matched `--text`. |

---

## 8. Plain-English Glossary

- **`H_in` (input Hessian):** Measures which *input* channels to a linear layer are most active on your calibration text (`E[x x^T]`). Always computed during conversion.
- **`H_out` (output sensitivity / `hout`):**
  - Measures which *output* channels of a layer matter most to the model's final next-token predictions, computed via a backward pass.
  - Enabled in `--quality standard` and `max`; skipped in `--quality fast`.
- **One-sided vs. Two-sided rounding:**
  - **One-sided:** Compensates quantization error using input activations (`H_in`) only (`--quality fast`).
  - **Two-sided:** Weights errors on *both* inputs (`H_in`) and outputs (`H_out`), improving accuracy at low bit-widths (`--quality standard` / `max`).
- **LDLQ:**
  - Block error-feedback rounding (the same family as GPTQ).
  - After quantizing each 16-column block of weights, remaining columns are adjusted to cancel out the rounding error along high-importance directions.
- **Hadamard rotation:** An exact orthogonal sign-flip + Walsh–Hadamard transform applied before quantization to spread outlier weights evenly across rows and columns.
- **Trellis codes (`t2`–`t6`):**
  - FITQ's seven packed matrix formats (`2.0`, `2.5`, `3.0`, `3.5`, `4.0`, `5.0`, `6.0` bits/weight).
  - Decode 4 `INT8` weights per step with pure 32-bit integer arithmetic and zero lookup tables.
- **`plain8` / `int8row` / `exact`:** Higher-precision storage kinds used for sensitive tensors:
  - `plain8`: Rotated 8-bit matrices like `lm_head`.
  - `int8row`: 8-bit per-row tables like token embeddings and vision projections.
  - `exact`: Unmodified norms, routers, and tiny gates.
- **Coverage pool (`--coverage auto`):** Extra calibration rows streamed automatically on MoE models so rarely-routed experts see enough tokens to get reliable statistics.
- **Universal multi-node TP (default) / `--single-node`:**
  - By default, row-parallel inputs (`o_proj`, `out_proj`, `down_proj`, expert `down`) cap Hadamard blocks at `128` for multi-node TP compatibility out of the box.
  - Pass `--single-node` to opt into uncapped wide blocks on cut inputs.
- **MTP (Multi-Token Prediction):**
  - A built-in speculative drafting block shipped inside some base checkpoints.
  - `--mtp keep` quantizes and includes it by default; `--mtp omit` optionally drops it when using a standalone drafter.
- **PLE / Engram tables:** Large n-gram embedding lookup tables used by certain architectures (such as Qwen3.8-Flash-Next and DeepSeek-V4.1) that live in host RAM rather than GPU VRAM.
- **High-confidence token flips:** In `fitq eval`, how often the quantized model picks a different top token when the original BF16 model was `≥ 90%` confident.
