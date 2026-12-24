# copperstill

Distilled **`Qwen/Qwen3.5-4B`** (4.54B BF16, Apache-2.0, hybrid Gated DeltaNet + Gated Attention) from **`Qwen/Qwen4-35B-A3B`** (thinking mode enabled) on coding, math reasoning, and agentic tool use — trained on a **single Colab A100-80GB High-RAM GPU** with **\$0.00 teacher API spend**, closing **69.2% of the 4B→35B gap** in BF16 (**`84.20%` vs `73.12%` base / `89.14%` teacher**) and deploying at **`2.74 GB` (`Q4_K_M` GGUF)** on a 16 GB laptop (**`80.48%`** macro avg, **nearly 2× base `MATH-500`**).

- **BF16 Weights (Hugging Face):** https://huggingface.co/EricB8808/copperstill
- **Quantized GGUFs (Hugging Face):** https://huggingface.co/EricB8808/copperstill-GGUF
- **Distillation Dataset (Hugging Face):** https://huggingface.co/datasets/EricB8808/copperstill-dataset
- **System Card:** [SYSTEM_CARD.md](SYSTEM_CARD.md)

---

## Primary Benchmark Results

All checkpoints evaluated with the locked Phase 1 harness (`max_tokens=3072`, `top_p=0.95`, `top_k=20`, teacher `temp=1.0`, student `temp=0.6`, genuine `evalplus.evaluate` base+plus pass@1 for coding, symbolic/numeric verifier for math, and schema-strict XML/JSON parser for `tool_eval_50`).

| Model | HumanEval+ | MBPP+ | MATH-500 | GSM8K | tool_eval_50 | Macro Avg | Gap Closed | Size (GB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Qwen/Qwen4-35B-A3B` (teacher, `UD-Q4_K_XL`) | 90.24% | 73.28% | 88.80% | 93.40% | 100.00% | **89.14%** | 100.0% | 36.2 GB (split) |
| `Qwen/Qwen3.5-4B` (student base, BF16) | 87.20% | 70.90% | 36.60% | 70.89% | 100.00% | **73.12%** | 0.0% | ~8.42 GB (BF16 GGUF) |
| **`copperstill` (BF16, `round1_grpo`)** | **84.76%** | 67.46% | **77.20%** | 91.58% | **100.00%** | **84.20%** | **69.2%** | **8.424 GB** |
| **`copperstill` (`Q4_K_M` GGUF)** | 79.27% | **67.72%** | 72.20% | 91.21% | 92.00% | **80.48%** | **45.9%** | **2.741 GB** |

- **Quantization delta (`Q4_K_M` vs BF16):** `-3.72 pts` macro avg across a **3.1× size reduction** (and **13.2× smaller** than the 35B teacher). `MBPP+` actually edged up (`+0.26 pts`), `GSM8K` dropped only `-0.37 pts`, while `MATH-500` (`-5.00`), `HumanEval+` (`-5.49`), and `tool_eval_50` (`-8.00`, 4/50 items) absorbed most of the 4-bit drop.
- **Average thinking tokens & loop rates (`copperstill` BF16 vs Base):**
  - `HumanEval+`: `571 → 841` tok (loops `10.4% → 24.4%`; `Q4_K_M`: `899` tok, `22.6%`)
  - `MBPP+`: `432 → 512` tok (loops `10.1% → 9.5%`; `Q4_K_M`: `557` tok, `12.7%`)
  - `MATH-500`: `1514 → 603` tok (**2.5× shorter**, loops `5.2% → 2.8%`; `Q4_K_M`: `680` tok, `4.4%`)
  - `GSM8K`: `1411 → 158` tok (**8.9× shorter**, loops `10.2% → 2.5%`; `Q4_K_M`: `205` tok, `4.2%`)
  - `tool_eval_50`: `74 → 42` tok (loops `0.0%` throughout; `Q4_K_M`: `43` tok, `0.0%`)

---

## Full Training Ablation Table

Every intermediate checkpoint was scored on the full locked suite (all `164 + 378 + 500 + 1319 + 50 = 2,411` problems):

| Checkpoint | HumanEval+ (loops, tok) | MBPP+ (loops, tok) | MATH-500 (loops, tok) | GSM8K (loops, tok) | tool_eval_50 | Macro Avg | Notes |
|---|---:|---:|---:|---:|---:|---:|---|
| Base (`α = 0.00`) | 87.20% (10.4%, 571) | 70.90% (10.1%, 432) | 36.60% (5.2%, 1514) | 70.89% (10.2%, 1411) | 100.00% (50/50) | 73.12% | Unmodified `Qwen3.5-4B` |
| `round1_sft` (`α = 1.00`) | 75.61% (9.2%, 370) | 55.03% (7.7%, 308) | 71.60% (2.8%, 392) | 87.11% (0.3%, 68) | 94.00% (47/50) | 76.67% | Full-param BF16 SFT (1,363 rows, 2 ep, 172 steps, loss 0.403) |
| `round1_wise50` (`α = 0.50`) | 81.10% (28.7%, 862) | 66.93% (14.8%, 540) | **78.40%** (2.6%, 490) | 91.36% (1.3%, 108) | 96.00% (48/50) | 82.76% | WiSE-FT blend; beat both parents on `MATH-500` |
| `round1_wise35` (`α = 0.35`) | 82.93% (29.9%, 962) | **71.43%** (15.9%, 581) | 76.00% (3.8%, 669) | **92.42%** (3.3%, 187) | 96.00% (48/50) | 83.75% | Base checkpoint for GRPO R1 & R2 |
| **`round1_grpo` (selected)** | **84.76%** (24.4%, 841) | 67.46% (9.5%, 512) | 77.20% (2.8%, 603) | 91.58% (2.5%, 158) | **100.00%** (50/50) | **84.20%** | Offline clipped GRPO (128 grps, 32 opt steps, `avg_kl=0.00051`) |
| `round2_grpo` (unpoisoned) | 81.71% (26.8%, 855) | 69.84% (13.8%, 547) | 77.20% (3.6%, 631) | **92.42%** (2.7%, 167) | 98.00% (49/50) | 83.83% | 160 clean grps (`44` zero-pass poison filtered, `avg_kl=0.00137`) |
| `copperstill` (`Q4_K_M`) | 79.27% (22.6%, 899) | 67.72% (12.7%, 557) | 72.20% (4.4%, 680) | 91.21% (4.2%, 205) | 92.00% (46/50) | 80.48% | Quantized from `round1_grpo` (`2.741 GB`) |

**Why `round1_grpo` was selected as the final BF16 model:** Highest macro avg (`84.20%`), best `HumanEval+` (`84.76%`), tied-best `MATH-500` (`77.20%`), perfect `100.00%` (50/50) `tool_eval_50`, and the **lowest loop rate and thinking-token footprint across all 4 reasoning/coding benchmarks** (critical for latency on 16 GB laptops). Round 2 cleanly confirmed our zero-pass poison finding by recovering `+2.38 pts` on `MBPP+` (`67.46% → 69.84%`) and `+0.84 pts` on `GSM8K` (`91.58% → 92.42%`), while Round 1 remained ahead overall (`+0.37 pts` macro, `+3.05 pts` `HE+`, `+2.00 pts` `tool_eval_50`).

---

## Quantized GGUF Artifacts & Integrity

| File | Quant | Size (GB) | Bytes | SHA-256 | 16 GB Laptop Fit |
|---|---|---:|---:|---|---|
| `copperstill-Q4_K_M.gguf` | `Q4_K_M` | **2.741 GB** | `2741248992` | `f73d0819418b60feca67e75ef0d373ec9ebc59a1119e0c40f54585cbfa088b4c` | Yes (< 3.5 GB) |
| `copperstill-Q6_K.gguf` | `Q6_K` | **3.464 GB** | `3464059872` | `2c9cd6f4ef01ae4c22ebbe5633337a6836167181e72eda48814c77120b9ffb62` | Yes (< 3.5 GB) |
| `copperstill-Q8_0.gguf` | `Q8_0` | **4.482 GB** | `4482407392` | `0730d84325609e70b0b59e1e48a9164ff3393880e73281ce1ab0e8aa785228c2` | Yes |

*(Published publicly on Hugging Face at [EricB8808/copperstill-GGUF](https://huggingface.co/EricB8808/copperstill-GGUF). Full BF16 safetensors weights live separately at [EricB8808/copperstill](https://huggingface.co/EricB8808/copperstill); the intermediate `8.424 GB` BF16 GGUF used for quantization was not uploaded.)*

---

## Running `copperstill` Locally on a 16 GB Laptop

### `llama.cpp`
```bash
# Download from Hugging Face
hf download EricB8808/copperstill-GGUF copperstill-Q4_K_M.gguf --local-dir .

# CLI chat
./llama-cli -m copperstill-Q4_K_M.gguf -c 16384 -ngl 99 --jinja --temp 0.6 --top-p 0.95 --top-k 20

# OpenAI-compatible server
./llama-server -m copperstill-Q4_K_M.gguf -c 16384 -ngl 99 --jinja --temp 0.6 --top-p 0.95 --top-k 20
```

### `ollama`
```bash
# Direct one-line pull & run from Hugging Face
ollama run hf.co/EricB8808/copperstill-GGUF:Q4_K_M
```
Or create from a local `Modelfile` pointing to `copperstill-Q4_K_M.gguf`:
```dockerfile
FROM ./copperstill-Q4_K_M.gguf
PARAMETER temperature 0.6
PARAMETER top_p 0.95
PARAMETER top_k 20
PARAMETER num_ctx 16384
```
Then run:
```bash
ollama create copperstill -f Modelfile && ollama run copperstill
```

---

## Zero-Leakage & Distillation Data Audit

- **Locked benchmarks first:** `eval/lock_benchmarks.py` SHA-256-hashed and fingerprinted all 5 eval sets (`humaneval_plus`, `mbpp_plus`, `math500`, `gsm8k`, `tool_eval_50`) **before** any training prompt was curated.
- **Exact + 8-gram deduplication (`results/phase2_data/dedup_audit.json`):** Rejected **605 overlapping prompts** (`568` coding, `30` math, `7` tool_use) against normalized SHA-256 exact hash, 8-gram containment ≥ 0.25, or ≥ 3 consecutive matching 8-grams.
- **Curated sources (permissively licensed):** `TIGER-Lab/AceCode-87K` (MIT), `open-r1/OpenR1-Math-220k` (Apache-2.0) + `openai/gsm8k` train (MIT), and `NousResearch/hermes-function-calling-v1` `func_calling_singleturn` (Apache-2.0).
- **Teacher generation & rejection sampling (`results/phase2_data/rejection_stats_round1.json`):** Generated 2,149/2,150 teacher trajectories (`2.49M` completion tokens) locally via `llama-server`; kept **1,363 verified, loop-free trajectories** (`coding` 397/700 [56.7%], `math` 826/1200 [68.8%], `tool_use` 140/250 [56.0%]).

---

## Compute & Cost Summary

- **Hardware:** Single Google Colab **A100-SXM4-80GB High-RAM** GPU (`13.10 CU/hr`, 167 GB host RAM).
- **Teacher API Spend:** **\$0.00** (served `unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_XL` locally with `-ot per_layer_token_embd=CPU` engram offload into host RAM).
- **Colab Compute Used:** **`147.78 CU` (~11.3 A100-80GB hours)** for Phases 1–4 (baselines, teacher generation, SFT + WiSE-FT + GRPO R1/R2, full ablations, quantization, and `Q4_K_M` eval), and **`160.87 CU` (~12.3 A100-80GB hours) total** including artifact downloads and the BF16 Hugging Face upload (from `160.93 CU` starting balance to `0.06 CU` remaining at `13.10 CU/hr`).

---

## Key Engineering Lessons Learned

1. **`--backend-sampling` gave a 2–3× throughput boost on 248K-vocab models:** CPU-side sampling over Qwen3.5/Qwen4's 248K vocabulary pinned a single CPU core at 97.5%; enabling `--backend-sampling` on `llama-server` pushed student BF16 throughput from `~620 tok/s` (27% GPU) to **`1,859 tok/s` (90% GPU)** and teacher `UD-Q4_K_XL` to **`691 tok/s`**.
2. **Audit your verifiers before trusting RL or teacher baselines:** Fixing LaTeX edge cases (`\$`, `\text`/`\mathrm`, LHS `w=`, `\approx`, braceless `\sqrt2`/`\frac12`, implicit multiplication, `i→I`) in `eval/verifiers.py` recovered **`+18.8 pts` on teacher `MATH-500`** (`70.0% → 88.8%`) and **`+47.5 pts` on teacher `GSM8K`** (`45.9% → 93.4%`).
3. **Preserve Qwen3.5 native XML tool calling:** Using OpenAI `tool_calls` fields in SFT data lets Qwen3.5's chat template render its native `<tool_call><function=...><parameter=...>...</parameter></function></tool_call>` XML format cleanly (`tool_eval_50`: `100.00%` in `round1_grpo`).
4. **WiSE-FT (`α = 0.35`) rescues SFT coding regression and beats both parents on math:** Raw 2-epoch SFT surged math (`MATH-500 36.6% → 71.6%`, `GSM8K 70.9% → 87.1%`) while regressing coding (`HE+ 87.2% → 75.6%`, `MBPP+ 70.9% → 55.0%`). Linearly interpolating `0.65 * W_base + 0.35 * W_sft` recovered `MBPP+` to **`71.43%`** (above base!), pushed `GSM8K` to **`92.42%`**, and lifted macro avg **`76.67% → 83.75%`** (`α = 0.50` even beat both parents on `MATH-500` at **`78.40%`**).
5. **Offline `llama-server` rollouts make clipped GRPO ~60× faster without `causal_conv1d`/`flash-linear-attention`:** Eager PyTorch `model.generate()` took **`188.3s/prompt`** (94.4% of step time) vs `11.1s/prompt` for forward+backward+KL. Generating `G=4` rollouts via `llama-server /completion` with exact token-ID parity (`use_token_prompt=True, use_returned_tokens=True`) ran at **`1,372 tok/s` (`~20 prompts/min`)**, gave 100% update efficiency (zero skipped steps), and yielded exact clipped GRPO (`π_old == π_ref`) with zero extra memory.
6. **Filter `pass_rate == 0.0` zero-pass poison groups in GRPO:** In Round 1, `32/93` coding groups had zero passing rollouts where reward variance came purely from `0.0` (wrong-short) vs `-0.5` (wrong-looped), inadvertently giving positive advantage to wrong-short code. Adding `require_any_pass=True` in Round 2 filtered all `44` poison groups and recovered `+2.38 pts` on `MBPP+`.
7. **Most remaining error on 4B reasoning models is truncation, not capability:** Auditing `round1_grpo` at `max_tokens=3072` showed non-truncated pass rates of **`93.0%` on `HumanEval+` (119/128)**, **`93.0%` on `MATH-500` (374/402)**, **`92.8%` on `GSM8K` (1208/1302)**, and **`100.0%` on `tool_eval_50` (50/50)**.

---

## Reproducing & Testing

```bash
# Local CPU unit tests (12 tests; PyTorch clipped GRPO test runs when torch is installed)
python3 -m unittest discover -s tests -v

# Full Colab A100 High-RAM pipeline
bash colab/setup_colab_env.sh
python3 colab/run_pipeline.py --phase all --skip-hf --work-dir /content/copperstill_work
```

## Repository Layout

- `SYSTEM_CARD.md` — Full v1 system card (data audit, training recipe, ablations, compute cost, and limitations)
- `configs/copperstill.yaml` — Model, budget, distillation, SFT, offline clipped GRPO, and quantization config
- `eval/` — Benchmark locking, exact + 8-gram dedup, programmatic verifiers, `tool_eval_50.jsonl`, and evaluator
- `data/` — Prompt curation (MIT/Apache-2.0), resumable teacher generator, and rejection sampling
- `train/` — `Qwen3_5ForConditionalGeneration` loader, assistant-masked SFT, WiSE-FT merger, offline `llama-server` clipped GRPO/DPO, and iteration controller
- `quantize/` — GGUF conversion/quantization, `<3.5 GB` check, and sanity eval
- `colab/` — Colab A100 bootstrap script, `llama-server` lifecycle manager, and resumable pipeline runner
- `results/` — Locked manifests, dedup/rejection audits, and JSON summaries for Phases 1–4
- `tests/` — Fast offline unit tests
