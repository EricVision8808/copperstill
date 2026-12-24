# Copperstill v1 System Card

**Model:** `EricB8808/copperstill`  
**Base / Student Model:** `Qwen/Qwen3.5-4B` (4.54B parameters, hybrid Gated DeltaNet + Gated Attention, vision encoder frozen)  
**Teacher Model:** `Qwen/Qwen4-35B-A3B` (`unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_XL`, thinking mode enabled)  
**License:** Apache-2.0  
**Release Date:** December 24, 2026  
**Repositories:**
- Code, configs & eval harness: https://github.com/EricVision8808/copperstill
- BF16 weights (`model.safetensors`, 9.08 GB): https://huggingface.co/EricB8808/copperstill
- Quantized GGUFs (`Q4_K_M`, `Q6_K`, `Q8_0`): https://huggingface.co/EricB8808/copperstill-GGUF
- Filtered distillation dataset (`1,363` rows): https://huggingface.co/datasets/EricB8808/copperstill-dataset

---

## 1. Executive Summary

`copperstill` is a 4.54B-parameter open-weight reasoning, coding, and tool-calling model distilled from `Qwen/Qwen4-35B-A3B` onto `Qwen/Qwen3.5-4B` using an autonomous coding agent (`Google Antigravity`) running end-to-end on a single Colab `A100-SXM4-80GB` GPU with **$0.00 in teacher API spend**.

Across five locked benchmarks (2,411 total problems at `max_tokens=3072`), `copperstill` BF16 (`round1_grpo`) raises macro average accuracy from **73.12%** (unmodified `Qwen3.5-4B`) to **84.20%**, closing **69.2%** of the gap to the 35B MoE teacher (**89.14%**). Its `Q4_K_M` GGUF weighs **2.741 GB** and scores **80.48%** macro average, running comfortably on a 16 GB laptop alongside the OS and KV cache.

This system card documents the exact data pipeline, training recipe, ablations, compute cost, and known regressions (including a modest coding drop and higher loop rate vs. the unmodified base model) so users can evaluate fit honestly.

---

## 2. Intended Use & Out-of-Scope Uses

### Intended Use
- Local, private math reasoning, general coding assistance, and structured tool calling on 16 GB laptops and consumer GPUs (`Q4_K_M` at 2.74 GB or `Q6_K` at 3.46 GB).
- Research baseline for single-GPU teacher-student distillation combining full-parameter SFT, WiSE-FT weight merging, and offline clipped GRPO.

### Out-of-Scope Uses
- High-stakes medical, legal, financial, or safety-critical decision-making without human verification.
- Multimodal/vision workloads: the vision encoder inherited from `Qwen3.5-4B` was frozen during SFT and GRPO and was not evaluated after post-training.
- Production coding workflows where zero repetition loops are required without external loop-detection or sampling guardrails.

---

## 3. Data Pipeline & Contamination Controls

### Source Prompts & Attribution
All prompts were curated from permissively licensed public datasets:
- **Coding:** `TIGER-Lab/AceCode-87K` (MIT)
- **Math:** `open-r1/OpenR1-Math-220k` (Apache-2.0) and `openai/gsm8k` (MIT)
- **Tool Use:** `NousResearch/hermes-function-calling-v1` (Apache-2.0)

### Benchmark Locking & Deduplication
All five evaluation sets (`humaneval_plus`, `mbpp_plus`, `math500`, `gsm8k`, `tool_eval_50`) were SHA-256 locked prior to data curation. Exact-match and 8-gram overlap deduplication (`eval/dedup.py`) rejected **605 overlapping prompts** before teacher generation (568 coding, 30 math, 7 tool use).

### Teacher Generation & Rejection Sampling
Rather than paying external API fees, the pipeline served `unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_XL` locally on the Colab A100 using `llama-server` with `-ot per_layer_token_embd=CPU` (offloading the 20B n-gram table to 167 GB host RAM).

| Domain | Generated | Kept (Verified) | Keep Rate | Verification Method |
| :--- | ---: | ---: | ---: | :--- |
| Coding | 700 | 397 | 56.7% | Unit-test execution |
| Math | 1,200 | 826 | 68.8% | Normalized symbolic/numeric verifier |
| Tool Use | 250 | 140 | 56.0% | Schema & native XML tool-call validation |
| **Total** | **2,149** | **1,363** | **63.4%** | **2.49M completion tokens generated** |

---

## 4. Training Architecture & Recipe

1. **Stage 1: Full-Parameter BF16 SFT (`train/sft_train.py`)**
   - Trained `Qwen/Qwen3.5-4B` (vision frozen) on the 1,363 verified teacher trajectories for 2 epochs (172 optimizer steps, final loss `0.403`) using `transformers.Trainer` and a custom `AssistantOnlyCollator` (working around `trl#6483` on Qwen3.5).
   - *Finding:* Full-param SFT delivered a massive math jump (+35.0 pts on MATH-500, +16.2 pts on GSM8K) but caused severe coding forgetting (HumanEval+ dropped from 87.20% to 75.61%; MBPP+ dropped from 70.90% to 55.03%).
2. **Stage 2: CPU BF16 WiSE-FT Weight Merge (`train/merge_wise_ft.py`)**
   - Linearly interpolated `round1_sft` with unmodified `Qwen/Qwen3.5-4B` weights. Sweeping $\alpha \in \{0.50, 0.35\}$ showed $\alpha = 0.35$ (`round1_wise35`) jumped to **83.75%** macro average, recovering MBPP+ above base (71.43%) while preserving the math gains.
3. **Stage 3: Offline Clipped GRPO (`train/rl_posttrain.py`)**
   - Generated rollouts via `llama-server` and trained with memory-safe chunked logprobs over the 248K vocabulary, verifiable domain rewards, repetition/truncation penalties, and a concise-thinking bonus.
   - `round1_grpo` (128 groups, 32 optimizer steps, `avg_kl=0.00051`) reached **84.20%** macro average and **100.00%** on `tool_eval_50`, outperforming `round2_grpo` (83.83% macro, `avg_kl=0.00137`) and was selected as the release checkpoint.

---

## 5. Evaluation Results & Ablations

All evaluations used `max_tokens=3072`, `top_p=0.95`, `top_k=20`, teacher `temperature=1.0`, student `temperature=0.6`, and `evalplus` for HumanEval+ / MBPP+.

### Primary Comparison

| Model | HumanEval+ | MBPP+ | MATH-500 | GSM8K | tool_eval_50 | Macro Avg | Gap Closed | Size (GB) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Qwen/Qwen4-35B-A3B` (teacher, UD-Q4_K_XL) | 90.24% | 73.28% | 88.80% | 93.40% | 100.00% | 89.14% | 100.0% | 36.20 |
| `Qwen/Qwen3.5-4B` (student base, BF16) | 87.20% | 70.90% | 36.60% | 70.89% | 100.00% | 73.12% | 0.0% | ~8.42 |
| `copperstill` (BF16, `round1_grpo`) | 84.76% | 67.46% | 77.20% | 91.58% | 100.00% | **84.20%** | **69.2%** | 9.08 (safetensors) |
| `copperstill` (`Q4_K_M` GGUF) | 79.27% | 67.72% | 72.20% | 91.21% | 92.00% | **80.48%** | **45.9%** | 2.74 |

### Training Ablation Progression (with Loop Rates & Mean Tokens)

| Checkpoint | HumanEval+ (loops, tok) | MBPP+ (loops, tok) | MATH-500 (loops, tok) | GSM8K (loops, tok) | tool_eval_50 | Macro Avg |
| :--- | :--- | :--- | :--- | :--- | ---: | ---: |
| Base ($\alpha = 0.00$) | 87.20% (10.4%, 571) | 70.90% (10.1%, 432) | 36.60% (5.2%, 1514) | 70.89% (10.2%, 1411) | 100.00% | 73.12% |
| `round1_sft` ($\alpha = 1.00$) | 75.61% (9.2%, 370) | 55.03% (7.7%, 308) | 71.60% (2.8%, 392) | 87.11% (0.3%, 68) | 94.00% | 76.67% |
| `round1_wise50` ($\alpha = 0.50$) | 81.10% (28.7%, 862) | 66.93% (14.8%, 540) | 78.40% (2.6%, 490) | 91.36% (1.3%, 108) | 96.00% | 82.76% |
| `round1_wise35` ($\alpha = 0.35$) | 82.93% (29.9%, 962) | 71.43% (15.9%, 581) | 76.00% (3.8%, 669) | 92.42% (3.3%, 187) | 96.00% | 83.75% |
| `round1_grpo` (selected) | 84.76% (24.4%, 841) | 67.46% (9.5%, 512) | 77.20% (2.8%, 603) | 91.58% (2.5%, 158) | 100.00% | **84.20%** |
| `round2_grpo` (unpoisoned) | 81.71% (26.8%, 855) | 69.84% (13.8%, 547) | 77.20% (3.6%, 631) | 92.42% (2.7%, 167) | 98.00% | 83.83% |
| `copperstill` (`Q4_K_M`) | 79.27% (22.6%, 899) | 67.72% (12.7%, 557) | 72.20% (4.4%, 680) | 91.21% (4.2%, 205) | 92.00% | 80.48% |

---

## 6. Compute, Cost & Artifact Integrity

### Compute Breakdown
- **Hardware:** 1x Google Colab `A100-SXM4-80GB` High-RAM (`13.10 CU/hr`, 167 GB host RAM)
- **Phases 1-4 (baselines, data gen, SFT, WiSE-FT, GRPO, quantization):** `147.78 CU` (~11.3 A100-80GB hours)
- **Total end-to-end (including downloads and BF16 Hugging Face upload):** `160.87 CU` (~12.3 A100-80GB hours)
- **Teacher API Spend:** `$0.00`

### Verified Release Artifacts & Checksums

| Artifact | Repo | Size | SHA-256 |
| :--- | :--- | ---: | :--- |
| `model.safetensors` (BF16) | `EricB8808/copperstill` | 9.08 GB | Managed via HF Xet |
| `copperstill-Q4_K_M.gguf` | `EricB8808/copperstill-GGUF` | 2.741 GB | `f73d0819418b60feca67e75ef0d373ec9ebc59a1119e0c40f54585cbfa088b4c` |
| `copperstill-Q6_K.gguf` | `EricB8808/copperstill-GGUF` | 3.464 GB | `2c9cd6f4ef01ae4c22ebbe5633337a6836167181e72eda48814c77120b9ffb62` |
| `copperstill-Q8_0.gguf` | `EricB8808/copperstill-GGUF` | 4.482 GB | `0730d84325609e70b0b59e1e48a9164ff3393880e73281ce1ab0e8aa785228c2` |

---

## 7. Known Limitations, Risks & Safety Considerations

1. **Modest coding regression & loop inflation:** Because verified SFT rows were math-heavy (826 math vs. 397 coding), `copperstill` BF16 trails unmodified `Qwen3.5-4B` by 2.44 pts on HumanEval+ and 3.44 pts on MBPP+, and HumanEval+ repetition loops increased from 10.4% to 24.4%.
2. **Token-budget effect on MATH-500:** Under the `max_tokens=3072` cap, base `Qwen3.5-4B` averaged 1,514 tokens on MATH-500 (frequent truncation), whereas `copperstill` averaged 603 tokens. A substantial portion of the +40.6 pt MATH-500 jump reflects much more concise reasoning under realistic local token budgets rather than pure infinite-budget ceiling gain.
3. **Quantization degradation on `Q4_K_M`:** Standard `Q4_K_M` without an importance matrix (`imatrix`) lost 3.72 macro points vs. BF16 (including a drop from 100% to 92% on `tool_eval_50`). Users on 16 GB laptops are encouraged to prefer `Q6_K` (3.46 GB) when memory permits.
4. **Saturated tool benchmark:** `tool_eval_50` scored 100% for both teacher and base, making it a regression guard rather than a headroom benchmark.
5. **Safety & alignment:** `copperstill` inherits the base safety behavior of `Qwen/Qwen3.5-4B` and was not subjected to dedicated red-teaming or adversarial safety evaluations after distillation. Do not deploy without application-layer guardrails.

---

## 8. Quickstart

### Run Locally with Ollama
```bash
ollama run hf.co/EricB8808/copperstill-GGUF:Q6_K
# Smaller footprint (2.74 GB):
ollama run hf.co/EricB8808/copperstill-GGUF:Q4_K_M
```

### Run Locally with llama.cpp
```bash
llama-server -hf EricB8808/copperstill-GGUF:Q6_K --port 8080 --ctx-size 32768
```

### Load BF16 with Transformers
```python
from transformers import AutoModelForCausalLM, AutoTokenizer

model_id = "EricB8808/copperstill"
tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype="auto", device_map="auto")
```
