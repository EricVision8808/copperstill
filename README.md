# copperstill

Distill **`Qwen/Qwen3.5-4B`** (4.66B BF16, Apache-2.0, hybrid Gated DeltaNet + Gated Attention) to rival **`Qwen/Qwen4-35B-A3B`** on coding, math reasoning, and agentic tool use — built to run on a **single Colab A100-80GB High-RAM GPU** (\$0 teacher API spend) and deploy locally under **3.5 GB (`Q4_K_M` GGUF)** on a 16 GB laptop.

## Architecture & Pipeline

```
Phase 1: Lock Benchmarks (zero leakage) -> Eval Qwen4-35B-A3B & Qwen3.5-4B baselines
Phase 2: Curate MIT/Apache-2.0 prompts (exact + 8-gram dedup) -> Teacher thinking trajectories -> Verifier rejection sampling
Phase 3: Full-param BF16 SFT (transformers.Trainer, vision frozen) -> Verifiable GRPO (chunked logprobs, LoRA ref) -> Promote best (max 3 rounds, 80% compute cap)
Phase 4: Merge -> convert_hf_to_gguf.py -> Quantize Q4_K_M (<3.5 GB), Q6_K, Q8_0 -> Sanity eval
```

### Key Qwen3.5 / Qwen4 Engineering Details
- **Zero teacher API cost on Colab A100 High-RAM:** Serves `unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_XL` (~36.2 GB split GGUF with `per_layer_token_embd=CPU` engram table offload into host RAM) using `llama-server` built for CUDA `sm_80` with `--backend-sampling` (**2–3× faster** throughput vs CPU sampling).
- **Correct checkpoint class:** Always loads/saves student weights as `Qwen3_5ForConditionalGeneration` (preserving `model.language_model.layers.*` and `model.visual.*`) for full `vLLM` and `llama.cpp` GGUF conversion compatibility.
- **Avoids `trl#6483`:** Uses `transformers.Trainer` directly with assistant-only loss masking (`-100` on prompt tokens).
- **Hybrid DeltaNet + Attention LoRA:** Targets both Gated DeltaNet (`in_proj_qkv`, `in_proj_z`, `in_proj_b`, `in_proj_a`, `out_proj`) and standard attention/MLP projections when using LoRA (SFT fallback or GRPO).
- **Memory-safe 248K-vocab GRPO:** Computes token log-softmax in 256-token chunks and reuses the frozen SFT checkpoint via `model.disable_adapter()`.

## Benchmark Results *(Phase 1 baselines locked; training in progress)*

| Model | HumanEval+ | MBPP+ | MATH-500 | GSM8K | tool_eval_50 | Macro Avg | Size (GB) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Qwen/Qwen4-35B-A3B` (teacher, UD-Q4_K_XL) | 90.2% | 73.3% | 88.8% | 93.4% | 100.0% | 89.1% | 36.2 GB (split) |
| `Qwen/Qwen3.5-4B` (student base, BF16) | 87.2% | 70.9% | 36.6% | 70.9% | 100.0% | 73.1% | 8.7 GB (GGUF) |
| `copperstill` (BF16) | — | — | — | — | — | — | ~9.3 GB |
| `copperstill` (`Q4_K_M` GGUF) | — | — | — | — | — | — | < 3.5 GB |

## Zero-Leakage Protocol

- All 5 evaluation suites (`evalplus/humanevalplus`, `evalplus/mbppplus`, `HuggingFaceH4/MATH-500`, `openai/gsm8k`, and local `eval/tool_eval_50.jsonl`) are hashed and fingerprinted by `eval/lock_benchmarks.py` **before** prompt curation.
- `data/curate_prompts.py` refuses to run unless `eval/locked_fingerprints.json.gz` exists and rejects any sample matching a normalized SHA-256 exact hash, 8-gram containment ≥ 0.25, or ≥ 3 consecutive matching 8-grams.

## Reproducing on a Single Colab A100 High-RAM GPU

```bash
# 1. Bootstrap environment & build llama.cpp (sm_80)
bash colab/setup_colab_env.sh

# 2. Run fast smoke validation first
python3 colab/run_pipeline.py --phase all --smoke --skip-hf

# 3. Run full pipeline (Phases 1-4, stops training at 80% of 12h cap)
python3 colab/run_pipeline.py --phase all --skip-hf --work-dir /content/drive/MyDrive/copperstill_staging
```

Run local CPU unit tests:

```bash
python3 -m unittest discover -s tests -v
```

## Running the Quantized Model on a 16 GB Laptop

### `llama.cpp`
```bash
./llama-server -m copperstill-Q4_K_M.gguf -c 16384 -ngl 99 --jinja --temp 0.6 --top-p 0.95 --top-k 20
```

### `ollama`
```bash
ollama create copperstill -f Modelfile && ollama run copperstill
```
*(Hugging Face publishing is currently skipped via `--skip-hf`; weights/datasets will be pushed to Hub once enabled.)*

## Repository Layout

- `configs/copperstill.yaml` — Model, budget, distillation, SFT, GRPO, and quantization config
- `eval/` — Benchmark locking, exact+8-gram deduplication, verifiers, `tool_eval_50.jsonl`, and evaluator
- `data/` — Prompt curation (MIT/Apache-2.0), resumable teacher generator, and rejection sampling
- `train/` — `Qwen3_5ForConditionalGeneration` loader, assistant-masked SFT, chunked GRPO/DPO, and iteration controller
- `quantize/` — Adapter merge, GGUF conversion/quantization, `<3.5 GB` check, and sanity eval
- `colab/` — Colab A100 bootstrap script, `llama-server` lifecycle manager, and resumable pipeline runner
- `tests/` — Fast offline unit tests
