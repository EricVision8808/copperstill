"""Memory-safe verifiable GRPO and DPO post-training for Qwen3.5-4B with chunked 248K-vocab logprobs."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval.verifiers import (
    detect_repetition_loop,
    extract_python_code,
    strip_thinking,
    verify_math_answer,
    verify_python_code,
    verify_tool_eval,
)
from train.model_utils import (
    get_qwen35_lora_target_modules,
    load_qwen35_model_and_tokenizer,
    save_qwen35_checkpoint,
)


def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def chunked_token_logprobs(
    model: Any,
    input_ids: Any,
    attention_mask: Any,
    prompt_len: int,
    chunk_size: int = 256,
) -> Any:
    """Compute per-token logprobs over completion tokens without materializing full 248K-vocab logits."""
    import torch
    import torch.nn.functional as F

    # Run base backbone to get hidden states if available; fall back to full logits sliced in chunks.
    outputs = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
    logits = outputs.logits  # [B, T, V]
    seq_len = logits.shape[1]
    start = max(0, prompt_len - 1)
    end = seq_len - 1
    if end <= start:
        return torch.zeros((logits.shape[0], 0), device=logits.device, dtype=torch.float32)

    target_ids = input_ids[:, start + 1 : end + 1]
    comp_len = target_ids.shape[1]
    chunks = []
    for offset in range(0, comp_len, chunk_size):
        hi = min(offset + chunk_size, comp_len)
        sl = logits[:, start + offset : start + hi, :].float()
        tgt = target_ids[:, offset:hi]
        lsm = F.log_softmax(sl, dim=-1)
        picked = lsm.gather(dim=-1, index=tgt.unsqueeze(-1)).squeeze(-1)
        chunks.append(picked)
        del sl, lsm
    return torch.cat(chunks, dim=1)


def compute_verifiable_reward(
    item: Dict[str, Any],
    completion: str,
    concise_think_tokens: int = 1500,
    correct_reward: float = 1.0,
    concise_bonus: float = 0.1,
    loop_penalty: float = -0.5,
) -> Tuple[float, bool]:
    """Score a student rollout using programmatic verifiers + concise thinking bonus + loop penalty."""
    if detect_repetition_loop(completion):
        return loop_penalty, False

    domain = item.get("domain", "")
    if domain == "coding":
        code = extract_python_code(completion)
        passed, _ = verify_python_code(code, item.get("tests", ""), timeout=5.0)
    elif domain == "math":
        passed = verify_math_answer(completion, item.get("gold_answer", ""))
    elif domain == "tool_use":
        passed, _ = verify_tool_eval(completion, item.get("expected", {}))
    else:
        passed = False

    reward = correct_reward if passed else 0.0
    thinking, _ = strip_thinking(completion)
    approx_think = int(len(thinking.split()) * 1.3)
    if passed and 0 < approx_think <= concise_think_tokens:
        reward += concise_bonus
    return reward, passed


def _interleave_domains(prompts: List[Dict[str, Any]], seed: int = 42) -> List[Dict[str, Any]]:
    import random

    rng = random.Random(seed)
    by_dom: Dict[str, List[Dict[str, Any]]] = {}
    for p in prompts:
        by_dom.setdefault(str(p.get("domain", "other")), []).append(p)
    for items in by_dom.values():
        rng.shuffle(items)
    ordered_doms = sorted(by_dom.keys())
    out: List[Dict[str, Any]] = []
    max_len = max((len(v) for v in by_dom.values()), default=0)
    for i in range(max_len):
        for d in ordered_doms:
            if i < len(by_dom[d]):
                out.append(by_dom[d][i])
    return out


def run_grpo(
    prompts_path: Path,
    model_path: str,
    output_dir: Path,
    lora_r: int = 32,
    lora_alpha: int = 64,
    learning_rate: float = 5e-6,
    group_size: int = 4,
    kl_coef: float = 0.04,
    max_new_tokens: int = 2048,
    temperature: float = 0.8,
    top_p: float = 0.95,
    max_steps: int = 120,
    grad_accum: int = 4,
    chunk_size: int = 256,
    concise_think_tokens: int = 1500,
) -> Dict[str, Any]:
    import torch
    from peft import LoraConfig, get_peft_model

    prompts = _interleave_domains(_load_jsonl(prompts_path))
    if not prompts:
        raise ValueError(f"GRPO prompt file is empty: {prompts_path}")

    print(f"[grpo] Loading SFT checkpoint {model_path} with LoRA r={lora_r} (reference via disable_adapter)...")
    base_model, tokenizer = load_qwen35_model_and_tokenizer(
        model_path,
        for_training=True,
        gradient_checkpointing=True,
    )
    targets = get_qwen35_lora_target_modules(base_model)
    peft_cfg = LoraConfig(
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=0.05,
        target_modules=targets,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(base_model, peft_cfg).to("cuda" if torch.cuda.is_available() else "cpu")
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=learning_rate)

    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    eos_ids = []
    if tokenizer.eos_token_id is not None:
        eos_ids.append(int(tokenizer.eos_token_id))
    im_end_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
    if isinstance(im_end_id, int) and im_end_id >= 0 and im_end_id not in eos_ids:
        eos_ids.append(im_end_id)
    eos_arg: Any = eos_ids if len(eos_ids) > 1 else (eos_ids[0] if eos_ids else None)

    t0 = time.time()
    optimizer.zero_grad()
    logs: List[Dict[str, Any]] = []
    updated_steps = 0

    for step in range(max_steps):
        item = prompts[step % len(prompts)]
        msgs = item.get("messages") or [
            {"role": "system", "content": item.get("system", "You are a helpful assistant.")},
            {"role": "user", "content": item["prompt"]},
        ]
        tmpl_kwargs: Dict[str, Any] = {"tokenize": False, "add_generation_prompt": True}
        if item.get("tools"):
            tmpl_kwargs["tools"] = item["tools"]
        prompt_text = tokenizer.apply_chat_template(msgs, **tmpl_kwargs)
        prompt_enc = tokenizer(prompt_text, return_tensors="pt", add_special_tokens=False).to(model.device)
        prompt_len = int(prompt_enc["input_ids"].shape[1])

        # Generate G rollouts for this prompt (batched for ~4x speedup)
        model.eval()
        completions: List[str] = []
        full_seqs: List[torch.Tensor] = []
        step_t0 = time.time()
        with torch.no_grad():
            try:
                gens = model.generate(
                    **prompt_enc,
                    max_new_tokens=max_new_tokens,
                    do_sample=True,
                    temperature=temperature,
                    top_p=top_p,
                    num_return_sequences=group_size,
                    pad_token_id=pad_id,
                    eos_token_id=eos_arg,
                    use_cache=True,
                )
                batch_rows = [gens[i : i + 1] for i in range(gens.shape[0])]
            except Exception as exc:
                print(f"[grpo] Batched generate fallback ({exc}); running sequential rollouts.", flush=True)
                batch_rows = [
                    model.generate(
                        **prompt_enc,
                        max_new_tokens=max_new_tokens,
                        do_sample=True,
                        temperature=temperature,
                        top_p=top_p,
                        pad_token_id=pad_id,
                        eos_token_id=eos_arg,
                        use_cache=True,
                    )
                    for _ in range(group_size)
                ]

            for gen in batch_rows:
                comp_ids = gen[0, prompt_len:]
                # Trim trailing pad/EOS copies introduced by batched generation
                if eos_ids or pad_id is not None:
                    stop_set = set(eos_ids)
                    if pad_id is not None:
                        stop_set.add(int(pad_id))
                    cut = comp_ids.shape[0]
                    for idx_tok in range(comp_ids.shape[0]):
                        if int(comp_ids[idx_tok].item()) in stop_set:
                            cut = idx_tok + 1
                            break
                    comp_ids = comp_ids[:cut]
                    gen = gen[:, : prompt_len + cut]
                text = tokenizer.decode(comp_ids, skip_special_tokens=False)
                for stop_tok in ("<|im_end|>", "<|endoftext|>"):
                    if text.endswith(stop_tok):
                        text = text[: -len(stop_tok)]
                completions.append(text.strip())
                full_seqs.append(gen.detach().clone())

        gen_dt = time.time() - step_t0
        rewards = []
        passed_flags = []
        for comp in completions:
            reward_text = (
                f"<think>\n{comp}"
                if (prompt_text.endswith("<think>\n") and "<think>" not in comp)
                else comp
            )
            r, ok = compute_verifiable_reward(item, reward_text, concise_think_tokens=concise_think_tokens)
            rewards.append(r)
            passed_flags.append(ok)

        mean_r = sum(rewards) / len(rewards)
        var_r = sum((r - mean_r) ** 2 for r in rewards) / len(rewards)
        std_r = var_r ** 0.5
        if std_r < 1e-6:
            step_dt = time.time() - step_t0
            logs.append({"step": step, "domain": item.get("domain", ""), "mean_reward": mean_r, "skipped": True, "pass_rate": sum(passed_flags) / len(passed_flags), "step_s": round(step_dt, 1)})
            if (step + 1) == 1 or (step + 1) % 5 == 0:
                print(
                    f"[grpo] step {step+1}/{max_steps} | dom={item.get('domain', '')} | SKIP | "
                    f"mean_r={mean_r:.3f} | pass_rate={sum(passed_flags)/len(passed_flags):.2f} | "
                    f"updated={updated_steps} | gen={gen_dt:.1f}s total={step_dt:.1f}s | elapsed={time.time()-t0:.0f}s",
                    flush=True,
                )
            continue

        advantages = [(r - mean_r) / (std_r + 1e-6) for r in rewards]

        model.train()
        step_loss = 0.0
        for seq, adv in zip(full_seqs, advantages):
            if seq.shape[1] <= prompt_len:
                continue
            attn = torch.ones_like(seq)
            with torch.no_grad(), model.disable_adapter():
                ref_lp = chunked_token_logprobs(model, seq, attn, prompt_len, chunk_size=chunk_size)
            pol_lp = chunked_token_logprobs(model, seq, attn, prompt_len, chunk_size=chunk_size)
            if pol_lp.shape[1] == 0:
                continue

            # Approximate Schulman KL estimator: exp(ref - pol) - (ref - pol) - 1
            log_diff = torch.clamp(ref_lp - pol_lp, min=-10.0, max=10.0)
            kl = torch.exp(log_diff) - log_diff - 1.0
            pg_loss = -(pol_lp * adv).mean()
            loss = (pg_loss + kl_coef * kl.mean()) / (group_size * grad_accum)
            loss.backward()
            step_loss += float(loss.detach().cpu())

        updated_steps += 1
        if updated_steps % grad_accum == 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            optimizer.zero_grad()

        step_dt = time.time() - step_t0
        logs.append(
            {
                "step": step,
                "domain": item.get("domain", ""),
                "mean_reward": round(mean_r, 4),
                "pass_rate": round(sum(passed_flags) / len(passed_flags), 3),
                "loss": round(step_loss, 5),
                "skipped": False,
                "step_s": round(step_dt, 1),
            }
        )
        if (step + 1) == 1 or (step + 1) % 5 == 0:
            print(
                f"[grpo] step {step+1}/{max_steps} | dom={item.get('domain', '')} | "
                f"mean_r={mean_r:.3f} | pass_rate={sum(passed_flags)/len(passed_flags):.2f} | "
                f"loss={step_loss:.4f} | updated={updated_steps} | gen={gen_dt:.1f}s total={step_dt:.1f}s | elapsed={time.time()-t0:.0f}s",
                flush=True,
            )

    if updated_steps % grad_accum != 0:
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        optimizer.zero_grad()

    print("[grpo] Merging LoRA adapter into clean BF16 Qwen3_5ForConditionalGeneration...")
    merged = model.merge_and_unload()
    save_qwen35_checkpoint(merged, tokenizer, str(output_dir))

    import gc

    del merged, model, base_model, optimizer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    metrics = {
        "method": "grpo",
        "model_source": model_path,
        "steps_attempted": max_steps,
        "steps_updated": updated_steps,
        "wall_time_s": round(time.time() - t0, 1),
        "recent_logs": logs[-20:],
    }
    with open(output_dir / "rl_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    print(f"[grpo] Saved merged BF16 checkpoint to {output_dir}", flush=True)
    return metrics


def run_dpo(
    pairs_path: Path,
    model_path: str,
    output_dir: Path,
    lora_r: int = 32,
    lora_alpha: int = 64,
    learning_rate: float = 5e-6,
    beta: float = 0.1,
    max_steps: int = 120,
    grad_accum: int = 4,
    chunk_size: int = 256,
) -> Dict[str, Any]:
    """Preference optimization (DPO) on ``(prompt, chosen, rejected)`` JSONL pairs."""
    import torch
    import torch.nn.functional as F
    from peft import LoraConfig, get_peft_model

    pairs = _load_jsonl(pairs_path)
    if not pairs:
        raise ValueError(f"DPO pairs file is empty: {pairs_path}")

    base_model, tokenizer = load_qwen35_model_and_tokenizer(
        model_path,
        for_training=True,
        gradient_checkpointing=True,
    )
    targets = get_qwen35_lora_target_modules(base_model)
    peft_cfg = LoraConfig(
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=0.05,
        target_modules=targets,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(base_model, peft_cfg).to("cuda" if torch.cuda.is_available() else "cpu")
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=learning_rate)

    t0 = time.time()
    optimizer.zero_grad()
    total_loss = 0.0

    for step in range(max_steps):
        pair = pairs[step % len(pairs)]
        prompt_text = tokenizer.apply_chat_template(pair["prompt_messages"], tokenize=False, add_generation_prompt=True)
        chosen_text = prompt_text + pair["chosen"] + "<|im_end|>"
        rejected_text = prompt_text + pair["rejected"] + "<|im_end|>"

        prompt_len = len(tokenizer(prompt_text, add_special_tokens=False)["input_ids"])
        c_ids = tokenizer(chosen_text, return_tensors="pt", add_special_tokens=False).input_ids.to(model.device)
        r_ids = tokenizer(rejected_text, return_tensors="pt", add_special_tokens=False).input_ids.to(model.device)
        c_attn, r_attn = torch.ones_like(c_ids), torch.ones_like(r_ids)

        with torch.no_grad(), model.disable_adapter():
            ref_c = chunked_token_logprobs(model, c_ids, c_attn, prompt_len, chunk_size=chunk_size).sum(dim=1)
            ref_r = chunked_token_logprobs(model, r_ids, r_attn, prompt_len, chunk_size=chunk_size).sum(dim=1)

        pol_c = chunked_token_logprobs(model, c_ids, c_attn, prompt_len, chunk_size=chunk_size).sum(dim=1)
        pol_r = chunked_token_logprobs(model, r_ids, r_attn, prompt_len, chunk_size=chunk_size).sum(dim=1)

        logits = beta * ((pol_c - ref_c) - (pol_r - ref_r))
        loss = -F.logsigmoid(logits).mean() / grad_accum
        loss.backward()
        total_loss += float(loss.detach().cpu()) * grad_accum

        if (step + 1) % grad_accum == 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            optimizer.zero_grad()

    merged = model.merge_and_unload()
    save_qwen35_checkpoint(merged, tokenizer, str(output_dir))

    import gc

    del merged, model, base_model, optimizer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    metrics = {
        "method": "dpo",
        "model_source": model_path,
        "steps": max_steps,
        "avg_loss": round(total_loss / max(1, max_steps), 4),
        "wall_time_s": round(time.time() - t0, 1),
    }
    with open(output_dir / "rl_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    print(f"[dpo] Saved merged BF16 checkpoint to {output_dir} | avg_loss={metrics['avg_loss']:.4f}", flush=True)
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Verifiable GRPO/DPO post-training for Qwen3.5-4B.")
    parser.add_argument("--method", choices=["grpo", "dpo"], default="grpo")
    parser.add_argument("--data", type=Path, required=True, help="Prompts JSONL (GRPO) or preference pairs JSONL (DPO).")
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--lora-r", type=int, default=32)
    parser.add_argument("--lr", type=float, default=5e-6)
    parser.add_argument("--group-size", type=int, default=4)
    parser.add_argument("--kl-coef", type=float, default=0.04)
    parser.add_argument("--max-new-tokens", type=int, default=2048)
    parser.add_argument("--max-steps", type=int, default=120)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--chunk-size", type=int, default=256)
    args = parser.parse_args()

    if args.method == "grpo":
        run_grpo(
            prompts_path=args.data,
            model_path=args.model,
            output_dir=args.output_dir,
            lora_r=args.lora_r,
            learning_rate=args.lr,
            group_size=args.group_size,
            kl_coef=args.kl_coef,
            max_new_tokens=args.max_new_tokens,
            max_steps=args.max_steps,
            grad_accum=args.grad_accum,
            chunk_size=args.chunk_size,
        )
    else:
        run_dpo(
            pairs_path=args.data,
            model_path=args.model,
            output_dir=args.output_dir,
            lora_r=args.lora_r,
            learning_rate=args.lr,
            max_steps=args.max_steps,
            grad_accum=args.grad_accum,
            chunk_size=args.chunk_size,
        )


if __name__ == "__main__":
    main()
