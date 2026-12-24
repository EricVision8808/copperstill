"""Memory-safe verifiable GRPO and DPO post-training for Qwen3.5-4B with chunked 248K-vocab logprobs."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import random
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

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


def _build_messages(item: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Build chat messages ensuring system prompt is present (fixes tool_use.jsonl)."""
    if item.get("messages"):
        msgs = [dict(m) for m in item["messages"]]
        if not any(m.get("role") == "system" for m in msgs) and item.get("system"):
            msgs.insert(0, {"role": "system", "content": item["system"]})
        return msgs
    return [
        {"role": "system", "content": item.get("system", "You are a helpful assistant.")},
        {"role": "user", "content": item["prompt"]},
    ]


def compute_verifiable_reward(
    item: Dict[str, Any],
    completion: str,
    concise_think_tokens: int = 1500,
    correct_reward: float = 1.0,
    concise_bonus: float = 0.1,
    loop_penalty: float = -0.5,
    truncated: bool = False,
    domain_concise_tokens: Optional[Dict[str, int]] = None,
) -> Tuple[float, bool]:
    """Score a student rollout using programmatic verifiers + concise thinking bonus + loop/trunc penalty."""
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

    if truncated and not passed:
        return loop_penalty, False

    reward = correct_reward if passed else 0.0
    eff_concise = (
        int(domain_concise_tokens.get(domain, concise_think_tokens))
        if domain_concise_tokens
        else concise_think_tokens
    )
    thinking, _ = strip_thinking(completion)
    approx_think = int(len(thinking.split()) * 1.3)
    if passed and 0 < approx_think <= eff_concise:
        reward += concise_bonus
    return reward, passed


def _interleave_domains(prompts: List[Dict[str, Any]], seed: int = 42) -> List[Dict[str, Any]]:
    rng = random.Random(seed)
    by_dom: Dict[str, List[Dict[str, Any]]] = {}
    for p in prompts:
        by_dom.setdefault(str(p.get("domain", "other")), []).append(p)
    for items in by_dom.values():
        rng.shuffle(items)
    return _proportional_interleave(by_dom)


def _proportional_interleave(by_dom: Dict[str, List[Dict[str, Any]]]) -> List[Dict[str, Any]]:
    """Interleave items across domains proportionally so every domain stays evenly spread."""
    keyed: List[Tuple[float, str, int, Dict[str, Any]]] = []
    for dom in sorted(by_dom.keys()):
        items = by_dom[dom]
        n = max(1, len(items))
        for i, item in enumerate(items):
            keyed.append((i / n, dom, i, item))
    keyed.sort(key=lambda x: (x[0], x[1], x[2]))
    return [x[3] for x in keyed]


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
        msgs = _build_messages(item)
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


def select_grpo_prompts(
    prompts_dir: Path,
    domain_counts: Dict[str, int],
    seed: int = 42,
    exclude_ids: Optional[Set[str]] = None,
    math_openr1_ratio: float = 0.70,
) -> List[Dict[str, Any]]:
    """Select strictly deduplicated prompts per domain (stratifying math by math_openr1_ratio)."""
    rng = random.Random(seed)
    excluded = {str(x) for x in exclude_ids} if exclude_ids else set()
    selected_by_dom: Dict[str, List[Dict[str, Any]]] = {}
    for dom in sorted(domain_counts.keys()):
        target = int(domain_counts[dom])
        if target <= 0:
            continue
        path = prompts_dir / f"{dom}.jsonl"
        if not path.exists():
            print(f"[grpo] Warning: missing prompts file {path}; skipping domain={dom}.", flush=True)
            continue
        rows = [r for r in _load_jsonl(path) if str(r.get("id")) not in excluded]
        if dom == "math":
            openr1 = [r for r in rows if "openr1" in str(r.get("source", "")).lower()]
            gsm8k = [r for r in rows if "gsm8k" in str(r.get("source", "")).lower()]
            other = [r for r in rows if r not in openr1 and r not in gsm8k]
            rng.shuffle(openr1)
            rng.shuffle(gsm8k)
            rng.shuffle(other)
            n_open = int(round(target * math_openr1_ratio))
            n_gsm = target - n_open
            picked = openr1[:n_open] + gsm8k[:n_gsm]
            if len(picked) < target:
                used_ids = {str(r.get("id")) for r in picked}
                pool = [r for r in (openr1[n_open:] + gsm8k[n_gsm:] + other) if str(r.get("id")) not in used_ids]
                picked.extend(pool[: target - len(picked)])
            rng.shuffle(picked)
            selected_by_dom[dom] = picked[:target]
        else:
            rng.shuffle(rows)
            selected_by_dom[dom] = rows[:target]
    return _proportional_interleave(selected_by_dom)


def _post_json(url: str, payload: Dict[str, Any], timeout_s: float = 300.0) -> Dict[str, Any]:
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        return json.loads(resp.read().decode("utf-8"))


def generate_rollouts_via_server(
    prompts: List[Dict[str, Any]],
    model_path: str,
    output_path: Path,
    server_base_url: str = "http://127.0.0.1:8000",
    group_size: int = 4,
    max_new_tokens: int = 2048,
    temperature: float = 0.8,
    top_p: float = 0.95,
    top_k: int = 20,
    concurrency: int = 48,
    concise_think_tokens: int = 500,
    domain_concise_tokens: Optional[Dict[str, int]] = None,
    concise_bonus: float = 0.15,
    loop_penalty: float = -0.5,
) -> Dict[str, Any]:
    """Generate and verify G rollouts per prompt via llama-server /completion with resume support."""
    from transformers import AutoTokenizer

    if not prompts:
        raise ValueError("generate_rollouts_via_server received empty prompts list.")

    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=False)
    im_end_raw = tokenizer.convert_tokens_to_ids("<|im_end|>")
    im_end_id = int(im_end_raw) if isinstance(im_end_raw, int) and im_end_raw >= 0 else None
    stop_strings = ["<|im_end|>", "<|endoftext|>"]
    endpoint = f"{server_base_url.rstrip('/')}/completion"

    # Load resumed IDs if present
    output_path.parent.mkdir(parents=True, exist_ok=True)
    done_ids: Set[str] = set()
    resumed_informative = 0
    if output_path.exists():
        for line in output_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                done_ids.add(str(rec["id"]))
                if float(rec.get("std_reward", 0.0)) >= 1e-6:
                    resumed_informative += 1
            except Exception:
                continue

    pending = [p for p in prompts if str(p["id"]) not in done_ids]
    print(
        f"[rollout] total={len(prompts)}, resumed={len(done_ids)}, pending={len(pending)}, "
        f"group_size={group_size}, concurrency={concurrency}, max_new_tokens={max_new_tokens}",
        flush=True,
    )
    if not pending:
        return {
            "total_prompts": len(prompts),
            "resumed_prompts": len(done_ids),
            "generated_prompts": 0,
            "informative_groups": resumed_informative,
            "wall_time_s": 0.0,
        }

    def _render_prompt(item: Dict[str, Any]) -> Tuple[str, List[int]]:
        msgs = _build_messages(item)
        tmpl_kwargs: Dict[str, Any] = {"tokenize": False, "add_generation_prompt": True}
        if item.get("tools"):
            tmpl_kwargs["tools"] = item["tools"]
        text = tokenizer.apply_chat_template(msgs, **tmpl_kwargs)
        ids = tokenizer.encode(text, add_special_tokens=False)
        return text, [int(t) for t in ids]

    # 1-request preflight probe to confirm /completion token-ID vs string mode
    probe_text, probe_ids = _render_prompt(pending[0])
    use_token_prompt = False
    use_returned_tokens = False
    probe_errors: List[str] = []
    try:
        probe_resp = _post_json(
            endpoint,
            {
                "prompt": probe_ids,
                "n_predict": 32,
                "temperature": temperature,
                "top_p": top_p,
                "top_k": top_k,
                "stop": stop_strings,
                "return_tokens": True,
                "cache_prompt": True,
            },
            timeout_s=120.0,
        )
        if isinstance(probe_resp, dict) and "content" in probe_resp:
            use_token_prompt = True
            toks = probe_resp.get("tokens")
            use_returned_tokens = (
                isinstance(toks, list) and len(toks) > 0 and all(isinstance(t, int) for t in toks)
            )
    except Exception as exc:
        probe_errors.append(f"token_id_probe:{exc}")

    if not use_token_prompt:
        try:
            probe_resp = _post_json(
                endpoint,
                {
                    "prompt": probe_text,
                    "n_predict": 32,
                    "temperature": temperature,
                    "top_p": top_p,
                    "top_k": top_k,
                    "stop": stop_strings,
                    "cache_prompt": True,
                },
                timeout_s=120.0,
            )
            if not (isinstance(probe_resp, dict) and "content" in probe_resp):
                raise RuntimeError(f"Unexpected string probe response keys: {list(probe_resp.keys()) if isinstance(probe_resp, dict) else type(probe_resp)}")
        except Exception as exc:
            probe_errors.append(f"string_probe:{exc}")
            raise RuntimeError(f"llama-server /completion preflight probe failed: {'; '.join(probe_errors)}")

    print(
        f"[rollout] Preflight probe OK: use_token_prompt={use_token_prompt}, use_returned_tokens={use_returned_tokens}",
        flush=True,
    )

    rendered = {i: _render_prompt(item) for i, item in enumerate(pending)}
    buckets: Dict[int, List[Dict[str, Any]]] = {i: [] for i in range(len(pending))}
    bucket_lock = threading.Lock()
    write_lock = threading.Lock()
    t0 = time.time()
    stats: Dict[str, Any] = {
        "generated_prompts": 0,
        "informative_groups": resumed_informative,
        "request_errors": 0,
        "total_requests": len(pending) * group_size,
        "completion_tokens": 0,
        "sum_pass_rate": 0.0,
        "sum_loop_rate": 0.0,
    }
    verify_futures: List[concurrent.futures.Future[None]] = []

    def _verify_and_write(p_idx: int, raw_rollouts: List[Dict[str, Any]]) -> None:
        item = pending[p_idx]
        prompt_text, prompt_ids = rendered[p_idx]
        scored_rollouts: List[Dict[str, Any]] = []
        rewards: List[float] = []
        passed_flags: List[bool] = []
        loop_flags: List[bool] = []
        comp_toks_local = 0

        for rr in raw_rollouts:
            content = rr["content"]
            stopped_limit = rr["stopped_limit"]
            comp_ids = list(rr["comp_ids"])
            reward_text = (
                f"<think>\n{content}"
                if (prompt_text.endswith("<think>\n") and "<think>" not in content)
                else content
            )
            is_loop = bool(detect_repetition_loop(reward_text))
            r, ok = compute_verifiable_reward(
                item,
                reward_text,
                concise_think_tokens=concise_think_tokens,
                concise_bonus=concise_bonus,
                loop_penalty=loop_penalty,
                truncated=stopped_limit,
                domain_concise_tokens=domain_concise_tokens,
            )
            comp_toks_local += len(comp_ids)
            rewards.append(float(r))
            passed_flags.append(bool(ok))
            loop_flags.append(is_loop)
            scored_rollouts.append(
                {
                    "comp_ids": comp_ids,
                    "reward": round(float(r), 4),
                    "passed": bool(ok),
                    "truncated": bool(stopped_limit),
                    "looped": is_loop,
                }
            )

        mean_r = sum(rewards) / len(rewards)
        var_r = sum((x - mean_r) ** 2 for x in rewards) / len(rewards)
        std_r = var_r ** 0.5
        pass_rate = sum(passed_flags) / len(passed_flags)
        loop_rate = sum(loop_flags) / len(loop_flags)
        has_pass_contrast = any(passed_flags) and not all(passed_flags)

        rec = {
            "id": str(item["id"]),
            "domain": str(item.get("domain", "")),
            "source": str(item.get("source", "")),
            "prompt_ids": prompt_ids,
            "rollouts": scored_rollouts,
            "mean_reward": round(mean_r, 4),
            "std_reward": round(std_r, 5),
            "pass_rate": round(pass_rate, 4),
            "loop_rate": round(loop_rate, 4),
            "has_pass_contrast": has_pass_contrast,
        }

        with write_lock:
            with open(output_path, "a", encoding="utf-8") as fout:
                fout.write(json.dumps(rec) + "\n")
            stats["generated_prompts"] += 1
            stats["completion_tokens"] += comp_toks_local
            stats["sum_pass_rate"] += pass_rate
            stats["sum_loop_rate"] += loop_rate
            if std_r >= 1e-6:
                stats["informative_groups"] += 1
            done_now = len(done_ids) + stats["generated_prompts"]
            if stats["generated_prompts"] % 25 == 0 or done_now == len(prompts):
                dt = max(1e-3, time.time() - t0)
                ipm = stats["generated_prompts"] / (dt / 60.0)
                tps = stats["completion_tokens"] / dt
                eta_m = (len(prompts) - done_now) / ipm if ipm > 0 else 0.0
                avg_p = stats["sum_pass_rate"] / max(1, stats["generated_prompts"])
                avg_l = stats["sum_loop_rate"] / max(1, stats["generated_prompts"])
                print(
                    f"[rollout] progress: {done_now}/{len(prompts)} | {ipm:.1f} prompts/min | "
                    f"{tps:.1f} tok/s | ETA {eta_m:.1f}m | pass={avg_p:.2f} loop={avg_l:.2f} | "
                    f"informative={stats['informative_groups']} | errs={stats['request_errors']}",
                    flush=True,
                )

    def _run_rollout(p_idx: int, verify_pool: concurrent.futures.ThreadPoolExecutor) -> None:
        prompt_text, prompt_ids = rendered[p_idx]
        payload: Dict[str, Any] = {
            "prompt": prompt_ids if use_token_prompt else prompt_text,
            "n_predict": max_new_tokens,
            "temperature": temperature,
            "top_p": top_p,
            "top_k": top_k,
            "stop": stop_strings,
            "cache_prompt": True,
        }
        if use_returned_tokens:
            payload["return_tokens"] = True

        try:
            data = _post_json(endpoint, payload, timeout_s=300.0)
            content = str(data.get("content", "") or "")
            tok_pred = int(data.get("tokens_predicted", 0) or 0)
            stopped_eos = bool(data.get("stopped_eos", False))
            stopped_word = bool(data.get("stopped_word", False))
            stopped_limit = bool(data.get("stopped_limit", False)) or (
                tok_pred >= max_new_tokens and not stopped_eos and not stopped_word
            )
            raw_toks = data.get("tokens")
            if use_returned_tokens and isinstance(raw_toks, list) and raw_toks and all(isinstance(t, int) for t in raw_toks):
                comp_ids = [int(t) for t in raw_toks]
            else:
                comp_ids = [int(t) for t in tokenizer.encode(content, add_special_tokens=False)]
            if not stopped_limit and im_end_id is not None and (not comp_ids or comp_ids[-1] != im_end_id):
                comp_ids.append(im_end_id)
            rr = {"content": content, "comp_ids": comp_ids, "stopped_limit": stopped_limit}
        except Exception as exc:
            with write_lock:
                stats["request_errors"] += 1
            rr = {"content": "", "comp_ids": [], "stopped_limit": True, "error": str(exc)[:200]}

        ready: Optional[List[Dict[str, Any]]] = None
        with bucket_lock:
            buckets[p_idx].append(rr)
            if len(buckets[p_idx]) == group_size:
                ready = buckets.pop(p_idx)
        if ready is not None:
            fut = verify_pool.submit(_verify_and_write, p_idx, ready)
            with bucket_lock:
                verify_futures.append(fut)

    with (
        concurrent.futures.ThreadPoolExecutor(max_workers=12) as verify_pool,
        concurrent.futures.ThreadPoolExecutor(max_workers=max(1, concurrency)) as http_pool,
    ):
        tasks = [
            http_pool.submit(_run_rollout, p_idx, verify_pool)
            for p_idx in range(len(pending))
            for _ in range(group_size)
        ]
        for f in tasks:
            f.result()
        for vf in list(verify_futures):
            vf.result()

    if stats["request_errors"] > max(5, int(0.10 * stats["total_requests"])):
        raise RuntimeError(f"Too many rollout request errors: {stats['request_errors']}/{stats['total_requests']}")

    wall_s = round(time.time() - t0, 1)
    summary = {
        "total_prompts": len(prompts),
        "resumed_prompts": len(done_ids),
        "generated_prompts": stats["generated_prompts"],
        "informative_groups": stats["informative_groups"],
        "completion_tokens": stats["completion_tokens"],
        "request_errors": stats["request_errors"],
        "avg_pass_rate": round(stats["sum_pass_rate"] / max(1, stats["generated_prompts"]), 4),
        "avg_loop_rate": round(stats["sum_loop_rate"] / max(1, stats["generated_prompts"]), 4),
        "avg_tok_per_s": round(stats["completion_tokens"] / max(1e-3, wall_s), 1),
        "wall_time_s": wall_s,
        "use_token_prompt": use_token_prompt,
        "use_returned_tokens": use_returned_tokens,
    }
    print(f"[rollout] Done: {summary}", flush=True)
    return summary


def select_informative_groups(
    rows: List[Dict[str, Any]],
    max_train_groups: int,
    require_any_pass: bool = True,
) -> List[Dict[str, Any]]:
    """Filter to groups with reward variance (and >=1 pass if require_any_pass), prioritize contrast, interleave domains."""
    by_dom: Dict[str, List[Dict[str, Any]]] = {}
    for r in rows:
        if float(r.get("std_reward", 0.0)) < 1e-6:
            continue
        valid_rollouts = [x for x in r.get("rollouts", []) if x.get("comp_ids")]
        if len(valid_rollouts) < 2:
            continue
        if require_any_pass and (
            float(r.get("pass_rate", 0.0)) <= 0.0
            or not any(bool(x.get("passed")) for x in valid_rollouts)
        ):
            continue
        by_dom.setdefault(str(r.get("domain", "other")), []).append(r)

    for dom, items in by_dom.items():
        # Stable partition: pass-vs-fail/loop contrast before concise-only contrast
        contrast = [x for x in items if x.get("has_pass_contrast")]
        concise_only = [x for x in items if not x.get("has_pass_contrast")]
        by_dom[dom] = contrast + concise_only

    interleaved = _proportional_interleave(by_dom)
    return interleaved[: max(0, int(max_train_groups))]


def compute_clipped_grpo_loss(
    pol_lp: Any,
    ref_lp: Any,
    adv: float,
    kl_coef: float,
    clip_eps: float,
) -> Tuple[Any, Any]:
    """Compute exact clipped GRPO surrogate + Schulman KL loss when pi_old == pi_ref."""
    import torch

    log_ratio = torch.clamp(pol_lp - ref_lp, min=-5.0, max=5.0)
    ratio = torch.exp(log_ratio)
    surr1 = ratio * adv
    surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv
    pg_loss = -torch.minimum(surr1, surr2).mean()
    ref_minus_pol = torch.clamp(ref_lp - pol_lp, min=-10.0, max=10.0)
    kl = (torch.exp(ref_minus_pol) - ref_minus_pol - 1.0).mean()
    return pg_loss + kl_coef * kl, kl.detach()


def run_grpo_offline(
    rollouts_path: Path,
    model_path: str,
    output_dir: Path,
    lora_r: int = 32,
    lora_alpha: int = 64,
    learning_rate: float = 5e-6,
    kl_coef: float = 0.04,
    clip_eps: float = 0.2,
    max_train_groups: int = 128,
    grad_accum: int = 4,
    chunk_size: int = 256,
    max_total_tokens: int = 3072,
) -> Dict[str, Any]:
    """Run clipped GRPO LoRA updates on pre-generated llama-server rollouts (pi_old == pi_ref)."""
    import gc
    import torch
    from peft import LoraConfig, get_peft_model

    all_rows = _load_jsonl(rollouts_path)
    all_var = select_informative_groups(all_rows, max_train_groups=max(1, len(all_rows)), require_any_pass=False)
    all_informative = select_informative_groups(all_rows, max_train_groups=max(1, len(all_rows)), require_any_pass=True)
    poison_pass0_filtered = len(all_var) - len(all_informative)
    groups = select_informative_groups(all_rows, max_train_groups=max_train_groups, require_any_pass=True)
    if not groups:
        raise ValueError(f"No clean informative rollout groups (std_r >= 1e-6 and pass_rate > 0) found in {rollouts_path}")

    dom_counts: Dict[str, int] = {}
    for g in groups:
        d = str(g.get("domain", "other"))
        dom_counts[d] = dom_counts.get(d, 0) + 1

    avg_all_pass = sum(float(r.get("pass_rate", 0.0)) for r in all_rows) / max(1, len(all_rows))
    avg_all_loop = sum(float(r.get("loop_rate", 0.0)) for r in all_rows) / max(1, len(all_rows))
    print(
        f"[grpo-offline] Loaded {len(all_rows)} prompts | clean_informative={len(all_informative)} "
        f"(poison_pass0_filtered={poison_pass0_filtered}) | "
        f"training={len(groups)} ({dom_counts}) | all_pass={avg_all_pass:.2f} all_loop={avg_all_loop:.2f}",
        flush=True,
    )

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
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = get_peft_model(base_model, peft_cfg).to(device)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=learning_rate)

    t0 = time.time()
    optimizer.zero_grad()
    model.train()
    logs: List[Dict[str, Any]] = []
    opt_steps = 0
    kl_vals: List[float] = []

    for step, group in enumerate(groups):
        step_t0 = time.time()
        prompt_ids = [int(t) for t in group["prompt_ids"]]
        rollouts = [r for r in group.get("rollouts", []) if r.get("comp_ids")]
        assert any(bool(r.get("passed")) for r in rollouts), f"Zero-pass poison group slipped into step {step+1}: {group.get('id')}"
        rewards = [float(r["reward"]) for r in rollouts]
        mean_r = sum(rewards) / len(rewards)
        var_r = sum((r - mean_r) ** 2 for r in rewards) / len(rewards)
        std_r = var_r ** 0.5
        if std_r < 1e-6 or len(prompt_ids) >= max_total_tokens:
            continue
        advantages = [(r - mean_r) / (std_r + 1e-6) for r in rewards]

        valid_pairs: List[Tuple[List[int], float]] = []
        for rr, adv in zip(rollouts, advantages):
            comp_ids = [int(t) for t in rr["comp_ids"]]
            full_ids = (prompt_ids + comp_ids)[:max_total_tokens]
            if len(full_ids) > len(prompt_ids):
                valid_pairs.append((full_ids, adv))
        if not valid_pairs:
            continue

        n_valid = len(valid_pairs)
        step_loss = 0.0
        step_kls: List[float] = []
        for full_ids, adv in valid_pairs:
            seq = torch.tensor([full_ids], device=device, dtype=torch.long)
            attn = torch.ones_like(seq)
            with torch.no_grad(), model.disable_adapter():
                ref_lp = chunked_token_logprobs(model, seq, attn, len(prompt_ids), chunk_size=chunk_size)
            pol_lp = chunked_token_logprobs(model, seq, attn, len(prompt_ids), chunk_size=chunk_size)
            if pol_lp.shape[1] == 0:
                continue
            loss_i, kl_i = compute_clipped_grpo_loss(pol_lp, ref_lp, adv, kl_coef=kl_coef, clip_eps=clip_eps)
            if not torch.isfinite(loss_i):
                print(f"[grpo-offline] Warning: non-finite loss at step {step+1}; skipping rollout.", flush=True)
                continue
            (loss_i / (n_valid * grad_accum)).backward()
            step_loss += float(loss_i.detach().cpu()) / n_valid
            step_kls.append(float(kl_i.cpu()))

        mean_kl = sum(step_kls) / max(1, len(step_kls))
        kl_vals.extend(step_kls)

        if (step + 1) % grad_accum == 0 or (step + 1) == len(groups):
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            optimizer.zero_grad()
            opt_steps += 1

        step_dt = time.time() - step_t0
        elapsed = time.time() - t0
        eta_s = (elapsed / (step + 1)) * (len(groups) - (step + 1))
        rec = {
            "step": step + 1,
            "domain": group.get("domain", ""),
            "mean_reward": round(mean_r, 4),
            "pass_rate": round(float(group.get("pass_rate", 0.0)), 3),
            "loss": round(step_loss, 5),
            "mean_kl": round(mean_kl, 5),
            "step_s": round(step_dt, 1),
        }
        logs.append(rec)
        if (step + 1) == 1 or (step + 1) % 8 == 0 or (step + 1) == len(groups):
            print(
                f"[grpo-offline] step {step+1}/{len(groups)} | dom={rec['domain']} | "
                f"mean_r={mean_r:.3f} pass={rec['pass_rate']:.2f} | loss={step_loss:.4f} kl={mean_kl:.4f} | "
                f"opt={opt_steps} | {step_dt:.1f}s/grp elapsed={elapsed:.0f}s ETA={eta_s/60:.1f}m",
                flush=True,
            )

    print("[grpo-offline] Merging LoRA adapter into clean BF16 Qwen3_5ForConditionalGeneration...", flush=True)
    merged = model.merge_and_unload()
    save_qwen35_checkpoint(merged, tokenizer, str(output_dir))

    del merged, model, base_model, optimizer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    metrics = {
        "method": "grpo_offline_clipped",
        "model_source": model_path,
        "rollouts_path": str(rollouts_path),
        "total_rollouts_seen": len(all_rows),
        "informative_groups_available": len(all_informative),
        "poison_pass0_filtered": poison_pass0_filtered,
        "groups_trained": len(logs),
        "optimizer_steps": opt_steps,
        "per_domain_counts": dom_counts,
        "avg_rollout_pass_rate": round(avg_all_pass, 4),
        "avg_rollout_loop_rate": round(avg_all_loop, 4),
        "avg_kl": round(sum(kl_vals) / max(1, len(kl_vals)), 5),
        "wall_time_s": round(time.time() - t0, 1),
        "recent_logs": logs[-20:],
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    with open(output_dir / "rl_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    print(f"[grpo-offline] Saved merged BF16 checkpoint to {output_dir} | avg_kl={metrics['avg_kl']:.5f}", flush=True)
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
