"""Locked benchmark evaluator for HumanEval+, MBPP+, MATH-500, GSM8K, and tool_eval_50.

Features:
- Genuine evalplus.evaluate base + plus pass@1 scoring when evalplus is installed (with isolated fallback).
- Incremental JSONL checkpointing & automatic resume per benchmark.
- Progress logging every 25 items with live throughput and ETA.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import re
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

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


def _approx_tokens(text: str) -> int:
    return max(0, int(len((text or "").split()) * 1.3))


def _load_existing_raw(raw_path: Path) -> Dict[str, Dict[str, Any]]:
    done: Dict[str, Dict[str, Any]] = {}
    if not raw_path.exists():
        return done
    with open(raw_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
                if "id" in row:
                    done[str(row["id"])] = row
            except Exception:
                continue
    return done


def _load_benchmark(name: str, limit: Optional[int] = None) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    if name == "tool_eval_50":
        path = ROOT / "eval/tool_eval_50.jsonl"
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
    elif name in ("humaneval_plus", "mbpp_plus"):
        loaded_via_evalplus = False
        try:
            if name == "humaneval_plus":
                from evalplus.data import get_human_eval_plus

                data = get_human_eval_plus()
                for task_id, r in data.items():
                    rows.append(
                        {
                            "id": str(task_id),
                            "prompt": r["prompt"],
                            "entry_point": r.get("entry_point", ""),
                            "test": "",
                            "via_evalplus": True,
                        }
                    )
            else:
                from evalplus.data import get_mbpp_plus

                data = get_mbpp_plus()
                for task_id, r in data.items():
                    rows.append(
                        {
                            "id": str(task_id),
                            "prompt": r["prompt"],
                            "entry_point": r.get("entry_point", ""),
                            "test": "",
                            "via_evalplus": True,
                        }
                    )
            loaded_via_evalplus = bool(rows)
        except Exception as exc:
            print(f"[eval] Warning: evalplus.data unavailable for {name} ({exc}); falling back to HF dataset.")

        if not loaded_via_evalplus:
            from datasets import load_dataset

            if name == "humaneval_plus":
                ds = load_dataset("evalplus/humanevalplus", split="test")
                for r in ds:
                    rows.append(
                        {
                            "id": str(r["task_id"]),
                            "prompt": r["prompt"],
                            "test": r["test"],
                            "entry_point": r["entry_point"],
                            "via_evalplus": False,
                        }
                    )
            else:
                ds = load_dataset("evalplus/mbppplus", split="test")
                for r in ds:
                    test_code = r.get("test") or "\n".join(r.get("test_list", []))
                    rows.append(
                        {
                            "id": str(r.get("task_id", len(rows))),
                            "prompt": r["prompt"],
                            "test": test_code,
                            "test_imports": "\n".join(r.get("test_imports", []) or []),
                            "via_evalplus": False,
                        }
                    )
    else:
        from datasets import load_dataset

        if name == "math500":
            ds = load_dataset("HuggingFaceH4/MATH-500", split="test")
            for i, r in enumerate(ds):
                rows.append(
                    {
                        "id": str(r.get("unique_id", f"math500_{i}")),
                        "prompt": r["problem"],
                        "answer": r["answer"],
                    }
                )
        elif name == "gsm8k":
            ds = load_dataset("openai/gsm8k", "main", split="test")
            for i, r in enumerate(ds):
                rows.append(
                    {
                        "id": f"gsm8k_{i}",
                        "prompt": r["question"],
                        "answer": r["answer"],
                    }
                )
        else:
            raise ValueError(f"Unknown benchmark: {name}")

    if limit is not None and limit > 0:
        return rows[:limit]
    return rows


def _build_messages(bench: str, item: Dict[str, Any]) -> Tuple[List[Dict[str, Any]], Optional[List[Dict[str, Any]]]]:
    if bench == "tool_eval_50":
        return item["messages"], item.get("tools")
    if bench == "humaneval_plus":
        return (
            [
                {
                    "role": "system",
                    "content": "You are an expert Python programmer. Complete the requested function cleanly inside a ```python``` block.",
                },
                {
                    "role": "user",
                    "content": f"Complete the following Python function. Return the full executable implementation including imports and the function signature.\n\n```python\n{item['prompt']}\n```",
                },
            ],
            None,
        )
    if bench == "mbpp_plus":
        return (
            [
                {
                    "role": "system",
                    "content": "You are an expert Python programmer. Solve the task inside a single ```python``` block.",
                },
                {
                    "role": "user",
                    "content": f"{item['prompt']}\n\nWrite a clean, self-contained Python solution inside a ```python``` code block.",
                },
            ],
            None,
        )
    return (
        [
            {
                "role": "system",
                "content": "You are an expert mathematician. Solve step by step and put your final answer inside \\boxed{...}.",
            },
            {
                "role": "user",
                "content": item["prompt"],
            },
        ],
        None,
    )


def _score_item(
    bench: str,
    item: Dict[str, Any],
    content: str,
    api_tool_calls: Optional[List[Dict[str, Any]]] = None,
) -> Tuple[bool, str]:
    if bench in ("humaneval_plus", "mbpp_plus"):
        if item.get("via_evalplus"):
            # Scored via evalplus.evaluate in batch after generation completes.
            return False, "pending_evalplus"
        code = extract_python_code(content)
        tests = item["test"]
        if bench == "humaneval_plus":
            ep = item.get("entry_point", "")
            if ep and "def check(" in tests and f"check({ep})" not in tests:
                tests = f"{tests}\ncheck({ep})\n"
        else:
            imports = item.get("test_imports", "")
            if imports:
                code = f"{imports}\n{code}"
        return verify_python_code(code, tests, timeout=8.0)

    if bench in ("math500", "gsm8k"):
        ok = verify_math_answer(content, item["answer"])
        return ok, "" if ok else "math_mismatch"

    if bench == "tool_eval_50":
        return verify_tool_eval(content, item["expected"], api_tool_calls=api_tool_calls)

    raise ValueError(f"Unknown benchmark: {bench}")


def _run_evalplus_scoring(
    bench: str,
    results: List[Dict[str, Any]],
    output_dir: Path,
) -> Optional[Dict[str, Any]]:
    """Run evalplus.evaluate CLI and return base/plus pass@1 plus per-task outcomes."""
    dataset_name = "humaneval" if bench == "humaneval_plus" else "mbpp"
    samples_path = output_dir / f"{bench}_evalplus_samples.jsonl"
    with open(samples_path, "w", encoding="utf-8") as f:
        for row in results:
            solution = extract_python_code(row.get("content", ""))
            f.write(json.dumps({"task_id": row["id"], "solution": solution}) + "\n")

    eval_results_path = samples_path.with_name(f"{samples_path.stem}_eval_results.json")
    if eval_results_path.exists():
        eval_results_path.unlink()

    cmd = [
        sys.executable,
        "-m",
        "evalplus.evaluate",
        "--dataset",
        dataset_name,
        "--samples",
        str(samples_path),
        "--i-just-wanna-run",
    ]
    print(f"[eval] Scoring {bench} with evalplus: {' '.join(cmd)}")
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    combined = (proc.stdout or "") + "\n" + (proc.stderr or "")
    if proc.returncode != 0:
        print(f"[eval] evalplus.evaluate failed (rc={proc.returncode}): {combined[-600:]}")
        return None

    base_pass: Optional[float] = None
    plus_pass: Optional[float] = None
    m_base = re.search(rf"{dataset_name}\s*\(base tests\).*?pass@1:\s*([0-9.]+)", combined, re.S | re.I)
    m_plus = re.search(rf"{dataset_name}\+?\s*\(base\s*\+\s*extra tests\).*?pass@1:\s*([0-9.]+)", combined, re.S | re.I)
    if m_base:
        base_pass = float(m_base.group(1)) * 100.0
    if m_plus:
        plus_pass = float(m_plus.group(1)) * 100.0

    per_task: Dict[str, Tuple[bool, bool]] = {}
    if eval_results_path.exists():
        data = json.loads(eval_results_path.read_text(encoding="utf-8"))
        eval_map = data.get("eval", {})
        for tid, entries in eval_map.items():
            if not entries:
                continue
            entry = entries[0]
            b_ok = entry.get("base_status") == "pass"
            p_ok = entry.get("plus_status") == "pass"
            per_task[str(tid)] = (b_ok, p_ok)

        # Compute exact metrics from per-task map for the evaluated subset (respects --limit!)
        if per_task:
            ids = [str(r["id"]) for r in results]
            b_hits = sum(1 for tid in ids if per_task.get(tid, (False, False))[0])
            p_hits = sum(1 for tid in ids if per_task.get(tid, (False, False))[1])
            n = max(1, len(ids))
            base_pass = 100.0 * b_hits / n
            plus_pass = 100.0 * p_hits / n

    if plus_pass is None:
        return None

    return {
        "base_pass_at_1_pct": round(base_pass if base_pass is not None else plus_pass, 2),
        "plus_pass_at_1_pct": round(plus_pass, 2),
        "per_task": per_task,
    }


def _fallback_hf_score(bench: str, results: List[Dict[str, Any]]) -> None:
    """Fallback scorer when evalplus.evaluate fails."""
    from datasets import load_dataset

    if bench == "humaneval_plus":
        ds = load_dataset("evalplus/humanevalplus", split="test")
        lookup = {str(r["task_id"]): {"test": r["test"], "entry_point": r["entry_point"]} for r in ds}
    else:
        ds = load_dataset("evalplus/mbppplus", split="test")
        lookup = {
            str(r.get("task_id", i)): {
                "test": r.get("test") or "\n".join(r.get("test_list", [])),
                "test_imports": "\n".join(r.get("test_imports", []) or []),
            }
            for i, r in enumerate(ds)
        }
    for row in results:
        meta = lookup.get(str(row["id"]))
        if not meta:
            row["passed"], row["error"] = False, "missing_task_meta"
            continue
        code = extract_python_code(row.get("content", ""))
        tests = meta["test"]
        if bench == "humaneval_plus":
            ep = meta.get("entry_point", "")
            if ep and "def check(" in tests and f"check({ep})" not in tests:
                tests = f"{tests}\ncheck({ep})\n"
        elif meta.get("test_imports"):
            code = f"{meta['test_imports']}\n{code}"
        ok, err = verify_python_code(code, tests, timeout=8.0)
        row["passed"] = bool(ok)
        row["error"] = err


class OpenAIClientRunner:
    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: str = "EMPTY",
        temperature: float = 0.6,
        top_p: float = 0.95,
        top_k: Optional[int] = 20,
        max_tokens: int = 4096,
    ) -> None:
        from openai import OpenAI

        self.client = OpenAI(base_url=base_url, api_key=api_key, timeout=600.0)
        self.model = model
        self.temperature = temperature
        self.top_p = top_p
        self.top_k = top_k
        self.max_tokens = max_tokens

    def generate(
        self,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]] = None,
    ) -> Tuple[str, Optional[List[Dict[str, Any]]], int]:
        kwargs: Dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "max_tokens": self.max_tokens,
        }
        if self.top_k is not None:
            kwargs["extra_body"] = {"top_k": self.top_k}
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = "auto"

        resp = self.client.chat.completions.create(**kwargs)
        choice = resp.choices[0].message
        content = choice.content or ""
        reasoning = getattr(choice, "reasoning_content", None)
        if reasoning and "<think>" not in content:
            content = f"<think>\n{reasoning}\n</think>\n{content}"

        raw_tcs = None
        if getattr(choice, "tool_calls", None):
            raw_tcs = [
                {
                    "function": {
                        "name": tc.function.name,
                        "arguments": tc.function.arguments,
                    }
                }
                for tc in choice.tool_calls
            ]

        usage_tokens = 0
        if getattr(resp, "usage", None) and getattr(resp.usage, "completion_tokens", None):
            usage_tokens = int(resp.usage.completion_tokens)
        else:
            usage_tokens = _approx_tokens(content)
        return content, raw_tcs, usage_tokens


class LocalHFRunner:
    """Fallback runner directly against a local BF16 Qwen3.5 checkpoint."""

    def __init__(
        self,
        model_path: str,
        temperature: float = 0.6,
        top_p: float = 0.95,
        max_tokens: int = 4096,
    ) -> None:
        import torch
        from train.model_utils import load_qwen35_model_and_tokenizer

        self.torch = torch
        self.model, self.tokenizer = load_qwen35_model_and_tokenizer(model_path, for_training=False)
        self.model.eval()
        self.temperature = temperature
        self.top_p = top_p
        self.max_tokens = max_tokens

    def generate(
        self,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]] = None,
    ) -> Tuple[str, Optional[List[Dict[str, Any]]], int]:
        kwargs: Dict[str, Any] = {
            "tokenize": False,
            "add_generation_prompt": True,
        }
        if tools:
            kwargs["tools"] = tools
        prompt = self.tokenizer.apply_chat_template(messages, **kwargs)
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
        in_len = inputs["input_ids"].shape[1]

        gen_kwargs: Dict[str, Any] = {
            "max_new_tokens": self.max_tokens,
            "pad_token_id": self.tokenizer.pad_token_id or self.tokenizer.eos_token_id,
            "eos_token_id": self.tokenizer.eos_token_id,
        }
        if self.temperature > 0:
            gen_kwargs.update({"do_sample": True, "temperature": self.temperature, "top_p": self.top_p})
        else:
            gen_kwargs.update({"do_sample": False})

        with self.torch.inference_mode():
            out = self.model.generate(**inputs, **gen_kwargs)
        gen_ids = out[0, in_len:]
        text = self.tokenizer.decode(gen_ids, skip_special_tokens=False)
        for stop_tok in ("<|im_end|>", "<|endoftext|>"):
            if text.endswith(stop_tok):
                text = text[: -len(stop_tok)]
        return text.strip(), None, int(gen_ids.shape[0])


def run_eval(
    benchmarks: List[str],
    output_dir: Path,
    base_url: Optional[str] = None,
    model_name: Optional[str] = None,
    hf_model: Optional[str] = None,
    api_key: str = "EMPTY",
    temperature: float = 0.6,
    top_p: float = 0.95,
    top_k: Optional[int] = 20,
    max_tokens: int = 4096,
    concurrency: int = 8,
    limit: Optional[int] = None,
    resume: bool = True,
) -> Dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    raw_dir = output_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    if hf_model:
        runner: Any = LocalHFRunner(
            model_path=hf_model,
            temperature=temperature,
            top_p=top_p,
            max_tokens=max_tokens,
        )
        effective_concurrency = 1
        label = hf_model
    elif base_url and model_name:
        runner = OpenAIClientRunner(
            base_url=base_url,
            model=model_name,
            api_key=api_key,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            max_tokens=max_tokens,
        )
        effective_concurrency = max(1, concurrency)
        label = model_name
    else:
        raise ValueError("Provide either --hf-model or both --base-url and --model.")

    t_start = time.time()
    summary: Dict[str, Any] = {
        "model": label,
        "temperature": temperature,
        "top_p": top_p,
        "top_k": top_k,
        "max_tokens": max_tokens,
        "limit": limit,
        "benchmarks": {},
    }

    scores: List[float] = []
    for bench in benchmarks:
        b_start = time.time()
        items = _load_benchmark(bench, limit=limit)
        raw_path = raw_dir / f"{bench}.jsonl"
        existing = _load_existing_raw(raw_path) if resume else {}
        if not resume and raw_path.exists():
            raw_path.unlink()

        pending = [it for it in items if str(it["id"]) not in existing]
        print(
            f"[eval] {bench}: total={len(items)}, resumed={len(items)-len(pending)}, "
            f"pending={len(pending)}, concurrency={effective_concurrency}",
            flush=True,
        )

        write_lock = threading.Lock()
        done_count = len(items) - len(pending)
        total_gen_tokens = 0
        gen_start = time.time()

        def _eval_one(item: Dict[str, Any]) -> Dict[str, Any]:
            nonlocal done_count, total_gen_tokens
            messages, tools = _build_messages(bench, item)
            try:
                content, api_tcs, comp_tokens = runner.generate(messages, tools=tools)
                passed, err = _score_item(bench, item, content, api_tool_calls=api_tcs)
                thinking, _ = strip_thinking(content)
                looped = detect_repetition_loop(content)
            except Exception as exc:
                content, api_tcs, comp_tokens = "", None, 0
                passed, err = False, f"gen_error:{exc}"
                thinking, looped = "", False
            row = {
                "id": str(item["id"]),
                "passed": bool(passed),
                "error": err,
                "looped": bool(looped),
                "completion_tokens": comp_tokens,
                "thinking_tokens_est": _approx_tokens(thinking),
                "content": content,
                "tool_calls": api_tcs,
            }
            with write_lock:
                with open(raw_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
                done_count += 1
                total_gen_tokens += comp_tokens
                if done_count % 25 == 0 or done_count == len(items):
                    dt = max(1e-3, time.time() - gen_start)
                    newly = done_count - (len(items) - len(pending))
                    rate = newly / (dt / 60.0) if newly > 0 else 0.0
                    tps = total_gen_tokens / dt
                    eta_m = (len(items) - done_count) / rate if rate > 0 else 0.0
                    print(
                        f"[eval] {bench} progress: {done_count}/{len(items)} | "
                        f"{rate:.1f} items/min | {tps:.1f} tok/s | ETA {eta_m:.1f}m",
                        flush=True,
                    )
            return row

        if pending:
            if effective_concurrency == 1:
                for item in pending:
                    _eval_one(item)
            else:
                with concurrent.futures.ThreadPoolExecutor(max_workers=effective_concurrency) as pool:
                    list(pool.map(_eval_one, pending))

        # Reload ordered results covering exactly `items`
        all_rows = _load_existing_raw(raw_path)
        results = [all_rows[str(it["id"])] for it in items if str(it["id"]) in all_rows]

        # Batch score via evalplus for genuine base + plus pass@1
        extra_metrics: Dict[str, Any] = {}
        if bench in ("humaneval_plus", "mbpp_plus") and items and items[0].get("via_evalplus"):
            ep_out = _run_evalplus_scoring(bench, results, output_dir)
            if ep_out is not None:
                per_task = ep_out["per_task"]
                for row in results:
                    b_ok, p_ok = per_task.get(str(row["id"]), (False, False))
                    row["base_passed"] = b_ok
                    row["passed"] = p_ok
                    row["error"] = "" if p_ok else ("plus_fail" if b_ok else "base_fail")
                extra_metrics["base_pass_at_1_pct"] = ep_out["base_pass_at_1_pct"]
                extra_metrics["plus_pass_at_1_pct"] = ep_out["plus_pass_at_1_pct"]
                extra_metrics["scorer"] = "evalplus"
            else:
                print(f"[eval] Falling back to isolated HF verifier for {bench}...")
                _fallback_hf_score(bench, results)
                extra_metrics["scorer"] = "hf_fallback"

            # Rewrite raw JSONL with finalized pass/fail labels
            with open(raw_path, "w", encoding="utf-8") as f:
                for row in results:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")

        n = max(1, len(results))
        acc = 100.0 * sum(1 for r in results if r["passed"]) / n
        loop_rate = 100.0 * sum(1 for r in results if r["looped"]) / n
        avg_think = sum(r.get("thinking_tokens_est", 0) for r in results) / n
        avg_comp = sum(r.get("completion_tokens", 0) for r in results) / n
        elapsed = time.time() - b_start

        entry = {
            "count": len(results),
            "correct": sum(1 for r in results if r["passed"]),
            "score_pct": round(acc, 2),
            "loop_rate_pct": round(loop_rate, 2),
            "avg_thinking_tokens": round(avg_think, 1),
            "avg_completion_tokens": round(avg_comp, 1),
            "wall_time_s": round(elapsed, 1),
        }
        entry.update(extra_metrics)
        summary["benchmarks"][bench] = entry
        scores.append(acc)

        extra_str = f" (base={entry['base_pass_at_1_pct']:.1f}%)" if "base_pass_at_1_pct" in entry else ""
        print(
            f"[eval] {bench}: {acc:.2f}%{extra_str} ({entry['correct']}/{len(results)}) | "
            f"loops={loop_rate:.1f}% | think_tok={avg_think:.0f} | {elapsed:.1f}s",
            flush=True,
        )

    summary["macro_avg_pct"] = round(sum(scores) / max(1, len(scores)), 2)
    summary["total_wall_time_s"] = round(time.time() - t_start, 1)

    summary_path = output_dir / "summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"[eval] Summary written to {summary_path} (macro avg={summary['macro_avg_pct']:.2f}%)", flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run locked copperstill evaluation suite.")
    parser.add_argument("--benchmarks", nargs="+", default=["humaneval_plus", "mbpp_plus", "math500", "gsm8k", "tool_eval_50"])
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--base-url", type=str, default=None)
    parser.add_argument("--model", type=str, default=None)
    parser.add_argument("--hf-model", type=str, default=None)
    parser.add_argument("--api-key", type=str, default="EMPTY")
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args()

    run_eval(
        benchmarks=args.benchmarks,
        output_dir=args.output_dir,
        base_url=args.base_url,
        model_name=args.model,
        hf_model=args.hf_model,
        api_key=args.api_key,
        temperature=args.temperature,
        top_p=args.top_p,
        top_k=args.top_k,
        max_tokens=args.max_tokens,
        concurrency=args.concurrency,
        limit=args.limit,
        resume=not args.no_resume,
    )


if __name__ == "__main__":
    main()
