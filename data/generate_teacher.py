"""Generate thinking + final-answer trajectories from Qwen/Qwen4-35B-A3B via local llama-server or API."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Set

from openai import OpenAI


def _load_existing_ids(path: Path) -> Set[str]:
    done: Set[str] = set()
    if not path.exists():
        return done
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                done.add(str(json.loads(line)["id"]))
            except Exception:
                continue
    return done


def _build_messages(rec: Dict[str, Any]) -> List[Dict[str, Any]]:
    if rec.get("messages"):
        msgs = list(rec["messages"])
        if not any(m.get("role") == "system" for m in msgs) and rec.get("system"):
            msgs.insert(0, {"role": "system", "content": rec["system"]})
        return msgs
    return [
        {"role": "system", "content": rec.get("system", "You are a helpful assistant.")},
        {"role": "user", "content": rec["prompt"]},
    ]


def generate_for_domain(
    prompt_file: Path,
    output_file: Path,
    base_url: str,
    model: str,
    api_key: str,
    temperature: float = 1.0,
    top_p: float = 0.95,
    top_k: int | None = 20,
    max_tokens: int = 4096,
    concurrency: int = 8,
    limit: int | None = None,
) -> Dict[str, Any]:
    if not prompt_file.exists():
        raise FileNotFoundError(f"Prompt file not found: {prompt_file}")

    prompts: List[Dict[str, Any]] = []
    with open(prompt_file, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                prompts.append(json.loads(line))
    if limit is not None and limit > 0:
        prompts = prompts[:limit]

    done_ids = _load_existing_ids(output_file)
    pending = [p for p in prompts if str(p["id"]) not in done_ids]
    print(f"[teacher] {prompt_file.name}: total={len(prompts)}, resumed={len(done_ids)}, pending={len(pending)}", flush=True)

    output_file.parent.mkdir(parents=True, exist_ok=True)
    client = OpenAI(base_url=base_url, api_key=api_key, timeout=600.0)
    write_lock = threading.Lock()
    stats = {"generated": 0, "errors": 0, "completion_tokens": 0, "prompt_tokens": 0}
    resumed_count = len(done_ids)
    done_count = resumed_count
    t0 = time.time()

    def _run_one(rec: Dict[str, Any]) -> None:
        nonlocal done_count
        messages = _build_messages(rec)
        kwargs: Dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "top_p": top_p,
            "max_tokens": max_tokens,
        }
        if top_k is not None:
            kwargs["extra_body"] = {"top_k": top_k}
        if rec.get("tools"):
            kwargs["tools"] = rec["tools"]
            kwargs["tool_choice"] = "auto"

        try:
            resp = client.chat.completions.create(**kwargs)
            msg = resp.choices[0].message
            content = msg.content or ""
            reasoning = getattr(msg, "reasoning_content", None)
            if reasoning and "<think>" not in content:
                content = f"<think>\n{reasoning}\n</think>\n{content}"

            tool_calls = None
            if getattr(msg, "tool_calls", None):
                tool_calls = [
                    {
                        "function": {
                            "name": tc.function.name,
                            "arguments": tc.function.arguments,
                        }
                    }
                    for tc in msg.tool_calls
                ]

            usage = getattr(resp, "usage", None)
            pt = int(getattr(usage, "prompt_tokens", 0) or 0)
            ct = int(getattr(usage, "completion_tokens", 0) or 0)

            out_rec = dict(rec)
            out_rec.update(
                {
                    "teacher_model": model,
                    "teacher_response": content,
                    "teacher_tool_calls": tool_calls,
                    "prompt_tokens": pt,
                    "completion_tokens": ct,
                    "error": "",
                }
            )
            with write_lock:
                with open(output_file, "a", encoding="utf-8") as fout:
                    fout.write(json.dumps(out_rec, ensure_ascii=False) + "\n")
                stats["generated"] += 1
                stats["prompt_tokens"] += pt
                stats["completion_tokens"] += ct
                done_count += 1
                if done_count % 25 == 0 or done_count == len(prompts):
                    dt = max(1e-3, time.time() - t0)
                    newly = done_count - resumed_count
                    rate = newly / (dt / 60.0) if newly > 0 else 0.0
                    tps = stats["completion_tokens"] / dt
                    eta = (len(prompts) - done_count) / rate if rate > 0 else 0.0
                    print(
                        f"[teacher] {prompt_file.name} progress: {done_count}/{len(prompts)} | "
                        f"{rate:.1f} items/min | {tps:.1f} tok/s | ETA {eta:.1f}m",
                        flush=True,
                    )
        except Exception as exc:
            out_rec = dict(rec)
            out_rec.update(
                {
                    "teacher_model": model,
                    "teacher_response": "",
                    "teacher_tool_calls": None,
                    "error": str(exc)[:300],
                }
            )
            with write_lock:
                with open(output_file, "a", encoding="utf-8") as fout:
                    fout.write(json.dumps(out_rec, ensure_ascii=False) + "\n")
                stats["errors"] += 1
                done_count += 1
                if done_count % 25 == 0 or done_count == len(prompts):
                    dt = max(1e-3, time.time() - t0)
                    newly = done_count - resumed_count
                    rate = newly / (dt / 60.0) if newly > 0 else 0.0
                    tps = stats["completion_tokens"] / dt
                    eta = (len(prompts) - done_count) / rate if rate > 0 else 0.0
                    print(
                        f"[teacher] {prompt_file.name} progress: {done_count}/{len(prompts)} | "
                        f"{rate:.1f} items/min | {tps:.1f} tok/s | ETA {eta:.1f}m",
                        flush=True,
                    )

    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, concurrency)) as pool:
        list(pool.map(_run_one, pending))

    stats["wall_time_s"] = round(time.time() - t0, 1)
    print(f"[teacher] Done {prompt_file.name}: {stats}", flush=True)
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Qwen4-35B-A3B teacher trajectories with resume support.")
    parser.add_argument("--prompts-dir", type=Path, default=Path("data/prompts"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/trajectories"))
    parser.add_argument("--domains", nargs="+", default=["coding", "math", "tool_use"])
    parser.add_argument("--base-url", type=str, default="http://127.0.0.1:8000/v1")
    parser.add_argument("--model", type=str, default="Qwen/Qwen4-35B-A3B")
    parser.add_argument("--api-key", type=str, default=os.environ.get("OPENROUTER_API_KEY", "EMPTY"))
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    all_stats = {}
    for domain in args.domains:
        all_stats[domain] = generate_for_domain(
            prompt_file=args.prompts_dir / f"{domain}.jsonl",
            output_file=args.output_dir / f"{domain}.jsonl",
            base_url=args.base_url,
            model=args.model,
            api_key=args.api_key,
            temperature=args.temperature,
            top_p=args.top_p,
            top_k=args.top_k,
            max_tokens=args.max_tokens,
            concurrency=args.concurrency,
            limit=args.limit,
        )

    stats_path = args.output_dir / "generation_stats.json"
    with open(stats_path, "w", encoding="utf-8") as f:
        json.dump(all_stats, f, indent=2)


if __name__ == "__main__":
    main()
