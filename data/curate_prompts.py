"""Curate permissively licensed prompts strictly deduplicated against locked eval benchmarks."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval.dedup import Deduplicator


def _extract_coding_record(row: Dict[str, Any], idx: int) -> Optional[Dict[str, Any]]:
    prompt = row.get("question") or row.get("prompt") or row.get("problem") or ""
    test_cases = row.get("test_cases") or row.get("tests") or row.get("test_list") or []
    if isinstance(test_cases, list):
        tests_str = "\n".join(str(t) for t in test_cases if t)
    else:
        tests_str = str(test_cases)
    if not prompt.strip() or not tests_str.strip():
        return None
    return {
        "id": f"code_{idx:05d}",
        "domain": "coding",
        "source": "TIGER-Lab/AceCode-87K",
        "license": "mit",
        "system": "You are an expert Python programmer. Think carefully, then output a single clean executable ```python``` solution.",
        "prompt": str(prompt).strip(),
        "tests": tests_str,
    }


def _extract_math_record(
    row: Dict[str, Any],
    idx: int,
    source: str = "open-r1/OpenR1-Math-220k",
    license_name: str = "apache-2.0",
) -> Optional[Dict[str, Any]]:
    prompt = row.get("problem") or row.get("question") or ""
    answer = str(row.get("answer") or "").strip()
    if "####" in answer:
        answer = answer.split("####")[-1].strip()
    if not str(prompt).strip() or not answer:
        return None
    # Skip messy multi-variable or unit-corrupted answers that hurt symbolic verifier yield.
    if len(answer) > 40 or "\\mathrm" in answer or "=" in answer or "," in answer:
        return None
    return {
        "id": f"math_{idx:05d}",
        "domain": "math",
        "source": source,
        "license": license_name,
        "system": "You are an expert mathematician. Solve step by step and wrap your final answer in \\boxed{...}.",
        "prompt": str(prompt).strip(),
        "gold_answer": answer,
    }


def _parse_maybe_json(val: Any) -> Any:
    if isinstance(val, (list, dict)):
        return val
    if isinstance(val, str):
        try:
            return json.loads(val)
        except json.JSONDecodeError:
            return None
    return None


def _normalize_openai_tools(raw_tools: Any) -> List[Dict[str, Any]]:
    """Ensure tool definitions use valid OpenAI function-calling schema."""
    if not isinstance(raw_tools, list):
        return []
    out: List[Dict[str, Any]] = []
    for t in raw_tools:
        if not isinstance(t, dict):
            continue
        if t.get("type") == "function" and isinstance(t.get("function"), dict):
            out.append(t)
            continue
        if "name" in t:
            params = t.get("parameters")
            if isinstance(params, dict) and params.get("type") == "object" and "properties" in params:
                schema = params
            elif isinstance(params, dict):
                props = {}
                req = []
                for pk, pv in params.items():
                    if isinstance(pv, dict):
                        ptype = str(pv.get("type", "string")).split(",")[0].strip().lower()
                        if ptype in ("int", "integer"):
                            ptype = "integer"
                        elif ptype in ("float", "number"):
                            ptype = "number"
                        elif ptype in ("bool", "boolean"):
                            ptype = "boolean"
                        elif ptype in ("list", "array"):
                            ptype = "array"
                        elif ptype in ("dict", "object"):
                            ptype = "object"
                        else:
                            ptype = "string"
                        props[pk] = {
                            "type": ptype,
                            "description": str(pv.get("description", "")),
                        }
                        if "optional" not in str(pv.get("type", "")).lower():
                            req.append(pk)
                schema = {"type": "object", "properties": props, "required": req}
            else:
                schema = {"type": "object", "properties": {}}
            out.append(
                {
                    "type": "function",
                    "function": {
                        "name": str(t["name"]),
                        "description": str(t.get("description", "")),
                        "parameters": schema,
                    },
                }
            )
    return out


def _extract_tool_record(row: Dict[str, Any], source: str, idx: int) -> Optional[Dict[str, Any]]:
    tools = _normalize_openai_tools(_parse_maybe_json(row.get("tools")))
    messages = _parse_maybe_json(row.get("conversations") or row.get("messages"))
    if not isinstance(messages, list) or not messages:
        prompt = row.get("prompt") or row.get("query") or ""
        if not prompt:
            return None
        messages = [{"role": "user", "content": str(prompt)}]

    norm_msgs: List[Dict[str, Any]] = []
    expected_calls: List[Dict[str, Any]] = []
    user_text = ""

    for msg in messages:
        if not isinstance(msg, dict):
            continue
        role = msg.get("role") or msg.get("from") or ""
        content = msg.get("content") or msg.get("value") or ""
        if role in ("human", "user"):
            role = "user"
            if not user_text:
                user_text = str(content)
            norm_msgs.append({"role": role, "content": str(content)})
        elif role in ("system",):
            continue
        elif role in ("gpt", "assistant"):
            if "<tool_call>" in str(content) and not expected_calls:
                from eval.verifiers import parse_tool_calls

                for tc in parse_tool_calls(str(content)):
                    expected_calls.append({"name": tc["name"], "required_args": tc["arguments"]})
            elif msg.get("tool_calls") and not expected_calls:
                for tc in msg["tool_calls"]:
                    fn = tc.get("function", tc)
                    args = _parse_maybe_json(fn.get("arguments", {})) or {}
                    if fn.get("name"):
                        expected_calls.append({"name": fn["name"], "required_args": args})
            break

    if not user_text.strip() or not tools:
        return None
    if not expected_calls:
        return None

    return {
        "id": f"tool_{idx:05d}",
        "domain": "tool_use",
        "source": source,
        "license": "apache-2.0",
        "system": "You are a helpful assistant with access to tools. Think carefully and call the appropriate tool(s) when needed.",
        "prompt": user_text.strip(),
        "messages": norm_msgs,
        "tools": tools,
        "expected": {
            "expect_no_tool": False,
            "expected_calls": expected_calls,
            "allow_extra_calls": False,
        },
    }


def curate_domain(
    domain: str,
    target_count: int,
    dedup: Deduplicator,
    output_path: Path,
) -> Dict[str, int]:
    from datasets import load_dataset

    stats = {"scanned": 0, "accepted": 0, "rejected_invalid": 0, "rejected_dup": 0}
    output_path.parent.mkdir(parents=True, exist_ok=True)

    sources = {
        "coding": [("TIGER-Lab/AceCode-87K", None, "train", "mit", target_count)],
        "math": [
            ("open-r1/OpenR1-Math-220k", None, "train", "apache-2.0", int(round(target_count * 0.67))),
            ("openai/gsm8k", "main", "train", "mit", target_count),
        ],
        "tool_use": [
            ("NousResearch/hermes-function-calling-v1", "func_calling_singleturn", "train", "apache-2.0", target_count),
            ("interstellarninja/hermes_reasoning_tool_use", None, "train", "apache-2.0", target_count),
        ],
    }[domain]

    with open(output_path, "w", encoding="utf-8") as fout:
        for repo_id, config_name, split, license_name, source_cap in sources:
            if stats["accepted"] >= target_count:
                break
            cap = min(target_count, int(source_cap))
            if stats["accepted"] >= cap:
                continue
            src_scanned = 0
            print(f"[curate] Streaming {domain} prompts from {repo_id} (config={config_name}, split={split}, cap={cap})...")
            try:
                ds = (
                    load_dataset(repo_id, config_name, split=split, streaming=True)
                    if config_name
                    else load_dataset(repo_id, split=split, streaming=True)
                )
            except Exception as exc:
                print(f"[curate] Warning: failed to stream {repo_id}: {exc}")
                continue

            for row in ds:
                if stats["accepted"] >= cap:
                    break
                stats["scanned"] += 1
                src_scanned += 1

                if domain == "coding":
                    rec = _extract_coding_record(row, stats["accepted"])
                elif domain == "math":
                    rec = _extract_math_record(row, stats["accepted"], source=repo_id, license_name=license_name)
                else:
                    rec = _extract_tool_record(row, repo_id, stats["accepted"])

                if rec is None:
                    stats["rejected_invalid"] += 1
                    continue

                dres = dedup.check_and_add(rec["prompt"])
                if dres.is_duplicate:
                    stats["rejected_dup"] += 1
                    continue

                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                stats["accepted"] += 1

                if src_scanned >= max(5000, target_count * 25):
                    break

    print(f"[curate] {domain}: accepted={stats['accepted']}/{target_count}, scanned={stats['scanned']}, dup_rejected={stats['rejected_dup']}")
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Curate strictly deduplicated prompts for teacher distillation.")
    parser.add_argument("--fingerprints-path", type=Path, default=ROOT / "eval/locked_fingerprints.json.gz")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "data/prompts")
    parser.add_argument("--audit-path", type=Path, default=ROOT / "data/dedup_audit.json")
    parser.add_argument("--coding-count", type=int, default=1500)
    parser.add_argument("--math-count", type=int, default=1500)
    parser.add_argument("--tool-count", type=int, default=1000)
    parser.add_argument("--domains", nargs="+", default=["coding", "math", "tool_use"])
    args = parser.parse_args()

    # Guardrail #1: refuse to curate prompts before benchmarks are locked!
    dedup = Deduplicator.load(args.fingerprints_path)

    counts = {"coding": args.coding_count, "math": args.math_count, "tool_use": args.tool_count}
    audit: Dict[str, Any] = {
        "fingerprints_path": str(args.fingerprints_path),
        "domains": {},
    }
    for domain in args.domains:
        audit["domains"][domain] = curate_domain(
            domain=domain,
            target_count=counts[domain],
            dedup=dedup,
            output_path=args.output_dir / f"{domain}.jsonl",
        )

    args.audit_path.parent.mkdir(parents=True, exist_ok=True)
    with open(args.audit_path, "w", encoding="utf-8") as f:
        json.dump(audit, f, indent=2)
    print(f"[curate] Audit saved to {args.audit_path}")


if __name__ == "__main__":
    main()
