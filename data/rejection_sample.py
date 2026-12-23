"""Rejection-sample teacher trajectories with programmatic verifiers and loop filtering."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval.verifiers import (
    detect_repetition_loop,
    extract_python_code,
    parse_tool_calls,
    strip_thinking,
    verify_math_answer,
    verify_python_code,
    verify_tool_eval,
)


def _build_assistant_message(rec: Dict[str, Any], domain: str) -> Dict[str, Any] | None:
    content = (rec.get("teacher_response") or "").strip()
    thinking, final = strip_thinking(content)
    if domain == "tool_use":
        tcs = parse_tool_calls(content, api_tool_calls=rec.get("teacher_tool_calls"))
        if tcs:
            return {
                "role": "assistant",
                "content": f"<think>\n{thinking}\n</think>" if thinking else "",
                "tool_calls": [
                    {"type": "function", "function": {"name": tc["name"], "arguments": tc["arguments"]}}
                    for tc in tcs
                ],
            }
        text = f"<think>\n{thinking}\n</think>\n{final}".strip() if thinking else final.strip()
        if not (thinking or final):
            return None
        return {"role": "assistant", "content": text}

    if not (thinking or final):
        return None
    text = f"<think>\n{thinking}\n</think>\n{final}".strip() if thinking else final.strip()
    return {"role": "assistant", "content": text}


def filter_trajectories(
    trajectories_dir: Path,
    domains: List[str],
    output_sft: Path,
    output_failed: Path,
    output_stats: Path,
    code_timeout: float = 5.0,
) -> Dict[str, Any]:
    output_sft.parent.mkdir(parents=True, exist_ok=True)
    stats: Dict[str, Any] = {"total_kept": 0, "total_seen": 0, "domains": {}}

    with (
        open(output_sft, "w", encoding="utf-8") as fsft,
        open(output_failed, "w", encoding="utf-8") as ffail,
    ):
        for domain in domains:
            in_path = trajectories_dir / f"{domain}.jsonl"
            if not in_path.exists():
                print(f"[reject] Skipping missing file: {in_path}")
                continue

            dstat = {"seen": 0, "kept": 0, "rejected_error": 0, "rejected_loop": 0, "rejected_verify": 0}
            with open(in_path, "r", encoding="utf-8") as fin:
                for line in fin:
                    line = line.strip()
                    if not line:
                        continue
                    rec = json.loads(line)
                    dstat["seen"] += 1
                    stats["total_seen"] += 1

                    resp = rec.get("teacher_response") or ""
                    api_tcs = rec.get("teacher_tool_calls")
                    if rec.get("error") or (not resp.strip() and not api_tcs):
                        dstat["rejected_error"] += 1
                        ffail.write(json.dumps({"id": rec.get("id"), "domain": domain, "reason": "api_error"}) + "\n")
                        continue

                    if resp and detect_repetition_loop(resp):
                        dstat["rejected_loop"] += 1
                        ffail.write(json.dumps({"id": rec.get("id"), "domain": domain, "reason": "repetition_loop"}) + "\n")
                        continue

                    if domain == "coding":
                        code = extract_python_code(resp)
                        passed, err = verify_python_code(code, rec.get("tests", ""), timeout=code_timeout)
                    elif domain == "math":
                        passed = verify_math_answer(resp, rec.get("gold_answer", ""))
                        err = "" if passed else "math_mismatch"
                    elif domain == "tool_use":
                        passed, err = verify_tool_eval(resp, rec.get("expected", {}), api_tool_calls=api_tcs)
                        if passed and not parse_tool_calls(resp, api_tool_calls=api_tcs) and not rec.get("expected", {}).get("expect_no_tool"):
                            passed, err = False, "no_parseable_tool_call"
                    else:
                        passed, err = False, f"unknown_domain:{domain}"

                    if not passed:
                        dstat["rejected_verify"] += 1
                        ffail.write(json.dumps({"id": rec.get("id"), "domain": domain, "reason": err}) + "\n")
                        continue

                    assistant_msg = _build_assistant_message(rec, domain)
                    if not assistant_msg:
                        dstat["rejected_error"] += 1
                        continue

                    if rec.get("messages"):
                        msgs = list(rec["messages"])
                        if not any(m.get("role") == "system" for m in msgs) and rec.get("system"):
                            msgs.insert(0, {"role": "system", "content": rec["system"]})
                    else:
                        msgs = [
                            {"role": "system", "content": rec.get("system", "You are a helpful assistant.")},
                            {"role": "user", "content": rec["prompt"]},
                        ]
                    msgs.append(assistant_msg)

                    sft_item: Dict[str, Any] = {
                        "id": rec["id"],
                        "domain": domain,
                        "source": rec.get("source", ""),
                        "license": rec.get("license", ""),
                        "messages": msgs,
                    }
                    if rec.get("tools"):
                        sft_item["tools"] = rec["tools"]
                    fsft.write(json.dumps(sft_item, ensure_ascii=False) + "\n")
                    dstat["kept"] += 1
                    stats["total_kept"] += 1

            keep_rate = 100.0 * dstat["kept"] / max(1, dstat["seen"])
            dstat["keep_rate_pct"] = round(keep_rate, 2)
            stats["domains"][domain] = dstat
            print(f"[reject] {domain}: kept={dstat['kept']}/{dstat['seen']} ({keep_rate:.1f}%) | loops={dstat['rejected_loop']} verify_fail={dstat['rejected_verify']}")

    with open(output_stats, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)
    print(f"[reject] Wrote {stats['total_kept']} verified SFT examples to {output_sft}")
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Rejection-sample teacher trajectories into clean SFT JSONL.")
    parser.add_argument("--trajectories-dir", type=Path, default=Path("data/trajectories"))
    parser.add_argument("--domains", nargs="+", default=["coding", "math", "tool_use"])
    parser.add_argument("--round", type=int, default=1)
    parser.add_argument("--output-sft", type=Path, default=None)
    parser.add_argument("--output-failed", type=Path, default=None)
    parser.add_argument("--output-stats", type=Path, default=None)
    parser.add_argument("--code-timeout", type=float, default=5.0)
    args = parser.parse_args()

    out_sft = args.output_sft or Path(f"data/sft_round{args.round}.jsonl")
    out_failed = args.output_failed or Path(f"data/failed_prompts_round{args.round}.jsonl")
    out_stats = args.output_stats or Path(f"data/rejection_stats_round{args.round}.json")

    filter_trajectories(
        trajectories_dir=args.trajectories_dir,
        domains=args.domains,
        output_sft=out_sft,
        output_failed=out_failed,
        output_stats=out_stats,
        code_timeout=args.code_timeout,
    )


if __name__ == "__main__":
    main()
