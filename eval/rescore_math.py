"""Offline re-scorer for saved MATH-500 and GSM8K raw JSONL outputs using updated verifiers."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval.verifiers import verify_math_answer


def _load_golds(bench: str) -> Dict[str, str]:
    from datasets import load_dataset

    if bench == "math500":
        ds = load_dataset("HuggingFaceH4/MATH-500", split="test")
        return {str(r.get("unique_id", f"math500_{i}")): str(r["answer"]) for i, r in enumerate(ds)}
    if bench == "gsm8k":
        ds = load_dataset("openai/gsm8k", "main", split="test")
        return {f"gsm8k_{i}": str(r["answer"]) for i, r in enumerate(ds)}
    raise ValueError(f"Unsupported math benchmark: {bench}")


def rescore_eval_dir(eval_dir: Path) -> Dict[str, dict]:
    summary_path = eval_dir / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {"benchmarks": {}}
    raw_dir = eval_dir / "raw"
    changes: Dict[str, dict] = {}

    for bench in ("math500", "gsm8k"):
        raw_path = raw_dir / f"{bench}.jsonl"
        if not raw_path.exists():
            continue
        golds = _load_golds(bench)
        rows = [json.loads(line) for line in raw_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        old_correct = sum(1 for r in rows if r.get("passed"))
        new_correct = 0

        for r in rows:
            gold = golds.get(str(r.get("id", "")))
            if gold is None:
                ok = bool(r.get("passed"))
            else:
                ok = verify_math_answer(r.get("content") or "", gold)
            r["passed"] = bool(ok)
            r["error"] = "" if ok else "math_mismatch"
            if ok:
                new_correct += 1

        with open(raw_path, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

        n = max(1, len(rows))
        old_pct = round(100.0 * old_correct / n, 2)
        new_pct = round(100.0 * new_correct / n, 2)
        b_entry = summary.setdefault("benchmarks", {}).setdefault(bench, {})
        b_entry["count"] = len(rows)
        b_entry["correct"] = new_correct
        b_entry["score_pct"] = new_pct
        b_entry["rescored"] = True
        changes[bench] = {
            "count": len(rows),
            "old_correct": old_correct,
            "new_correct": new_correct,
            "old_pct": old_pct,
            "new_pct": new_pct,
            "delta_pts": round(new_pct - old_pct, 2),
        }
        print(f"[rescore] {eval_dir.name}/{bench}: {old_pct:.2f}% ({old_correct}/{len(rows)}) -> {new_pct:.2f}% ({new_correct}/{len(rows)}) [{new_pct-old_pct:+.2f} pts]")

    scores = [float(info["score_pct"]) for info in summary.get("benchmarks", {}).values() if "score_pct" in info]
    if scores:
        summary["macro_avg_pct"] = round(sum(scores) / len(scores), 2)
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[rescore] Updated {summary_path} | macro_avg_pct={summary.get('macro_avg_pct')}")
    return changes


def main() -> None:
    parser = argparse.ArgumentParser(description="Re-score saved MATH-500 and GSM8K raw JSONLs offline.")
    parser.add_argument("--eval-dir", type=Path, required=True)
    args = parser.parse_args()
    rescore_eval_dir(args.eval_dir)


if __name__ == "__main__":
    main()
