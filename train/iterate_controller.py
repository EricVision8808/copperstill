"""Iterative training loop controller enforcing 80% compute cap and regression-free promotion."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple


def check_budget_remaining(
    start_time_s: float,
    max_gpu_hours: float = 12.0,
    early_stop_fraction: float = 0.80,
) -> Tuple[bool, float]:
    """Return ``(can_continue, elapsed_hours)`` against the 80% compute stop cap."""
    elapsed_hours = (time.time() - start_time_s) / 3600.0
    cap_hours = max_gpu_hours * early_stop_fraction
    return elapsed_hours < cap_hours, round(elapsed_hours, 3)


def should_promote_checkpoint(
    candidate_summary: Dict[str, Any],
    best_summary: Dict[str, Any],
    max_regression_pts: float = 2.0,
) -> Tuple[bool, str]:
    """Promote candidate only if macro average improves with no benchmark regressing > max_regression_pts."""
    cand_macro = float(candidate_summary.get("macro_avg_pct", 0.0))
    best_macro = float(best_summary.get("macro_avg_pct", 0.0))

    cand_b = candidate_summary.get("benchmarks", {})
    best_b = best_summary.get("benchmarks", {})
    for bench, binfo in best_b.items():
        if bench not in cand_b:
            continue
        delta = float(cand_b[bench]["score_pct"]) - float(binfo["score_pct"])
        if delta < -max_regression_pts:
            return False, f"regression_on_{bench}:{delta:+.2f}pts"

    if cand_macro > best_macro:
        return True, f"macro_improved:{best_macro:.2f}->{cand_macro:.2f}"
    return False, f"no_macro_gain:{cand_macro:.2f}<={best_macro:.2f}"


def identify_weakest_domains(summary: Dict[str, Any]) -> List[str]:
    """Rank domains (coding, math, tool_use) from weakest to strongest for targeted data rounds."""
    b = summary.get("benchmarks", {})
    domain_scores: Dict[str, List[float]] = {"coding": [], "math": [], "tool_use": []}
    mapping = {
        "humaneval_plus": "coding",
        "mbpp_plus": "coding",
        "math500": "math",
        "gsm8k": "math",
        "tool_eval_50": "tool_use",
    }
    for bench, info in b.items():
        if bench in mapping:
            domain_scores[mapping[bench]].append(float(info.get("score_pct", 0.0)))

    avgs = [
        (sum(vals) / len(vals), dom)
        for dom, vals in domain_scores.items()
        if vals
    ]
    avgs.sort(key=lambda x: x[0])
    return [dom for _, dom in avgs]


def append_round_history(path: Path, entry: Dict[str, Any]) -> List[Dict[str, Any]]:
    history: List[Dict[str, Any]] = []
    if path.exists():
        with open(path, "r", encoding="utf-8") as f:
            history = json.load(f)
    history.append(entry)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)
    return history
