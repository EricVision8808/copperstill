"""Download and lock all evaluation benchmarks with SHA-256 manifests and dedup fingerprints."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval.dedup import Deduplicator


def _sha256_items(items: List[str]) -> str:
    h = hashlib.sha256()
    for item in items:
        h.update(item.encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()


def _load_tool_eval(path: Path) -> List[Dict[str, Any]]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def lock_benchmarks(
    tool_eval_path: Path,
    manifest_path: Path,
    fingerprints_path: Path,
    ngram_size: int = 8,
    max_containment: float = 0.25,
    max_consecutive_ngram_hits: int = 3,
    skip_hf_download: bool = False,
) -> Dict[str, Any]:
    dedup = Deduplicator(
        ngram_size=ngram_size,
        max_containment=max_containment,
        max_consecutive_ngram_hits=max_consecutive_ngram_hits,
    )
    manifest: Dict[str, Any] = {
        "locked_at_utc": datetime.now(timezone.utc).isoformat(),
        "ngram_size": ngram_size,
        "max_containment": max_containment,
        "max_consecutive_ngram_hits": max_consecutive_ngram_hits,
        "benchmarks": {},
    }

    # 1. Local held-out tool_eval_50
    tool_rows = _load_tool_eval(tool_eval_path)
    tool_texts = []
    for row in tool_rows:
        msg_text = " ".join(m.get("content", "") for m in row.get("messages", []) if m.get("role") == "user")
        tool_texts.append(msg_text)
    dedup.add_texts(tool_texts)
    manifest["benchmarks"]["tool_eval_50"] = {
        "source": str(tool_eval_path),
        "count": len(tool_rows),
        "sha256": _sha256_items(tool_texts),
    }

    if not skip_hf_download:
        from datasets import load_dataset

        hf_specs = [
            ("humaneval_plus", "evalplus/humanevalplus", None, "test", "prompt"),
            ("mbpp_plus", "evalplus/mbppplus", None, "test", "prompt"),
            ("math500", "HuggingFaceH4/MATH-500", None, "test", "problem"),
            ("gsm8k", "openai/gsm8k", "main", "test", "question"),
        ]
        for bench_name, repo_id, config_name, split, text_field in hf_specs:
            print(f"[lock] Loading {bench_name} from {repo_id} ({split})...")
            ds = (
                load_dataset(repo_id, config_name, split=split)
                if config_name
                else load_dataset(repo_id, split=split)
            )
            texts = [str(row.get(text_field, "")) for row in ds]
            dedup.add_texts(texts)
            manifest["benchmarks"][bench_name] = {
                "source": repo_id,
                "config": config_name,
                "split": split,
                "count": len(texts),
                "sha256": _sha256_items(texts),
            }
            print(f"[lock] Indexed {len(texts)} items from {bench_name}.")

    dedup.save(fingerprints_path, metadata={"benchmarks": list(manifest["benchmarks"].keys())})
    manifest["fingerprints_path"] = str(fingerprints_path)
    manifest["exact_hash_count"] = len(dedup.exact_hashes)
    manifest["ngram_hash_count"] = len(dedup.ngram_hashes)

    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    print(f"[lock] Saved manifest to {manifest_path}")
    print(f"[lock] Saved fingerprints to {fingerprints_path} ({len(dedup.exact_hashes)} exact, {len(dedup.ngram_hashes)} {ngram_size}-grams)")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Lock evaluation benchmarks and build dedup fingerprints.")
    parser.add_argument("--tool-eval-path", type=Path, default=ROOT / "eval/tool_eval_50.jsonl")
    parser.add_argument("--manifest-path", type=Path, default=ROOT / "eval/locked_benchmarks_manifest.json")
    parser.add_argument("--fingerprints-path", type=Path, default=ROOT / "eval/locked_fingerprints.json.gz")
    parser.add_argument("--ngram-size", type=int, default=8)
    parser.add_argument("--max-containment", type=float, default=0.25)
    parser.add_argument("--max-consecutive-hits", type=int, default=3)
    parser.add_argument("--skip-hf-download", action="store_true", help="Only lock local tool_eval_50 (for offline tests).")
    args = parser.parse_args()

    lock_benchmarks(
        tool_eval_path=args.tool_eval_path,
        manifest_path=args.manifest_path,
        fingerprints_path=args.fingerprints_path,
        ngram_size=args.ngram_size,
        max_containment=args.max_containment,
        max_consecutive_ngram_hits=args.max_consecutive_hits,
        skip_hf_download=args.skip_hf_download,
    )


if __name__ == "__main__":
    main()
