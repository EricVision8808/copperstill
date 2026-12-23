"""Strict exact + n-gram deduplication against locked evaluation benchmarks."""

from __future__ import annotations

import gzip
import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Set, Tuple

_NON_ALNUM_RE = re.compile(r"[^a-z0-9\s]+")
_WHITESPACE_RE = re.compile(r"\s+")


def normalize_text(text: str) -> str:
    """Lowercase and strip punctuation/extra whitespace for deterministic matching."""
    if not text:
        return ""
    lowered = text.lower()
    cleaned = _NON_ALNUM_RE.sub(" ", lowered)
    return _WHITESPACE_RE.sub(" ", cleaned).strip()


def exact_hash(text: str) -> str:
    """Return SHA-256 hex digest of normalized text."""
    return hashlib.sha256(normalize_text(text).encode("utf-8")).hexdigest()


def _hash_shingle(shingle: str) -> str:
    """Compact 64-bit blake2b hex digest for an n-gram shingle."""
    return hashlib.blake2b(shingle.encode("utf-8"), digest_size=8).hexdigest()


def extract_ngram_list(text: str, n: int = 8) -> List[str]:
    """Extract ordered 64-bit hashed word n-grams from normalized text."""
    tokens = normalize_text(text).split()
    if len(tokens) < n:
        return []
    return [
        _hash_shingle(" ".join(tokens[i : i + n]))
        for i in range(len(tokens) - n + 1)
    ]


def extract_ngrams(text: str, n: int = 8) -> Set[str]:
    """Extract unique 64-bit hashed word n-grams from normalized text."""
    return set(extract_ngram_list(text, n=n))


@dataclass
class DedupResult:
    is_duplicate: bool
    reason: str = ""
    containment: float = 0.0
    max_consecutive_hits: int = 0


class Deduplicator:
    """Checks candidate training prompts against locked benchmark fingerprints."""

    def __init__(
        self,
        exact_hashes: Set[str] | None = None,
        ngram_hashes: Set[str] | None = None,
        ngram_size: int = 8,
        max_containment: float = 0.25,
        max_consecutive_ngram_hits: int = 3,
    ) -> None:
        self.exact_hashes: Set[str] = set(exact_hashes or ())
        self.ngram_hashes: Set[str] = set(ngram_hashes or ())
        self.ngram_size = ngram_size
        self.max_containment = max_containment
        self.max_consecutive_ngram_hits = max_consecutive_ngram_hits

    def add_texts(self, texts: Iterable[str]) -> None:
        """Index additional reference texts for exact and n-gram deduplication."""
        for text in texts:
            norm = normalize_text(text)
            if not norm:
                continue
            self.exact_hashes.add(hashlib.sha256(norm.encode("utf-8")).hexdigest())
            self.ngram_hashes.update(extract_ngrams(text, n=self.ngram_size))

    def check(self, text: str) -> DedupResult:
        """Return whether ``text`` collides with any locked/indexed item."""
        norm = normalize_text(text)
        if not norm:
            return DedupResult(is_duplicate=True, reason="empty_after_normalization")

        digest = hashlib.sha256(norm.encode("utf-8")).hexdigest()
        if digest in self.exact_hashes:
            return DedupResult(is_duplicate=True, reason="exact_match", containment=1.0)

        ordered = extract_ngram_list(text, n=self.ngram_size)
        if not ordered:
            return DedupResult(is_duplicate=False)

        unique = set(ordered)
        hits = sum(1 for ng in unique if ng in self.ngram_hashes)
        containment = hits / max(1, len(unique))

        max_streak = 0
        streak = 0
        for ng in ordered:
            if ng in self.ngram_hashes:
                streak += 1
                if streak > max_streak:
                    max_streak = streak
            else:
                streak = 0

        if containment >= self.max_containment:
            return DedupResult(
                is_duplicate=True,
                reason=f"ngram_containment>={self.max_containment:.2f}",
                containment=containment,
                max_consecutive_hits=max_streak,
            )

        if max_streak >= self.max_consecutive_ngram_hits:
            return DedupResult(
                is_duplicate=True,
                reason=f"consecutive_ngrams>={self.max_consecutive_ngram_hits}",
                containment=containment,
                max_consecutive_hits=max_streak,
            )

        return DedupResult(
            is_duplicate=False,
            containment=containment,
            max_consecutive_hits=max_streak,
        )

    def check_and_add(self, text: str) -> DedupResult:
        """Check against existing index; if unique, add to index for internal dedup."""
        res = self.check(text)
        if not res.is_duplicate:
            self.add_texts([text])
        return res

    def save(self, path: str | Path, metadata: dict | None = None) -> None:
        """Persist fingerprints as gzipped JSON."""
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "ngram_size": self.ngram_size,
            "max_containment": self.max_containment,
            "max_consecutive_ngram_hits": self.max_consecutive_ngram_hits,
            "exact_hashes": sorted(self.exact_hashes),
            "ngram_hashes": sorted(self.ngram_hashes),
            "metadata": metadata or {},
        }
        with gzip.open(out, "wt", encoding="utf-8") as f:
            json.dump(payload, f)

    @classmethod
    def load(
        cls,
        path: str | Path,
        max_containment: float | None = None,
        max_consecutive_ngram_hits: int | None = None,
    ) -> "Deduplicator":
        """Load locked fingerprints from gzipped JSON."""
        in_path = Path(path)
        if not in_path.exists():
            raise FileNotFoundError(
                f"Locked benchmark fingerprints not found at {in_path}. "
                "Run `python3 eval/lock_benchmarks.py` first."
            )
        with gzip.open(in_path, "rt", encoding="utf-8") as f:
            payload = json.load(f)
        return cls(
            exact_hashes=set(payload.get("exact_hashes", [])),
            ngram_hashes=set(payload.get("ngram_hashes", [])),
            ngram_size=int(payload.get("ngram_size", 8)),
            max_containment=(
                float(payload.get("max_containment", 0.25))
                if max_containment is None
                else max_containment
            ),
            max_consecutive_ngram_hits=(
                int(payload.get("max_consecutive_ngram_hits", 3))
                if max_consecutive_ngram_hits is None
                else max_consecutive_ngram_hits
            ),
        )


def build_fingerprints_from_texts(
    texts: Iterable[str],
    ngram_size: int = 8,
    max_containment: float = 0.25,
    max_consecutive_ngram_hits: int = 3,
) -> Tuple[Deduplicator, int]:
    """Build a Deduplicator from an iterable of benchmark prompt texts."""
    dedup = Deduplicator(
        ngram_size=ngram_size,
        max_containment=max_containment,
        max_consecutive_ngram_hits=max_consecutive_ngram_hits,
    )
    count = 0
    for text in texts:
        dedup.add_texts([text])
        count += 1
    return dedup, count
