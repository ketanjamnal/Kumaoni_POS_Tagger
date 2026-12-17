#!/usr/bin/env python3
"""Lexicon construction and post-processing rules for the Kumaoni Hybrid POS Tagger."""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from pathlib import Path

from features import normalize_spelling

PUNCT_ONLY_RE = re.compile(r"^[^\w\s]+$", re.UNICODE)
DIGIT_ONLY_RE = re.compile(r"^[0-9]+(?:[.,][0-9]+)*$")
SENTENCE_BOUNDARY_PUNCT = {".", "?", "!", "।", "॥", ":", ";", "\"", "'"}

AMBIGUOUS_DO_NOT_OVERRIDE = {
    "ki", "me", "ke", "par", "bhal", "le", "lai", "yo", "u", "we",
    "holi", "go", "ge", "ber", "ko", "se", "kuch", "koi", "kun",
}


def load_name_set(path: Path) -> set[str]:
    if not path.exists():
        return set()
    return {
        line.strip().lower()
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    }


def build_lexicon_from_records(
    records: list[dict],
    min_count: int = 20,
    min_purity: float = 0.95,
    exclude_words: set[str] | None = None,
) -> tuple[dict[str, str], dict[str, str]]:
    """Build lowercased + spelling-normalized lexicon strictly from given records."""
    counts: dict[str, Counter] = defaultdict(Counter)
    for r in records:
        for w, t in zip(r["sentence"], r["labels"]):
            counts[w.lower()][t] += 1

    lexicon: dict[str, str] = {}
    norm_counts: dict[str, Counter] = defaultdict(Counter)

    for w, cnt in counts.items():
        if exclude_words and w in exclude_words:
            continue
        total = sum(cnt.values())
        if total < min_count:
            continue
        top_tag, top_n = cnt.most_common(1)[0]
        if (top_n / total) >= min_purity:
            lexicon[w] = top_tag
            norm_counts[normalize_spelling(w)][top_tag] += top_n

    norm_lexicon: dict[str, str] = {
        nw: next(iter(ncnt.keys()))
        for nw, ncnt in norm_counts.items()
        if len(ncnt) == 1
    }
    return lexicon, norm_lexicon
