#!/usr/bin/env python3
"""Shared feature extraction for Baseline CRF (Step 2) and Lexicon-augmented CRF (Step 4)."""

from __future__ import annotations

import re

SPELLING_VARIANTS = {
    "chhe": "chha",
    "cha": "chha",
    "chhau": "chha",
    "chh": "chha",
    "chhu": "chu",
    "naun": "nawo",
    "bhautee": "bhaute",
    "bhot": "bhaute",
    "bahut": "bhaute",
    "nahi": "ni",
    "nahin": "ni",
    "nai": "ni",
    "nahai": "ni",
    "gaanv": "gaun",
    "janchh": "janchha",
    "hunch": "hunchha",
}


def normalize_spelling(word: str) -> str:
    """Lowercase and normalize common Romanized Kumaoni spelling variations."""
    w = word.lower()
    if w in SPELLING_VARIANTS:
        return SPELLING_VARIANTS[w]
    if not w.isascii():
        return w
    w = re.sub(r"([a-z])\1+", r"\1", w)
    w = w.replace("ph", "f").replace("w", "v")
    return w


def word_shape(word: str) -> str:
    """Compress token into a compact orthographic shape (e.g., Xxxx, xxxx, dddd)."""
    out = []
    for ch in word:
        if ch.isupper():
            out.append("X")
        elif ch.islower():
            out.append("x")
        elif ch.isdigit():
            out.append("d")
        else:
            out.append(ch)
    # Collapse consecutive identical shape symbols > 4
    s = "".join(out)
    return re.sub(r"(.)\1{3,}", lambda m: m.group(1) * 4, s)


def token_to_features(
    sentence: list[str],
    i: int,
    lexicon: dict[str, str] | None = None,
    norm_lexicon: dict[str, str] | None = None,
) -> dict[str, object]:
    """Extract Step 2 baseline features (plus Step 4 lexicon features when lexicon is provided)."""
    n = len(sentence)
    word = sentence[i]
    low = word.lower()
    norm = normalize_spelling(word)

    feats: dict[str, object] = {
        "bias": 1.0,
        "word.lower": low,
        "word.norm": norm,
        "word.isupper": word.isupper(),
        "word.istitle": word.istitle(),
        "word.isdigit": word.isdigit(),
        "word.shape": word_shape(word),
        "pos": i,
        "rel_pos": round(i / max(1, n - 1), 2),
        "is_first": i == 0,
        "is_last": i == n - 1,
    }

    # Prefixes & suffixes of 1-4 characters
    for k in range(1, 5):
        feats[f"pref{k}"] = low[:k]
        feats[f"suf{k}"] = low[-k:]

    # Neighboring words (±2)
    for offset, tag in ((-2, "-2"), (-1, "-1"), (1, "+1"), (2, "+2")):
        j = i + offset
        if 0 <= j < n:
            nb = sentence[j]
            feats[f"{tag}:word.lower"] = nb.lower()
            feats[f"{tag}:word.norm"] = normalize_spelling(nb)
            feats[f"{tag}:word.istitle"] = nb.istitle()
            feats[f"{tag}:word.shape"] = word_shape(nb)
        else:
            feats[f"{tag}:BOUNDARY"] = "<BOS>" if offset < 0 else "<EOS>"

    # Step 4: Lexicon features (when lexicon is supplied)
    if lexicon is not None:
        def lookup(tok: str) -> str:
            t_low = tok.lower()
            if t_low in lexicon:
                return lexicon[t_low]
            if norm_lexicon:
                t_norm = normalize_spelling(tok)
                if t_norm in norm_lexicon:
                    return norm_lexicon[t_norm]
            return "?"

        lex_curr = lookup(word)
        lex_prev = lookup(sentence[i - 1]) if i > 0 else "<BOS>"
        lex_next = lookup(sentence[i + 1]) if i + 1 < n else "<EOS>"
        feats["lex_curr"] = lex_curr
        feats["lex_prev"] = lex_prev
        feats["lex_next"] = lex_next
        feats["lex_prev_curr"] = f"{lex_prev}+{lex_curr}"

    return feats


def sentence_to_features(
    sentence: list[str],
    lexicon: dict[str, str] | None = None,
    norm_lexicon: dict[str, str] | None = None,
) -> list[dict[str, object]]:
    return [token_to_features(sentence, i, lexicon=lexicon, norm_lexicon=norm_lexicon) for i in range(len(sentence))]
