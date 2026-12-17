#!/usr/bin/env python3
"""Portable Kumaoni Hybrid POS Tagger model bundle."""

from __future__ import annotations

import pickle
import re
from pathlib import Path

from features import normalize_spelling, sentence_to_features
from rules import (
    AMBIGUOUS_DO_NOT_OVERRIDE,
    DIGIT_ONLY_RE,
    PUNCT_ONLY_RE,
    SENTENCE_BOUNDARY_PUNCT,
)

TOKEN_RE = re.compile(
    r"(?:[A-Za-z]\.){2,}"
    r"|[0-9]+(?:[.,][0-9]+)*"
    r"|[A-Za-z0-9\u0900-\u0963\u0966-\u097F]+(?:[-'][A-Za-z0-9\u0900-\u0963\u0966-\u097F]+)*"
    r"|[^\w\s]",
    re.UNICODE,
)


def tokenize_kumaoni(text: str) -> list[str]:
    return TOKEN_RE.findall(re.sub(r"\s+", " ", str(text or "").strip()))


class KumaoniHybridPOSModel:
    """Self-contained Kumaoni POS model bundle supporting Baseline CRF and Hybrid CRF+Rules."""

    def __init__(
        self,
        baseline_crf,
        lexicon_crf,
        lexicon_95: dict[str, str],
        norm_95: dict[str, str],
        strict_99: dict[str, str],
        strict_norm_99: dict[str, str],
        propn_names: set[str],
        label_mapping: dict,
    ):
        self.baseline_crf = baseline_crf
        self.lexicon_crf = lexicon_crf
        self.lexicon_95 = lexicon_95
        self.norm_95 = norm_95
        self.strict_99 = strict_99
        self.strict_norm_99 = strict_norm_99
        self.propn_names = propn_names
        self.label_mapping = label_mapping

    def predict_tokens(self, tokens: list[str], mode: str = "hybrid") -> list[dict]:
        if not tokens:
            return []

        if mode == "baseline":
            feats = sentence_to_features(tokens)
            pred_tags = self.baseline_crf.predict([feats])[0]
            marginals = self.baseline_crf.predict_marginals([feats])[0]
            return [
                {
                    "token": tok,
                    "upos": tag,
                    "confidence": round(float(marg.get(tag, 0.0)), 4),
                    "source": "Baseline CRF",
                }
                for tok, tag, marg in zip(tokens, pred_tags, marginals)
            ]

        feats = sentence_to_features(tokens, lexicon=self.lexicon_95, norm_lexicon=self.norm_95)
        raw_tags = self.lexicon_crf.predict([feats])[0]
        marginals = self.lexicon_crf.predict_marginals([feats])[0]

        results: list[dict] = []
        for i, (tok, raw_tag, marg) in enumerate(zip(tokens, raw_tags, marginals)):
            low = tok.lower()
            final_tag = raw_tag
            src = "Lexicon CRF"
            conf = float(marg.get(raw_tag, 0.0))

            if PUNCT_ONLY_RE.match(tok):
                final_tag = "PUNCT"
                src = "Rule: Punctuation"
                conf = 1.0
            elif DIGIT_ONLY_RE.match(tok):
                final_tag = "NUM"
                src = "Rule: Digits"
                conf = 1.0
            elif low not in AMBIGUOUS_DO_NOT_OVERRIDE:
                if low in self.strict_99:
                    final_tag = self.strict_99[low]
                    src = "Rule: Strict99 Lexicon"
                    conf = max(conf, 0.99)
                else:
                    norm = normalize_spelling(tok)
                    if norm in self.strict_norm_99:
                        final_tag = self.strict_norm_99[norm]
                        src = "Rule: Strict99 Normalized"
                        conf = max(conf, 0.99)

            if src == "Lexicon CRF" and i > 0:
                prev_tok = tokens[i - 1]
                if tok[:1].isupper() and prev_tok not in SENTENCE_BOUNDARY_PUNCT and low in self.propn_names:
                    final_tag = "PROPN"
                    src = "Rule: PROPN Name List"
                    conf = max(conf, 0.95)

            results.append(
                {
                    "token": tok,
                    "upos": final_tag,
                    "confidence": round(conf, 4),
                    "source": src,
                }
            )
        return results

    def predict_text(self, text: str, mode: str = "hybrid") -> list[dict]:
        return self.predict_tokens(tokenize_kumaoni(text), mode=mode)

    def save(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @classmethod
    def load(cls, path: Path) -> "KumaoniHybridPOSModel":
        with open(path, "rb") as f:
            obj = pickle.load(f)
        if not isinstance(obj, cls):
            raise TypeError(f"Expected KumaoniHybridPOSModel in {path}, got {type(obj)}")
        return obj
