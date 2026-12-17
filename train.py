#!/usr/bin/env python3
"""Train Baseline CRF and 5-fold leak-free Lexicon CRF, then save models/kumaoni_hybrid_pos_bundle.pkl."""

from __future__ import annotations

import json
from pathlib import Path

import sklearn_crfsuite
from sklearn.model_selection import KFold

from features import sentence_to_features
from model_bundle import KumaoniHybridPOSModel
from rules import AMBIGUOUS_DO_NOT_OVERRIDE, build_lexicon_from_records, load_name_set

PROJ_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJ_DIR / "data"
MODELS_DIR = PROJ_DIR / "models"


def main():
    train_recs = json.loads((DATA_DIR / "train.json").read_text(encoding="utf-8"))
    label_mapping = json.loads((DATA_DIR / "label_mapping.json").read_text(encoding="utf-8"))
    propn_names = load_name_set(DATA_DIR / "propn_names.txt")
    y_train = [r["labels"] for r in train_recs]

    # 1. Baseline CRF
    X_base = [sentence_to_features(r["sentence"]) for r in train_recs]
    baseline_crf = sklearn_crfsuite.CRF(
        algorithm="lbfgs",
        c1=0.2,
        c2=0.05,
        max_iterations=150,
        all_possible_transitions=True,
    )
    baseline_crf.fit(X_base, y_train)

    # 2. 5-fold leak-free Lexicon CRF
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    X_lex: list[list[dict[str, object]] | None] = [None] * len(train_recs)
    for fit_idx, val_idx in kf.split(train_recs):
        other_4 = [train_recs[i] for i in fit_idx]
        lex, norm_lex = build_lexicon_from_records(other_4, min_count=20, min_purity=0.95)
        for idx in val_idx:
            X_lex[idx] = sentence_to_features(train_recs[idx]["sentence"], lexicon=lex, norm_lexicon=norm_lex)

    lexicon_crf = sklearn_crfsuite.CRF(
        algorithm="lbfgs",
        c1=0.2,
        c2=0.05,
        max_iterations=150,
        all_possible_transitions=True,
    )
    lexicon_crf.fit([x for x in X_lex if x is not None], y_train)

    # 3. Full-train lexicons for inference
    lex_95, norm_95 = build_lexicon_from_records(train_recs, min_count=20, min_purity=0.95)
    strict_99, strict_norm_99 = build_lexicon_from_records(
        train_recs,
        min_count=20,
        min_purity=0.99,
        exclude_words=AMBIGUOUS_DO_NOT_OVERRIDE,
    )

    bundle = KumaoniHybridPOSModel(
        baseline_crf=baseline_crf,
        lexicon_crf=lexicon_crf,
        lexicon_95=lex_95,
        norm_95=norm_95,
        strict_99=strict_99,
        strict_norm_99=strict_norm_99,
        propn_names=propn_names,
        label_mapping=label_mapping,
    )
    out_path = MODELS_DIR / "kumaoni_hybrid_pos_bundle.pkl"
    bundle.save(out_path)
    print(f"Saved model bundle to {out_path}")


if __name__ == "__main__":
    main()
