#!/usr/bin/env python3
"""Evaluate the saved Kumaoni POS model bundle on data/dev.json and data/test.json."""

from __future__ import annotations

import json
from pathlib import Path

from sklearn.metrics import accuracy_score, classification_report, f1_score

from model_bundle import KumaoniHybridPOSModel

PROJ_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJ_DIR / "data"
BUNDLE_PATH = PROJ_DIR / "models" / "kumaoni_hybrid_pos_bundle.pkl"


def evaluate_split(model: KumaoniHybridPOSModel, split_name: str, train_vocab: set[str], mode: str) -> dict:
    recs = json.loads((DATA_DIR / f"{split_name}.json").read_text(encoding="utf-8"))
    y_true, y_pred, oov_true, oov_pred = [], [], [], []

    for r in recs:
        preds = model.predict_tokens(r["sentence"], mode=mode)
        for w, gt, p in zip(r["sentence"], r["labels"], preds):
            y_true.append(gt)
            y_pred.append(p["upos"])
            if w.lower() not in train_vocab:
                oov_true.append(gt)
                oov_pred.append(p["upos"])

    rep = classification_report(y_true, y_pred, output_dict=True, zero_division=0)
    return {
        "split": split_name,
        "mode": mode,
        "tokens": len(y_true),
        "token_accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "oov_tokens": len(oov_true),
        "oov_accuracy": round(float(accuracy_score(oov_true, oov_pred)), 4) if oov_true else 0.0,
        "PROPN_f1": round(float(rep.get("PROPN", {}).get("f1-score", 0.0)), 4),
    }


def main():
    model = KumaoniHybridPOSModel.load(BUNDLE_PATH)
    train_recs = json.loads((DATA_DIR / "train.json").read_text(encoding="utf-8"))
    train_vocab = {w.lower() for r in train_recs for w in r["sentence"]}

    for split in ("dev", "test"):
        for mode in ("baseline", "hybrid"):
            print(json.dumps(evaluate_split(model, split, train_vocab, mode)))


if __name__ == "__main__":
    main()
