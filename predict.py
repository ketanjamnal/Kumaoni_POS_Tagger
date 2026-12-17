#!/usr/bin/env python3
"""Predict POS tags on any Kumaoni sentence using the saved model bundle."""

from __future__ import annotations

import argparse
from pathlib import Path

from model_bundle import KumaoniHybridPOSModel

PROJ_DIR = Path(__file__).resolve().parent
BUNDLE_PATH = PROJ_DIR / "models" / "kumaoni_hybrid_pos_bundle.pkl"


def main():
    parser = argparse.ArgumentParser(description="Tag Kumaoni sentences with the trained CRF POS Tagger.")
    parser.add_argument("--text", type=str, default=None, help="Kumaoni sentence to tag")
    parser.add_argument("--baseline-only", action="store_true", help="Use baseline CRF without lexicon/rules")
    args = parser.parse_args()

    model = KumaoniHybridPOSModel.load(BUNDLE_PATH)
    mode = "baseline" if args.baseline_only else "hybrid"

    if args.text:
        for p in model.predict_text(args.text, mode=mode):
            print(f"{p['token']:16s} {p['upos']}")
        return

    print("Kumaoni POS Tagger (type 'quit' to exit)")
    while True:
        s = input("\nEnter Kumaoni sentence: ").strip()
        if s.lower() in {"quit", "exit", "q"}:
            break
        if s:
            for p in model.predict_text(s, mode=mode):
                print(f"  {p['token']:16s} {p['upos']}")


if __name__ == "__main__":
    main()
