#!/usr/bin/env python3
"""Minimalist Streamlit UI for the Kumaoni Hybrid POS Tagger with Single & Batch Tagging."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from model_bundle import KumaoniHybridPOSModel

PROJ_DIR = Path(__file__).resolve().parent
BUNDLE_PATH = PROJ_DIR / "models" / "kumaoni_hybrid_pos_bundle.pkl"

TAG_DESCRIPTIONS = {
    "NOUN": "Common Noun",
    "PROPN": "Proper Noun",
    "VERB": "Verb",
    "AUX": "Auxiliary",
    "ADJ": "Adjective",
    "ADV": "Adverb",
    "PRON": "Pronoun",
    "DET": "Determiner",
    "ADP": "Postposition",
    "CCONJ": "Coordinating Conj.",
    "SCONJ": "Subordinating Conj.",
    "PART": "Particle",
    "NUM": "Numeral",
    "INTJ": "Interjection",
    "PUNCT": "Punctuation",
    "X": "Other",
}


@st.cache_resource
def load_model() -> KumaoniHybridPOSModel:
    return KumaoniHybridPOSModel.load(BUNDLE_PATH)


def main():
    st.set_page_config(
        page_title="Kumaoni POS Tagger",
        page_icon="🏷️",
        layout="centered",
        initial_sidebar_state="collapsed",
    )

    if not BUNDLE_PATH.exists():
        st.error(f"Model bundle not found at `{BUNDLE_PATH}`. Run `python3 save_model.py` first.")
        st.stop()

    model = load_model()

    st.title("Kumaoni POS Tagger")
    tab_single, tab_batch = st.tabs(["Tag Sentence", "Batch Tagging"])

    with tab_single:
        text_input = st.text_area(
            "Enter Kumaoni sentence",
            value="Tum ki karan lagirya chha?",
            height=90,
            label_visibility="collapsed",
            placeholder="Enter a Kumaoni sentence...",
        )
        st.button("Tag", type="primary")

        if text_input.strip():
            preds = model.predict_text(text_input, mode="hybrid")
            if preds:
                df = pd.DataFrame(
                    [
                        {
                            "Token": p["token"],
                            "POS Tag": p["upos"],
                            "Meaning": TAG_DESCRIPTIONS.get(p["upos"], ""),
                        }
                        for p in preds
                    ]
                )
                st.dataframe(df, hide_index=True, use_container_width=True)

    with tab_batch:
        uploaded = st.file_uploader(
            "Upload .txt (one sentence per line) or .json",
            type=["txt", "json"],
        )
        batch_text = st.text_area(
            "Paste sentences (one per line)",
            value="Tum ki karan lagirya chha?\nMain Almora me raun chu.",
            height=130,
            placeholder="One Kumaoni sentence per line...",
        )

        if st.button("Tag Batch", type="primary"):
            records_out = []
            if uploaded is not None:
                raw_bytes = uploaded.read().decode("utf-8")
                if uploaded.name.endswith(".json"):
                    items = json.loads(raw_bytes)
                    for idx, item in enumerate(items):
                        toks = item["sentence"] if isinstance(item, dict) else item
                        preds = model.predict_tokens(toks, mode="hybrid")
                        records_out.append({"index": idx, "sentence": [p["token"] for p in preds], "labels": [p["upos"] for p in preds]})
                else:
                    for idx, line in enumerate([l.strip() for l in raw_bytes.splitlines() if l.strip()]):
                        preds = model.predict_text(line, mode="hybrid")
                        records_out.append({"index": idx, "sentence": [p["token"] for p in preds], "labels": [p["upos"] for p in preds]})
            else:
                for idx, line in enumerate([l.strip() for l in batch_text.splitlines() if l.strip()]):
                    preds = model.predict_text(line, mode="hybrid")
                    records_out.append({"index": idx, "sentence": [p["token"] for p in preds], "labels": [p["upos"] for p in preds]})

            if records_out:
                st.success(f"Tagged {len(records_out)} sentences.")
                preview_df = pd.DataFrame(
                    [
                        {
                            "Index": rec["index"],
                            "Tagged": " ".join(f"{w}/{t}" for w, t in zip(rec["sentence"], rec["labels"])),
                        }
                        for rec in records_out[:20]
                    ]
                )
                st.dataframe(preview_df, hide_index=True, width="stretch")
                st.download_button(
                    "Download JSON",
                    data=json.dumps(records_out, indent=2, ensure_ascii=False),
                    file_name="kumaoni_batch_tagged.json",
                    mime="application/json",
                )


if __name__ == "__main__":
    main()
