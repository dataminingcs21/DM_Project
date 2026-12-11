"""Leak-free rebuild (v2) - Pipeline & features: the leak-free pipeline, its steps, and the feature set.

Reads only committed artifacts in ``reports/v2/confirmatory/confirmatory_cv.json`` (feature set) and
``reports/v2/screening/screening_report.json`` (class imbalance). No compute.
"""

from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

import analysis_data as D
import style
from config import settings

CONF_DIR = settings.REPORTS_DIR / "v2" / "confirmatory"
SCR_DIR = settings.REPORTS_DIR / "v2" / "screening"

STEPS = [
    ("1", "Infinities → missing: CICFlowMeter emits inf for rates over zero-duration flows."),
    ("2", "Median imputation on the training-fold median (robust to heavy tails)."),
    ("3", "Signed log1p: compresses the many-orders-of-magnitude range, keeps sign."),
    ("4", "Constant + correlation filter: drop constants and one of each |r|≥0.95 pair, per fold."),
    ("5", "Standardise: zero-mean/unit-variance on training-fold statistics only."),
    ("6", "Imbalance handling (fit-time only): class weighting here — never resamples validation/test."),
    ("7", "The classifier (the selected Random Forest)."),
]


def _imbalance_chart(class_counts: list) -> None:
    df = pd.DataFrame(class_counts)
    if "train_full" not in df.columns:
        return
    df = df.sort_values("train_full", ascending=False)
    chart = (
        alt.Chart(df)
        .mark_bar(color=style.ACCENT, height=15)
        .encode(
            y=alt.Y("class:N", sort=list(df["class"]), title=None),
            x=alt.X("train_full:Q", title="training rows (log scale)", scale=alt.Scale(type="log")),
            tooltip=["class", alt.Tooltip("train_full:Q", format=",.0f")],
        )
        .properties(height=380, title="Class imbalance in the training split (log scale)")
    )
    st.altair_chart(chart, width="stretch")
    st.caption(
        "BENIGN is ~1.68 M rows while Heartbleed has 9 — about five orders of magnitude. This is why an imbalance "
        "strategy is needed, and why the rarest classes are reported but excluded from the reliable macro-F1."
    )


def render() -> None:
    st.title("Pipeline & variables (v2)")
    style.hero(
        "The architectural defence against leakage: every data-derived step lives inside one pipeline that is "
        "refitted from scratch in each cross-validation fold, so nothing it learns has seen the validation rows.",
        ["one Pipeline", "refit per fold", "fit-time resampling", "no Destination Port"],
    )
    conf = D.read_json(str(CONF_DIR / "confirmatory_cv.json"))
    screening = D.read_json(str(SCR_DIR / "screening_report.json"))
    if conf is None:
        D.missing_hint(CONF_DIR / "confirmatory_cv.json", "23_confirmatory_cv.py")
        return

    st.subheader("A. The leak-free pipeline, in order")
    style.steps(STEPS)
    style.verdict(
        True, "Why this cannot leak",
        "Because the pipeline is cloned and refitted on each fold's training rows only, no median, scale, "
        "correlation decision or synthetic sample can have seen that fold's validation rows. The same object is "
        "refitted on the whole training split and applied, untouched, to the test set — read exactly once.",
    )

    st.divider()
    st.subheader("B. Features")
    feats = conf.get("features", [])
    excluded = conf.get("excluded_features", [])
    style.kpi_row(
        [
            ("Candidate features", str(len(feats)), "after excluding Destination Port", style.ACCENT),
            ("Kept after filter", "~39", "constants + correlated dropped, per fold", style.BENIGN),
            ("Excluded by design", ", ".join(excluded) or "none", "label-in-disguise shortcut", style.WARN),
        ]
    )
    st.markdown(
        "**Why `Destination Port` is excluded.** In CIC-IDS2017 each attack was staged against a fixed service, so "
        "the destination port is very nearly a label in disguise — v1's single most important feature. A model that "
        "reads it memorises the experimental setup rather than attack behaviour and would not transfer to a network "
        "where the same attack targets a different port. v2 learns from flow *behaviour* only."
    )
    with st.expander(f"The {len(feats)} candidate flow features"):
        st.dataframe(pd.DataFrame({"feature": feats}), hide_index=True, width="stretch", height=320)

    if screening is not None and screening.get("class_counts"):
        st.divider()
        st.subheader("C. The imbalance the pipeline must handle")
        _imbalance_chart(screening["class_counts"])
