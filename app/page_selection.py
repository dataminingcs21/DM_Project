"""Leak-free rebuild (v2) - Model selection: screening (S1 ranking, S2 strategy) and the confirmatory CV.

Reads only committed artifacts in ``reports/v2/screening/`` and ``reports/v2/confirmatory/``. No compute.
Shows why the random forest was selected, and the balanced-accuracy-vs-macro-F1 lesson from logistic regression.
"""

from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

import analysis_data as D
import style
from config import settings

SCR_DIR = settings.REPORTS_DIR / "v2" / "screening"
CONF_DIR = settings.REPORTS_DIR / "v2" / "confirmatory"

NAMES = {"dummy": "Dummy", "decision_tree": "Decision Tree", "random_forest": "Random Forest",
         "extra_trees": "Extra Trees", "xgboost": "XGBoost", "lightgbm": "LightGBM",
         "logistic_regression": "Logistic Regression"}


def _s1_section(s1: pd.DataFrame) -> None:
    df = s1.copy()
    df["model"] = df["model"].map(lambda m: NAMES.get(m, m))
    chart = (
        alt.Chart(df)
        .mark_bar(color=style.ACCENT, height=18)
        .encode(
            y=alt.Y("model:N", sort=alt.EncodingSortField(field="macro_f1_corrected_mean", op="max", order="descending"), title=None),
            x=alt.X("macro_f1_corrected_mean:Q", title="macro-F1 (prior-corrected)", scale=alt.Scale(domain=[0, 1])),
            tooltip=["model", alt.Tooltip("macro_f1_corrected_mean:Q", format=".3f"),
                     alt.Tooltip("reliable_macro_f1_corrected_mean:Q", format=".3f"),
                     alt.Tooltip("balanced_accuracy_mean:Q", format=".3f")],
        )
        .properties(height=260, title="Stage S1: candidate ranking on the 25 % sample")
    )
    st.altair_chart(chart, width="stretch")
    lr = s1[s1["model"] == "logistic_regression"]
    if not lr.empty:
        row = lr.iloc[0]
        style.verdict(
            True, "Why macro-F1, not balanced accuracy, is the primary metric",
            f"Logistic regression records the highest balanced accuracy of any model "
            f"({row['balanced_accuracy_mean']:.3f}) yet a macro-F1 of only {row['macro_f1_corrected_mean']:.3f}: "
            "class weighting buys recall on rare classes at ruinous precision. Balanced accuracy can be bought with "
            "recall alone; macro-F1 penalises the resulting false alarms.",
        )


def _s2_section(decisions: dict) -> None:
    rows = [{"finalist": NAMES.get(m, m), "chosen strategy": d.get("chosen"), "reason": d.get("reason")}
            for m, d in (decisions or {}).items()]
    if rows:
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    st.caption(
        "Stage S2 compared class weighting against BENIGN undersampling, SMOTE and SMOTE+Tomek for each tree "
        "finalist. The pre-registered rule keeps class weighting unless another strategy is both Holm-significant "
        "and materially (≥0.005 macro-F1) better; none was, so all three finalists keep the simplest, cheapest option."
    )


def _confirmatory_section(summary: list, tests: pd.DataFrame | None, selected: str) -> None:
    rows = [{"model": NAMES.get(r["model"], r["model"]),
             "reliable macro-F1": r["reliable_macro_f1_corrected_mean"],
             "± (std)": r["reliable_macro_f1_corrected_std"],
             "full macro-F1": r["macro_f1_corrected_mean"],
             "balanced acc.": r["balanced_accuracy_mean"],
             "selected": "✓" if r["model"] == selected else ""} for r in summary]
    frame = pd.DataFrame(rows)
    st.dataframe(frame.style.format({"reliable macro-F1": "{:.4f}", "± (std)": "{:.4f}",
                                     "full macro-F1": "{:.4f}", "balanced acc.": "{:.3f}"}),
                 hide_index=True, width="stretch")
    st.caption(
        f"Confirmatory 5×2 CV on the full training split. Selection metric is the reliable macro-F1, on which the "
        f"three finalists are a near-tie (**{NAMES.get(selected, selected)}** selected). Note the inversion: the "
        "gradient boosters lead on the *full* 15-class macro-F1 (the rare classes), while the random forest leads on "
        "the *reliable* 12-class macro-F1."
    )
    if tests is not None and not tests.empty:
        t = tests.copy()
        t["comparison"] = t["name"].map(lambda m: NAMES.get(m, m)) + " vs " + t["vs"].map(lambda m: NAMES.get(m, m))
        st.markdown("**Corrected pairwise tests (Nadeau–Bengio, Holm-adjusted):**")
        st.dataframe(t[["comparison", "mean_diff", "t", "p", "p_holm"]].style.format(
            {"mean_diff": "{:+.4f}", "t": "{:.3f}", "p": "{:.3f}", "p_holm": "{:.3f}"}),
            hide_index=True, width="stretch")
        st.caption("No finalist is significantly better than the random forest (Holm p ≈ 0.19), so the selection is "
                   "defensible rather than decisive — and we say so in the report.")


def render() -> None:
    st.title("Sélection de modèle (v2)")
    style.hero(
        "How the final model was chosen, before the test set was touched: a cheap screening to rank candidates and "
        "pick an imbalance strategy, then a full-data confirmatory cross-validation.",
        ["S1 ranking", "S2 strategy", "5×2 confirmatory", "corrected tests"],
    )
    s1 = D.read_csv(str(SCR_DIR / "s1_summary.csv"))
    screening = D.read_json(str(SCR_DIR / "screening_report.json"))
    conf = D.read_json(str(CONF_DIR / "confirmatory_cv.json"))
    tests = D.read_csv(str(CONF_DIR / "finalist_tests.csv"))
    if s1 is None or screening is None or conf is None:
        D.missing_hint(SCR_DIR / "s1_summary.csv", "22_screening.py")
        return

    st.subheader("A. Screening — Stage S1 (ranking)")
    _s1_section(s1)
    st.divider()
    st.subheader("B. Screening — Stage S2 (imbalance strategy)")
    _s2_section((screening.get("s2") or {}).get("decisions", {}))
    st.divider()
    st.subheader("C. Confirmatory cross-validation and the final choice")
    _confirmatory_section(conf.get("summary", []), tests, conf.get("selected_final_model", ""))
    st.markdown(
        "**The chain, pre-registered.** Screening ran on a 25 % prior-corrected sample; the confirmatory CV on the "
        "full training split with no tuning (so the numbers are a floor); the final model was fixed here, and only "
        "then was the test set read once. Every step is in `docs/protocol.md` with its dated amendment."
    )
