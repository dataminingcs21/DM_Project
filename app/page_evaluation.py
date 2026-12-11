"""Leak-free rebuild (v2) - Test-set evaluation: the single honest measurement, final RF vs a decision-tree reference.

Reads only committed artifacts in ``reports/v2/final_test/`` (JSON + CSV). No model load, no compute.
"""

from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

import analysis_data as D
import style
from config import settings

TEST_DIR = settings.REPORTS_DIR / "v2" / "final_test"

METRIC_LABELS = {
    "macro_f1": "macro-F1 (15 classes)", "reliable_macro_f1": "reliable macro-F1 (12 classes)",
    "weighted_f1": "weighted-F1", "balanced_accuracy": "balanced accuracy", "mcc": "MCC",
    "accuracy": "accuracy", "detection_rate": "detection rate", "false_alarm_rate": "false-alarm rate",
}


def _headline(report: dict) -> None:
    fm = report.get("final_metrics", {})
    style.kpi_row(
        [
            ("Macro-F1", f"{fm.get('macro_f1', float('nan')):.3f}", "all 15 classes", style.ACCENT),
            ("Reliable macro-F1", f"{fm.get('reliable_macro_f1', float('nan')):.3f}", "12 classes ≥30 test rows", style.BENIGN),
            ("Detection rate", f"{fm.get('detection_rate', float('nan')):.2%}", "attacks caught", style.BENIGN),
            ("False-alarm rate", f"{fm.get('false_alarm_rate', float('nan')):.3%}", "benign flagged", style.WARN),
        ]
    )


def _comparison_table(report: dict) -> None:
    final, ref = report.get("final_metrics", {}), report.get("reference_metrics", {})
    rows = [{"metric": lab, report.get("final_model", "final"): final.get(k), report.get("reference_model", "reference"): ref.get(k)}
            for k, lab in METRIC_LABELS.items()]
    frame = pd.DataFrame(rows)
    fmt = {c: "{:.4f}" for c in frame.columns if c != "metric"}
    st.dataframe(frame.style.format(fmt), hide_index=True, width="stretch")
    st.caption(
        f"The final model ({report.get('final_model', '?')}) was selected by the confirmatory cross-validation "
        f"*before* the test set was read. The decision tree is a transparent reference. On a random split this "
        "dataset is nearly saturated, so the margin is small by design — the day-split is where the honest "
        "difference shows."
    )


def _per_class_chart(per_class: pd.DataFrame) -> None:
    pc = per_class.copy()
    pc["kind"] = pc["reliable"].map({True: "reliable (≥30 rows)", False: "rare (<30 rows)"})
    chart = (
        alt.Chart(pc)
        .mark_bar(height=16)
        .encode(
            y=alt.Y("class:N", sort=alt.EncodingSortField(field="f1", op="max", order="descending"), title=None),
            x=alt.X("f1:Q", title="F1", scale=alt.Scale(domain=[0, 1])),
            color=alt.Color("kind:N", title=None, scale=alt.Scale(
                domain=["reliable (≥30 rows)", "rare (<30 rows)"], range=[style.BENIGN, style.MUTED])),
            tooltip=["class", alt.Tooltip("precision:Q", format=".3f"), alt.Tooltip("recall:Q", format=".3f"),
                     alt.Tooltip("f1:Q", format=".3f"), alt.Tooltip("test_support:Q", format=",.0f")],
        )
        .properties(height=400, title="Per-class F1 on the test set (final model)")
    )
    st.altair_chart(chart, width="stretch")
    st.caption(
        "Macro-F1 is pulled down by the web attacks (XSS, Brute Force) and Bot. The rare classes (grey: Heartbleed, "
        "Sql Injection, Infiltration) have too few test rows for a stable F1 and are excluded from the reliable macro-F1."
    )


def _confusion(matrix: pd.DataFrame) -> None:
    m = matrix.rename(columns={matrix.columns[0]: "true"})
    long = m.melt(id_vars="true", var_name="predicted", value_name="count")
    long["count"] = pd.to_numeric(long["count"], errors="coerce").fillna(0)
    totals = long.groupby("true")["count"].transform("sum")
    long["row share"] = (long["count"] / totals).fillna(0)
    long["off_diagonal"] = long["true"] != long["predicted"]
    chart = (
        alt.Chart(long)
        .mark_rect()
        .encode(
            x=alt.X("predicted:N", title="predicted", sort=list(m.columns[1:])),
            y=alt.Y("true:N", title="true", sort=list(m["true"])),
            color=alt.Color("row share:Q", title="row share", scale=alt.Scale(scheme="tealblues")),
            tooltip=["true", "predicted", alt.Tooltip("count:Q", format=",.0f"), alt.Tooltip("row share:Q", format=".2%")],
        )
        .properties(height=460, title="Confusion matrix (colour = share of each true class; hover for counts)")
    )
    st.altair_chart(chart, width="stretch")


def render() -> None:
    st.title("Évaluation sur le test (v2)")
    style.hero(
        "The test set, read exactly once: the final model's honest numbers, its per-class breakdown and confusion "
        "matrix, against a transparent decision-tree reference.",
        ["test set used once", "macro-F1 + reliable", "per-class", "RF vs decision tree"],
    )
    report = D.read_json(str(TEST_DIR / "final_test.json"))
    per_class = D.read_csv(str(TEST_DIR / "per_class.csv"))
    matrix = D.read_csv(str(TEST_DIR / "confusion_matrix.csv"))
    if report is None or per_class is None or matrix is None:
        D.missing_hint(TEST_DIR / "final_test.json", "24_final_test.py")
        return

    _headline(report)
    st.divider()
    st.subheader("A. Final model vs decision-tree reference")
    _comparison_table(report)
    st.divider()
    st.subheader("B. Per-class F1")
    _per_class_chart(per_class)
    st.divider()
    st.subheader("C. Confusion matrix")
    _confusion(matrix)
    st.markdown(
        "**Reading this honestly.** v1 reported macro-F1 above 0.99; that figure came from preprocessing fitted on "
        "all rows, selection on the test set, and SMOTE before the split. Removing all three and excluding the "
        "`Destination Port` shortcut, the same task supports macro-F1 ≈ 0.90 — the leak-free measurement of what was "
        "always a contaminated score."
    )
