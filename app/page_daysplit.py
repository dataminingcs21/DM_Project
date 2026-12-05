"""Leak-free rebuild (v2) - Day-split generalisation: detection of attack *types* never seen in training.

The report's headline, made interactive. Reads only committed artifacts in ``reports/v2/day_split/``
(JSON + CSV); no model load, no compute, so it runs from a fresh clone.
"""

from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

import analysis_data as D
import style
from config import settings

DAY_DIR = settings.REPORTS_DIR / "v2" / "day_split"


def _headline(report: dict) -> None:
    pooled = report.get("pooled_detection_unseen")
    ref = (report.get("random_split_reference") or {}).get("detection_rate")
    gap = (ref - pooled) if (pooled is not None and ref is not None) else None
    style.verdict(
        False,
        "Recognising known attacks is not the same as catching new ones",
        "Held out one capture day at a time, the detector catches a fraction of attack types it has never seen — "
        "far below its near-perfect score when the same attacks appear in training. The random split hides this gap.",
    )
    style.kpi_row(
        [
            ("Unseen-attack detection", f"{pooled:.1%}" if pooled is not None else "n/a", "pooled over held-out days", style.ATTACK),
            ("Random-split reference", f"{ref:.1%}" if ref is not None else "n/a", "same detector, attacks seen", style.BENIGN),
            ("The gap", f"{gap:.1%}" if gap is not None else "n/a", "what a random split hides", style.WARN),
            ("Model", str(report.get("model", "?")), "binary BENIGN-vs-attack", style.ACCENT),
        ]
    )


def _collapse_chart(per_class: pd.DataFrame) -> None:
    long = pd.concat(
        [
            per_class.assign(setting="unseen (held-out day)", detection=per_class["detected_unseen"]),
            per_class.assign(setting="seen (random split)", detection=per_class["detected_random_split"]),
        ]
    )[["class", "setting", "detection"]]
    chart = (
        alt.Chart(long)
        .mark_bar(height=11)
        .encode(
            y=alt.Y("class:N", sort=alt.EncodingSortField(field="detection", op="min", order="ascending"), title=None),
            x=alt.X("detection:Q", title="detection rate", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%")),
            yOffset=alt.YOffset("setting:N"),
            color=alt.Color("setting:N", title=None,
                            scale=alt.Scale(domain=["unseen (held-out day)", "seen (random split)"],
                                            range=[style.ATTACK, style.BENIGN])),
            tooltip=["class", "setting", alt.Tooltip("detection:Q", format=".1%")],
        )
        .properties(height=360, title="Detection per attack type: never-seen vs seen in training")
    )
    st.altair_chart(chart, width="stretch")


def _threshold_chart(folds: pd.DataFrame) -> None:
    base = alt.Chart(folds)
    bars = base.mark_bar(color=style.ATTACK, height=16).encode(
        y=alt.Y("held_out:N", sort=alt.EncodingSortField(field="roc_auc", op="max", order="descending"), title=None),
        x=alt.X("detection_rate:Q", title="score", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%")),
        tooltip=["held_out", "unseen_attacks", alt.Tooltip("detection_rate:Q", format=".1%"),
                 alt.Tooltip("roc_auc:Q", format=".3f"), alt.Tooltip("average_precision:Q", format=".3f")],
    )
    roc = base.mark_point(color=style.ACCENT, size=90, filled=True, shape="diamond").encode(
        y=alt.Y("held_out:N", sort=alt.EncodingSortField(field="roc_auc", op="max", order="descending")),
        x=alt.X("roc_auc:Q"),
        tooltip=["held_out", alt.Tooltip("roc_auc:Q", format=".3f")],
    )
    st.altair_chart((bars + roc).properties(height=320,
        title="Why the collapse is largely threshold transfer: detection (red bars) vs ranking ROC-AUC (blue ◆)"),
        width="stretch")
    st.caption(
        "On several held-out days the detection rate at the fixed operating point is near zero while ROC-AUC stays "
        "high (e.g. the Wednesday DoS fold: detection ~1 % but ROC-AUC ~0.98). The model still *ranks* the unseen "
        "attacks above benign traffic — the threshold learned on other days simply does not transfer. Bot and "
        "Infiltration (low average precision) are the genuine misses, not a threshold artefact."
    )


def render() -> None:
    st.title("Day-split generalisation (v2)")
    style.hero(
        "The headline of the leak-free rebuild: hold out one capture day at a time so its attack types are "
        "genuinely unseen, and measure how much the detector still catches.",
        ["leave-one-day-out", "unseen attack types", "the honest test", "training rows only"],
    )
    report = D.read_json(str(DAY_DIR / "day_split_report.json"))
    folds = D.read_csv(str(DAY_DIR / "folds.csv"))
    per_class = D.read_csv(str(DAY_DIR / "per_class.csv"))
    if report is None or folds is None or per_class is None:
        D.missing_hint(DAY_DIR / "day_split_report.json", "25_day_split_v2.py")
        return

    _headline(report)
    st.divider()
    st.subheader("A. The collapse, per attack type")
    _collapse_chart(per_class)
    st.caption(
        "Attacks that resemble something in training survive best (web attacks, the DDoS flood); attacks with their "
        "own signature and no trained-on analogue (Bot, the Patators, Infiltration) are missed almost entirely when "
        "unseen. `Destination Port` is excluded, so none of this is the port shortcut."
    )
    st.divider()
    st.subheader("B. Ranking survives better than fixed-threshold detection")
    _threshold_chart(folds)
    st.divider()
    st.subheader("C. Per held-out day")
    show = folds.rename(columns={
        "held_out": "held-out day", "unseen_attacks": "unseen attacks", "test_rows": "test rows",
        "detection_rate": "detection", "false_alarm_rate": "false alarm", "f1_attack": "F1",
        "roc_auc": "ROC-AUC", "average_precision": "avg. precision"})
    cols = ["held-out day", "unseen attacks", "test rows", "detection", "false alarm", "F1", "ROC-AUC", "avg. precision"]
    st.dataframe(show[cols].style.format({
        "test rows": "{:,.0f}", "detection": "{:.1%}", "false alarm": "{:.2%}",
        "F1": "{:.3f}", "ROC-AUC": "{:.3f}", "avg. precision": "{:.3f}"}),
        hide_index=True, width="stretch")
    ref = report.get("random_split_reference") or {}
    st.markdown(
        f"**The honest message.** Pooled over all held-out days the detector catches "
        f"**{report.get('pooled_detection_unseen', float('nan')):.1%}** of unseen-attack flows, against "
        f"**{ref.get('detection_rate', float('nan')):.1%}** for the same detector under the random split. A model "
        "trained on known attacks is not a detector of novel ones — and because each attack type lives in a single "
        "capture file, an ordinary random split cannot reveal this. This experiment runs on the training-split rows "
        "only, so it never touches the held-out test set and stands on its own (report §8)."
    )
