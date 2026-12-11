"""Page 5 - Explainability (SHAP): what the v2 final model relies on, and why one flow was flagged.

Reads only the small committed artifacts in ``reports/v2/shap/`` (JSON, CSVs, PNG figures) produced by
``scripts/26_shap_report.py``, so the page works on a fresh checkout without the 266 MB fitted model.
The figures are exact TreeSHAP over the v2 leak-free pipeline; the additivity identity
``base + sum(SHAP) = output`` is unit-tested (``tests/test_shap_engine.py``) and its residual is shown here.
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

import analysis_data as D
import style
from config import settings

SHAP_DIR = settings.REPORTS_DIR / "v2" / "shap"
FIG_DIR = SHAP_DIR / "figures"
LIME_DIR = settings.REPORTS_DIR / "v2" / "lime"


def _evidence(report: dict) -> None:
    residual = report.get("additivity_residual_max")
    deterministic = report.get("deterministic")
    passed = residual is not None and residual < 1e-6
    style.kpi_row(
        [
            ("Model explained", str(report.get("model", "?")), f"strategy {report.get('strategy', '?')}", style.ACCENT),
            ("Flows explained", f"{report.get('explained_rows', 0):,}", "stratified training sample", None),
            ("Additivity residual", f"{residual:.1e}" if residual is not None else "n/a",
             "max |base + Σshap − output|", style.BENIGN if passed else style.WARN),
            ("Deterministic", "yes" if deterministic else "no", "bit-identical across runs", style.BENIGN if deterministic else style.WARN),
        ]
    )
    style.verdict(
        bool(passed and deterministic),
        "Exact and reproducible" if passed and deterministic else "Check the SHAP run",
        "TreeSHAP reconstructs every class probability to within 1e-6 and the explanations are identical across "
        "runs — the attributions are exact, not sampled approximations." if passed and deterministic else
        "The additivity or determinism check did not pass; regenerate with scripts/26_shap_report.py.",
    )


def _global_section(report: dict) -> None:
    st.subheader("A. What the model relies on overall")
    img = FIG_DIR / "global_importance.png"
    heat = FIG_DIR / "per_class_heatmap.png"
    c1, c2 = st.columns(2)
    if img.is_file():
        c1.image(str(img), caption="Global feature importance (mean |SHAP|, share of total).", width="stretch")
    if heat.is_file():
        c2.image(str(heat), caption="Per-class feature importance (mean |SHAP|).", width="stretch")
    top = report.get("global_top") or []
    if top:
        frame = pd.DataFrame(top)
        keep = [c for c in ("feature", "importance", "mean_abs_shap") if c in frame.columns]
        st.dataframe(frame[keep].rename(columns={"importance": "share of total", "mean_abs_shap": "mean |SHAP|"}),
                     hide_index=True, width="stretch", height=300)
    st.caption(
        "Importance is measured on the transformed features the trees actually split on, pooled over classes. "
        "`Destination Port` is absent by design — it is excluded as a label-in-disguise shortcut (report §4)."
    )


def _waterfall_section(report: dict) -> None:
    st.subheader("B. Why this flow was flagged")
    waterfalls = report.get("waterfalls") or []
    if not waterfalls:
        st.info("No single-flow explanations were saved. Regenerate with scripts/26_shap_report.py.")
        return
    labels = [f"{w.get('true_class', '?')}  →  predicted {w.get('predicted_class', '?')}" for w in waterfalls]
    idx = st.selectbox("Example flow (one per attack type in the sample)", range(len(waterfalls)),
                       format_func=lambda i: labels[i], key="shap_flow")
    w = waterfalls[idx]
    base, out = w.get("base_value"), w.get("output")
    correct = str(w.get("true_class")) == str(w.get("predicted_class"))
    style.kpi_row(
        [
            ("True class", str(w.get("true_class", "?")), "ground truth", None),
            ("Predicted", str(w.get("predicted_class", "?")), "model decision", style.BENIGN if correct else style.ATTACK),
            ("Base value", f"{base:.3f}" if base is not None else "n/a", "prior for this class", style.MUTED),
            ("Output", f"{out:.3f}" if out is not None else "n/a", "base + Σ(SHAP)", style.ACCENT),
        ]
    )
    fig = w.get("figure")
    fig_path = (SHAP_DIR / fig) if fig else None
    if fig_path and fig_path.is_file():
        st.image(str(fig_path), caption="Each bar is a feature's push toward the predicted class; they sum (with the base value) to the output.", width="stretch")
    top = w.get("top_features") or []
    if top:
        st.dataframe(pd.DataFrame(top).rename(columns={"shap_value": "SHAP value (push to predicted class)"}),
                     hide_index=True, width="stretch")
    st.caption(
        "The identity base + Σ(SHAP) = output holds exactly (the residual above is < 1e-6), so these are the "
        "complete reasons for this decision — not a post-hoc rationalisation."
    )


def _lime_section() -> None:
    report = D.read_json(str(LIME_DIR / "lime_report.json"))
    if report is None:
        st.info("LIME results not found. Regenerate with `python scripts\\27_lime_report.py`.")
        return
    rho = report.get("shap_lime_spearman_mean")
    rho_med = report.get("shap_lime_spearman_median")
    style.kpi_row(
        [
            ("SHAP–LIME agreement", f"{rho_med:+.2f}" if rho_med is not None else "n/a",
             f"median Spearman, {report.get('shap_lime_spearman_n', 0)} flows", style.MUTED),
            ("Mean local fidelity", f"{report.get('mean_local_fidelity', float('nan')):.2f}", "LIME surrogate R²", style.ACCENT),
            ("Reproducible", "yes" if report.get("deterministic") else "no", "fixed-seed LIME (to 1e-6)", style.BENIGN if report.get("deterministic") else style.WARN),
            ("Flows explained", str(report.get("flows_explained", 0)), f"{report.get('num_samples', 0)} perturbations each", None),
        ]
    )
    c1, c2 = st.columns(2)
    ex = LIME_DIR / "figures" / "lime_example.png"
    ag = LIME_DIR / "figures" / "agreement.png"
    if ex.is_file():
        c1.image(str(ex), caption="A single flow explained by LIME (local linear surrogate).", width="stretch")
    if ag.is_file():
        c2.image(str(ag), caption="Per-flow rank agreement between LIME and exact TreeSHAP.", width="stretch")
    style.verdict(
        False, "The two methods disagree — and that is informative",
        "SHAP and LIME agree only weakly here. This is expected: the random forest classifies most flows with "
        "near-certainty, so the probability surface is locally flat and LIME's local linear surrogate is poorly "
        "conditioned — a documented LIME limitation. We therefore treat exact TreeSHAP as the primary explanation "
        "and offer LIME as an independent, model-agnostic second opinion, reported honestly rather than tuned to agree.",
    )


def render() -> None:
    st.title("7. Explicabilité (SHAP + LIME)")
    style.hero(
        "Two explanation methods over the v2 leak-free pipeline: exact TreeSHAP (global, per-class, per-flow) and "
        "model-agnostic LIME, plus how well they agree.",
        ["TreeSHAP", "LIME", "additivity < 1e-6", "deterministic", "SHAP–LIME agreement"],
    )
    report = D.read_json(str(SHAP_DIR / "shap_report.json"))
    if report is None:
        D.missing_hint(SHAP_DIR / "shap_report.json", "26_shap_report.py")
        return
    _evidence(report)
    st.divider()
    _global_section(report)
    st.divider()
    _waterfall_section(report)
    st.divider()
    st.subheader("C. A second opinion: LIME, and SHAP–LIME agreement")
    _lime_section()
    st.markdown(
        "**How to read this.** Global importance (A) answers *what the model uses*; the per-class heatmap shows "
        "*which features identify each attack type*; the waterfall (B) answers *why this particular flow was "
        "flagged*. All three are the same exact Shapley attribution at different scopes. The attributions explain "
        "the model's behaviour on the random-split training distribution — read them alongside the day-split "
        "(report §8), which shows that behaviour does not transfer to entirely unseen attack types."
    )
