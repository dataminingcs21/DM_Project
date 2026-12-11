"""Page 4 — Benchmark des modèles (v2, sans `Destination Port`).

Trois vues, toutes lues dans ``reports/v2/`` :

A. **Screening (S1)** — les 7 candidats, modèles de **base** (Dummy, régression logistique, arbre de
   décision) vs **ensembles** (forêt aléatoire, Extra Trees, XGBoost, LightGBM), en CV stratifiée
   (moyenne ± écart-type sur les plis).
B. **CV confirmatoire** — les trois finalistes sur l'ensemble des données d'entraînement (5×2).
C. **Test** — le modèle final sur le jeu de test, avec les intervalles de confiance bootstrap 95 %
   (``scripts/29_test_statistics.py``).
"""

from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

import style
import v2_service as V

FAMILY_COLORS = alt.Scale(domain=["base", "ensemble"], range=[style.WARN, style.ACCENT])
FAMILY_FR = {"base": "base", "ensemble": "ensemble", "autre": "autre"}


def _with_display(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["modèle"] = df["model"].map(V.DISPLAY).fillna(df["model"])
    df["famille"] = df["model"].map(V.family_of)
    return df


def screening_section() -> None:
    s1 = V.s1_summary()
    if s1 is None:
        V.missing_v2_hint(V.SCREEN_DIR / "s1_summary.csv", "22_screening.py")
        return
    df = _with_display(s1)
    st.markdown(
        "Étage S1 du protocole : les 7 candidats avec pondération de classes, sur un échantillon stratifié "
        "de 25 % des données d'entraînement, pipeline sans fuite refait dans chaque pli. "
        "**Métrique primaire : macro-F1 (15 classes).**"
    )
    metric = st.selectbox("Métrique", {
        "macro_f1_plain": "macro-F1 (15 classes)",
        "reliable_macro_f1_corrected": "macro-F1 fiable (12 classes)",
        "balanced_accuracy": "exactitude équilibrée",
    }.keys(), format_func=lambda k: {
        "macro_f1_plain": "macro-F1 (15 classes)",
        "reliable_macro_f1_corrected": "macro-F1 fiable (12 classes)",
        "balanced_accuracy": "exactitude équilibrée",
    }[k], key="bench_metric")
    mean_col, std_col = f"{metric}_mean", f"{metric}_std"
    bars = alt.Chart(df).mark_bar().encode(
        x=alt.X(f"{mean_col}:Q", title="moyenne sur les plis"),
        y=alt.Y("modèle:N", sort="-x", title=None),
        color=alt.Color("famille:N", scale=FAMILY_COLORS, title="famille"),
        tooltip=["modèle", "famille", alt.Tooltip(f"{mean_col}:Q", format=".4f", title="moyenne"),
                 alt.Tooltip(f"{std_col}:Q", format=".4f", title="écart-type")],
    )
    err = alt.Chart(df).mark_errorbar(color="white").encode(
        x=f"{mean_col}:Q", xError=f"{std_col}:Q", y=alt.Y("modèle:N", sort="-x"))
    st.altair_chart((bars + err).properties(title="Modèles de base vs ensembles (CV stratifiée)", height=320),
                    width="stretch")
    show = df[["modèle", "famille", "macro_f1_plain_mean", "macro_f1_plain_std",
               "reliable_macro_f1_corrected_mean", "reliable_macro_f1_corrected_std",
               "balanced_accuracy_mean"]].round(4)
    show.columns = ["modèle", "famille", "macro-F1 moy.", "macro-F1 σ", "macro-F1 fiable moy.",
                    "macro-F1 fiable σ", "exact. équilibrée"]
    st.dataframe(show.sort_values("macro-F1 moy.", ascending=False), hide_index=True, width="stretch")
    st.caption("Les modèles de base (Dummy, régression logistique, arbre) situent le plancher ; "
               "les ensembles (forêt, Extra Trees, XGBoost, LightGBM) les dominent nettement.")


def confirmatory_section() -> None:
    rep = V.confirmatory()
    if rep is None:
        V.missing_v2_hint(V.CONFIRM_DIR / "confirmatory_cv.json", "23_confirmatory_cv.py")
        return
    df = _with_display(pd.DataFrame(rep["summary"]))
    st.markdown(
        f"CV confirmatoire **{rep.get('cv', '5×2')}** sur **{rep['train_rows']:,}** lignes d'entraînement, "
        f"{len(rep['features'])} variables (`Destination Port` exclue), aucune ligne de test lue."
    )
    long = df.melt(id_vars=["modèle"], value_vars=["macro_f1_corrected_mean", "reliable_macro_f1_corrected_mean"],
                   var_name="métrique", value_name="valeur")
    long["métrique"] = long["métrique"].map({
        "macro_f1_corrected_mean": "macro-F1 (15 cl.)", "reliable_macro_f1_corrected_mean": "macro-F1 fiable (12 cl.)"})
    st.altair_chart(
        alt.Chart(long).mark_bar().encode(
            y=alt.Y("modèle:N", title=None), x=alt.X("valeur:Q", scale=alt.Scale(domain=[0.8, 0.95])),
            yOffset="métrique:N", color=alt.Color("métrique:N", scale=alt.Scale(range=[style.ACCENT, style.BENIGN])),
            tooltip=["modèle", "métrique", alt.Tooltip("valeur:Q", format=".4f")],
        ).properties(title="Finalistes : macro-F1 primaire vs fiable", height=260),
        width="stretch",
    )
    show = df[["modèle", "macro_f1_corrected_mean", "macro_f1_corrected_std",
               "reliable_macro_f1_corrected_mean", "reliable_macro_f1_corrected_std",
               "false_alarm_rate_mean"]].round(4)
    show.columns = ["modèle", "macro-F1 moy.", "macro-F1 σ", "macro-F1 fiable moy.", "macro-F1 fiable σ", "fausses alertes"]
    st.dataframe(show, hide_index=True, width="stretch")
    selected = V.DISPLAY.get(rep.get("selected_final_model", ""), rep.get("selected_final_model", ""))
    st.warning(
        f"**Sélection : {selected}.** Le script a classé sur le macro-F1 **fiable** (co-primaire), alors que "
        "la règle pré-enregistrée (protocole §3/§6) classe sur le macro-F1 **primaire** (15 classes), sur "
        "lequel XGBoost mène (+0,029). La forêt est conservée pour une raison **déclarée après coup** (égalité "
        "sur le fiable, moitié moins de fausses alertes). Voir *Sélection de modèle* et `docs/protocol.md` §13."
    )


def test_section() -> None:
    stt = V.statistics()
    if stt is None:
        V.missing_v2_hint(V.FINAL_DIR / "statistics.json", "29_test_statistics.py")
        return
    st.markdown(
        f"Modèle final **{V.DISPLAY.get(stt['final_model'], stt['final_model'])}** sur le jeu de test "
        f"({stt['n_test']:,} lignes, lues une seule fois). Intervalles bootstrap 95 % "
        f"({stt['bootstrap']['replicates']} rééchantillonnages stratifiés, graine {stt['bootstrap']['seed']})."
    )
    h = stt["bootstrap"]["headline"]
    rows = [{"métrique": fr, "estimation": h[k]["estimate"], "bas": h[k]["ci_low"], "haut": h[k]["ci_high"]}
            for k, fr in [("macro_f1", "macro-F1 (15 cl.)"), ("reliable_macro_f1", "macro-F1 fiable (12 cl.)"),
                          ("balanced_accuracy", "exactitude équilibrée"), ("mcc", "MCC")]]
    hdf = pd.DataFrame(rows)
    base = alt.Chart(hdf).encode(y=alt.Y("métrique:N", sort=None, title=None))
    pts = base.mark_point(color=style.ACCENT, filled=True, size=90).encode(
        x=alt.X("estimation:Q", scale=alt.Scale(domain=[0.84, 1.0]), title="valeur [IC 95 %]"),
        tooltip=["métrique", alt.Tooltip("estimation:Q", format=".4f"),
                 alt.Tooltip("bas:Q", format=".4f"), alt.Tooltip("haut:Q", format=".4f")])
    bars = base.mark_rule(color=style.MUTED).encode(x="bas:Q", x2="haut:Q")
    st.altair_chart((bars + pts).properties(title="Métriques du modèle final avec IC 95 %", height=200), width="stretch")

    pc = stt["bootstrap"]["per_class_f1"]
    pcf = pd.DataFrame([{"classe": k, "F1": v["estimate"], "bas": v["ci_low"], "haut": v["ci_high"],
                         "fiable": "oui" if v["reliable"] else "non"} for k, v in pc.items()]).sort_values("F1", ascending=False)
    st.dataframe(pcf.round(4), hide_index=True, width="stretch", height=380)
    mc = stt["mcnemar_final_vs_reference"]
    d = stt["bootstrap"]["macro_f1_difference_final_minus_reference"]
    st.caption(
        f"McNemar vs référence (arbre) : p = {mc['p_value']:.3f} ({mc['method']}). "
        f"Différence de macro-F1 (final − référence) : {d['estimate']:.4f} "
        f"[{d['ci_low']:.4f}, {d['ci_high']:.4f}], IC "
        + ("excluant" if d['excludes_zero'] else "incluant") + " zéro."
    )


def render() -> None:
    st.title("4. Benchmark des modèles")
    style.hero(
        "Modèles de base vs ensembles sous validation croisée stratifiée avec un pipeline sans fuite, "
        "puis le modèle final sur le test avec intervalles de confiance.",
        ["CV stratifiée", "base vs ensemble", "moyenne ± écart-type", "IC bootstrap 95 %", "sans port"],
    )
    tab_a, tab_b, tab_c = st.tabs(["Screening (base vs ensembles)", "CV confirmatoire (finalistes)",
                                   "Test (modèle final, IC 95 %)"])
    with tab_a:
        screening_section()
    with tab_b:
        confirmatory_section()
    with tab_c:
        test_section()
