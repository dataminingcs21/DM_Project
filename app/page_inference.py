"""Page 5 — Inférence par lot (CSV) avec le modèle v2 (sans `Destination Port`).

Téléchargez un modèle de CSV, importez vos flux, validez-les ligne par ligne, obtenez les prédictions et
la distribution des classes, un score si une colonne `Label` est présente, puis exportez le résultat.
Le modèle servi est le pipeline v2 (la forêt aléatoire évaluée si elle est présente, sinon le modèle
démo compact committé) : il sélectionne lui-même ses 65 variables et ignore `Destination Port`.
"""

from __future__ import annotations

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

import style
import v2_service as V
from nids.prediction.v2_predictor import V2PredictorError

MAX_ROWS = 50_000


def _read_csv(upload) -> pd.DataFrame:
    df = pd.read_csv(upload, low_memory=False, nrows=MAX_ROWS)
    df.columns = [str(c).strip() for c in df.columns]
    return df


def render() -> None:
    st.title("5. Inférence par lot (CSV)")
    style.hero(
        "Importez un fichier CSV de flux réseau : le pipeline v2 (sans `Destination Port`) valide les colonnes, "
        "prédit la classe de chaque flux et exporte le résultat.",
        ["modèle sans port", "validation ligne par ligne", "distribution des classes", "export CSV"],
    )

    try:
        predictor = V.get_v2_predictor()
    except V2PredictorError as error:
        st.error(f"Le modèle v2 n'a pas pu être chargé : {error}")
        st.info("Reconstruisez le modèle démo avec `python scripts\\30_build_demo_v2.py`.")
        return

    kind = "démo compact" if predictor.is_demo else "forêt aléatoire évaluée"
    st.caption(
        f"Modèle servi : **{V.DISPLAY.get(predictor.model_name, predictor.model_name)}** ({kind}), "
        f"{len(predictor.features)} variables, `Destination Port` exclue. "
        + ("⚠️ Le modèle démo est un substitut compact ; les scores officiels sont dans `reports/v2/`."
           if predictor.is_demo else "")
    )

    # --- 1. Modèle de CSV téléchargeable ---------------------------------
    samples = V.get_samples()
    template = predictor.template_frame(5, samples=samples)
    st.download_button(
        "⬇️ Télécharger un modèle de CSV (en-têtes des 65 variables + 5 lignes d'exemple)",
        data=template.to_csv(index=False).encode("utf-8"),
        file_name="modele_inference_v2.csv", mime="text/csv",
    )
    if samples is not None and len(samples):
        cols = [c for c in samples.columns]
        st.download_button(
            f"⬇️ Télécharger {len(samples)} flux réels étiquetés (colonne `Label`) pour tester le score",
            data=samples[cols].to_csv(index=False).encode("utf-8"),
            file_name="flux_exemples_etiquetes.csv", mime="text/csv",
        )

    st.divider()
    upload = st.file_uploader("Fichier CSV de flux (une ligne par flux, noms de colonnes CIC-IDS2017)",
                              type=["csv"], key="inf_upload")
    if upload is None:
        st.info(f"Au plus {MAX_ROWS:,} lignes sont lues. Une colonne `Label`, si présente, sert au score.")
        return

    try:
        df = _read_csv(upload)
    except (ValueError, UnicodeDecodeError) as error:
        st.error(f"Le fichier n'a pas pu être lu comme un CSV : {error}")
        return

    st.caption(f"{len(df):,} lignes et {df.shape[1]} colonnes lues.")

    # --- 2. Validation ----------------------------------------------------
    report = predictor.validate_frame(df)
    if report.missing_columns:
        st.error(
            f"{len(report.missing_columns)} colonne(s) de variables manquante(s) : "
            f"{', '.join(report.missing_columns[:8])}"
            + (" …" if len(report.missing_columns) > 8 else "")
            + ". Le fichier ne peut pas être prédit. Utilisez le modèle de CSV ci-dessus."
        )
        return

    col1, col2, col3 = st.columns(3)
    col1.metric("Lignes", f"{len(df):,}")
    col2.metric("Cellules à compléter", f"{report.n_filled:,}",
                help="Valeurs manquantes ou non numériques ; remplies par la médiane d'entraînement (pipeline).")
    col3.metric("Colonnes ignorées", f"{len(report.extra_columns)}",
                help="Colonnes du fichier qui ne sont pas des variables du modèle (dont `Destination Port`, `Label`).")
    if report.issues:
        with st.expander(f"Voir les {len(report.issues)} problèmes de cellules (ligne par ligne, plafonné)"):
            st.dataframe(pd.DataFrame(report.issues), hide_index=True, width="stretch", height=240)
        st.warning(
            "Ces cellules seront remplies par la médiane d'entraînement (comme dans le pipeline d'origine). "
            "Corrigez le fichier si vous préférez des valeurs exactes."
        )
    else:
        st.success("Toutes les cellules des variables sont numériques et complètes.")

    # --- 3. Prédiction ----------------------------------------------------
    if not st.button("Prédire ce fichier", type="primary", key="inf_predict"):
        return
    with st.spinner(f"Prédiction de {len(df):,} flux ..."):
        pred = predictor.predict_frame(df)

    out = pd.DataFrame({"ligne": np.arange(1, len(df) + 1), "classe_predite": pred.labels})
    if pred.proba is not None:
        out["confiance"] = np.round(pred.proba.max(axis=1), 4)

    score = predictor.score_frame(df, pred.labels)
    if score is not None and score.n_scored:
        label_col = predictor.label_column(df)
        out.insert(1, "classe_reelle", df[label_col].astype(str).to_numpy())
        out["correct"] = out["classe_reelle"] == out["classe_predite"]
        a, b, c = st.columns(3)
        a.metric("Exactitude", f"{score.accuracy:.4f}")
        b.metric("Macro-F1", f"{score.macro_f1:.4f}")
        c.metric("F1 pondéré", f"{score.weighted_f1:.4f}")
        st.caption(f"Score calculé sur {score.n_scored:,} lignes dont l'étiquette est une classe connue."
                   + (f" Étiquettes inconnues ignorées : {', '.join(score.unknown_labels)}." if score.unknown_labels else ""))

    # --- 4. Distribution + table + export --------------------------------
    counts = (pd.Series(pred.distribution).rename_axis("classe").reset_index(name="flux")
              .sort_values("flux", ascending=False))
    st.altair_chart(
        alt.Chart(counts).mark_bar(color=style.ACCENT).encode(
            x=alt.X("flux:Q", title="flux"), y=alt.Y("classe:N", sort="-x", title=None),
            tooltip=["classe", "flux"]).properties(title="Distribution des classes prédites", height=300),
        width="stretch",
    )
    st.dataframe(out, hide_index=True, width="stretch", height=320)
    st.download_button(
        "⬇️ Télécharger les prédictions (CSV)", data=out.to_csv(index=False).encode("utf-8"),
        file_name="predictions_v2.csv", mime="text/csv", type="primary",
    )
