"""Page d'accueil : synthèse du projet v2 (reconstruction sans fuite), lue depuis reports/v2/**.

Tous les chiffres sont lus dans les fichiers JSON du dépôt ; aucun n'est écrit en dur.
"""

from __future__ import annotations

import streamlit as st

import style
import v2_service as V


def render() -> None:
    st.title("Détection d'attaques réseau sur CIC-IDS2017 — v2")
    style.hero(
        "Reconstruction sans fuite du projet : pipeline hermétique, protocole pré-enregistré, sélection de "
        "modèle déclarée, et une seule lecture du jeu de test. La variable `Destination Port` est exclue.",
        ["protocole pré-enregistré", "pipeline sans fuite", "65 variables", "sans Destination Port",
         "15 classes", "lecture unique du test"],
    )

    ft = V.final_test()
    stt = V.statistics()
    ds = V.day_split()
    if ft is None:
        V.missing_v2_hint(V.FINAL_DIR / "final_test.json", "24_final_test.py")
        return

    fm = ft["final_metrics"]
    model_fr = V.DISPLAY.get(ft.get("final_model", ""), ft.get("final_model", ""))
    style.kpi_row([
        ("Modèle final", model_fr, "sélectionné avant le test (voir §Sélection)", style.ACCENT),
        ("Macro-F1 (15 classes)", f"{fm['macro_f1']:.3f}", "métrique primaire, test tenu à l'écart", None),
        ("Macro-F1 fiable (12 cl.)", f"{fm['reliable_macro_f1']:.3f}", "classes ≥ 30 lignes de test", None),
        ("Fausses alertes", f"{fm['false_alarm_rate']:.2%}", f"détection {fm['detection_rate']:.2%}", style.BENIGN),
    ])
    st.write("")

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Ce que montre la v2")
        st.markdown(
            f"- **{ft['n_test']:,} lignes de test** lues **une seule fois**, par le modèle final et par la "
            f"référence (arbre de décision).\n"
            f"- Modèle final : **{model_fr}**, {len(ft['features'])} variables, `Destination Port` exclue.\n"
            "- La variable `Destination Port` dominait la v1 ; la retirer corrige une fuite liée au banc d'essai.\n"
            "- Les trois classes minuscules (Heartbleed, Sql Injection, Infiltration) sont rapportées à part, "
            "avec des intervalles exacts."
        )
        if stt is not None:
            h = stt["bootstrap"]["headline"]["macro_f1"]
            mc = stt["mcnemar_final_vs_reference"]
            st.markdown(
                f"- **Statistiques (test)** : macro-F1 {h['estimate']:.3f} "
                f"[{h['ci_low']:.3f}, {h['ci_high']:.3f}] (bootstrap 95 %). "
                f"McNemar vs référence : p = {mc['p_value']:.3f}."
            )
    with c2:
        st.subheader("Généralisation aux attaques inédites")
        if ds is not None:
            pooled = ds.get("pooled_detection_unseen")
            ref = ds.get("random_split_reference", {})
            st.markdown(
                f"- En **laissant un jour de capture de côté**, la détection des types d'attaques **jamais vus** "
                f"à l'entraînement tombe à **{pooled:.1%}** (pondérée par le volume).\n"
                f"- Sous le découpage aléatoire (type déjà vu) : **{ref.get('detection_rate', float('nan')):.2%}**.\n"
                "- C'est le chapitre principal : un détecteur appris sur un réseau reconnaît surtout les attaques "
                "de types déjà rencontrés."
            )
        else:
            V.missing_v2_hint(V.DAYSPLIT_DIR / "day_split_report.json", "25_day_split_v2.py")

    st.divider()
    st.subheader("Comment lire cette application")
    style.steps([
        ("1–3", "Qualité des données, visualisations EDA, et validation statistique."),
        ("4", "Benchmark des modèles : modèles de base vs ensembles, CV stratifiée, intervalles de confiance."),
        ("5", "Inférence par lot : importez un CSV de flux, obtenez les prédictions (modèle sans port)."),
        ("6", "Détection : une capture .pcap ou un flux unique, servis par le modèle v2."),
        ("7", "Explicabilité : SHAP (et LIME, présenté comme une limite)."),
        ("v2", "Reconstruction sans fuite : pipeline, sélection, évaluation test, généralisation par jour."),
    ])
    dm = V.demo_meta()
    if dm is not None and isinstance(dm.get("agreement_with_v2_final_on_train_sample"), (int, float)):
        ag = dm["agreement_with_v2_final_on_train_sample"]
        rows = dm.get("agreement_sample", {}).get("rows", 20000)
        st.info(
            f"**Modèle démo compact** (servi depuis un clone neuf, ~4 Mo) : ce n'est **pas** le modèle "
            f"évalué, mais sur un échantillon stratifié de {rows:,} flux du split d'entraînement (le test "
            f"n'est jamais lu), ses prédictions coïncident avec celles de la forêt évaluée dans "
            f"**{ag:.1%}** des cas.",
            icon="🔁",
        )

    st.caption(
        "Les chiffres de cette page proviennent de `reports/v2/final_test/` et `reports/v2/day_split/`. "
        "La page *Héritage v1 (avec port)* conserve l'ancien vote à 11 modèles, clairement étiqueté."
    )
