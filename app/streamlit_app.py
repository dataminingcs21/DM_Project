"""Détection d'attaques réseau : l'application Streamlit (v2).

Lancer depuis le dossier du projet (environnement virtuel actif) ::

    streamlit run app\\streamlit_app.py

Navigation (français), dans l'ordre de la grille d'évaluation :

* **Accueil** (par défaut) : synthèse de la v2, lue depuis ``reports/v2/**``.
* **Analyse** : 1. qualité des données, 2. visualisations EDA, 3. validation statistique,
  4. benchmark des modèles, 5. inférence par lot (CSV), 6. détection (capture / flux),
  7. explicabilité.
* **Reconstruction sans fuite (v2)** : pipeline & variables, sélection de modèle, évaluation sur le
  test, généralisation par jour.
* **Héritage v1 (avec port)** : l'ancien vote à 11 modèles (avec ``Destination Port``), conservé mais
  clairement étiqueté et **non** servi par défaut.

Les pages 5 et 6 servent le modèle **v2** (sans ``Destination Port``) : la forêt aléatoire évaluée si
elle est présente, sinon le modèle démo compact committé. Toutes les autres pages lisent de petits
fichiers de ``reports/`` et fonctionnent depuis un clone neuf, sans le jeu de données.

Rien n'est entraîné ni réglé ici, et rien de ce qui est saisi n'est enregistré.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # so "import page_*" works however the page is started

import streamlit as st  # noqa: E402

import page_accueil  # noqa: E402
import page_benchmark  # noqa: E402
import page_daysplit  # noqa: E402
import page_detection_v2  # noqa: E402
import page_eda  # noqa: E402
import page_evaluation  # noqa: E402
import page_explain  # noqa: E402
import page_inference  # noqa: E402
import page_legacy_v1  # noqa: E402
import page_pipeline  # noqa: E402
import page_quality  # noqa: E402
import page_selection  # noqa: E402
import page_stats  # noqa: E402
import style  # noqa: E402


def main() -> None:
    st.set_page_config(page_title="Détection d'attaques réseau (CIC-IDS2017) — v2", page_icon=":material/shield:", layout="wide")
    style.inject_css()
    # Les pages d'analyse et v2 lisent de petits fichiers committés (reports/) ; elles marchent sans le jeu de données.
    pages = {
        "Accueil": [
            st.Page(page_accueil.render, title="Accueil", icon=":material/home:", url_path="accueil", default=True),
        ],
        "Analyse": [
            st.Page(page_quality.render, title="1. Qualité des données", icon=":material/fact_check:", url_path="qualite"),
            st.Page(page_eda.render, title="2. Visualisations EDA", icon=":material/insights:", url_path="eda"),
            st.Page(page_stats.render, title="3. Validation statistique", icon=":material/functions:", url_path="statistiques"),
            st.Page(page_benchmark.render, title="4. Benchmark des modèles", icon=":material/leaderboard:", url_path="benchmark"),
            st.Page(page_inference.render, title="5. Inférence par lot (CSV)", icon=":material/upload_file:", url_path="inference"),
            st.Page(page_detection_v2.render, title="6. Détection (capture / flux)", icon=":material/shield:", url_path="detection"),
            st.Page(page_explain.render, title="7. Explicabilité", icon=":material/lightbulb:", url_path="explicabilite"),
        ],
        "Reconstruction sans fuite (v2)": [
            st.Page(page_pipeline.render, title="Pipeline & variables", icon=":material/account_tree:", url_path="pipeline"),
            st.Page(page_selection.render, title="Sélection de modèle", icon=":material/rule:", url_path="selection"),
            st.Page(page_evaluation.render, title="Évaluation sur le test", icon=":material/verified:", url_path="evaluation"),
            st.Page(page_daysplit.render, title="Généralisation par jour", icon=":material/travel_explore:", url_path="daysplit"),
        ],
        "Héritage v1 (avec port)": [
            st.Page(page_legacy_v1.render, title="Vote v1 à 11 modèles (avec port)", icon=":material/history:", url_path="heritage-v1"),
        ],
    }
    st.navigation(pages).run()


main()
