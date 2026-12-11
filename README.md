# Détection d'attaques réseau sur CIC-IDS2017 — v2 (reconstruction sans fuite)

Classification de flux réseau en **15 classes** (BENIGN + 14 types d'attaques) sur le jeu de données
CIC-IDS2017, avec un **protocole pré-enregistré**, un **pipeline hermétique (sans fuite)** et une
**lecture unique** du jeu de test. La variable `Destination Port` est **exclue** : elle dominait la v1 à
cause d'une particularité du banc d'essai (chaque attaque part d'un port fixe), ce qui gonflait les
scores sans valeur de généralisation.

- **Protocole** : [`docs/protocol.md`](docs/protocol.md) (tag Git `v2-protocol`), amendements inclus,
  et **§13 — écarts déclarés après coup**.
- **Rapport** : [`docs/report/v2_report.md`](docs/report/v2_report.md) et le PDF
  [`docs/Rapport_Projet.pdf`](docs/Rapport_Projet.pdf).
- **Testé sous Python 3.11, 3.12 et 3.13** (Windows 11 / Linux).

## À lire d'abord : ce que les résultats disent et ne disent pas

Les scores élevés sur le découpage aléatoire mesurent la reconnaissance d'attaques de **types déjà vus**
sur **un seul réseau de laboratoire**. Le chapitre principal (généralisation par jour) montre qu'un
détecteur appris ainsi **rate la plupart des attaques d'un type jamais rencontré**. Une prédiction de
l'application est un **indice**, pas une preuve.

## Démarrage rapide

**Windows (cmd)**

```cmd
git clone https://github.com/dataminingcs21/DM_Project.git
cd DM_Project
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
streamlit run app/streamlit_app.py
```

**Linux / macOS**

```bash
git clone https://github.com/dataminingcs21/DM_Project.git
cd DM_Project
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
streamlit run app/streamlit_app.py
```

L'application démarre **depuis un clone neuf**, sans le jeu de données ni le modèle de 266 Mo : les
pages d'analyse lisent de petits fichiers committés dans `reports/`, et la détection/inférence utilisent
un **modèle démo compact sans port** (`demo/demo_model_v2.joblib`, ~4 Mo). Les tests :
`python -m pytest -q`.

## Données

8 fichiers CSV de CIC-IDS2017 (une semaine de capture), nettoyés et fusionnés en 2 522 362 flux.
Découpage **stratifié 80/20** (graine 42) : **2 017 889** lignes d'entraînement, **504 473** de test.
Le jeu de test n'est lu **qu'une fois**, à la toute fin.

## Méthodologie

- **Pipeline sans fuite** : `inf → NaN → imputation médiane → log1p signé → filtre de corrélation →
  mise à l'échelle`, dans un `ColumnTransformer` **réajusté dans chaque pli** de validation croisée.
  Aucune statistique issue des données de validation/test ne fuit vers l'entraînement.
- **65 variables**, `Destination Port` exclue (protocole §5).
- **Sélection de modèle** (données d'entraînement uniquement) : screening des 7 candidats → 3 finalistes
  (forêt aléatoire, XGBoost, LightGBM) → **CV confirmatoire 5×2** sur les 2 M lignes.
- **Métrique primaire** : macro-F1 (15 classes) ; **co-primaire** : macro-F1 « fiable » (12 classes
  ≥ 30 lignes de test). Les 3 classes minuscules (Heartbleed, Sql Injection, Infiltration) sont
  rapportées à part avec des intervalles exacts (Clopper–Pearson).
- **Statistiques** (`scripts/29_test_statistics.py`) : IC bootstrap 95 % stratifiés, McNemar vs
  référence (arbre de décision), IC bootstrap apparié de la différence de macro-F1.

> **Écart au protocole, déclaré (§13).** Le script a sélectionné la **forêt aléatoire** sur le macro-F1
> *fiable*, alors que la règle pré-enregistrée classe sur le macro-F1 *primaire*, sur lequel **XGBoost**
> mène (0,869 contre 0,840). La forêt est conservée pour une raison **post hoc** (égalité sur le fiable,
> moitié moins de fausses alertes) ; XGBoost n'est **pas** évalué sur le test, pour respecter la lecture
> unique. Détails dans `docs/protocol.md` §13 et le rapport §6.1.

## Résultats (jeu de test, 504 473 flux)

Modèle final : **forêt aléatoire**, 65 variables, pondération de classes. Chiffres lus depuis
[`reports/v2/final_test/final_test.json`](reports/v2/final_test/final_test.json) et
[`statistics.json`](reports/v2/final_test/statistics.json).

| métrique | final (forêt) | référence (arbre) |
|---|---:|---:|
| macro-F1 (15 classes) | **0,903** [IC 95 % 0,866–0,927] | 0,898 |
| macro-F1 fiable (12 classes) | **0,914** [0,906–0,922] | 0,907 |
| exactitude équilibrée | 0,884 | 0,891 |
| MCC | 0,995 | 0,995 |
| taux de détection | 99,75 % | 99,78 % |
| fausses alertes | **0,09 %** | 0,10 % |

McNemar final vs référence : **p = 0,030** (différence significative sur l'exactitude par ligne) ; la
différence de macro-F1 est **+0,006 [−0,018, +0,024]**, IC incluant zéro (non significative). Les deux
tests mesurent des choses différentes. Classes minuscules (rappel exact) : Infiltration 4/7, Sql
Injection 3/4, Heartbleed 2/2 — intervalles très larges, aucune conclusion ne repose dessus.

## Généralisation aux attaques inédites (chapitre principal)

En laissant **un jour de capture de côté** (types d'attaques jamais vus à l'entraînement), la détection
tombe à **0,197** (pondérée par le volume ; moyenne non pondérée par jour ≈ 0,21), contre **99,89 %** sous
le découpage aléatoire. Web (85 %) et DDoS (63 %) résistent car ils ressemblent à d'autres flux HTTP ;
PortScan, Patator, Bot, DoS lents, Infiltration : **0–1 %**. Retirer le jour Infiltration porte les
fausses alertes à **12,9 %**. Source : [`reports/v2/day_split/`](reports/v2/day_split/).

## L'application (pages en français)

`Accueil` · `1. Qualité des données` · `2. Visualisations EDA` · `3. Validation statistique` ·
`4. Benchmark des modèles` (base vs ensembles, CV stratifiée, IC) · `5. Inférence par lot (CSV)`
(modèle sans port, validation ligne par ligne, export) · `6. Détection (capture / flux)` ·
`7. Explicabilité` (SHAP ; LIME en limite) · groupe `Reconstruction sans fuite (v2)` ·
groupe `Héritage v1 (avec port)` (l'ancien vote à 11 modèles, étiqueté, **non** par défaut).

## Exigences du cours → où les trouver dans le dépôt

| Exigence | Où |
|---|---|
| Pipeline hermétique (sans fuite) | `src/nids/modeling/candidates.py`, `src/nids/preprocessing/pipeline_builder.py` ; protocole §4 |
| Application multi-volets | `app/` — pages Accueil, Analyse 1–7, Reconstruction v2, Héritage v1 |
| ≥ 10 figures EDA | `reports/eda/`, `scripts/02_run_eda.py`, notebook `03_rebuild_eda_v2.ipynb` |
| ≥ 4 tests statistiques | **Validation des variables** : `reports/stats/` (chi-deux, ANOVA, Kruskal–Wallis, Shapiro–Wilk, Mann–Whitney U, correction de Holm, tailles d'effet), `scripts/19_stat_tests.py`, page *3. Validation statistique*. **Évaluation** : `reports/v2/final_test/statistics.json` (bootstrap, McNemar, Clopper–Pearson, diff appariée), `scripts/29_test_statistics.py` |
| CV stratifiée ≥ 4 modèles | `reports/v2/screening/s1_summary.csv` (7 candidats), `reports/v2/confirmatory/` (3 finalistes) |
| Inférence CSV | Page *5. Inférence par lot (CSV)* ; `src/nids/prediction/v2_predictor.py` |
| Notebooks exécutés | `notebooks/` (voir `notebooks/README.md`) |
| Rapport PDF | `docs/Rapport_Projet.pdf` ; source `docs/report/v2_report.md` |
| Sélection de modèle + écart déclaré | `scripts/23_confirmatory_cv.py`, protocole §13, page *Sélection de modèle* |

## Lancer le pipeline et les notebooks

```bash
python scripts/22_screening.py          # screening S1/S2 (échantillon)
python scripts/23_confirmatory_cv.py    # CV confirmatoire des finalistes
python scripts/24_final_test.py         # évaluation unique sur le test (+ sauvegarde du modèle)
python scripts/29_test_statistics.py    # IC bootstrap, McNemar, Clopper–Pearson
python scripts/30_build_demo_v2.py      # (re)construire le modèle démo compact de l'app
```

Notebooks exécutés avec sorties : voir [`notebooks/README.md`](notebooks/README.md).

## Extensions de data mining — **exploratoires v1 (avec port)**

Les scripts **09–17** (clustering, règles d'association, anomalies, ablation du port, day-split v1,
rééquilibrage, granularité) et le vote à 11 modèles appartiennent à la **v1 avec `Destination Port`** ;
ils sont conservés comme exploration, mais **ne font pas partie du système évalué v2** et ne doivent pas
être lus comme tels.

## Tests

`python -m pytest -q` : **822 tests** passent (données synthétiques uniquement ; le jeu de données réel
n'est jamais touché). L'application est testée sans navigateur avec `AppTest` — un test par page
(`tests/test_app_v2.py`). Les tests statistiques ont leurs cas connus (`tests/test_test_statistics.py`).

## Artefacts complets (optionnel)

Le modèle v2 évalué (`artifacts/models/v2_final/`, forêt aléatoire ~266 Mo) et le jeu de données
(`dataset/`, via Git LFS) **ne sont pas** nécessaires pour lancer l'application : celle-ci sert le modèle
démo compact committé. Pour reproduire l'évaluation, exécutez les scripts 22–24 (le jeu de données est
requis).

## Structure du projet

```
app/            application Streamlit (pages en français)
src/nids/       pipeline, modèles, prédiction (v2_predictor), évaluation (test_statistics)
scripts/        01–30 : pipeline, screening, CV, test, statistiques, démo v2
reports/v2/     résultats committés (screening, confirmatory, final_test, day_split, shap, lime)
docs/           protocol.md, report/v2_report.md, Rapport_Projet.pdf
notebooks/      carnets exécutés (voir notebooks/README.md)
demo/           modèle démo compact (v2 sans port ; v1 héritage)
tests/          pytest (822 tests, données synthétiques)
```

## Objectif

Projet Data Mining PROJ-CS21 : détection d'attaques réseau sur CIC-IDS2017, avec une méthodologie
honnête (protocole pré-enregistré, pipeline sans fuite, lecture unique du test, écarts déclarés).
