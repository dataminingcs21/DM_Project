# Carnets Jupyter (exécutés, sorties enregistrées)

Tous les carnets sont **exécutés** et committés **avec leurs sorties**. La première cellule Markdown de
chaque carnet indique l'objectif, la version de Python, la date d'exécution et la durée.

## Liste

| Carnet | Contenu | Version |
|---|---|---|
| `01_qualite_eda_tests_statistiques.ipynb` | Qualité des données, EDA, validation statistique | — |
| `02_benchmark_modeles_pipeline.ipynb` | Benchmark des modèles (pipeline, CV) — **v1, utilise `Destination Port`** | v1 (avec port) |
| `03_rebuild_eda_v2.ipynb` | EDA de la reconstruction v2 (lit `reports/v2/`) | v2 |
| `04_pipeline_confirmatory_v2.ipynb` | Pipeline sans fuite et sélection de modèle | v2 |
| `05_explainability_daysplit_v2.ipynb` | SHAP + LIME et généralisation par jour | v2 |
| `06_modelisation_validation_croisee_v2.ipynb` | **Modélisation + CV stratifiée sans fuite** (6 modèles, échantillon committé) — **remplace le 02** | v2 (sans port) |

> `02` appartient à la v1 (avec `Destination Port`). Le carnet **`06`** est son équivalent **v2 sans
> fuite** : il exécute réellement une validation croisée stratifiée à 5 plis sur un échantillon committé,
> sans la variable de port. Les chiffres **de référence** du projet proviennent des scripts 22–24
> (`reports/v2/`), pas des carnets.

## Exécution

Depuis la racine du projet, environnement virtuel actif (dépendances installées via
`pip install -r requirements.txt` puis `pip install -e .`), avec Python **3.11–3.13** :

```bash
# Un carnet
jupyter nbconvert --to notebook --execute --inplace notebooks/06_modelisation_validation_croisee_v2.ipynb

# Tous les carnets
jupyter nbconvert --to notebook --execute --inplace notebooks/*.ipynb
```

- `03`, `04`, `05` lisent uniquement de petits fichiers committés dans `reports/v2/` : ils fonctionnent
  depuis un clone neuf, **sans** le jeu de données.
- `06` lit l'échantillon committé `reports/app_data/analysis_sample.parquet` (22 143 flux) et nécessite
  la pile ML (scikit-learn, XGBoost, LightGBM, imbalanced-learn) ; durée < 5 min.
- `01` et `02` (v1) utilisent l'échantillon d'analyse committé.
