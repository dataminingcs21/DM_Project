"""Shared helpers for the v2 (leak-free, port-free) pages of the application.

The predictor is cached as a resource (loaded once per session). All reports are the small committed
JSON/CSV files under ``reports/v2/``, so every v2 page works from a fresh clone without the dataset.
"""

from __future__ import annotations

import os
from pathlib import Path

import pandas as pd
import streamlit as st

import analysis_data as D
from config import settings
from nids.prediction.v2_predictor import V2Predictor, V2PredictorError

V2_DIR = settings.REPORTS_DIR / "v2"
FINAL_DIR = V2_DIR / "final_test"
CONFIRM_DIR = V2_DIR / "confirmatory"
SCREEN_DIR = V2_DIR / "screening"
DAYSPLIT_DIR = V2_DIR / "day_split"

BASE_MODELS = {"dummy", "logistic_regression", "decision_tree"}
ENSEMBLE_MODELS = {"random_forest", "extra_trees", "xgboost", "lightgbm"}
DISPLAY = {
    "dummy": "Référence (Dummy)", "logistic_regression": "Régression logistique",
    "decision_tree": "Arbre de décision", "random_forest": "Forêt aléatoire",
    "extra_trees": "Extra Trees", "xgboost": "XGBoost", "lightgbm": "LightGBM",
}


@st.cache_resource(show_spinner="Chargement du modèle v2 ...")
def get_v2_predictor() -> V2Predictor:
    """The v2 pipeline (the evaluated Random Forest if present, else the committed compact demo).

    Set ``NIDS_V2_PREFER_DEMO=1`` to force the small committed demo (used in tests and to reproduce
    exactly what a fresh clone serves)."""
    prefer_final = os.environ.get("NIDS_V2_PREFER_DEMO") != "1"
    return V2Predictor.load(prefer_final=prefer_final)


@st.cache_data(show_spinner=False)
def get_samples() -> pd.DataFrame | None:
    if not settings.SAMPLE_FLOWS_FILE.is_file():
        return None
    return pd.read_parquet(settings.SAMPLE_FLOWS_FILE)


def final_test() -> dict | None:
    return D.read_json(str(FINAL_DIR / "final_test.json"))


def statistics() -> dict | None:
    return D.read_json(str(FINAL_DIR / "statistics.json"))


def confirmatory() -> dict | None:
    return D.read_json(str(CONFIRM_DIR / "confirmatory_cv.json"))


def day_split() -> dict | None:
    return D.read_json(str(DAYSPLIT_DIR / "day_split_report.json"))


def demo_meta() -> dict | None:
    """Metadata of the committed compact demo model (demo/demo_model_v2.json)."""
    return D.read_json(str(settings.DEMO_DIR / "demo_model_v2.json"))


def s1_summary() -> pd.DataFrame | None:
    return D.read_csv(str(SCREEN_DIR / "s1_summary.csv"))


def family_of(model_key: str) -> str:
    return "base" if model_key in BASE_MODELS else ("ensemble" if model_key in ENSEMBLE_MODELS else "autre")


def missing_v2_hint(path: Path, script: str) -> None:
    D.missing_hint(path, script)
