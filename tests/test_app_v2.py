"""One AppTest per page of the v2 application (Checkpoint T4).

Each page is rendered headlessly against the real committed files (``reports/**``, ``demo/``,
``data/preprocessed/``) through a small ASCII entry script (``_page_runner.py``) so that
``AppTest.from_file`` never has to decode the French page sources. The v2 predictor is forced to the
committed compact demo (``NIDS_V2_PREFER_DEMO=1``), exactly what a fresh clone serves.

The assertion for every page is the same: it renders with **no exception**. A few pages get an extra
content check. This proves the whole app works from a clone without the dataset or the 266 MB model.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

streamlit_testing = pytest.importorskip("streamlit.testing.v1")
AppTest = streamlit_testing.AppTest

ROOT = Path(__file__).resolve().parents[1]
APP_DIR = ROOT / "app"
RUNNER = Path(__file__).resolve().parent / "_page_runner.py"
sys.path.insert(0, str(APP_DIR))

TIMEOUT = 120

# (navigation label, page module) for every page in the app.
PAGES = [
    ("Accueil", "page_accueil"),
    ("1. Qualité des données", "page_quality"),
    ("2. Visualisations EDA", "page_eda"),
    ("3. Validation statistique", "page_stats"),
    ("4. Benchmark des modèles", "page_benchmark"),
    ("5. Inférence par lot (CSV)", "page_inference"),
    ("6. Détection (capture / flux)", "page_detection_v2"),
    ("7. Explicabilité", "page_explain"),
    ("Pipeline & variables", "page_pipeline"),
    ("Sélection de modèle", "page_selection"),
    ("Évaluation sur le test", "page_evaluation"),
    ("Généralisation par jour", "page_daysplit"),
    ("Héritage v1 (avec port)", "page_legacy_v1"),
]


@pytest.fixture(autouse=True)
def _real_repo_reports(monkeypatch):
    """conftest.py redirects the project root to an empty temp folder; point the pages' data
    constants back at the real committed reports/demo so the tests exercise what a fresh clone
    actually ships (reports/v2/**, demo/, data/preprocessed/). Also force the compact demo model."""
    import streamlit as st

    import analysis_data as D
    import v2_service as V
    from config import settings

    monkeypatch.setenv("NIDS_V2_PREFER_DEMO", "1")  # fast, and matches a fresh clone

    reports = ROOT / "reports"
    monkeypatch.setattr(settings, "PROJECT_ROOT", ROOT, raising=False)
    monkeypatch.setattr(settings, "REPORTS_DIR", reports, raising=False)
    monkeypatch.setattr(settings, "MODELS_DIR", ROOT / "artifacts" / "models", raising=False)
    monkeypatch.setattr(settings, "SAMPLE_FLOWS_FILE", ROOT / "data" / "preprocessed" / "sample_flows.parquet", raising=False)
    # analysis_data captured its directories at import time (against the temp root): repoint them.
    monkeypatch.setattr(D, "REPORTS", reports, raising=False)
    monkeypatch.setattr(D, "SAMPLE_FILE", reports / "app_data" / "analysis_sample.parquet", raising=False)
    monkeypatch.setattr(D, "STATS_DIR", reports / "stats", raising=False)
    monkeypatch.setattr(D, "BENCH_DIR", reports / "benchmark", raising=False)
    monkeypatch.setattr(D, "EDA_TABLES", reports / "eda" / "tables", raising=False)
    monkeypatch.setattr(D, "INSPECTION", reports / "inspection", raising=False)
    monkeypatch.setattr(D, "EVAL_DIR", reports / "evaluation", raising=False)
    # v2_service captured reports/v2 sub-directories at import time: repoint them too.
    monkeypatch.setattr(V, "V2_DIR", reports / "v2", raising=False)
    monkeypatch.setattr(V, "FINAL_DIR", reports / "v2" / "final_test", raising=False)
    monkeypatch.setattr(V, "CONFIRM_DIR", reports / "v2" / "confirmatory", raising=False)
    monkeypatch.setattr(V, "SCREEN_DIR", reports / "v2" / "screening", raising=False)
    monkeypatch.setattr(V, "DAYSPLIT_DIR", reports / "v2" / "day_split", raising=False)
    st.cache_data.clear()
    st.cache_resource.clear()
    yield
    st.cache_data.clear()
    st.cache_resource.clear()


def _run(module: str) -> AppTest:
    import os

    os.environ["NIDS_PAGE_MODULE"] = module
    app = AppTest.from_file(str(RUNNER), default_timeout=TIMEOUT)
    app.run()
    return app


@pytest.mark.parametrize("label,module", PAGES, ids=[m for _, m in PAGES])
def test_every_page_renders_without_exception(label, module):
    app = _run(module)
    assert not app.exception, f"{label} raised: {app.exception}"
    assert app.title, f"{label} drew no title"


def test_accueil_shows_the_v2_headline_numbers():
    app = _run("page_accueil")
    blob = " ".join(m.value for m in list(app.markdown) + list(app.caption)).lower()
    headings = " ".join(h.value for h in list(app.title) + list(app.header) + list(app.subheader)).lower()
    assert "macro-f1" in headings or "macro-f1" in blob


def test_inference_page_offers_a_template_and_an_uploader():
    app = _run("page_inference")
    assert not app.exception
    labels = [b.label for b in app.get("download_button")]
    assert any("modèle de CSV" in l for l in labels), labels
    assert app.get("file_uploader"), "no CSV uploader on the inference page"


def test_detection_page_has_single_flow_and_capture_tabs():
    app = _run("page_detection_v2")
    assert not app.exception
    assert app.get("file_uploader"), "no pcap uploader on the detection page"


def test_benchmark_page_distinguishes_base_and_ensemble():
    app = _run("page_benchmark")
    assert not app.exception
    blob = " ".join(m.value for m in list(app.markdown) + list(app.caption)).lower()
    assert "base" in blob and "ensemble" in blob
