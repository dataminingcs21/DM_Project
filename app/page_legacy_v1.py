"""Héritage v1 (avec `Destination Port`) — l'ancien système : un vote à 11 modèles entraînés AVEC la
variable `Destination Port`, qui causait la fuite liée au banc d'essai.

Cette page est conservée pour comparaison et **n'est pas** le système évalué. Son interface reste en
anglais (telle quelle) et porte un bandeau d'avertissement en français. Le système v2 sans fuite est
servi par les pages *5. Inférence par lot* et *6. Détection*.

``render()`` is a function-based Streamlit page (used by ``streamlit_app.py`` navigation and by the
integration tests via ``AppTest.from_function``).
"""

from __future__ import annotations

import streamlit as st

import capture_view
import style
import ui_components as ui
from config import settings
from nids.prediction import input_validator as validator
from nids.prediction import predictor as predictor_module

MISSING_CHOICES = {
    "Refuse a flow that has a missing value (default)": "error",
    "Fill a missing value with the training median and warn": "median",
}

TABS = ["Analyze a capture", "Single flow", "Upload a CSV file", "About the models"]


def show_load_failure(error: Exception) -> None:
    st.warning(
        "The live predictor is unavailable because the committed demo model could not be loaded "
        f"({error}). The analysis pages in the sidebar still work; to restore live detection, reinstall "
        "the requirements or rebuild the preprocessing bundle with `python scripts\\04_preprocess.py`."
    )


def single_flow_tab(predictor: predictor_module.Predictor, samples, reliability, missing: str) -> None:
    st.markdown(
        f"Type the {len(validator.required_features(predictor.schema))} feature values of one network flow (or start from a real example) and press **Predict**. "
        "The input is checked first; then all available models vote and the majority wins."
    )
    values, pressed = ui.render_form(predictor, samples)
    if pressed:
        with st.spinner("Predicting ..."):
            try:
                st.session_state["last_prediction"] = (dict(values), missing, predictor.predict_flow(values, missing=missing))
            except predictor_module.PredictorError as error:
                st.session_state.pop("last_prediction", None)
                st.error(f"The prediction failed: {error}")
    stored = st.session_state.get("last_prediction")
    if stored is not None:
        used_values, used_missing, result = stored
        st.divider()
        if used_values != values or used_missing != missing:
            st.info("The fields or the missing-value setting changed after this result. Press **Predict** again to update it.")
        ui.render_prediction(result, reliability, n_expected=len(predictor.expected_keys))


def upload_tab(predictor: predictor_module.Predictor, samples, missing: str) -> None:
    st.markdown(
        "Upload a CSV file with one flow per row and the feature names as column headers. "
        f"At most {ui.MAX_UPLOAD_ROWS:,} rows are read; a `Label` column, if present, is ignored."
    )
    if samples is not None and len(samples):
        example = samples.drop(columns=[c for c in (settings.LABEL_COLUMN, "test_row_position", "cleaned_row_position") if c in samples.columns])
        st.download_button(
            f"Download {len(example)} real example flows as a CSV (to try the upload)", data=ui.to_csv_bytes(example),
            file_name="example_flows.csv", mime="text/csv",
        )
    upload = st.file_uploader("CSV file", type=["csv"], key="csv_upload")
    if upload is None:
        return
    try:
        table, notes = ui.read_uploaded_csv(upload)
    except ValueError as error:
        st.error(str(error))
        return
    for note in notes:
        st.info(note)
    st.caption(f"{len(table):,} rows and {table.shape[1]} columns read.")
    signature = (upload.name, upload.size, missing)
    if st.button("Predict this file", type="primary", key="csv_predict"):
        with st.spinner(f"Predicting {len(table):,} flows ..."):
            try:
                st.session_state["last_batch"] = (signature, predictor.predict_frame(table, missing=missing))
            except predictor_module.PredictorError as error:
                st.session_state.pop("last_batch", None)
                st.error(f"The prediction failed: {error}")
    stored = st.session_state.get("last_batch")
    if stored is not None and stored[0] == signature:
        st.divider()
        ui.render_batch_result(stored[1])


def header(predictor: predictor_module.Predictor, scores) -> None:
    st.title("Network intrusion detection")
    style.hero(
        "Upload a packet capture or describe a network flow: eleven machine-learning models trained on CIC-IDS2017 "
        "vote on whether it is benign traffic or one of 14 attack types.",
        ["11 models", "majority vote", "15 classes", "CIC-IDS2017", ".pcap / .pcapng / .csv"],
    )
    final_vote = next((v for v in (scores or {}).get("votes", []) if "final" in str(v.get("key", ""))), None)
    style.kpi_row(
        [
            ("Models loaded", f"{len(predictor.models)} / {len(predictor.expected_keys)}", "demo model" if getattr(predictor, "demo", False) else "final set (tuned or baseline)", style.ACCENT),
            ("Classes", f"{len(predictor.classes)}", "BENIGN + 14 attack types", None),
            ("Test macro F1", f"{final_vote['macro_f1']:.3f}" if final_vote else "n/a", "majority vote, held-out flows", None),
            ("Attacks detected", f"{final_vote['detection_rate']:.2%}" if final_vote else "n/a", f"false alarms {final_vote['false_alarm_rate']:.2%}" if final_vote else "", style.BENIGN),
        ]
    )
    st.write("")


def render() -> None:
    try:
        predictor = ui.get_predictor()
    except (predictor_module.PredictorError, FileNotFoundError, ValueError) as error:
        st.title("Network intrusion detection")
        show_load_failure(error)
        st.stop()
    samples = ui.get_samples() if settings.SAMPLE_FLOWS_FILE.is_file() else None
    reliability, scores = ui.get_reliability(), ui.get_model_scores()
    header(predictor, scores)
    st.warning(
        ":material/history: **Héritage v1 (avec `Destination Port`).** Cette page sert l'ancien système : "
        "un vote à 11 modèles entraînés **avec** `Destination Port`, la variable qui causait la fuite liée au "
        "banc d'essai. Ce n'est **pas** le système évalué. Le système v2 sans fuite (sans port) est servi par "
        "les pages **5. Inférence par lot** et **6. Détection**, et décrit dans **Reconstruction sans fuite (v2)**."
    )
    if getattr(predictor, "demo", False):
        st.info(
            ":material/science: **Demonstration mode.** Live predictions use a single compact model (~0.5 MB) "
            "committed to the repository, so this page works from a fresh clone with no download. The headline "
            "scores above describe the full 11-model system (an optional download; see *Full artifacts* in the README)."
        )

    with st.sidebar:
        st.header(":material/monitor_heart: Status")
        ui.render_status(predictor)
        st.header(":material/help: Missing values")
        choice = st.radio("If a feature value is missing", list(MISSING_CHOICES), key="missing_choice", label_visibility="collapsed")
        st.caption("Applies to typed flows and CSV files. Typed flows normally have every value. Missing values are filled with the training median only if you choose so, and the page then says which.")
        st.caption(f"{len(validator.required_features(predictor.schema))} features are required; the other columns of the dataset are not used by the models.")
        st.header(":material/info: Good to know")
        st.caption("Packet captures always fill the undefined rates of zero-length flows with the training median, as the dataset did.")
        st.caption("A prediction is a vote of models trained on one lab network: treat it as a lead, not proof.")
    missing = MISSING_CHOICES[choice]

    tab_capture, tab_single, tab_upload, tab_models = st.tabs(TABS)
    with tab_capture:
        capture_view.capture_tab(predictor)
    with tab_single:
        single_flow_tab(predictor, samples, reliability, missing)
    with tab_upload:
        upload_tab(predictor, samples, missing)
    with tab_models:
        ui.render_models_panel(predictor, scores, reliability)
        ui.render_limits()


if __name__ == "__main__":
    # Run standalone (e.g. AppTest.from_file) so the legacy page can be tested in isolation; when
    # imported by streamlit_app.py for navigation, render() is called by st.Page instead.
    render()
