"""Page 6 — Détection (capture / flux) avec le modèle v2 (sans `Destination Port`).

Deux entrées : un **flux unique** (à partir d'un exemple réel, modifiable) et une **capture réseau**
(.pcap/.pcapng) dont on extrait les flux. Dans les deux cas la prédiction vient du pipeline v2
(la forêt aléatoire évaluée si présente, sinon le modèle démo compact committé), qui ignore
`Destination Port`. Rien n'est entraîné ni enregistré ici.
"""

from __future__ import annotations

import time

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

import style
import v2_service as V
from config import settings
from nids.capture.pcap_flows import DEFAULT_MAX_PACKETS, PcapError, extract_flows
from nids.prediction.v2_predictor import V2PredictorError

MAX_FLOWS = 50_000


def _proba_chart(predictor, proba_row: np.ndarray, top: int = 6) -> alt.Chart:
    order = np.argsort(proba_row)[::-1][:top]
    data = pd.DataFrame({"classe": [predictor.classes[i] for i in order],
                         "probabilité": proba_row[order]})
    return (alt.Chart(data).mark_bar(color=style.ACCENT)
            .encode(x=alt.X("probabilité:Q", scale=alt.Scale(domain=[0, 1])),
                    y=alt.Y("classe:N", sort="-x", title=None),
                    tooltip=["classe", alt.Tooltip("probabilité:Q", format=".3f")])
            .properties(title=f"Probabilités (top {top})", height=34 * len(order) + 30))


def _single_flow_tab(predictor) -> None:
    samples = V.get_samples()
    if samples is None or not len(samples):
        st.info("Aucun flux d'exemple n'est disponible (`data/preprocessed/sample_flows.parquet`).")
        return
    label_col = settings.LABEL_COLUMN
    classes = sorted(samples[label_col].astype(str).unique()) if label_col in samples.columns else ["(tous)"]
    chosen = st.selectbox("Partir d'un exemple réel de la classe", classes, key="det_class")
    pool = samples[samples[label_col].astype(str) == chosen] if label_col in samples.columns else samples
    idx = st.number_input("Numéro de l'exemple", min_value=0, max_value=max(len(pool) - 1, 0), value=0, step=1, key="det_idx")
    row = pool.iloc[int(idx)]

    show = {f: float(row[f]) for f in predictor.features[:12] if f in row.index}
    with st.expander("Voir quelques variables de ce flux (12 premières)"):
        st.dataframe(pd.DataFrame({"variable": list(show), "valeur": list(show.values())}),
                     hide_index=True, width="stretch")

    if st.button("Prédire ce flux", type="primary", key="det_single_predict"):
        flow = pd.DataFrame([row])
        pred = predictor.predict_frame(flow)
        predicted = pred.labels[0]
        true = str(row[label_col]) if label_col in row.index else None
        ok = (true is None) or (predicted == settings.BENIGN_LABEL) == (true == settings.BENIGN_LABEL)
        is_benign = predicted == settings.BENIGN_LABEL
        style.verdict(is_benign, "Trafic bénin" if is_benign else f"Attaque détectée : {predicted}",
                      (f"Classe réelle de l'exemple : {true}." if true else "")
                      + (" `Destination Port` n'est pas utilisée." ))
        if pred.proba is not None:
            st.altair_chart(_proba_chart(predictor, pred.proba[0]), width="stretch")
        if true is not None and predicted != true:
            st.caption(f"Note : prédit **{predicted}**, réel **{true}**. Le modèle sans port confond "
                       "certaines classes (ex. PortScan → BENIGN), ce qui illustre le coût du retrait de la variable.")


def _capture_tab(predictor) -> None:
    st.markdown("Importez une capture **.pcap / .pcapng**. Les flux TCP/UDP en sont extraits, puis classés "
                "par le modèle v2. `Destination Port` est ignorée par le modèle.")
    upload = st.file_uploader("Capture réseau", type=["pcap", "pcapng"], key="det_pcap")
    if upload is None:
        return
    data = upload.getvalue()
    try:
        with st.spinner(f"Lecture de {len(data) / 1e6:.1f} Mo et extraction des flux ..."):
            flows = extract_flows(data, max_packets=DEFAULT_MAX_PACKETS, flag_mode="cic")
    except PcapError as error:
        st.error(f"La capture n'a pas pu être lue : {error}")
        return
    if flows.n_flows == 0:
        st.warning("Aucun flux TCP/UDP trouvé dans cette capture.")
        return
    features, meta = flows.features, flows.meta
    capped = len(features) > MAX_FLOWS
    if capped:
        features, meta = features.head(MAX_FLOWS), meta.head(MAX_FLOWS)
    st.caption(f"{flows.stats['packets_read']:,} paquets → {flows.n_flows:,} flux"
               + (f" (limité aux {MAX_FLOWS:,} premiers)" if capped else "") + ".")

    with st.spinner(f"Classement de {len(features):,} flux ..."):
        pred = predictor.predict_frame(features)

    table = meta.reset_index(drop=True).copy()
    table.insert(1, "classe_predite", pred.labels)
    if pred.proba is not None:
        table.insert(2, "confiance", np.round(pred.proba.max(axis=1), 3))
    table["attaque"] = ~pd.Series(pred.labels).isin([settings.BENIGN_LABEL])
    if "start_time" in table.columns:
        try:
            table["start_time"] = pd.to_datetime(table["start_time"]).dt.tz_localize(None)
        except (TypeError, ValueError):
            pass

    n_attack = int(table["attaque"].sum())
    style.kpi_row([
        ("Flux", f"{len(table):,}", "classés", None),
        ("Attaques", f"{n_attack:,}", f"{n_attack / max(len(table), 1):.1%} des flux", style.ATTACK),
        ("Bénins", f"{len(table) - n_attack:,}", "", style.BENIGN),
    ])
    counts = (pd.Series(pred.distribution).rename_axis("classe").reset_index(name="flux"))
    counts["type"] = np.where(counts["classe"] == settings.BENIGN_LABEL, "bénin", "attaque")
    st.altair_chart(
        alt.Chart(counts).mark_bar().encode(
            x=alt.X("flux:Q", scale=alt.Scale(type="symlog")), y=alt.Y("classe:N", sort="-x", title=None),
            color=alt.Color("type:N", scale=alt.Scale(domain=["bénin", "attaque"], range=[style.BENIGN, style.ATTACK]), legend=None),
            tooltip=["classe", "flux"]).properties(title="Classes prédites dans la capture", height=max(120, 30 * len(counts))),
        width="stretch",
    )
    st.dataframe(table, hide_index=True, width="stretch", height=320)
    st.download_button("⬇️ Télécharger les flux classés (CSV)",
                       data=table.to_csv(index=False).encode("utf-8"),
                       file_name="flux_captures_v2.csv", mime="text/csv", type="primary")


def render() -> None:
    st.title("6. Détection (capture / flux)")
    style.hero(
        "Classez une capture réseau ou un flux unique avec le modèle v2 sans fuite (65 variables, "
        "sans `Destination Port`).",
        ["modèle sans port", "flux unique", ".pcap / .pcapng", "15 classes"],
    )
    try:
        predictor = V.get_v2_predictor()
    except V2PredictorError as error:
        st.error(f"Le modèle v2 n'a pas pu être chargé : {error}")
        st.info("Reconstruisez le modèle démo avec `python scripts\\30_build_demo_v2.py`.")
        return
    kind = "démo compact" if predictor.is_demo else "forêt aléatoire évaluée"
    st.caption(f"Modèle : **{V.DISPLAY.get(predictor.model_name, predictor.model_name)}** ({kind}). "
               "Une prédiction est un indice, pas une preuve : le modèle est appris sur un seul réseau de laboratoire.")
    tab_flow, tab_pcap = st.tabs(["Flux unique", "Capture réseau (.pcap)"])
    with tab_flow:
        _single_flow_tab(predictor)
    with tab_pcap:
        _capture_tab(predictor)
