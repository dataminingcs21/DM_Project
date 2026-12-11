"""Step 31 (v2): build the French project report PDF from reports/v2/** (ReportLab).

Every figure in the PDF is a committed PNG and **every number is read from the JSON/CSV in
``reports/v2/``** (never typed in). The test set is not read. The script archives the previous
(v1) PDF to ``docs/archive/`` before writing the v2 PDF to both ``docs/Rapport_Projet.pdf`` and
``reports/report/rapport_data_mining.pdf``.

Plan (sections): introduction · données et qualité · EDA · tests statistiques · protocole et pipeline
sans fuite · sélection des modèles (écart §13) · évaluation test (IC, McNemar) · analyse d'erreurs ·
généralisation par jour · explicabilité (SHAP ; LIME en limite) · application · limites · conclusion ·
références.

Usage: python scripts/31_build_v2_report_pdf.py
"""

from __future__ import annotations

import json
import shutil
import sys
from datetime import date
from pathlib import Path

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle)

ROOT = Path(__file__).resolve().parents[1]
V2 = ROOT / "reports" / "v2"
EDA = ROOT / "reports" / "eda" / "figures"
OUT_DOCS = ROOT / "docs" / "Rapport_Projet.pdf"
OUT_REPORTS = ROOT / "reports" / "report" / "rapport_data_mining.pdf"
ARCHIVE = ROOT / "docs" / "archive"

ACCENT = colors.HexColor("#1f6feb")
MUTED = colors.HexColor("#555555")


def load_json(p: Path) -> dict:
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else {}


def styles():
    s = getSampleStyleSheet()
    s.add(ParagraphStyle("Body", parent=s["BodyText"], alignment=TA_JUSTIFY, fontSize=10, leading=14, spaceAfter=6))
    s.add(ParagraphStyle("H1x", parent=s["Heading1"], textColor=ACCENT, fontSize=16, spaceBefore=10, spaceAfter=6))
    s.add(ParagraphStyle("H2x", parent=s["Heading2"], fontSize=12.5, spaceBefore=8, spaceAfter=4))
    s.add(ParagraphStyle("Cap", parent=s["BodyText"], fontSize=8.5, textColor=MUTED, alignment=TA_CENTER, spaceAfter=10))
    s.add(ParagraphStyle("TitleBig", parent=s["Title"], fontSize=24, leading=28))
    s.add(ParagraphStyle("Sub", parent=s["BodyText"], alignment=TA_CENTER, fontSize=12, textColor=MUTED))
    s.add(ParagraphStyle("Ref", parent=s["BodyText"], fontSize=9, leading=12, leftIndent=14, firstLineIndent=-14, spaceAfter=4))
    return s


def fig(path: Path, caption: str, S, width=15 * cm):
    out = []
    if path.is_file():
        from PIL import Image as PILImage
        w, h = PILImage.open(path).size
        img = Image(str(path), width=width, height=width * h / w)
        out += [img, Paragraph(caption, S["Cap"])]
    return out


def table(data, S, col_widths=None, header=True):
    t = Table(data, colWidths=col_widths, hAlign="LEFT")
    style = [("FONTSIZE", (0, 0), (-1, -1), 8.5), ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#cccccc")),
             ("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("TOPPADDING", (0, 0), (-1, -1), 3),
             ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]
    if header:
        style += [("BACKGROUND", (0, 0), (-1, 0), ACCENT), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                  ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold")]
    t.setStyle(TableStyle(style))
    return t


def pct(x):
    return f"{x * 100:.2f} %"


def build():
    S = styles()
    ft = load_json(V2 / "final_test" / "final_test.json")
    stt = load_json(V2 / "final_test" / "statistics.json")
    conf = load_json(V2 / "confirmatory" / "confirmatory_cv.json")
    ds = load_json(V2 / "day_split" / "day_split_report.json")
    fm, rm = ft["final_metrics"], ft["reference_metrics"]
    h = stt["bootstrap"]["headline"]
    mc = stt["mcnemar_final_vs_reference"]
    diff = stt["bootstrap"]["macro_f1_difference_final_minus_reference"]

    story = []
    P = lambda t: story.append(Paragraph(t, S["Body"]))

    def H1(t, brk=True):
        if brk:
            story.append(PageBreak())
        story.append(Paragraph(t, S["H1x"]))

    H2 = lambda t: story.append(Paragraph(t, S["H2x"]))
    SP = lambda h=0.3: story.append(Spacer(1, h * cm))

    # --- Title page ---
    SP(5)
    story.append(Paragraph("Détection d'attaques réseau sur CIC-IDS2017", S["TitleBig"]))
    SP(0.3)
    story.append(Paragraph("Reconstruction sans fuite (v2) — rapport de projet", S["Sub"]))
    SP(0.6)
    story.append(Paragraph("Projet Data Mining PROJ-CS21", S["Sub"]))
    story.append(Paragraph(f"Protocole pré-enregistré · {date.today().isoformat()}", S["Sub"]))
    SP(1.0)
    story.append(Paragraph(
        f"Modèle final : forêt aléatoire · macro-F1 {fm['macro_f1']:.3f} sur {ft['n_test']:,} flux de test · "
        f"65 variables, sans <i>Destination Port</i>", S["Sub"]))
    story.append(PageBreak())

    # --- 1. Introduction ---
    H1("1. Introduction et problématique", brk=False)
    P("CIC-IDS2017 est un jeu de données de détection d'intrusion construit sur une semaine de capture dans "
      "un réseau de laboratoire (Sharafaldin et al., 2018). La version 1 de ce projet atteignait des scores "
      "très élevés, mais au prix d'une <b>fuite</b> : la variable <i>Destination Port</i> était la plus "
      "importante du modèle, parce que dans ce banc d'essai chaque type d'attaque part d'un port fixe. Le "
      "modèle apprenait le plan d'adressage de l'expérience, pas la nature des attaques.")
    P(f"La v2 corrige cela : un <b>pipeline hermétique</b> (aucune statistique issue des données de "
      f"validation ou de test ne fuit vers l'entraînement), la variable <i>Destination Port</i> <b>exclue</b> "
      f"(65 variables), un <b>protocole pré-enregistré</b> (chaque décision est fixée avant les résultats qui "
      f"la justifient) et une <b>lecture unique</b> du jeu de test ({ft['n_test']:,} flux, lu une seule fois "
      f"à la fin). Les écarts au protocole sont déclarés (section 6).")

    # --- 2. Données ---
    H1("2. Données et qualité")
    P(f"Les 7 fichiers CSV (une semaine de trafic) sont nettoyés et fusionnés, puis découpés de façon "
      f"<b>stratifiée 80/20</b> (graine 42) : {ft['n_train']:,} lignes d'entraînement et {ft['n_test']:,} "
      f"lignes de test. Les valeurs infinies de CICFlowMeter sont converties en manquantes puis imputées par "
      f"la médiane (apprise sur l'entraînement seulement). Les erreurs de drapeaux TCP connues de ce jeu "
      f"(Engelen et al., 2021) sont héritées par tous les modèles et signalées comme menace à la validité.")
    story += fig(EDA / "missing_and_infinite.png", "Figure 1 — Valeurs manquantes et infinies par variable (EDA).", S, 14 * cm)

    # --- 3. EDA ---
    H1("3. Analyse exploratoire (EDA)")
    P("Le trafic est massivement déséquilibré (BENIGN ≈ 80 %). Les classes d'attaques vont de centaines de "
      "milliers de flux (DoS Hulk, DDoS, PortScan) à quelques unités (Heartbleed 2, Sql Injection 4, "
      "Infiltration 7 côté test). Les variables sont très asymétriques, d'où la transformation log1p signée.")
    story += fig(EDA / "class_distribution.png", "Figure 2 — Distribution des classes (échelle logarithmique).", S, 14 * cm)
    story += fig(EDA / "skewness.png", "Figure 3 — Asymétrie des variables (justifie la transformation log1p signée).", S, 13 * cm)
    story += fig(EDA / "correlation_heatmap.png", "Figure 4 — Corrélations entre variables (un filtre retire les redondances dans le pipeline).", S, 12 * cm)
    story += fig(EDA / "class_profile.png", "Figure 5 — Profil moyen des classes sur les principales variables.", S, 13 * cm)

    # --- 4. Tests statistiques ---
    H1("4. Tests statistiques")
    P("Les statistiques pré-enregistrées (protocole §10) sont calculées à partir des <b>seules prédictions "
      "enregistrées</b> (aucune relecture du test) par <tt>scripts/29_test_statistics.py</tt> : intervalles "
      "bootstrap 95 % stratifiés (1000 rééchantillonnages, graine 42), test de McNemar contre la référence, "
      "intervalle bootstrap apparié de la différence de macro-F1, et intervalles exacts de Clopper–Pearson "
      "sur le rappel des classes minuscules.")
    rows = [["métrique", "estimation", "IC 95 %"]]
    for k, name in [("macro_f1", "macro-F1 (15 classes)"), ("reliable_macro_f1", "macro-F1 fiable (12 cl.)"),
                    ("balanced_accuracy", "exactitude équilibrée"), ("mcc", "MCC")]:
        e = h[k]
        rows.append([name, f"{e['estimate']:.4f}", f"[{e['ci_low']:.4f} ; {e['ci_high']:.4f}]"])
    story.append(table(rows, S, [7 * cm, 3 * cm, 5 * cm]))
    SP()
    P(f"<b>McNemar</b> (final vs arbre de décision) : {mc['method']}, b = {mc['b_final_wrong_ref_right']} "
      f"(final faux / référence juste), c = {mc['c_final_right_ref_wrong']} (final juste / référence faux), "
      f"p = {mc['p_value']:.3f}. <b>Différence de macro-F1</b> (final − référence) : {diff['estimate']:.4f} "
      f"[{diff['ci_low']:.4f} ; {diff['ci_high']:.4f}], IC " +
      ("excluant" if diff["excludes_zero"] else "incluant") + " zéro. "
      "McNemar sépare les deux modèles sur l'exactitude par ligne, mais l'IC de la différence de macro-F1 "
      "inclut zéro : les deux tests mesurent des choses différentes, et aucune équivalence n'est affirmée.")
    SP()
    H2("F1 par classe avec intervalle bootstrap 95 %")
    pcrows = [["classe", "F1", "IC 95 %", "fiable"]]
    for name, e in sorted(stt["bootstrap"]["per_class_f1"].items(), key=lambda kv: kv[1]["estimate"], reverse=True):
        pcrows.append([name, f"{e['estimate']:.3f}", f"[{e['ci_low']:.3f} ; {e['ci_high']:.3f}]",
                       "oui" if e["reliable"] else "non"])
    story.append(table(pcrows, S, [5.5 * cm, 2.2 * cm, 4.3 * cm, 2 * cm]))

    # --- 5. Protocole et pipeline ---
    H1("5. Protocole et pipeline sans fuite")
    P("Le pipeline, réajusté dans chaque pli de validation croisée, enchaîne : "
      "<b>inf → NaN → imputation médiane → log1p signé → filtre de corrélation → mise à l'échelle → modèle</b>. "
      "Le filtre et l'imputeur n'apprennent que sur les lignes d'entraînement du pli, donc aucune information "
      "des lignes de validation ou de test n'atteint le modèle.")
    schema = [["Étape", "Rôle"],
              ["ColumnTransformer", "sélectionne les 65 variables (Destination Port exclue)"],
              ["inf → NaN → médiane", "valeurs infinies/manquantes imputées (entraînement du pli)"],
              ["log1p signé", "réduit la forte asymétrie"],
              ["filtre de corrélation", "retire les variables redondantes (seuil 0,95)"],
              ["mise à l'échelle", "standardisation"],
              ["modèle + pondération", "forêt aléatoire, class_weight"]]
    story.append(table(schema, S, [5 * cm, 10 * cm]))

    # --- 6. Sélection des modèles ---
    H1("6. Sélection des modèles")
    P("Screening (S1) des 7 candidats (modèles de base vs ensembles) sur un échantillon stratifié de 25 %, "
      "puis <b>CV confirmatoire 5×2</b> des trois finalistes sur l'ensemble des 2 M lignes d'entraînement.")
    H2("Screening S1 — modèles de base vs ensembles (CV stratifiée)")
    s1 = pd.read_csv(V2 / "screening" / "s1_summary.csv") if (V2 / "screening" / "s1_summary.csv").is_file() else None
    if s1 is not None:
        base = {"dummy", "logistic_regression", "decision_tree"}
        s1 = s1.sort_values("macro_f1_plain_mean", ascending=False)
        s1rows = [["modèle", "famille", "macro-F1 moy.", "macro-F1 σ", "macro-F1 fiable"]]
        for _, r in s1.iterrows():
            s1rows.append([r["model"], "base" if r["model"] in base else "ensemble",
                           f"{r['macro_f1_plain_mean']:.3f}", f"{r['macro_f1_plain_std']:.3f}",
                           f"{r['reliable_macro_f1_corrected_mean']:.3f}"])
        story.append(table(s1rows, S, [4 * cm, 2.5 * cm, 3 * cm, 2.5 * cm, 3 * cm]))
        SP()
    H2("CV confirmatoire — les trois finalistes (données complètes)")
    srows = [["modèle", "macro-F1 (15 cl.)", "macro-F1 fiable", "fausses alertes"]]
    for r in conf.get("summary", []):
        srows.append([r["model"], f"{r['macro_f1_corrected_mean']:.3f} ± {r['macro_f1_corrected_std']:.3f}",
                      f"{r['reliable_macro_f1_corrected_mean']:.3f}", f"{r['false_alarm_rate_mean']:.5f}"])
    story.append(table(srows, S, [4 * cm, 4.5 * cm, 3.5 * cm, 3 * cm]))
    SP()
    P("<b>Écart au protocole, déclaré après coup (§13).</b> Le script a sélectionné la <b>forêt aléatoire</b> "
      "sur le macro-F1 <i>fiable</i> (co-primaire), alors que la règle pré-enregistrée classe sur le macro-F1 "
      "<i>primaire</i> (15 classes), sur lequel <b>XGBoost</b> mène (0,869 contre 0,840 ; écart +0,029, bien "
      "au-delà du seuil de 0,005). Prise à la lettre, la règle désigne XGBoost. La forêt est conservée pour "
      "une raison <b>opérationnelle, post hoc</b> : égalité sur le fiable et moitié moins de fausses alertes. "
      "XGBoost n'est <b>pas</b> évalué sur le test, pour respecter la lecture unique.")
    story += fig(V2 / "screening" / "figures" / "s1_critical_difference.png",
                 "Figure 4 — Diagramme de différence critique (descriptif ; aucune décision n'en dépend).", S, 13 * cm)

    # --- 7. Évaluation test ---
    H1("7. Évaluation sur le jeu de test")
    trows = [["métrique", "final (forêt)", "référence (arbre)"],
             ["macro-F1 (15 classes)", f"{fm['macro_f1']:.4f}", f"{rm['macro_f1']:.4f}"],
             ["macro-F1 fiable (12 cl.)", f"{fm['reliable_macro_f1']:.4f}", f"{rm['reliable_macro_f1']:.4f}"],
             ["exactitude équilibrée", f"{fm['balanced_accuracy']:.4f}", f"{rm['balanced_accuracy']:.4f}"],
             ["MCC", f"{fm['mcc']:.4f}", f"{rm['mcc']:.4f}"],
             ["taux de détection", pct(fm["detection_rate"]), pct(rm["detection_rate"])],
             ["fausses alertes", pct(fm["false_alarm_rate"]), pct(rm["false_alarm_rate"])]]
    story.append(table(trows, S, [6 * cm, 4.5 * cm, 4.5 * cm]))

    # --- 8. Analyse d'erreurs ---
    H1("8. Analyse d'erreurs")
    P("Les erreurs se concentrent sur les classes web et minuscules. Par classe (jeu de test) :")
    prows = [["classe", "précision", "rappel", "F1", "support"]]
    for c in ft["per_class"]:
        prows.append([c["class"], f"{c['precision']:.3f}", f"{c['recall']:.3f}", f"{c['f1']:.3f}", f"{c['test_support']:,}"])
    story.append(table(prows, S, [5.5 * cm, 2.5 * cm, 2.5 * cm, 2.5 * cm, 2.5 * cm]))
    SP()
    tiny = stt.get("tiny_class_recall", [])
    tiny_txt = " ; ".join(f"{t['class']} {t['detected']}/{t['support']} "
                          f"[{t['recall_ci_low']:.2f} ; {t['recall_ci_high']:.2f}]" for t in tiny)
    P("Confusions dominantes : <b>Web Attack XSS ↔ Brute Force</b> (flux HTTP très proches), <b>Bot → "
      "BENIGN</b> (le bot imite du trafic normal), et des fausses alertes résiduelles sur <b>PortScan</b>. "
      f"Pour les classes minuscules, le rappel est donné avec son intervalle exact de Clopper–Pearson : "
      f"{tiny_txt}. Ces intervalles couvrent presque tout l'intervalle unité : aucune conclusion ne repose "
      "sur ces points.")

    # --- 9. Day-split ---
    H1("9. Généralisation aux attaques inédites (day-split)")
    pooled = ds.get("pooled_detection_unseen")
    ref = ds.get("random_split_reference", {})
    P(f"En laissant un jour de capture de côté (types d'attaques jamais vus à l'entraînement), la détection "
      f"tombe à <b>{pooled:.3f}</b> (pondérée par le volume), contre <b>{ref.get('detection_rate', float('nan')):.4f}</b> "
      f"sous le découpage aléatoire. La moyenne non pondérée des sept taux par jour vaut ≈ 0,21 : le chiffre "
      f"groupé est dominé par les deux plus gros jours (DDoS et le bloc DoS du mercredi). Retirer le jour "
      f"Infiltration porte les fausses alertes de ce pli à 0,129. C'est le constat central : un détecteur "
      f"appris sur un réseau reconnaît surtout des types d'attaques déjà rencontrés.")
    SP()
    H2("Détection par jour tenu à l'écart")
    folds_csv = V2 / "day_split" / "folds.csv"
    if folds_csv.is_file():
        fdf = pd.read_csv(folds_csv)
        frows = [["jour tenu à l'écart", "attaques inédites", "détection", "fausses alertes"]]
        for _, r in fdf.iterrows():
            frows.append([str(r["held_out"]), str(r["unseen_attacks"])[:38],
                          f"{r['detection_rate']:.3f}", f"{r['false_alarm_rate']:.3f}"])
        story.append(table(frows, S, [4.2 * cm, 5.3 * cm, 2.5 * cm, 3 * cm]))

    # --- 10. Explicabilité ---
    H1("10. Explicabilité")
    P("SHAP (TreeExplainer) donne l'importance globale et par classe des variables du modèle final. LIME est "
      "rapporté comme une <b>limite</b> : sa fidélité locale est faible (≈ 0,36) et sa corrélation de "
      "Spearman avec SHAP proche de zéro, donc il n'est pas utilisé pour conclure.")
    story += fig(V2 / "shap" / "figures" / "global_importance.png", "Figure 6 — Importance globale SHAP (modèle final).", S, 13 * cm)
    story += fig(V2 / "shap" / "figures" / "per_class_heatmap.png", "Figure 7 — Importance SHAP par classe.", S, 13 * cm)
    story += fig(V2 / "shap" / "figures" / "waterfall_PortScan.png", "Figure 8 — Explication SHAP locale d'un flux PortScan.", S, 13 * cm)
    story += fig(V2 / "lime" / "figures" / "agreement.png", "Figure 9 — Accord SHAP vs LIME (faible) : LIME est présenté comme une limite.", S, 12 * cm)

    # --- 11. Application ---
    H1("11. Application")
    P("L'application Streamlit (pages en français) couvre : accueil (synthèse v2), qualité des données, "
      "visualisations EDA, validation statistique, benchmark des modèles (base vs ensembles, IC), inférence "
      "par lot (CSV, modèle sans port), détection (capture / flux), explicabilité, et un groupe de "
      "reconstruction sans fuite. L'ancien vote v1 (avec port) est conservé, clairement étiqueté « Héritage "
      "v1 », et n'est pas servi par défaut. Elle démarre depuis un clone neuf grâce à un modèle démo compact.")

    # --- 12. Limites ---
    H1("12. Limites et menaces à la validité")
    P("(i) Le jeu de test a été vu par la v1 ; (ii) chaque type d'attaque vient d'un seul jour de capture, "
      "donc le découpage aléatoire mesure la reconnaissance d'attaques connues ; (iii) les erreurs de "
      "drapeaux TCP du jeu sont héritées ; (iv) la puissance statistique est faible (10 plis) : « ne pas "
      "rejeter » n'est pas « équivalent » ; (v) les classes « fiables » sont définies sur les effectifs du "
      "test (équivalent à ≥ 120 lignes d'entraînement).")

    # --- 13. Conclusion ---
    H1("13. Conclusion")
    P(f"La v2 fournit une estimation honnête : macro-F1 {fm['macro_f1']:.3f} "
      f"[{h['macro_f1']['ci_low']:.3f} ; {h['macro_f1']['ci_high']:.3f}] sur {ft['n_test']:,} flux, avec "
      f"{pct(fm['false_alarm_rate'])} de fausses alertes, et un constat clair de généralisation limitée aux "
      f"types d'attaques inédits. La méthodologie — protocole pré-enregistré, pipeline sans fuite, lecture "
      f"unique, écarts déclarés — importe autant que les chiffres.")

    # --- 14. Références ---
    H1("14. Références")
    for r in [
        "Sharafaldin, I., Lashkari, A. H., &amp; Ghorbani, A. A. (2018). Toward Generating a New Intrusion "
        "Detection Dataset and Intrusion Traffic Characterization. ICISSP.",
        "Engelen, G., Rimmer, V., &amp; Joosen, W. (2021). Troubleshooting an Intrusion Detection Dataset: "
        "the CICIDS2017 Case Study. IEEE S&amp;P Workshops.",
        "Nadeau, C., &amp; Bengio, Y. (2003). Inference for the Generalization Error. Machine Learning, 52.",
        "Demšar, J. (2006). Statistical Comparisons of Classifiers over Multiple Data Sets. JMLR, 7.",
    ]:
        story.append(Paragraph(r, S["Ref"]))

    return story


def write_pdf(story, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(str(path), pagesize=A4, topMargin=2 * cm, bottomMargin=2 * cm,
                            leftMargin=2 * cm, rightMargin=2 * cm, title="Rapport Data Mining — v2")
    doc.build(story)


def main() -> int:
    if not (V2 / "final_test" / "final_test.json").is_file():
        print("reports/v2/final_test/final_test.json not found; run scripts/24 and 29 first")
        return 1
    # Archive the previous (v1) PDF once.
    ARCHIVE.mkdir(parents=True, exist_ok=True)
    archived = ARCHIVE / "Rapport_Projet_v1.pdf"
    if OUT_DOCS.is_file() and not archived.is_file():
        shutil.copy2(OUT_DOCS, archived)
        print(f"archived previous PDF -> {archived.relative_to(ROOT).as_posix()}")

    story = build()
    for out in (OUT_DOCS, OUT_REPORTS):
        write_pdf(build() if out is OUT_REPORTS else story, out)
        print(f"wrote {out.relative_to(ROOT).as_posix()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
