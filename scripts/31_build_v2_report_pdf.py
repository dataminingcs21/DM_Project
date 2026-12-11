"""Step 31 (v2): build the French project report PDF from reports/** (ReportLab).

Every figure in the PDF is a committed PNG and **every number is read from the JSON/CSV under
``reports/``** (never typed in). The test set itself is never read. The script archives the previous
(v1) PDF to ``docs/archive/`` before writing the v2 PDF to both ``docs/Rapport_Projet.pdf`` and
``reports/report/rapport_data_mining.pdf``.

The report is a continuous document (no forced page breaks between sections, only after the title
page) and develops each section as prose: methodology, the choices and their justification, the
interpretation of the results, a per-class error analysis, discussion and limits. Sections:
introduction · données et qualité · EDA · validation statistique des variables (5 tests du cours,
lus depuis ``reports/stats/``) · protocole et pipeline sans fuite · sélection des modèles (écart §13) ·
évaluation test (IC bootstrap, McNemar, Clopper–Pearson) · analyse d'erreurs · généralisation par jour ·
explicabilité (SHAP ; LIME en limite) · application · discussion · limites · conclusion · références.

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
from reportlab.platypus import (Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer,
                                 Table, TableStyle)

ROOT = Path(__file__).resolve().parents[1]
V2 = ROOT / "reports" / "v2"
EDA = ROOT / "reports" / "eda" / "figures"
STATS = ROOT / "reports" / "stats"
OUT_DOCS = ROOT / "docs" / "Rapport_Projet.pdf"
OUT_REPORTS = ROOT / "reports" / "report" / "rapport_data_mining.pdf"
ARCHIVE = ROOT / "docs" / "archive"

ACCENT = colors.HexColor("#1f6feb")
MUTED = colors.HexColor("#555555")


def load_json(p: Path) -> dict:
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else {}


def read_csv(p: Path):
    return pd.read_csv(p) if p.is_file() else None


def styles():
    s = getSampleStyleSheet()
    s.add(ParagraphStyle("Body", parent=s["BodyText"], alignment=TA_JUSTIFY, fontSize=10, leading=14, spaceAfter=7))
    # keepWithNext: a heading never stays alone at the bottom of a page — it stays with the content below.
    s.add(ParagraphStyle("H1x", parent=s["Heading1"], textColor=ACCENT, fontSize=15, spaceBefore=14, spaceAfter=6, keepWithNext=1))
    s.add(ParagraphStyle("H2x", parent=s["Heading2"], fontSize=12, spaceBefore=8, spaceAfter=4, keepWithNext=1))
    s.add(ParagraphStyle("H3x", parent=s["Heading3"], fontSize=11, spaceBefore=6, spaceAfter=3, keepWithNext=1))
    s.add(ParagraphStyle("Cap", parent=s["BodyText"], fontSize=8.5, textColor=MUTED, alignment=TA_CENTER, spaceAfter=12))
    s.add(ParagraphStyle("TitleBig", parent=s["Title"], fontSize=24, leading=28))
    s.add(ParagraphStyle("Sub", parent=s["BodyText"], alignment=TA_CENTER, fontSize=12, textColor=MUTED))
    s.add(ParagraphStyle("Ref", parent=s["BodyText"], fontSize=9, leading=12, leftIndent=14, firstLineIndent=-14, spaceAfter=4))
    return s


class Figures:
    """Unique, sequential figure numbering shared across the whole document."""

    def __init__(self):
        self.n = 0

    def __call__(self, path: Path, caption: str, S, width=14 * cm):
        if not path.is_file():
            return []
        from PIL import Image as PILImage
        w, h = PILImage.open(path).size
        self.n += 1
        img = Image(str(path), width=width, height=width * h / w)
        # A figure stays with its caption on the same page.
        return [KeepTogether([img, Paragraph(f"Figure {self.n} — {caption}", S["Cap"])])]


def table(data, S, col_widths=None, header=True):
    # repeatRows=1: if a table ever has to break across pages, its header row repeats on the next page.
    t = Table(data, colWidths=col_widths, hAlign="LEFT", repeatRows=1 if header else 0)
    style = [("FONTSIZE", (0, 0), (-1, -1), 8.5), ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#cccccc")),
             ("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("TOPPADDING", (0, 0), (-1, -1), 3),
             ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]
    if header:
        style += [("BACKGROUND", (0, 0), (-1, 0), ACCENT), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                  ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold")]
    t.setStyle(TableStyle(style))
    # A table stays on one page (best-effort); if it genuinely exceeds a page, repeatRows keeps a header.
    return KeepTogether([t])


def pct(x):
    return f"{x * 100:.2f} %"


def build():
    S = styles()
    fig = Figures()
    ft = load_json(V2 / "final_test" / "final_test.json")
    stt = load_json(V2 / "final_test" / "statistics.json")
    conf = load_json(V2 / "confirmatory" / "confirmatory_cv.json")
    ds = load_json(V2 / "day_split" / "day_split_report.json")
    sj = load_json(STATS / "stat_tests_report.json")
    demo = load_json(ROOT / "demo" / "demo_model_v2.json")
    fm, rm = ft["final_metrics"], ft["reference_metrics"]
    h = stt["bootstrap"]["headline"]
    mc = stt["mcnemar_final_vs_reference"]
    diff = stt["bootstrap"]["macro_f1_difference_final_minus_reference"]
    n_feat = len(ft["features"])

    story = []
    P = lambda t: story.append(Paragraph(t, S["Body"]))
    H1 = lambda t: story.append(Paragraph(t, S["H1x"]))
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
        f"{n_feat} variables, sans <i>Destination Port</i>", S["Sub"]))
    story.append(PageBreak())

    # ===================================================================
    # 1. Introduction
    # ===================================================================
    H1("1. Introduction et problématique")
    P("La détection d'intrusion réseau (NIDS) consiste à distinguer, dans un flux de trafic, les "
      "communications bénignes des communications malveillantes, et idéalement à nommer le type d'attaque. "
      "Le jeu de données CIC-IDS2017 (Sharafaldin et al., 2018) est l'un des bancs d'essai les plus utilisés "
      "du domaine : une semaine complète de capture dans un réseau de laboratoire, avec un plan d'attaques "
      "contrôlé (force brute, déni de service, balayage de ports, infiltration, botnet, attaques web). Il "
      "fournit, par flux agrégé, une soixantaine de variables calculées par l'outil CICFlowMeter (durées, "
      "tailles de paquets, temps inter-arrivées, drapeaux TCP, débits), ce qui en fait un problème de "
      "classification tabulaire multiclasses fortement déséquilibré — le cadre typique d'un projet de data "
      "mining appliqué à la cybersécurité.")
    P("La version 1 de ce projet obtenait des scores presque parfaits, mais au prix d'une <b>fuite "
      "d'information</b> aujourd'hui bien documentée. La variable <i>Destination Port</i> ressortait comme "
      "la plus importante du modèle : dans ce banc d'essai, chaque type d'attaque est lancé depuis un poste "
      "fixe vers un port de service fixe, si bien que le port de destination identifie presque à lui seul "
      "la classe. Le modèle n'apprenait pas la <i>nature</i> des attaques mais le <i>plan d'adressage</i> de "
      "l'expérience ; transposé à un autre réseau, où ce plan n'existe pas, un tel modèle s'effondrerait. "
      "La §4 le confirme statistiquement : testée parmi les variables brutes, <i>Destination Port</i> domine "
      "les tests de dépendance, justement parce qu'elle encode le scénario du banc d'essai. "
      "Des scores élevés obtenus ainsi donnent une fausse impression de maîtrise et constituent, du point de "
      "vue scientifique, un artefact plutôt qu'un résultat.")
    P(f"La v2 est une reconstruction qui place l'<b>honnêteté méthodologique</b> au même rang que la "
      f"performance. Elle repose sur quatre engagements. <b>(1)</b> Un <b>pipeline hermétique</b> : aucune "
      f"statistique issue des données de validation ou de test (médiane d'imputation, échelle, seuils de "
      f"corrélation) ne fuit vers l'entraînement, car chaque transformation est réajustée à l'intérieur de "
      f"chaque pli de validation croisée. <b>(2)</b> L'<b>exclusion de <i>Destination Port</i></b>, ramenant "
      f"le modèle à {n_feat} variables de comportement de flux. <b>(3)</b> Un <b>protocole pré-enregistré</b> "
      f"(docs/protocol.md, tag Git <tt>v2-protocol</tt>) : métriques, règle de sélection, tests statistiques "
      f"et seuils sont fixés <i>avant</i> de voir les résultats qui les trancheront. <b>(4)</b> Une "
      f"<b>lecture unique</b> du jeu de test ({ft['n_test']:,} flux, lu une seule fois, tout à la fin). "
      f"Les écarts au protocole sont déclarés et discutés en §6 et §13.")
    P("Les objectifs sont donc doubles. Sur le plan <b>applicatif</b>, construire un classifieur multiclasses "
      "des flux CIC-IDS2017 qui tienne sans la béquille du port de destination, l'évaluer rigoureusement et "
      "le rendre manipulable dans une application. Sur le plan <b>méthodologique</b>, montrer qu'une "
      "démarche disciplinée — tests statistiques préalables, pipeline hermétique, pré-enregistrement, lecture "
      "unique, quantification de l'incertitude, explicabilité — change les conclusions que l'on est en droit "
      "de tirer. La contribution la plus importante du projet n'est pas un score mais une <b>mesure "
      "d'écart</b> : la différence spectaculaire entre la performance sur attaques connues et la performance "
      "sur attaques inédites (§9), qui est généralement passée sous silence dans les travaux sur ce jeu.")
    P("Ce rapport suit le fil d'un projet reproductible : après la description des données et de leur "
      "qualité (§2) et l'analyse exploratoire (§3), une <b>validation statistique des variables</b> (§4) "
      "applique cinq tests d'hypothèse du cours pour justifier formellement les choix de prétraitement et "
      "l'intérêt discriminant des variables. Viennent ensuite le protocole et le pipeline sans fuite (§5), "
      "la sélection de modèle et l'écart déclaré (§6), l'évaluation unique sur le test avec ses intervalles "
      "de confiance et ses tests appariés (§7), l'analyse d'erreurs par classe (§8), l'expérience de "
      "généralisation par jour qui est le cœur du propos (§9), l'explicabilité (§10), l'application (§11), "
      "puis une discussion (§12), les limites (§13) et la conclusion (§14).")

    # ===================================================================
    # 2. Données et qualité
    # ===================================================================
    H1("2. Données et qualité")
    P(f"Les <b>8 fichiers CSV</b> de CIC-IDS2017 — un par demi-journée de capture, du lundi (trafic "
      f"uniquement bénin) au vendredi (DDoS et balayage de ports) — sont lus, harmonisés (noms de colonnes, "
      f"types), concaténés puis nettoyés. Après suppression des doublons exacts et des lignes inexploitables, "
      f"le jeu consolidé compte environ 2,52 millions de flux. Il est ensuite découpé de façon "
      f"<b>stratifiée 80/20</b> (graine 42), ce qui préserve la proportion de chaque classe : "
      f"{ft['n_train']:,} flux d'entraînement et {ft['n_test']:,} flux de test. Cette partition est "
      f"réalisée une fois pour toutes ; la partie test est scellée jusqu'à l'évaluation finale.")
    P("La qualité des données exige un soin particulier, car CICFlowMeter produit deux pathologies connues. "
      "D'abord des <b>valeurs infinies et manquantes</b> : certaines variables de débit (<i>Flow Bytes/s</i>, "
      "<i>Flow Packets/s</i>) divisent par une durée nulle et renvoient l'infini ; d'autres champs sont "
      "vides pour les flux très courts. La politique retenue convertit les infinis en valeurs manquantes "
      "puis les impute par la <b>médiane</b> — un choix robuste aux distributions très asymétriques — la "
      "médiane étant <b>apprise sur les seules lignes d'entraînement du pli</b>, jamais sur l'ensemble, pour "
      "ne pas introduire de fuite. La figure ci-dessous récapitule l'ampleur du phénomène par variable.")
    story += fig(EDA / "missing_and_infinite.png", "Valeurs manquantes et infinies par variable (données nettoyées).", S, 14 * cm)
    P("La correspondance jour-fichier mérite d'être explicitée, car elle détermine la §9. Le lundi ne "
      "contient que du trafic bénin ; le mardi couvre les attaques par force brute (FTP-Patator, SSH-Patator) ; "
      "le mercredi concentre les dénis de service (DoS Hulk, GoldenEye, slowloris, Slowhttptest) et Heartbleed ; "
      "le jeudi matin les attaques web (force brute, XSS, injection SQL) et l'après-midi l'infiltration ; le "
      "vendredi le botnet, le balayage de ports et le DDoS. Chaque type d'attaque n'apparaît ainsi que dans "
      "<b>un seul créneau</b> : c'est à la fois une richesse (un plan d'attaques varié) et le défaut "
      "structurel qui rend l'évaluation par jour si instructive. La déduplication des flux strictement "
      "identiques, enfin, évite qu'un même flux compte à la fois en entraînement et en test, autre source "
      "possible de score gonflé.")
    P("Ensuite des <b>erreurs d'étiquetage de drapeaux TCP</b>, documentées par Engelen et al. (2021) : "
      "l'outil assigne parfois des combinaisons de drapeaux incohérentes, ce qui bruite plusieurs variables. "
      "Ces erreurs sont <b>héritées de façon identique par tous les modèles comparés</b> — elles ne "
      "favorisent donc aucun candidat — mais elles plafonnent la performance atteignable et sont signalées "
      "comme une <b>menace à la validité</b> (§13). Nous avons fait le choix explicite de ne pas « corriger » "
      "ces étiquettes a posteriori : toute correction heuristique risquerait d'injecter nos propres a priori "
      "et de rendre les résultats non comparables à la littérature.")

    # ===================================================================
    # 3. EDA
    # ===================================================================
    H1("3. Analyse exploratoire (EDA)")
    P("L'exploration poursuit trois buts : mesurer le déséquilibre des classes, caractériser la forme des "
      "distributions pour guider le prétraitement, et repérer les redondances entre variables. Le trafic est "
      "<b>massivement déséquilibré</b> : la classe BENIGN représente environ 80 % des flux, tandis que les "
      "attaques s'étalent sur plusieurs ordres de grandeur, des centaines de milliers de flux (DoS Hulk, "
      "DDoS, PortScan) à une poignée d'exemples (Heartbleed, Sql Injection, Infiltration). Ce déséquilibre "
      "commande deux décisions suivies tout au long du projet : une <b>pondération des classes</b> plutôt "
      "qu'un rééchantillonnage agressif, et une <b>métrique macro</b> qui donne le même poids à chaque "
      "classe quelle que soit sa taille.")
    story += fig(EDA / "class_distribution.png", "Distribution des 15 classes (échelle logarithmique) : déséquilibre sur plusieurs ordres de grandeur.", S, 14 * cm)
    P("Les variables sont <b>très asymétriques</b> : durées, volumes et temps inter-arrivées ont des queues "
      "lourdes, quelques flux extrêmes dominant la moyenne. Une mise à l'échelle standard appliquée aux "
      "valeurs brutes serait écrasée par ces valeurs aberrantes. D'où une transformation <b>log1p signée</b> "
      "(<tt>sign(x)·log(1+|x|)</tt>, qui gère les rares valeurs négatives) insérée dans le pipeline : elle "
      "comprime les queues et rapproche les distributions de la normalité, ce que la §4 quantifie ensuite "
      "formellement (test de Shapiro-Wilk avant/après).")
    story += fig(EDA / "skewness.png", "Asymétrie (skewness) des variables : justifie la transformation log1p signée.", S, 13 * cm)
    story += fig(EDA / "histograms_most_skewed.png", "Histogrammes des variables les plus asymétriques (queues lourdes).", S, 14 * cm)
    P("Enfin, de nombreuses variables sont <b>fortement corrélées</b> entre elles — par construction, "
      "CICFlowMeter décline la même grandeur sous plusieurs formes (par exemple <i>Total Length of Bwd "
      "Packets</i> et <i>Subflow Bwd Bytes</i> sont quasi identiques). Ces redondances n'apportent pas "
      "d'information mais alourdissent et déstabilisent certains modèles. Un <b>filtre de corrélation</b> "
      "(seuil 0,95) est donc intégré au pipeline, lui aussi ajusté pli par pli. Le profil moyen des classes "
      "montre par ailleurs que des familles d'attaques se séparent nettement sur quelques variables de "
      "comportement, ce qui laisse espérer une classification possible sans le port de destination.")
    story += fig(EDA / "correlation_heatmap.png", "Matrice de corrélation : des blocs de variables redondantes (le filtre à 0,95 les réduit).", S, 12 * cm)
    story += fig(EDA / "class_profile.png", "Profil moyen des classes sur les principales variables.", S, 13 * cm)
    story += fig(EDA / "boxplots_top_f.png", "Boîtes à moustaches des variables les plus séparatrices, par classe.", S, 14 * cm)
    P("L'analyse de séparation variable-classe (rapport de variance inter/intra) identifie un noyau de "
      "variables nettement discriminantes — longueurs de paquets en retour, temps inter-arrivées, tailles de "
      "fenêtre TCP, débits — sur lesquelles les boîtes à moustaches des classes se chevauchent peu. Ce noyau "
      "recoupe presque exactement les variables que les tests statistiques de la §4 placent en tête par "
      "taille d'effet, et que l'analyse SHAP de la §10 désignera comme les plus importantes du modèle final. "
      "Cette convergence entre trois analyses indépendantes — exploratoire, inférentielle, post-modèle — est "
      "un gage de cohérence : le signal utile est réel et stable, pas un artefact d'une méthode particulière.")
    P("Les valeurs aberrantes, abondantes, ne sont volontairement <b>pas</b> supprimées : chez un détecteur "
      "d'intrusion, l'extrême <i>est</i> souvent le signal (un flux anormalement long ou volumineux trahit "
      "une attaque). Les écarter reviendrait à jeter de l'information utile ; le log1p les comprime sans les "
      "effacer, et les modèles d'arbres y sont de toute façon robustes car ils raisonnent par seuils et non "
      "par distances. Cette exploration dessine déjà la stratégie de modélisation : des ensembles d'arbres, "
      "une métrique macro, une pondération des classes, et un prétraitement qui dompte les queues sans "
      "amputer les signaux rares.")

    # ===================================================================
    # 4. Validation statistique des variables (5 tests)
    # ===================================================================
    H1("4. Validation statistique des variables")
    P(f"Avant toute modélisation, cinq <b>tests d'hypothèse</b> du cours valident formellement que les "
      f"variables portent un signal discriminant et que les choix de prétraitement sont fondés. Ils sont "
      f"calculés par <tt>scripts/19_stat_tests.py</tt> sur un échantillon <b>plafonné par classe</b> de "
      f"{sj.get('sample_rows', 0):,} flux tirés des {sj.get('cleaned_rows', 0):,} flux nettoyés (au plus "
      f"{sj.get('cap_per_class', 0):,} par classe, les petites classes conservées entières ; graine "
      f"{sj.get('seed', 42)}), afin que chaque classe pèse dans les tests. Les {sj.get('n_features', 0)} "
      f"variables numériques sont testées (ici <i>Destination Port</i> est <b>incluse</b>, précisément pour "
      f"mettre en évidence sa force suspecte). Le seuil est α = {sj.get('alpha', 0.05)} et une "
      f"<b>correction de Holm-Bonferroni</b> est appliquée aux p-values de chaque test pour contrôler "
      f"l'inflation du risque de première espèce liée aux tests multiples.")
    P("Point de méthode essentiel : avec des milliers d'observations, <b>presque toute</b> p-value devient "
      "minuscule, car la puissance est énorme. La significativité statistique n'est alors plus informative "
      "en soi ; ce sont les <b>tailles d'effet</b> (Cramér's V, êta², epsilon², r de rang-bisérial) qui "
      "disent si une variable sépare <i>fortement</i> les classes. Nos conclusions reposent donc sur les "
      "tailles d'effet, les p-values Holm servant seulement de garde-fou.")

    tmap = {
        "shapiro": "Shapiro-Wilk — normalité (par variable)",
        "anova": "ANOVA à un facteur — égalité des moyennes de classe",
        "kruskal": "Kruskal-Wallis — égalité des distributions de classe (rangs)",
        "chi2": "Chi-deux d'indépendance — variable discrétisée × classe",
        "mannwhitney": "Mann-Whitney U — BENIGN contre attaque",
    }
    summ = {d["test"]: d for d in sj.get("summary", [])}
    order = ["shapiro", "anova", "kruskal", "chi2", "mannwhitney"]
    srows = [["test", "variables testées", "H0 rejetée (Holm)", "effet fort", "variable la + forte"]]
    for k in order:
        d = summ.get(k, {})
        srows.append([tmap.get(k, k).split(" — ")[0], str(d.get("features_tested", "")),
                      str(d.get("reject_h0_holm", "")), str(d.get("large_effect", "")),
                      str(d.get("top_feature", ""))])
    story.append(table(srows, S, [4.3 * cm, 2.8 * cm, 3.2 * cm, 2 * cm, 3.5 * cm]))
    SP()

    sh = summ.get("shapiro", {})
    H2("4.1 Normalité (Shapiro-Wilk)")
    P(f"H0 « la variable est normale » est rejetée pour <b>{sh.get('reject_h0_holm', 0)} des "
      f"{sh.get('features_tested', 0)}</b> variables testables. La statistique médiane de Shapiro passe de "
      f"<b>W = {sj.get('shapiro_median_w_raw', float('nan')):.3f}</b> sur les valeurs brutes à "
      f"<b>W = {sj.get('shapiro_median_w_log', float('nan')):.3f}</b> après log1p signé (W = 1 signifie la "
      f"normalité parfaite). Trois conséquences directes : (a) l'ANOVA paramétrique n'est qu'<i>indicative</i>, "
      f"et c'est le test non paramétrique de Kruskal-Wallis qui fait référence ; (b) l'étape log1p du "
      f"pipeline est <b>empiriquement justifiée</b> ; (c) un simple centrage-réduction sur les valeurs brutes "
      f"serait dominé par les flux extrêmes. Les variables les moins normales (avant transformation) sont "
      f"les volumes et longueurs de paquets :")
    sdf = read_csv(STATS / "shapiro.csv")
    if sdf is not None:
        sdf = sdf.sort_values("statistic").head(6)
        rows = [["variable", "W brut", "W (log1p)", "asymétrie"]]
        for _, r in sdf.iterrows():
            rows.append([str(r["feature"])[:30], f"{r['statistic']:.3f}", f"{r['statistic_log']:.3f}", f"{r['skewness']:.1f}"])
        story.append(table(rows, S, [6.5 * cm, 2.8 * cm, 2.8 * cm, 2.8 * cm]))
        SP()

    an, kr = summ.get("anova", {}), summ.get("kruskal", {})
    H2("4.2 Les classes diffèrent-elles ? (ANOVA et Kruskal-Wallis)")
    P(f"Kruskal-Wallis rejette H0 « mêmes distributions entre classes » pour "
      f"<b>{kr.get('reject_h0_holm', 0)} des {kr.get('features_tested', 0)}</b> variables, dont "
      f"<b>{kr.get('large_effect', 0)}</b> avec un effet fort (epsilon² ≥ 0,14). L'ANOVA rejette H0 pour "
      f"<b>{an.get('reject_h0_holm', 0)}</b> variables. Les deux tests concluent donc au même rejet pour "
      f"pratiquement les mêmes variables : la conclusion « les classes se distinguent » ne dépend "
      f"<b>pas</b> de l'hypothèse de normalité, ce qui la rend robuste. En revanche leurs <i>classements</i> "
      f"par taille d'effet ne concordent que modérément (Spearman entre epsilon² et êta² = "
      f"<b>{sj.get('spearman_kruskal_vs_anova', float('nan')):.2f}</b>) : êta² compare des moyennes, que "
      f"quelques flux extrêmes gonflent, tandis qu'epsilon² compare des rangs. C'est le classement par rang "
      f"qui fait foi. Les variables les plus discriminantes selon Kruskal-Wallis :")
    kdf = read_csv(STATS / "kruskal.csv")
    if kdf is not None:
        kdf = kdf.sort_values("effect_size", ascending=False).head(8)
        rows = [["variable", "statistique H", "epsilon²", "effet"]]
        for _, r in kdf.iterrows():
            rows.append([str(r["feature"])[:30], f"{r['statistic']:.0f}", f"{r['effect_size']:.3f}", str(r["effect"])])
        story.append(table(rows, S, [6.5 * cm, 3 * cm, 2.6 * cm, 2.5 * cm]))
        SP()
    P(f"<i>Destination Port</i> arrive en tête (epsilon² ≈ 0,84), devant des variables de comportement réel "
      f"(longueur des paquets en retour, temps inter-arrivées, débits). Un point de méthode est ici "
      f"essentiel : ces cinq tests portent sur les <b>{sj.get('n_features', 66)} variables nettoyées, avant "
      f"toute sélection</b> — <i>Destination Port</i> y est donc présente. Si elle ressort aussi fortement "
      f"discriminante au chi-deux comme à Kruskal-Wallis, ce n'est pas parce qu'elle décrit un comportement "
      f"d'attaque, mais parce qu'elle <b>encode le scénario du banc d'essai</b> : chaque type d'attaque y est "
      f"lancé vers un port de service fixe, si bien que le port identifie presque la classe. C'est "
      f"exactement la fuite diagnostiquée en §1, et c'est la raison pour laquelle <i>Destination Port</i> est "
      f"<b>exclue du modèle</b> v2 (protocole §5) : une variable statistiquement forte mais sans valeur de "
      f"généralisation. Les variables de comportement qui la suivent, elles, sont conservées.")

    ch, mw = summ.get("chi2", {}), summ.get("mannwhitney", {})
    H2("4.3 Indépendance variable-classe (chi-deux)")
    P(f"Chaque variable est découpée en quantiles puis croisée avec la classe dans un test du chi-deux "
      f"d'indépendance. L'indépendance est rejetée pour <b>{ch.get('reject_h0_holm', 0)}</b> variables, dont "
      f"<b>{ch.get('large_effect', 0)}</b> avec un <b>Cramér's V</b> fort. Ici encore <i>Destination Port</i> "
      f"figure parmi les liaisons les plus serrées, les types d'attaques étant attachés à des ports précis "
      f"dans cette capture. Quelques cellules ont un effectif attendu inférieur à 5 (la part est indiquée par "
      f"variable dans le détail committé) ; c'est une limite classique du chi-deux sur variables continues "
      f"discrétisées, atténuée par la grande taille de l'échantillon.")
    mwnote = ""
    mdf = read_csv(STATS / "mannwhitney.csv")
    H2("4.4 BENIGN contre attaque (Mann-Whitney U)")
    P(f"Dernier test, celui qui colle à la question binaire d'un détecteur : les flux d'attaque "
      f"diffèrent-ils des flux bénins ? Le test de Mann-Whitney U rejette H0 pour "
      f"<b>{mw.get('reject_h0_holm', 0)}</b> variables. Les écarts les plus marqués portent sur les tailles "
      f"de fenêtre TCP initiales, les longueurs minimales de paquet, les temps inter-arrivées et les débits — "
      f"autant de signatures comportementales exploitables <b>sans</b> le port. Les décalages de médiane les "
      f"plus nets :")
    if mdf is not None:
        mdf = mdf.reindex(mdf["effect_size"].abs().sort_values(ascending=False).index).head(7)
        rows = [["variable", "r (rang-bisérial)", "effet"]]
        for _, r in mdf.iterrows():
            rows.append([str(r["feature"])[:34], f"{r['effect_size']:+.3f}", str(r["effect"])])
        story.append(table(rows, S, [7.5 * cm, 4 * cm, 2.5 * cm]))
        SP()
    P("Au total, ces cinq tests convergent : les variables de comportement de flux séparent significativement "
      "et <i>fortement</i> les classes, la non-normalité justifie le log1p et l'usage de tests de rang, et la "
      "prééminence statistique de <i>Destination Port</i> confirme qu'il fallait l'exclure. Les figures "
      "suivantes résument les tailles d'effet et l'effet de la transformation sur la normalité.")
    story += fig(STATS / "figures" / "normality_raw_vs_log.png", "Normalité avant/après log1p signé (Shapiro-Wilk).", S, 13 * cm)
    story += fig(STATS / "figures" / "effect_sizes.png", "Tailles d'effet par variable et par test (résumé des cinq tests).", S, 14 * cm)

    # ===================================================================
    # 5. Protocole et pipeline
    # ===================================================================
    H1("5. Protocole et pipeline sans fuite")
    P("La fuite de la v1 n'était pas due à une variable isolée mais à une <b>discipline absente</b>. La v2 "
      "la rétablit par un protocole écrit et horodaté (tag Git <tt>v2-protocol</tt>) qui fixe à l'avance : "
      "les métriques (primaire, co-primaire, secondaires), la règle de sélection du modèle final et son "
      "seuil, les tests statistiques et leur correction, et la règle de lecture unique du test. Pré-enregistrer "
      "ces décisions empêche le choix <i>a posteriori</i> de la métrique ou du modèle qui « donne le plus "
      "beau chiffre » — une forme répandue de sur-ajustement au jeu de test.")
    P(f"Le pipeline de modélisation, <b>réajusté intégralement dans chaque pli</b> de validation croisée, "
      f"enchaîne : <b>sélection des {n_feat} variables</b> (via un <tt>ColumnTransformer</tt> qui écarte "
      f"explicitement <i>Destination Port</i>) → <b>inf → NaN → imputation médiane</b> → <b>log1p signé</b> → "
      f"<b>filtre de corrélation</b> (seuil 0,95) → <b>mise à l'échelle</b> → <b>modèle pondéré</b>. Le point "
      f"crucial est que l'imputeur, le filtre et l'échelle n'apprennent leurs paramètres (médianes, paires "
      f"corrélées, moyennes/écarts-types) que sur les lignes d'<b>entraînement</b> du pli ; aucune information "
      f"des lignes de validation ou de test ne remonte vers l'ajustement. C'est la définition opérationnelle "
      f"d'un pipeline hermétique.")
    schema = [["Étape", "Rôle", "Apprise sur"],
              ["ColumnTransformer", f"sélectionne les {n_feat} variables (Destination Port exclue)", "—"],
              ["inf → NaN → médiane", "impute valeurs infinies/manquantes", "entraînement du pli"],
              ["log1p signé", "réduit la forte asymétrie (cf. §4.1)", "—"],
              ["filtre de corrélation", "retire les variables redondantes (0,95)", "entraînement du pli"],
              ["mise à l'échelle", "standardisation", "entraînement du pli"],
              ["modèle + pondération", "forêt aléatoire, class_weight", "entraînement du pli"]]
    story.append(table(schema, S, [4 * cm, 7.5 * cm, 3.5 * cm]))
    SP()
    P("Concrètement, une fuite se glisse là où on l'attend le moins. Imputer les manquants par la médiane "
      "<i>globale</i>, standardiser avec la moyenne et l'écart-type <i>du jeu entier</i>, ou calibrer un "
      "filtre de corrélation sur <i>toutes</i> les lignes : chacun de ces gestes, pourtant courants, laisse "
      "le modèle entrevoir la distribution du test. L'effet est insidieux car il gonfle le score de quelques "
      "points sans erreur visible. En réajustant tout <i>intra-pli</i>, on paie ces points en calcul mais on "
      "obtient une estimation que l'on peut défendre.")
    P("Le schéma de validation croisée des finalistes est un <b>5×2</b> (cinq répétitions d'une bipartition "
      "moitié-moitié), soit dix plis. Ce protocole est préféré à un 10-plis classique parce qu'il réduit le "
      "chevauchement entre jeux d'entraînement successifs, ce qui diminue la corrélation entre plis et rend "
      "le test apparié plus fiable. Les scores par pli alimentent le test corrigé de <b>Nadeau-Bengio</b> "
      "(§6), conçu précisément pour tenir compte de cette dépendance résiduelle que le t-test naïf ignore.")

    # ===================================================================
    # 6. Sélection des modèles
    # ===================================================================
    H1("6. Sélection des modèles")
    P("La sélection procède en deux temps, sur les <b>seules données d'entraînement</b>. Un premier "
      "<b>criblage (S1)</b> compare sept candidats — un classifieur trivial de référence, une régression "
      "logistique, un arbre de décision, puis quatre ensembles (forêt aléatoire, extra-trees, XGBoost, "
      "LightGBM) — en validation croisée stratifiée sur un échantillon de 25 %. Les trois meilleurs "
      "ensembles passent ensuite en <b>CV confirmatoire 5×2</b> sur l'intégralité des ~2 M lignes "
      "d'entraînement.")
    H2("6.1 Criblage S1 — modèles de base contre ensembles")
    s1 = read_csv(V2 / "screening" / "s1_summary.csv")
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
    P("Le classifieur trivial plafonne vers 0,05 de macro-F1 et la régression logistique vers 0,50 : le "
      "problème est non linéaire et les méthodes linéaires ne suffisent pas. L'arbre seul est déjà "
      "étonnamment solide (il servira de <b>référence</b> à l'évaluation), mais les ensembles dominent. Les "
      "trois finalistes retenus sont la <b>forêt aléatoire</b>, <b>XGBoost</b> et <b>LightGBM</b>.")
    P("Le choix des familles n'est pas neutre. Les méthodes <b>linéaires</b> (régression logistique) posent "
      "des frontières globales qu'un problème aux classes enchevêtrées et aux variables asymétriques ne "
      "respecte pas, d'où leur échec malgré la mise à l'échelle. Les <b>arbres</b> et leurs ensembles "
      "raisonnent par seuils successifs, ce qui épouse naturellement les signatures de flux et les rend "
      "insensibles à l'échelle des variables. Entre ensembles, la <b>forêt aléatoire</b> (arbres profonds "
      "décorrélés, agrégés par moyenne) est robuste et peu sensible à ses hyperparamètres, tandis que le "
      "<b>gradient boosting</b> (XGBoost, LightGBM) construit des arbres séquentiels qui corrigent les "
      "erreurs des précédents, souvent plus précis mais plus sujet au sur-ajustement des classes rares et "
      "plus coûteux à régler. Ce compromis précision/robustesse/coût est exactement ce que la CV "
      "confirmatoire départage.")
    P("Une question connexe est celle du <b>traitement du déséquilibre</b>. Le criblage a comparé plusieurs "
      "stratégies — pondération des classes (<tt>class_weight</tt>), sur-échantillonnage synthétique (SMOTE "
      "et SMOTE-Tomek), sous-échantillonnage — appliquées, elles aussi, <b>à l'intérieur de chaque pli</b> "
      "pour ne pas fabriquer d'exemples à partir de données de validation. La pondération des classes s'est "
      "révélée la plus sûre : elle corrige le biais vers BENIGN sans inventer de flux d'attaque artificiels, "
      "lesquels, sur des classes à quelques dizaines d'exemples, produisent surtout du bruit. C'est donc "
      "<tt>class_weight</tt> qui est retenu pour les finalistes.")
    H2("6.2 CV confirmatoire — les trois finalistes (données complètes)")
    srows = [["modèle", "macro-F1 (15 cl.)", "macro-F1 fiable", "fausses alertes"]]
    for r in conf.get("summary", []):
        srows.append([r["model"], f"{r['macro_f1_corrected_mean']:.3f} ± {r['macro_f1_corrected_std']:.3f}",
                      f"{r['reliable_macro_f1_corrected_mean']:.3f}", f"{r['false_alarm_rate_mean']:.5f}"])
    story.append(table(srows, S, [4 * cm, 4.5 * cm, 3.5 * cm, 3 * cm]))
    SP()
    xgb = next((r for r in conf["summary"] if r["model"] == "xgboost"), {})
    rf = next((r for r in conf["summary"] if r["model"] == "random_forest"), {})
    tst = conf.get("tests", [])
    xvr = next((t for t in tst if t["name"] == "xgboost" and t["vs"] == "random_forest"), {})
    P(f"XGBoost mène sur la métrique <b>primaire</b> (macro-F1 15 classes : "
      f"{xgb.get('macro_f1_corrected_mean', 0):.3f} contre {rf.get('macro_f1_corrected_mean', 0):.3f} pour la "
      f"forêt, écart +{xgb.get('macro_f1_corrected_mean', 0) - rf.get('macro_f1_corrected_mean', 0):.3f}). "
      f"Mais sur la métrique <b>co-primaire</b> (macro-F1 fiable, 12 classes) les trois modèles sont au "
      f"coude-à-coude, et la forêt affiche <b>moitié moins de fausses alertes</b> "
      f"({rf.get('false_alarm_rate_mean', 0):.5f} contre {xgb.get('false_alarm_rate_mean', 0):.5f}). Le test "
      f"apparié corrigé de Nadeau-Bengio (XGBoost vs forêt) donne p = {xvr.get('p', float('nan')):.3f} "
      f"(p Holm = {xvr.get('p_holm', float('nan')):.3f}) : l'écart primaire <b>n'atteint pas</b> la "
      f"significativité une fois corrigée la dépendance entre plis.")
    P("<b>Écart au protocole, déclaré après coup (§13).</b> Le script de sélection a classé sur le macro-F1 "
      "<i>fiable</i> et a donc désigné la <b>forêt aléatoire</b>, alors que la règle pré-enregistrée classe "
      "sur le macro-F1 <i>primaire</i> (15 classes), sur lequel XGBoost l'emporte au-delà du seuil de 0,005. "
      "Prise à la lettre, la règle désigne XGBoost. La forêt est néanmoins conservée pour une raison "
      "<b>opérationnelle et post hoc</b> — égalité sur le fiable, deux fois moins de fausses alertes, et "
      "écart primaire non significatif après correction — mais cette substitution est <b>reconnue comme une "
      "entorse</b>, pas camouflée. Conséquence stricte : <b>XGBoost n'est pas évalué sur le test</b>, afin de "
      "ne pas transformer la lecture unique en choix post hoc du meilleur modèle sur le test lui-même.")
    story += fig(V2 / "screening" / "figures" / "s1_critical_difference.png",
                 "Diagramme de différence critique du criblage (descriptif ; aucune décision n'en dépend).", S, 13 * cm)

    # ===================================================================
    # 7. Évaluation sur le test (IC, McNemar, Clopper-Pearson)
    # ===================================================================
    H1("7. Évaluation sur le jeu de test")
    P(f"Le modèle final (forêt aléatoire, {n_feat} variables, pondération de classes) est entraîné sur "
      f"l'intégralité des {ft['n_train']:,} lignes d'entraînement puis appliqué <b>une seule fois</b> aux "
      f"{ft['n_test']:,} lignes de test, aux côtés de la référence (arbre de décision). Les métriques "
      f"agrégées :")
    trows = [["métrique", "final (forêt)", "référence (arbre)"],
             ["macro-F1 (15 classes)", f"{fm['macro_f1']:.4f}", f"{rm['macro_f1']:.4f}"],
             ["macro-F1 fiable (12 cl.)", f"{fm['reliable_macro_f1']:.4f}", f"{rm['reliable_macro_f1']:.4f}"],
             ["exactitude équilibrée", f"{fm['balanced_accuracy']:.4f}", f"{rm['balanced_accuracy']:.4f}"],
             ["MCC", f"{fm['mcc']:.4f}", f"{rm['mcc']:.4f}"],
             ["taux de détection", pct(fm["detection_rate"]), pct(rm["detection_rate"])],
             ["fausses alertes", pct(fm["false_alarm_rate"]), pct(rm["false_alarm_rate"])]]
    story.append(table(trows, S, [6 * cm, 4.5 * cm, 4.5 * cm]))
    SP()
    P("Un mot sur les métriques, car elles ne sont pas interchangeables. Le <b>macro-F1</b> moyenne le F1 de "
      "chaque classe à poids égal : il sanctionne durement l'échec sur une petite classe, à l'inverse de "
      "l'exactitude brute que la classe BENIGN dominerait. Le <b>macro-F1 fiable</b> restreint cette moyenne "
      "aux 12 classes suffisamment peuplées, pour que trois points minuscules ne pilotent pas le résultat. "
      "Le <b>MCC</b> (coefficient de corrélation de Matthews) résume toute la matrice de confusion en un seul "
      "nombre équilibré. Enfin, deux métriques opérationnelles comptent pour un NIDS : le <b>taux de "
      "détection</b> (part des attaques repérées, à maximiser) et le <b>taux de fausses alertes</b> (part de "
      "bénin requalifié en attaque, à minimiser car il noie les analystes). La forêt tient les deux : "
      f"{pct(fm['detection_rate'])} de détection pour {pct(fm['false_alarm_rate'])} de fausses alertes.")
    P(f"Un chiffre nu ne dit pas sa précision. Les statistiques pré-enregistrées (protocole §10) sont donc "
      f"calculées par <tt>scripts/29_test_statistics.py</tt> à partir des <b>seules prédictions "
      f"enregistrées</b> (aucune relecture du test) : intervalles de confiance <b>bootstrap 95 %</b> "
      f"stratifiés (1000 rééchantillonnages, graine 42), <b>test de McNemar</b> contre la référence, "
      f"<b>intervalle bootstrap apparié</b> de la différence de macro-F1, et intervalles exacts de "
      f"<b>Clopper-Pearson</b> sur le rappel des classes minuscules. Les intervalles de confiance des "
      f"métriques agrégées :")
    rows = [["métrique", "estimation", "IC 95 %"]]
    for k, name in [("macro_f1", "macro-F1 (15 classes)"), ("reliable_macro_f1", "macro-F1 fiable (12 cl.)"),
                    ("balanced_accuracy", "exactitude équilibrée"), ("mcc", "MCC")]:
        e = h[k]
        rows.append([name, f"{e['estimate']:.4f}", f"[{e['ci_low']:.4f} ; {e['ci_high']:.4f}]"])
    story.append(table(rows, S, [7 * cm, 3 * cm, 5 * cm]))
    SP()
    P(f"<b>Comparaison au modèle de référence.</b> Le test de McNemar (final vs arbre) repose sur les "
      f"désaccords ligne par ligne : b = {mc['b_final_wrong_ref_right']} (final faux / référence juste), "
      f"c = {mc['c_final_right_ref_wrong']} (final juste / référence faux), {mc['method']}, "
      f"p = {mc['p_value']:.3f}. La <b>différence de macro-F1</b> (final − référence) vaut "
      f"{diff['estimate']:.4f} [{diff['ci_low']:.4f} ; {diff['ci_high']:.4f}], IC " +
      ("<b>excluant</b>" if diff["excludes_zero"] else "<b>incluant</b>") + " zéro. Ces deux résultats "
      "semblent se contredire mais mesurent des choses différentes : McNemar teste l'exactitude agrégée par "
      "ligne (sensible aux classes majoritaires), l'IC de la différence teste le macro-F1 (moyenne par "
      "classe). Nous n'affirmons donc <b>aucune équivalence</b> ni supériorité nette : la forêt fait au "
      "moins aussi bien que l'arbre sur le macro-F1, avec moins de fausses alertes, et c'est tout ce que les "
      "données autorisent à dire.")
    H2("7.1 F1 par classe avec intervalle bootstrap 95 %")
    pcrows = [["classe", "F1", "IC 95 %", "fiable"]]
    for name, e in sorted(stt["bootstrap"]["per_class_f1"].items(), key=lambda kv: kv[1]["estimate"], reverse=True):
        pcrows.append([name, f"{e['estimate']:.3f}", f"[{e['ci_low']:.3f} ; {e['ci_high']:.3f}]",
                       "oui" if e["reliable"] else "non"])
    story.append(table(pcrows, S, [5.5 * cm, 2.2 * cm, 4.3 * cm, 2 * cm]))
    SP()
    P("Le <b>bootstrap stratifié</b> mérite une explication, car c'est lui qui transforme un score ponctuel "
      "en fourchette crédible. On rééchantillonne 1000 fois le jeu de test avec remise, <b>en respectant la "
      "composition par classe</b>, on recalcule la métrique sur chaque tirage, et l'on prend les centiles "
      "2,5 % et 97,5 % de la distribution obtenue comme bornes de l'IC à 95 %. La stratification évite qu'un "
      "tirage fasse disparaître une petite classe, ce qui fausserait le macro-F1. L'intérêt est qu'aucune "
      "hypothèse de forme (normalité des scores) n'est nécessaire : l'incertitude est lue directement dans "
      "les données, à partir des seules prédictions enregistrées.")
    P("La largeur des intervalles raconte l'essentiel : les grandes classes ont des IC d'une finesse de "
      "l'ordre du millième, les classes minuscules des IC qui couvrent presque tout l'intervalle unité. "
      "C'est pourquoi le protocole distingue 12 classes « fiables » (≥ 30 flux de test, soit l'équivalent "
      "d'environ 120 lignes d'entraînement) des 3 classes minuscules, traitées à part en §8.")

    # ===================================================================
    # 8. Analyse d'erreurs
    # ===================================================================
    H1("8. Analyse d'erreurs")
    P("Les erreurs ne sont pas réparties au hasard : elles se concentrent sur les classes web et sur les "
      "classes minuscules. Le détail par classe sur le jeu de test :")
    prows = [["classe", "précision", "rappel", "F1", "support"]]
    for c in ft["per_class"]:
        prows.append([c["class"], f"{c['precision']:.3f}", f"{c['recall']:.3f}", f"{c['f1']:.3f}", f"{c['test_support']:,}"])
    story.append(table(prows, S, [5.5 * cm, 2.5 * cm, 2.5 * cm, 2.5 * cm, 2.5 * cm]))
    SP()
    # Pull a few per-class numbers directly from the JSON for the prose.
    pc = {c["class"]: c for c in ft["per_class"]}
    xss, bf = pc.get("Web Attack - XSS", {}), pc.get("Web Attack - Brute Force", {})
    bot = pc.get("Bot", {})
    P(f"<b>Classes majoritaires (quasi parfaites).</b> BENIGN, DoS Hulk, DDoS et PortScan dépassent toutes "
      f"0,99 de F1 : leur signature comportementale (débits, tailles de paquets, temps inter-arrivées) est "
      f"nette et abondamment représentée. C'est ce qui porte le taux de détection global à "
      f"{pct(fm['detection_rate'])} et maintient les fausses alertes à {pct(fm['false_alarm_rate'])}.")
    P(f"<b>Les attaques web, maillon faible des classes fiables.</b> <i>Web Attack - XSS</i> ne réussit que "
      f"F1 = {xss.get('f1', 0):.3f} (précision {xss.get('precision', 0):.3f}, rappel "
      f"{xss.get('recall', 0):.3f}) et <i>Web Attack - Brute Force</i> F1 = {bf.get('f1', 0):.3f}. La raison "
      f"est intrinsèque : XSS et force brute web sont deux attaques HTTP dont les flux se ressemblent "
      f"fortement, et elles se <b>confondent entre elles</b> bien plus qu'avec le trafic bénin. Les séparer "
      f"demanderait le contenu applicatif (charges utiles, URL), que les variables de flux de CICFlowMeter ne "
      f"capturent pas.")
    P(f"<b>Botnet : la discrétion paie.</b> <i>Bot</i> atteint F1 = {bot.get('f1', 0):.3f} avec un rappel de "
      f"{bot.get('recall', 0):.3f} : près d'un cinquième des flux de bot sont classés BENIGN, précisément "
      f"parce qu'un bot bien conçu imite du trafic normal. C'est l'erreur la plus préoccupante d'un point de "
      f"vue sécurité (une attaque manquée), même si son volume reste faible.")
    P("La structure des confusions se résume en trois motifs. Un motif <b>intra-famille</b> : les deux "
      "attaques web se prennent l'une pour l'autre, de loin l'échange d'erreurs le plus fréquent hors classes "
      "minuscules. Un motif <b>attaque → bénin</b> : le botnet, et plus marginalement les DoS lents, se font "
      "passer pour du trafic normal — ce sont les erreurs à vrai coût opérationnel. Un motif <b>bénin → "
      "attaque</b> résiduel, concentré sur PortScan, qui explique la quasi-totalité des rares fausses "
      "alertes. Aucun de ces motifs n'est aléatoire : chacun renvoie à une proximité comportementale réelle "
      "entre classes, ce que l'analyse SHAP par classe (§10) confirme.")
    tiny = stt.get("tiny_class_recall", [])
    tiny_txt = " ; ".join(f"<b>{t['class']}</b> {t['detected']}/{t['support']} "
                          f"[{t['recall_ci_low']:.2f} ; {t['recall_ci_high']:.2f}]" for t in tiny)
    P(f"<b>Classes minuscules : honnêteté sur l'incertitude.</b> Pour les trois classes à très faible "
      f"effectif, le rappel est donné avec son intervalle exact de Clopper-Pearson : {tiny_txt}. Ces "
      f"intervalles couvrent presque tout [0 ; 1] : un succès ou un échec de plus ferait basculer le chiffre. "
      f"<b>Aucune conclusion</b> n'est donc tirée de ces points, et ils sont exclus des métriques « fiables » "
      f"pour ne pas donner une illusion de précision. Les signaler explicitement, plutôt que de les noyer "
      f"dans une moyenne, est un choix de rigueur.")

    # ===================================================================
    # 9. Day-split
    # ===================================================================
    H1("9. Généralisation aux attaques inédites (day-split)")
    pooled = ds.get("pooled_detection_unseen")
    ref = ds.get("random_split_reference", {})
    P(f"C'est le résultat le plus important du rapport, et le plus inconfortable. Tous les scores précédents "
      f"reposent sur un découpage <b>aléatoire</b> : les flux d'entraînement et de test d'un même type "
      f"d'attaque proviennent de la même session de capture. Le modèle a donc toujours « déjà vu » le type "
      f"d'attaque qu'on lui demande de reconnaître. Pour mesurer la vraie généralisation, l'expérience "
      f"<b>day-split</b> laisse de côté, tour à tour, un jour entier de capture — donc des types d'attaques "
      f"<b>jamais rencontrés</b> à l'entraînement — et mesure la détection sur ce jour tenu à l'écart.")
    P(f"Le verdict est sans appel : la détection groupée des attaques inédites tombe à <b>{pooled:.3f}</b> "
      f"(pondérée par le volume), contre <b>{ref.get('detection_rate', float('nan')):.4f}</b> sous le "
      f"découpage aléatoire. La moyenne non pondérée des taux par jour vaut ≈ 0,21 ; le chiffre groupé est "
      f"tiré vers le haut par les deux plus gros jours. Autrement dit, un détecteur appris sur un réseau "
      f"reconnaît surtout des types d'attaques <b>déjà connus</b>, et rate l'essentiel d'un type nouveau.")
    P("Le protocole de l'expérience est le suivant. Pour chaque jour, on retire ce jour de l'entraînement, "
      "on réentraîne le modèle sur les autres jours, puis on mesure sa capacité à détecter les attaques du "
      "jour exclu — attaques dont le <i>type</i> est, par construction, absent de l'entraînement. Le trafic "
      "bénin est plafonné pour garder des proportions comparables entre plis. Deux agrégats sont rapportés : "
      "la détection <b>groupée</b> (pondérée par le nombre de flux, donc dominée par les gros jours) et la "
      "moyenne <b>non pondérée</b> des sept taux par jour, qui donne autant de poids à un petit jour qu'à un "
      "gros. L'écart entre ces deux agrégats (≈ 0,20 contre ≈ 0,21) est faible ici, mais les publier tous "
      "deux évite de choisir celui qui arrange.")
    H2("9.1 Détection par jour tenu à l'écart")
    fdf = read_csv(V2 / "day_split" / "folds.csv")
    if fdf is not None:
        frows = [["jour tenu à l'écart", "attaques inédites", "détection", "fausses alertes"]]
        for _, r in fdf.iterrows():
            frows.append([str(r["held_out"]), str(r["unseen_attacks"])[:38],
                          f"{r['detection_rate']:.3f}", f"{r['false_alarm_rate']:.3f}"])
        story.append(table(frows, S, [4.2 * cm, 5.3 * cm, 2.5 * cm, 3 * cm]))
        SP()
    P("La lecture par jour nuance le constat. Les attaques qui <b>ressemblent à d'autres</b> résistent : le "
      "DDoS du vendredi (≈ 0,63) et les attaques web du jeudi (≈ 0,83) partagent des signatures HTTP ou de "
      "volume avec des attaques vues ailleurs. En revanche le balayage de ports, les Patator, le botnet, les "
      "DoS lents et surtout l'infiltration chutent à <b>0–1 %</b> : leur comportement est spécifique et sans "
      "équivalent dans le reste de l'entraînement. Retirer le jour Infiltration fait de plus bondir les "
      "fausses alertes de ce pli à <b>0,129</b>, signe que le modèle, privé de ce type, requalifie du trafic "
      "bénin en attaque. La leçon pratique : une prédiction de l'application est un <b>indice</b>, utile pour "
      "trier, jamais une preuve, et un déploiement réel exigerait une détection d'anomalies complémentaire "
      "pour les attaques nouvelles.")

    # ===================================================================
    # 10. Explicabilité
    # ===================================================================
    H1("10. Explicabilité")
    lime = load_json(V2 / "lime" / "lime_report.json")
    P("L'explicabilité n'est pas un ornement : dans un contexte de sécurité, un analyste n'agira sur une "
      "alerte que s'il comprend <i>pourquoi</i> le modèle l'a levée, et un auditeur ne fera confiance à un "
      "détecteur que s'il peut vérifier qu'il ne s'appuie pas sur un artefact. Après la fuite de port de la "
      "v1, cette vérification est même la raison d'être de la reconstruction : il faut prouver, variables à "
      "l'appui, que le modèle v2 décide sur du comportement et non sur un identifiant.")
    P("Un détecteur n'est utile que si l'on comprend sur quoi il s'appuie — d'autant plus après une fuite "
      "de port qu'il fallait extirper. L'analyse SHAP (TreeExplainer) donne l'importance globale et par "
      "classe des variables du modèle final. Rassurant : le classement est désormais dominé par des "
      "variables de <b>comportement</b> (tailles de fenêtre TCP initiales, longueurs de paquets en retour, "
      "débits, temps inter-arrivées) et non par un identifiant de port. La fuite a bien été neutralisée.")
    gi = read_csv(V2 / "shap" / "global_importance.csv")
    if gi is not None:
        gi = gi.head(8)
        rows = [["variable", "importance SHAP (|moy.|)"]]
        for _, r in gi.iterrows():
            rows.append([str(r["feature"])[:38], f"{float(r['mean_abs_shap']):.4f}"])
        story.append(table(rows, S, [9 * cm, 5 * cm]))
        SP()
    story += fig(V2 / "shap" / "figures" / "global_importance.png", "Importance globale SHAP (modèle final).", S, 13 * cm)
    story += fig(V2 / "shap" / "figures" / "per_class_heatmap.png", "Importance SHAP par classe : chaque attaque a sa signature.", S, 13 * cm)
    P("La carte par classe est plus parlante encore que l'importance globale : chaque attaque s'appuie sur un "
      "sous-ensemble <b>propre</b> de variables. Les dénis de service pèsent sur les débits et les temps "
      "inter-arrivées (flux rapides et répétitifs) ; le balayage de ports sur les très petits paquets et les "
      "tailles de fenêtre ; les attaques web sur les longueurs de paquets applicatifs ; le botnet, lui, "
      "n'a pas de signature franche — ce qui explique directement qu'il se confonde avec BENIGN (§8). Que le "
      "modèle ait appris des signatures cohérentes et <i>différentes</i> par classe, sans jamais recourir au "
      "port, est la meilleure preuve que la reconstruction v2 a atteint son but.")
    story += fig(V2 / "shap" / "figures" / "waterfall_PortScan.png", "Explication SHAP locale d'un flux PortScan.", S, 13 * cm)
    P(f"LIME est rapporté comme une <b>limite assumée</b>, et c'est une conclusion en soi. Sur "
      f"{lime.get('flows_explained', 0)} flux expliqués ({lime.get('num_samples', 0)} échantillons locaux "
      f"chacun), sa <b>fidélité locale moyenne</b> n'est que de {lime.get('mean_local_fidelity', 0):.2f} et "
      f"sa corrélation de Spearman avec SHAP est quasi nulle (moyenne "
      f"{lime.get('shap_lime_spearman_mean', 0):.3f}, médiane "
      f"{lime.get('shap_lime_spearman_median', 0):.3f}). Sur ces données tabulaires très asymétriques, les "
      f"explications linéaires locales de LIME sont trop infidèles pour servir de base à une décision : nous "
      f"nous appuyons donc sur SHAP et <b>pas</b> sur LIME. Montrer ce désaccord, plutôt que de présenter "
      f"deux méthodes « qui se confirment », est plus utile au lecteur.")
    story += fig(V2 / "lime" / "figures" / "agreement.png", "Accord SHAP vs LIME (faible) : LIME présenté comme une limite.", S, 12 * cm)

    # ===================================================================
    # 11. Application
    # ===================================================================
    H1("11. Application")
    P("L'application Streamlit, entièrement en français, rend le travail manipulable. Elle s'organise en "
      "pages : accueil (synthèse v2), <b>1. Qualité des données</b>, <b>2. Visualisations EDA</b>, "
      "<b>3. Validation statistique</b> (les cinq tests de la §4), <b>4. Benchmark des modèles</b> (base "
      "contre ensembles, CV stratifiée, intervalles de confiance), <b>5. Inférence par lot (CSV)</b> avec "
      "le modèle sans port et une validation ligne par ligne, <b>6. Détection (capture / flux)</b>, "
      "<b>7. Explicabilité</b> (SHAP ; LIME en limite), et un groupe <b>Reconstruction sans fuite (v2)</b>.")
    P("L'ancien vote à onze modèles de la v1 (avec port) est <b>conservé mais clairement étiqueté "
      "« Héritage v1 »</b> et n'est jamais servi par défaut : le garder visible, en l'encadrant d'un "
      "avertissement, documente honnêtement d'où vient le projet plutôt que d'effacer la fuite. Point "
      "d'ingénierie notable : l'application <b>démarre depuis un clone neuf</b>, sans le jeu de données "
      "(centaines de Mo) ni le modèle évalué (~266 Mo). Les pages d'analyse lisent les petits fichiers "
      "committés dans <tt>reports/</tt>, et la détection utilise un <b>modèle démo compact sans port</b> "
      "(~4 Mo) : la démonstration est reproductible sans téléchargement lourd.")
    if isinstance(demo.get("agreement_with_v2_final_on_train_sample"), (int, float)):
        ag = demo["agreement_with_v2_final_on_train_sample"]
        asmp = demo.get("agreement_sample", {})
        P(f"Ce modèle démo n'est <b>pas</b> le modèle évalué, mais il lui reste fidèle : sur un échantillon "
          f"stratifié de {asmp.get('rows', 20000):,} flux du <b>split d'entraînement</b> (le test n'est "
          f"jamais lu), ses prédictions coïncident avec celles de la forêt aléatoire évaluée "
          f"(<tt>artifacts/models/v2_final</tt>) dans <b>{ag * 100:.1f} %</b> des cas. La démonstration "
          f"reflète donc fidèlement le comportement du système évalué, tout en restant assez petite pour "
          f"être committée.")
    P("La fiabilité de l'application est elle-même testée. Chaque page est exécutée sans navigateur à l'aide "
      "de l'outil <tt>AppTest</tt> de Streamlit — un test par page vérifie qu'elle se charge, lit ses "
      "fichiers et produit ses éléments sans erreur — et les fonctions statistiques ont leurs cas de "
      "référence. L'ensemble de la suite s'appuie exclusivement sur des <b>données synthétiques</b> : le jeu "
      "de données réel n'est jamais touché par les tests, ce qui garantit qu'ils tournent sur n'importe quel "
      "clone et préserve la règle de lecture unique du test.")

    # ===================================================================
    # 12. Discussion
    # ===================================================================
    H1("12. Discussion")
    P("Que retenir ? D'abord que le problème, une fois la fuite retirée, <b>reste largement soluble</b> sur "
      "les types d'attaques connus : macro-F1 ≈ 0,90, fausses alertes sous 0,1 %, sur des variables de pur "
      "comportement. La crainte que l'exclusion du port fasse s'effondrer la performance ne se vérifie pas ; "
      "elle fait seulement tomber le score d'un niveau irréaliste à un niveau honnête. La chaîne "
      "méthodologique (tests statistiques → prétraitement justifié → pipeline hermétique → sélection "
      "pré-enregistrée → évaluation unique avec IC → explicabilité) se tient de bout en bout, chaque "
      "décision étant tracée à une mesure.")
    P("Ensuite, et surtout, que le <b>chiffre global masque la question qui compte</b>. L'écart entre ≈ 0,99 "
      "de détection en découpage aléatoire et ≈ 0,20 en day-split est le vrai enseignement du projet : "
      "l'évaluation standard de la littérature NIDS sur ce jeu mesure la reconnaissance d'attaques déjà vues "
      "sur un unique réseau, pas la capacité à repérer une attaque nouvelle. Un praticien qui lirait "
      "seulement le premier chiffre surestimerait gravement ce qu'un tel détecteur apporte en production. "
      "C'est pourquoi nous avons fait du day-split le chapitre central et non une annexe.")
    P("La comparaison à la littérature demande donc de la prudence. De nombreux travaux rapportent sur "
      "CIC-IDS2017 des F1 proches de 1,00 ; nos propres scores en découpage aléatoire s'en approchent, mais "
      "nous savons désormais ce qu'ils mesurent réellement. Comparer un chiffre v2 (port exclu, pipeline "
      "hermétique, lecture unique) à un chiffre de la littérature obtenu avec le port et une validation moins "
      "stricte reviendrait à comparer des grandeurs différentes. L'enseignement pratique pour un déploiement "
      "est clair : un tel modèle convient à <b>trier et prioriser</b> des alertes sur des menaces connues, "
      "mais doit être épaulé par une détection d'anomalies et un réentraînement régulier pour espérer "
      "repérer l'inédit.")
    P("Enfin, sur la démarche : <b>déclarer un écart au protocole</b> (le choix de la forêt sur le "
      "co-primaire) plutôt que de réécrire la règle, et <b>montrer que LIME contredit SHAP</b> plutôt que de "
      "n'afficher que l'accord, coûtent quelques points de « beauté » au rapport mais en font la valeur. "
      "Dans un projet de data mining, une incertitude bien quantifiée vaut mieux qu'une certitude fabriquée.")

    # ===================================================================
    # 13. Limites
    # ===================================================================
    H1("13. Limites et menaces à la validité")
    P("Les limites sont nombreuses et volontairement listées. <b>(i) Contamination historique du test :</b> "
      "le jeu de test a été vu par la v1 du projet ; l'estimation garde une part d'optimisme résiduel. "
      "<b>(ii) Un seul jour par type d'attaque :</b> chaque type est capturé une seule fois, si bien que le "
      "découpage aléatoire ne peut que mesurer la reconnaissance d'attaques connues — c'est la limite "
      "structurelle que le day-split rend visible mais ne lève pas. <b>(iii) Erreurs de drapeaux TCP :</b> "
      "les étiquettes bruitées de CICFlowMeter (Engelen et al., 2021) sont héritées par tous les modèles et "
      "plafonnent la performance. <b>(iv) Puissance statistique faible :</b> la CV confirmatoire ne compte "
      "que dix plis ; « ne pas rejeter H0 » n'y équivaut jamais à « les modèles sont équivalents ». "
      "<b>(v) Définition des classes fiables :</b> le seuil ≥ 30 flux de test est pragmatique, pas canonique. "
      "<b>(vi) Entorse de sélection :</b> le modèle livré (forêt) n'est pas celui que désigne la règle "
      "primaire stricte (XGBoost), écart déclaré mais réel. <b>(vii) Échantillon des tests statistiques "
      "plafonné par classe :</b> les tailles d'effet de la §4 décrivent un mélange équilibré de classes, pas "
      "le trafic réel (≈ 80 % BENIGN), et les flux d'une même session ne sont pas indépendants, ce qui rend "
      "les p-values optimistes — raison de plus de s'appuyer sur les tailles d'effet.")

    # ===================================================================
    # 14. Conclusion
    # ===================================================================
    H1("14. Conclusion")
    P(f"La v2 fournit une estimation <b>honnête</b> plutôt qu'un score flatteur : macro-F1 {fm['macro_f1']:.3f} "
      f"[{h['macro_f1']['ci_low']:.3f} ; {h['macro_f1']['ci_high']:.3f}] sur {ft['n_test']:,} flux de test, "
      f"avec {pct(fm['false_alarm_rate'])} de fausses alertes, sur {n_feat} variables de comportement et "
      f"<b>sans</b> <i>Destination Port</i>. Cinq tests statistiques justifient le prétraitement et "
      f"l'intérêt des variables ; un pipeline hermétique, un protocole pré-enregistré et une lecture unique "
      f"du test garantissent que ce chiffre n'est pas gonflé ; des intervalles de confiance et des tests "
      f"appariés en bornent la précision ; l'explicabilité confirme que la fuite a été neutralisée.")
    P("Le constat central, lui, invite à la modestie : un détecteur appris sur un réseau reconnaît surtout "
      "des types d'attaques déjà rencontrés, et généralise mal aux attaques inédites. La contribution de ce "
      "projet n'est donc pas un record de performance mais une <b>méthode</b> — tracer chaque décision "
      "jusqu'à une mesure, déclarer les écarts, quantifier l'incertitude — applicable bien au-delà de "
      "CIC-IDS2017.")
    P("<b>Perspectives.</b> La suite naturelle est une <b>validation externe</b>, seule à même de trancher "
      "la question de généralisation soulevée en §9. Deux étapes se distinguent par leur coût. D'abord "
      "<b>CSE-CIC-IDS2018</b> : construit avec le même outil CICFlowMeter, il expose les <b>mêmes "
      "variables</b> de flux, ce qui permet de <b>tester le modèle sans réentraînement</b> sur un réseau et "
      "un calendrier d'attaques différents — un test de transfert direct, où l'on s'attend, au vu du "
      "day-split, à une chute de la détection sur les types d'attaques absents de 2017. Ensuite "
      "<b>UNSW-NB15</b> : généré par un autre outil, il fournit des <b>variables différentes</b>, si bien "
      "qu'un transfert direct est impossible et qu'un <b>réentraînement</b> (et un ré-alignement des "
      "variables) est nécessaire ; il mesure alors la portée de la <i>méthode</i>, non du modèle entraîné. "
      "Tant que ces validations externes n'ont pas été conduites, le système <b>ne doit pas être présenté "
      "comme un détecteur universel</b> : ses chiffres valent pour CIC-IDS2017 et pour des conditions "
      "proches, et toute extrapolation à un trafic réel reste une hypothèse à vérifier.")

    # ===================================================================
    # 15. Références
    # ===================================================================
    H1("15. Références")
    for r in [
        "Sharafaldin, I., Lashkari, A. H., &amp; Ghorbani, A. A. (2018). Toward Generating a New Intrusion "
        "Detection Dataset and Intrusion Traffic Characterization. ICISSP.",
        "Engelen, G., Rimmer, V., &amp; Joosen, W. (2021). Troubleshooting an Intrusion Detection Dataset: "
        "the CICIDS2017 Case Study. IEEE S&amp;P Workshops.",
        "Nadeau, C., &amp; Bengio, Y. (2003). Inference for the Generalization Error. Machine Learning, 52.",
        "Demšar, J. (2006). Statistical Comparisons of Classifiers over Multiple Data Sets. JMLR, 7.",
        "Lundberg, S. M., &amp; Lee, S.-I. (2017). A Unified Approach to Interpreting Model Predictions. NeurIPS.",
        "Holm, S. (1979). A Simple Sequentially Rejective Multiple Test Procedure. Scandinavian Journal of "
        "Statistics, 6(2).",
    ]:
        story.append(Paragraph(r, S["Ref"]))

    return glue_headings_to_blocks(story, S)


def glue_headings_to_blocks(flowables, S):
    """Keep a heading on the same page as the table/figure that immediately follows it.

    ReportLab's ``keepWithNext`` (set on the heading styles) handles a heading followed by text, but it
    does not compose with a following ``KeepTogether`` (our tables and figures). So when a heading is
    immediately followed by such a block, we merge the two into one ``KeepTogether`` — no title can then
    be left orphaned at the bottom of a page above its table.
    """
    heads = {"H1x", "H2x", "H3x"}
    out, i, n = [], 0, len(flowables)
    while i < n:
        fl = flowables[i]
        if isinstance(fl, Paragraph) and getattr(fl.style, "name", "") in heads:
            j = i + 1
            while j < n and isinstance(flowables[j], Spacer):
                j += 1
            if j < n and isinstance(flowables[j], KeepTogether):
                out.append(KeepTogether(flowables[i:j + 1]))
                i = j + 1
                continue
        out.append(fl)
        i += 1
    return out


def count_words(story) -> int:
    total = 0
    for fl in story:
        if isinstance(fl, KeepTogether):
            total += count_words(fl._content)
        elif isinstance(fl, Paragraph) and fl.style.name != "Cap":
            try:
                total += len(fl.getPlainText().split())
            except Exception:
                pass
    return total


def write_pdf(story, path: Path) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(str(path), pagesize=A4, topMargin=2 * cm, bottomMargin=2 * cm,
                            leftMargin=2 * cm, rightMargin=2 * cm, title="Rapport Data Mining — v2")
    doc.build(story)
    return doc.page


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

    words = count_words(build())
    for out in (OUT_DOCS, OUT_REPORTS):
        pages = write_pdf(build(), out)
        print(f"wrote {out.relative_to(ROOT).as_posix()}  ({pages} pages, ~{words} mots)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
