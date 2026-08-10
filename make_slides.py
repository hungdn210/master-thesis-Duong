#!/usr/bin/env python3
"""Generate a detailed meeting slide deck (.pptx) from the benchmark results.

Three content slides (Data, Models, Results) plus a title and a takeaway slide,
populated with the real numbers from ``results/.../dissertation``.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.util import Inches, Pt

RESULTS = Path("results/research_horizon_ensemble_main")
FIG = RESULTS / "dissertation" / "model_family_by_horizon.png"
OUT = Path("docs/bankruptcy_meeting_slides.pptx")

NAVY = RGBColor(0x1F, 0x33, 0x55)
BLUE = RGBColor(0x33, 0x66, 0xAA)
GREY = RGBColor(0x55, 0x55, 0x55)
GREEN = RGBColor(0x1B, 0x7A, 0x3D)
RED = RGBColor(0xB0, 0x2A, 0x2A)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)

prs = Presentation()
prs.slide_width = Inches(13.333)
prs.slide_height = Inches(7.5)
BLANK = prs.slide_layouts[6]


def add_title(slide, text, sub=None):
    box = slide.shapes.add_textbox(Inches(0.5), Inches(0.3), Inches(12.3), Inches(1.0))
    tf = box.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    r = p.add_run()
    r.text = text
    r.font.size = Pt(30)
    r.font.bold = True
    r.font.color.rgb = NAVY
    if sub:
        p2 = tf.add_paragraph()
        r2 = p2.add_run()
        r2.text = sub
        r2.font.size = Pt(15)
        r2.font.color.rgb = GREY
    # accent underline bar
    bar = slide.shapes.add_shape(1, Inches(0.5), Inches(1.35), Inches(12.3), Pt(2.5))
    bar.fill.solid()
    bar.fill.fore_color.rgb = BLUE
    bar.line.fill.background()


def bullets(slide, items, left, top, width, height, size=14):
    box = slide.shapes.add_textbox(left, top, width, height)
    tf = box.text_frame
    tf.word_wrap = True
    first = True
    for level, text, color, bold in items:
        p = tf.paragraphs[0] if first else tf.add_paragraph()
        first = False
        p.level = level
        p.space_after = Pt(4)
        r = p.add_run()
        prefix = "" if level == 0 else ("– " if level == 1 else "· ")
        r.text = prefix + text
        r.font.size = Pt(size - level * 1)
        r.font.bold = bold
        r.font.color.rgb = color
    return box


def section_label(slide, text):
    box = slide.shapes.add_textbox(Inches(0.5), Inches(1.45), Inches(8.5), Inches(0.4))
    r = box.text_frame.paragraphs[0].add_run()
    r.text = text
    r.font.size = Pt(13)
    r.font.italic = True
    r.font.color.rgb = BLUE


def matrix_table_slide(title, subtitle, csv_path, top_n_highlight=3, note=None):
    """Add a slide rendering a full results matrix (model x horizon + mean)."""

    import csv as _csv

    with open(csv_path, newline="") as fh:
        data = list(_csv.reader(fh))
    header, body = data[0], data[1:]
    # Rename first column header and horizon headers for display.
    header = ["Model"] + [h.replace("h", "h") for h in header[1:]]

    sl = prs.slides.add_slide(BLANK)
    add_title(sl, title)
    section_label(sl, subtitle)

    n_rows = len(body) + 1
    n_cols = len(header)
    table_h = min(5.4, 0.26 * n_rows + 0.2)
    tbl = sl.shapes.add_table(n_rows, n_cols, Inches(0.5), Inches(1.95), Inches(8.6), Inches(table_h)).table
    tbl.first_row = False
    tbl.columns[0].width = Inches(3.2)
    other_w = 5.4 / (n_cols - 1)
    for c in range(1, n_cols):
        tbl.columns[c].width = Inches(other_w)
    fs = 11 if n_rows <= 8 else 9
    # header
    for c in range(n_cols):
        cell = tbl.cell(0, c)
        cell.fill.solid()
        cell.fill.fore_color.rgb = NAVY
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        para = cell.text_frame.paragraphs[0]
        para.alignment = PP_ALIGN.LEFT if c == 0 else PP_ALIGN.CENTER
        run = para.add_run()
        run.text = header[c]
        run.font.size = Pt(fs)
        run.font.bold = True
        run.font.color.rgb = WHITE
    for r_i, row in enumerate(body, start=1):
        is_top = r_i <= top_n_highlight
        for c in range(n_cols):
            cell = tbl.cell(r_i, c)
            cell.fill.solid()
            if is_top:
                cell.fill.fore_color.rgb = RGBColor(0xDD, 0xEE, 0xDD)
            else:
                cell.fill.fore_color.rgb = WHITE if r_i % 2 else RGBColor(0xEE, 0xF2, 0xF8)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            para = cell.text_frame.paragraphs[0]
            para.alignment = PP_ALIGN.LEFT if c == 0 else PP_ALIGN.CENTER
            run = para.add_run()
            run.text = row[c]
            run.font.size = Pt(fs)
            run.font.bold = (c == 0) or (c == n_cols - 1)
            run.font.color.rgb = GREEN if (is_top and c == 0) else (NAVY if c == n_cols - 1 else GREY)
    if note:
        nb = sl.shapes.add_textbox(Inches(9.4), Inches(1.95), Inches(3.5), Inches(5.0))
        ntf = nb.text_frame
        ntf.word_wrap = True
        first = True
        for line, col, bold in note:
            p = ntf.paragraphs[0] if first else ntf.add_paragraph()
            first = False
            p.space_after = Pt(6)
            run = p.add_run()
            run.text = line
            run.font.size = Pt(12)
            run.font.bold = bold
            run.font.color.rgb = col


# --------------------------------------------------------------------------- #
# Slide 1: Title
# --------------------------------------------------------------------------- #
s = prs.slides.add_slide(BLANK)
bg = s.shapes.add_shape(1, 0, 0, prs.slide_width, prs.slide_height)
bg.fill.solid()
bg.fill.fore_color.rgb = NAVY
bg.line.fill.background()
s.shapes._spTree.remove(bg._element)
s.shapes._spTree.insert(2, bg._element)

tb = s.shapes.add_textbox(Inches(0.8), Inches(2.4), Inches(11.7), Inches(2.6))
tf = tb.text_frame
tf.word_wrap = True
r = tf.paragraphs[0].add_run()
r.text = "Horizon-Aware Bankruptcy Early Warning"
r.font.size = Pt(40)
r.font.bold = True
r.font.color.rgb = WHITE
p = tf.add_paragraph()
r = p.add_run()
r.text = "A leakage-safe benchmark: classical ML, selective ensembles, and deep sequence models"
r.font.size = Pt(19)
r.font.color.rgb = RGBColor(0xBB, 0xCC, 0xEE)
p = tf.add_paragraph()
p.space_before = Pt(18)
r = p.add_run()
r.text = "Dataset: American Bankruptcy panel (Lombardo et al., Future Internet 2022)  |  Master's dissertation progress"
r.font.size = Pt(14)
r.font.color.rgb = RGBColor(0x99, 0xAA, 0xCC)


# --------------------------------------------------------------------------- #
# Slide 2: Data & paper alignment
# --------------------------------------------------------------------------- #
s = prs.slides.add_slide(BLANK)
add_title(s, "1 | Data & Reproduction Check")
section_label(s, "What the data is, and whether it matches the paper")

left_items = [
    (0, "Dataset (public, from the paper's GitHub release)", NAVY, True),
    (1, "78,682 firm-year rows  ·  8,971 companies  ·  1999–2018", GREY, False),
    (1, "18 accounting features X1–X18 + industry codes (Division/MajorGroup)", GREY, False),
    (1, "609 failed firms; event year = year after last observed fiscal year", GREY, False),
    (0, "Reproduction check vs the paper", NAVY, True),
    (1, "Reconstructed the paper's Table 1 bankruptcy counts EXACTLY", GREEN, True),
    (1, "quality gate: paper_table1_bankrupt_counts_match = true", GREEN, False),
    (1, "Same event definition: failed firm's final fiscal year = pre-bankruptcy year", GREY, False),
]
bullets(s, left_items, Inches(0.5), Inches(1.95), Inches(6.2), Inches(5.0), size=14)

right_items = [
    (0, "Our additions beyond the paper", NAVY, True),
    (1, "Leakage-safe chronological split by PREDICTED year:", BLUE, True),
    (2, "train 1999–2009 · calibrate 2010–2011 · validate 2012–2014 · test 2015–2018", GREY, False),
    (1, "Horizon-aware labels: within_horizon (k = 1..5 years)", GREY, False),
    (2, "+ event_1y, exact_horizon, static_status (audit/sensitivity)", GREY, False),
    (1, "5 incremental feature blocks:", BLUE, True),
    (2, "raw → +finance ratios (Altman) → +temporal deterioration", GREY, False),
    (2, "→ +industry-year adjustment → +FRED macro", GREY, False),
    (1, "Imbalance (~1–4% positives): repeated random undersampling", GREY, False),
    (2, "+ probability calibration (isotonic/Platt)", GREY, False),
    (1, "No test rows used for any fitting/selection/calibration", GREEN, True),
]
bullets(s, right_items, Inches(6.95), Inches(1.95), Inches(6.0), Inches(5.0), size=14)


# --------------------------------------------------------------------------- #
# Slide 3: Models
# --------------------------------------------------------------------------- #
s = prs.slides.add_slide(BLANK)
add_title(s, "2 | Model Zoo — 32 model families")
section_label(s, "Every model trained under the identical leakage-safe protocol")

col1 = [
    (0, "Classical ML  (20 models)", NAVY, True),
    (1, "Linear/prob: LogReg, Elastic-Net, Ridge, SGD-log", GREY, False),
    (1, "Margin/kernel: Linear-SVM, RBF-SVM", GREY, False),
    (1, "Instance/Bayes: KNN, GaussianNB, LDA", GREY, False),
    (1, "Trees: Decision Tree, Random Forest, Extra Trees, Bagging", GREY, False),
    (1, "Boosting: AdaBoost, GradientBoosting, HistGB,", GREY, False),
    (2, "XGBoost, LightGBM, CatBoost", GREY, False),
    (1, "Neural: MLP", GREY, False),
]
bullets(s, col1, Inches(0.5), Inches(1.95), Inches(6.2), Inches(5.0), size=14)

col2 = [
    (0, "Selective ensembles  (4)", NAVY, True),
    (1, "Weighted soft voting (PR-AUC-lift weights)", GREY, False),
    (1, "Rank averaging  ·  Stacking (logistic meta)", GREY, False),
    (1, "All-20 voting (naive baseline)", GREY, False),
    (0, "Deep sequence models  (3)", NAVY, True),
    (1, "LSTM  ·  GRU  (recurrent)", GREY, False),
    (1, "iTransformer (inverted attention, ICLR 2024)", GREY, False),
    (2, "on the raw 5-year accounting time series", GREY, False),
    (0, "Discrete-time survival  (5)", NAVY, True),
    (1, "Hazard models → cumulative 1–5y bankruptcy risk", GREY, False),
    (1, "Logistic, Elastic-Net, RF, GradBoost, HistGB", GREY, False),
    (0, "Per-model protocol", NAVY, True),
    (1, "Calibration + F2 threshold (on validation only)", GREY, False),
    (1, "7 metric families: ROC, PR-AUC, ap-lift, Brier, ECE,", GREY, False),
    (2, "top-K capture, cost-weighted error  ·  + SHAP", GREY, False),
    (1, "Scale: 5,000 classical rows + ensembles + 150 deep + 500 survival rows", BLUE, True),
]
bullets(s, col2, Inches(6.95), Inches(1.95), Inches(6.0), Inches(5.0), size=13)


# --------------------------------------------------------------------------- #
# Slide 4: Results
# --------------------------------------------------------------------------- #
s = prs.slides.add_slide(BLANK)
add_title(s, "3 | Results — time-to-event structure matters")
section_label(s, "Test ROC-AUC (2015–2018), 95% CIs over repeated runs")

# results table: best per horizon, read from the consolidated comparison so the
# deck can never go stale relative to the dissertation tables.
_mc = pd.read_csv(RESULTS / "dissertation" / "master_model_comparison.csv")
_short = {"catboost": "CatBoost", "random_forest": "RF", "extra_trees": "ExtraTrees",
          "gradient_boosting": "GradBoost", "hist_gradient_boosting": "HistGB",
          "logistic_regression": "LogReg", "elastic_net_logistic": "EN"}
table_data = [["Horizon", "Classical", "Survival", "Ensemble", "Deep"]]
for _r in _mc.sort_values("horizon").itertuples(index=False):
    def _fmt(val, name=None):
        if pd.isna(val):
            return "-"
        label = f"{val:.3f}"
        if name and isinstance(name, str):
            label += f"  {_short.get(name, name)}"
        return label
    table_data.append([
        f"{int(_r.horizon)}y",
        _fmt(_r.classical_roc, getattr(_r, "classical_model", None)),
        _fmt(getattr(_r, "survival_roc", float("nan")), getattr(_r, "survival_model", None)),
        _fmt(getattr(_r, "ensemble_roc", float("nan"))),
        _fmt(getattr(_r, "deep_roc", float("nan")), getattr(_r, "deep_model", None)),
    ])
rows, cols = len(table_data), len(table_data[0])
gt = s.shapes.add_table(rows, cols, Inches(0.5), Inches(1.95), Inches(6.35), Inches(3.1)).table
gt.columns[0].width = Inches(0.85)
gt.columns[1].width = Inches(1.55)
gt.columns[2].width = Inches(1.65)
gt.columns[3].width = Inches(1.1)
gt.columns[4].width = Inches(1.2)
for c in range(cols):
    cell = gt.cell(0, c)
    cell.fill.solid()
    cell.fill.fore_color.rgb = NAVY
    para = cell.text_frame.paragraphs[0]
    run = para.add_run()
    run.text = table_data[0][c]
    run.font.size = Pt(12)
    run.font.bold = True
    run.font.color.rgb = WHITE
for r_i in range(1, rows):
    for c in range(cols):
        cell = gt.cell(r_i, c)
        cell.fill.solid()
        cell.fill.fore_color.rgb = WHITE if r_i % 2 else RGBColor(0xEE, 0xF2, 0xF8)
        para = cell.text_frame.paragraphs[0]
        run = para.add_run()
        run.text = table_data[r_i][c]
        run.font.size = Pt(10)
        run.font.color.rgb = NAVY if c in {1, 2} else GREY
        if c in {1, 2}:
            run.font.bold = True

if FIG.exists():
    s.shapes.add_picture(str(FIG), Inches(0.5), Inches(5.15), height=Inches(2.15))

findings = [
    (0, "Key findings", NAVY, True),
    (1, "Horizon decay is real & monotonic: 0.823 (1y) → 0.711 (5y)", GREY, False),
    (1, "Survival: protocol-fair comparison ties at 1–4y, +1.4 pt edge at 5y only", GREEN, True),
    (1, "All deep sequence models lose; iTransformer weakest", RED, True),
    (2, "iTransformer ≈ 0.52 at 5y → near random (short look-back,", GREY, False),
    (2, "sparse positives → outside its design regime)", GREY, False),
    (1, "Feature engineering pays only in combination, at 4y & 5y", GREY, False),
    (2, "only the full macro-augmented set beats raw (q<0.05)", GREY, False),
    (2, "temporal step robust at 3–5y but offset by ratio step", GREY, False),
    (1, "Selective ensembles stabilise but do not beat RF (0.768 vs 0.771)", GREY, False),
]
bullets(s, findings, Inches(6.85), Inches(1.95), Inches(6.1), Inches(5.2), size=13)


# --------------------------------------------------------------------------- #
# Slides 5-8: Full results tables (ML, survival, ensemble, DL)
# --------------------------------------------------------------------------- #
DISS = RESULTS / "dissertation"
matrix_table_slide(
    "4 | All 20 Classical ML Models",
    "Test ROC-AUC per horizon (best feature block selected on validation)",
    DISS / "table_ml_full_roc.csv",
    top_n_highlight=3,
    note=[
        ("Tree bagging/boosting", NAVY, True),
        ("families dominate.", GREY, False),
        ("Random Forest is the", GREY, False),
        ("strongest single model", GREY, False),
        ("(mean 0.771).", GREY, False),
        ("", GREY, False),
        ("Linear / KNN / single", NAVY, True),
        ("tree trail badly.", GREY, False),
    ],
)
matrix_table_slide(
    "5 | Discrete-Time Survival Models",
    "Test ROC-AUC per horizon (feature block selected on validation)",
    DISS / "table_survival_roc.csv",
    top_n_highlight=2,
    note=[
        ("Protocol-fair verdict:", GREEN, True),
        ("ties binary through 4y,", GREY, False),
        ("small edge at 5y.", GREY, False),
        ("", GREY, False),
        ("Legacy gaps were mostly", NAVY, True),
        ("protocol asymmetries —", GREY, False),
        ("see protocol_robustness/.", GREY, False),
    ],
)
matrix_table_slide(
    "6 | Ensemble Models",
    "Test ROC-AUC per horizon (best feature block selected on validation)",
    DISS / "table_ensemble_roc.csv",
    top_n_highlight=1,
    note=[
        ("Stacking averages 0.768,", NAVY, True),
        ("slightly below the best", GREY, False),
        ("single model (RF 0.771).", GREY, False),
        ("", GREY, False),
        ("But all-20 voting", NAVY, True),
        ("remains competitive at", GREY, False),
        ("several horizons.", GREY, False),
    ],
)
matrix_table_slide(
    "7 | Deep Learning Models Only",
    "Test ROC-AUC per horizon (raw 5-year sequences)",
    DISS / "table_dl_roc.csv",
    top_n_highlight=1,
    note=[
        ("GRU > LSTM > iTransformer.", NAVY, True),
        ("", GREY, False),
        ("All three trail the classical", RED, True),
        ("models at every horizon", RED, True),
        ("(GRU 0.640 vs RF 0.771).", GREY, False),
        ("", GREY, False),
        ("iTransformer ~ random at", GREY, False),
        ("long horizons.", GREY, False),
    ],
)


# --------------------------------------------------------------------------- #
# Slide 8: Takeaway
# --------------------------------------------------------------------------- #
s = prs.slides.add_slide(BLANK)
add_title(s, "Takeaway & Contribution")
items = [
    (0, "One-line thesis", NAVY, True),
    (1, "Accounting LEVELS predict near-term failure; DETERIORATION TRENDS matter", BLUE, True),
    (1, "for the long term — and discrete-time survival adds medium/long-horizon", BLUE, True),
    (1, "structure where generic deep sequence models do not win.", BLUE, True),
    (0, "What makes this dissertation-grade", NAVY, True),
    (1, "Breadth: 32 model families, ensembles, deep sequences, and hazard models", GREY, False),
    (1, "Rigor: exact Table-1 reproduction, leakage-safe split, 95% CIs, paired tests", GREY, False),
    (1, "Novelty: censoring-aware labels, matched survival, conformal, cost curves", GREY, False),
    (0, "Next steps", NAVY, True),
    (1, "Write Results chapter from the consolidated tables (already generated)", GREY, False),
    (1, "Optional: save per-firm predictions for DeLong tests; credit-portfolio simulation", GREY, False),
]
bullets(s, items, Inches(0.7), Inches(1.95), Inches(12.0), Inches(5.0), size=15)

prs.save(OUT)
print(f"Saved {OUT}  ({len(prs.slides.__iter__.__self__._sldIdLst)} slides)")
