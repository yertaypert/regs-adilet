#!/usr/bin/env python3
"""Build the 12-slide defense deck (PPTX) and its PDF rendering."""
from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Iterable

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "results" / "figures"
OUT_DIR = ROOT / "slides"
PPTX = OUT_DIR / "adilet_defense.pptx"
PDF = OUT_DIR / "adilet_defense.pdf"

NAVY = RGBColor(15, 23, 42)
BLUE = RGBColor(29, 78, 216)
SLATE = RGBColor(71, 85, 105)
LIGHT = RGBColor(241, 245, 249)
MID = RGBColor(226, 232, 240)
WHITE = RGBColor(255, 255, 255)
GREEN = RGBColor(22, 163, 74)
AMBER = RGBColor(245, 158, 11)
RED = RGBColor(220, 38, 38)


def set_background(slide, color=WHITE):
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = color


def add_text(slide, left, top, width, height, text, size=16, bold=False,
             color=NAVY, align=PP_ALIGN.LEFT, font="Arial"):
    box = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    frame = box.text_frame
    frame.word_wrap = True
    frame.margin_left = 0
    frame.margin_right = 0
    frame.margin_top = 0
    frame.margin_bottom = 0
    for index, line in enumerate(text.split("\n")):
        paragraph = frame.paragraphs[0] if index == 0 else frame.add_paragraph()
        paragraph.alignment = align
        run = paragraph.add_run()
        run.text = line
        run.font.size = Pt(size)
        run.font.bold = bold
        run.font.color.rgb = color
        run.font.name = font
    return box


def add_bullets(slide, left, top, width, height, items: Iterable[str],
                size=16, color=NAVY, spacing=6):
    box = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    frame = box.text_frame
    frame.word_wrap = True
    frame.margin_left = 0
    frame.margin_right = 0
    frame.margin_top = 0
    frame.margin_bottom = 0
    first = True
    for item in items:
        paragraph = frame.paragraphs[0] if first else frame.add_paragraph()
        first = False
        paragraph.text = f"• {item}"
        paragraph.space_after = Pt(spacing)
        paragraph.level = 0
        for run in paragraph.runs:
            run.font.size = Pt(size)
            run.font.color.rgb = color
            run.font.name = "Arial"
    return box


def add_title(slide, title, subtitle=None):
    add_text(slide, 0.55, 0.28, 12.2, 0.65, title, size=26, bold=True, color=NAVY)
    if subtitle:
        add_text(slide, 0.55, 0.90, 12.2, 0.35, subtitle, size=12, color=SLATE)
    line = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.55), Inches(1.25),
                                  Inches(12.2), Inches(0.035))
    line.fill.solid()
    line.fill.fore_color.rgb = BLUE
    line.line.fill.background()


def add_footer(slide, page):
    add_text(slide, 0.55, 7.15, 8.0, 0.25,
             "Adilet legal extraction · NLP course project · 2026",
             size=9, color=SLATE)
    add_text(slide, 12.2, 7.15, 0.6, 0.25, str(page), size=9, color=SLATE,
             align=PP_ALIGN.RIGHT)


def add_notes(slide, text):
    slide.notes_slide.notes_text_frame.text = text


def add_table(slide, data, left, top, width, col_widths, font_size=11,
              header_color=NAVY, row_height=0.32):
    rows, cols = len(data), len(data[0])
    shape = slide.shapes.add_table(rows, cols, Inches(left), Inches(top),
                                   Inches(width), Inches(row_height * rows))
    table = shape.table
    for index, column_width in enumerate(col_widths):
        table.columns[index].width = Inches(column_width)
    for r, row in enumerate(data):
        for c, value in enumerate(row):
            cell = table.cell(r, c)
            cell.text = str(value)
            cell.margin_left = Inches(0.05)
            cell.margin_right = Inches(0.05)
            cell.margin_top = Inches(0.02)
            cell.margin_bottom = Inches(0.02)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.fill.solid()
            cell.fill.fore_color.rgb = header_color if r == 0 else (
                WHITE if r % 2 else LIGHT
            )
            for paragraph in cell.text_frame.paragraphs:
                paragraph.alignment = PP_ALIGN.LEFT if c == 0 else PP_ALIGN.CENTER
                for run in paragraph.runs:
                    run.font.size = Pt(font_size)
                    run.font.name = "Arial"
                    run.font.bold = r == 0
                    run.font.color.rgb = WHITE if r == 0 else NAVY
    return table


def add_image(slide, filename, left, top, max_width, max_height, caption=None):
    path = FIG / filename
    if not path.is_file():
        raise FileNotFoundError(path)
    with Image.open(path) as image:
        width_px, height_px = image.size
    ratio = height_px / width_px
    width = max_width
    height = width * ratio
    if height > max_height:
        height = max_height
        width = height / ratio
    x = left + (max_width - width) / 2
    y = top + (max_height - height) / 2
    slide.shapes.add_picture(str(path), Inches(x), Inches(y),
                             width=Inches(width), height=Inches(height))
    if caption:
        add_text(slide, left, top + max_height + 0.03, max_width, 0.25, caption,
                 size=9, color=SLATE, align=PP_ALIGN.CENTER)


def add_card(slide, left, top, width, height, heading, body, accent=BLUE,
             heading_size=14, body_size=11):
    shape = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left),
                                   Inches(top), Inches(width), Inches(height))
    shape.fill.solid()
    shape.fill.fore_color.rgb = LIGHT
    shape.line.color.rgb = MID
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(left), Inches(top),
                                 Inches(0.08), Inches(height))
    bar.fill.solid()
    bar.fill.fore_color.rgb = accent
    bar.line.fill.background()
    add_text(slide, left + 0.18, top + 0.10, width - 0.28, 0.30, heading,
             size=heading_size, bold=True, color=NAVY)
    add_text(slide, left + 0.18, top + 0.45, width - 0.28, height - 0.55,
             body, size=body_size, color=SLATE)


def build() -> Presentation:
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    # 1. Title
    slide = prs.slides.add_slide(blank)
    set_background(slide, NAVY)
    add_text(slide, 0.8, 1.25, 11.8, 1.4,
             "Extracting Legal Modality, Actors and Deadlines\nfrom Kazakhstan Legislation",
             size=34, bold=True, color=WHITE)
    add_text(slide, 0.8, 2.95, 11.8, 0.45,
             "NLP Course Project · 2026", size=18, color=RGBColor(191, 219, 254))
    add_text(slide, 0.8, 3.65, 11.8, 0.35,
             "Russian · AdiletCodex v2.0 · 1,700 sentences · 4 approaches",
             size=14, color=RGBColor(203, 213, 225))
    line = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.8), Inches(4.25),
                                  Inches(3.2), Inches(0.06))
    line.fill.solid()
    line.fill.fore_color.rgb = AMBER
    line.line.fill.background()
    add_text(slide, 0.8, 6.55, 11.8, 0.35,
             "Report · code · reproducible experiments · live demo",
             size=12, color=RGBColor(148, 163, 184))
    add_notes(slide, "0:30 — Title. State the task, the language, the dataset size and "
                     "the headline result: ruBERT 0.884 macro-F1. Add team names here "
                     "before the defense if required.")

    # 2. Problem and task
    slide = prs.slides.add_slide(blank)
    set_background(slide)
    add_title(slide, "Problem and task definition",
              "What the system reads, what it returns, and what counts as success")
    add_bullets(slide, 0.55, 1.55, 5.7, 4.8, [
        "Legal texts are dense: duties, prohibitions, rights, actors, deadlines and penalties.",
        "Manual review is slow; a sentence-level extractor can prioritize clauses for a lawyer.",
        "Users: legal researchers, compliance analysts, access-to-justice teams.",
        "This is a research prototype, not legal advice.",
    ], size=14, spacing=10)
    labels = [
        ("OBLIGATION", "required action or binding function", BLUE),
        ("PROHIBITION", "forbidden conduct", RED),
        ("PERMISSION", "right, option or authorization", GREEN),
        ("OTHER", "definition, scope, consequence, description", SLATE),
    ]
    for index, (label, description, color) in enumerate(labels):
        top = 1.55 + index * 1.12
        add_card(slide, 6.55, top, 6.2, 0.98, label, description, accent=color,
                 heading_size=14, body_size=11)
    add_text(slide, 0.55, 6.30, 12.2, 0.55,
             "Input: sentence + article title  →  Output: label + actor/deadline/penalty spans + evidence\n"
             "Success: macro-F1 on a held-out test set, significant improvement over the rule baseline",
             size=12, color=NAVY, bold=True)
    add_footer(slide, len(prs.slides))
    add_notes(slide, "0:55 — Define the task precisely. Stress the four labels and the "
                     "actor-centric policy. Say that the output is evidence-linked and "
                     "that the evaluation is macro-F1, not accuracy.")

    # 3. Data source and shape
    slide = prs.slides.add_slide(blank)
    set_background(slide)
    add_title(slide, "Data source and shape",
              "AdiletCodex v2.0: article-level JSONL from the official Adilet system")
    add_bullets(slide, 0.55, 1.55, 6.6, 2.9, [
        "AdiletCodex v2.0 (Zenodo DOI 10.5281/zenodo.23260689), parsed from adilet.zan.kz.",
        "Trilingual article-level corpus: Kazakh / Russian / English.",
        "JSONL: one article record per line; a paragraphs list with id, number and text.",
        "Raw: 65,807 article records from 343 acts; Russian subset: 22,112 records.",
        "We use doc_id, lang, title, article_id, article_no, article_title, paragraphs[].text, url.",
    ], size=12, spacing=7)
    add_table(slide, [
        ["Raw corpus", "Value"],
        ["Article records", "65,807"],
        ["Acts", "343"],
        ["Russian records", "22,112"],
        ["Final sentences", "1,700"],
        ["Final acts", "194"],
        ["Train / val / test", "1,191 / 255 / 254"],
    ], left=7.55, top=1.55, width=5.2, col_widths=[3.2, 2.0], font_size=10, row_height=0.30)
    add_card(slide, 0.55, 4.55, 6.0, 1.55, "Key columns used",
             "doc_id, doc_type, lang, title\n"
             "article_id, article_no, article_title\n"
             "paragraphs[].text, url\n"
             "context: chapter, section, part",
             accent=BLUE, heading_size=12, body_size=10)
    add_card(slide, 6.75, 4.55, 6.0, 1.55, "Cleaning before annotation",
             "removed Сноска / Примечание / (исключен)\n"
             "removed tables, newlines, extra whitespace\n"
             "40–1,000 chars, Cyrillic, digit ratio <= 0.25\n"
             "exact dedupe; split by doc_id",
             accent=GREEN, heading_size=12, body_size=10)
    add_text(slide, 0.55, 6.45, 12.2, 0.3,
             "Near-duplicate leakage across splits is documented as a limitation.",
             size=11, color=SLATE)
    add_footer(slide, len(prs.slides))
    add_notes(slide, "0:25 — Source and shape. 65,807 article records from 343 acts; "
                     "22,112 Russian records; final dataset 1,700 sentences from 194 acts. "
                     "Key columns: doc_id, article_id, article_no, article_title, "
                     "paragraphs[].text, url. Cleaning removed editorial notes, tables, "
                     "short/long fragments and exact duplicates. Near-duplicate leakage is "
                     "documented as a limitation.")

    # 4. Annotation, labels and splits
    slide = prs.slides.add_slide(blank)
    set_background(slide)
    add_title(slide, "Annotation, labels and splits",
              "1,700 sentences from 194 acts, annotated with LLM assistance and audited")
    add_table(slide, [
        ["Label", "Rows", "Share"],
        ["OBLIGATION", "417", "24.5%"],
        ["PROHIBITION", "392", "23.1%"],
        ["PERMISSION", "295", "17.4%"],
        ["OTHER", "596", "35.1%"],
    ], left=0.55, top=1.55, width=3.8, col_widths=[1.9, 1.0, 0.9], font_size=11)
    add_table(slide, [
        ["Split", "Rows", "Acts"],
        ["Train", "1,191", "136"],
        ["Validation", "255", "29"],
        ["Test", "254", "29"],
    ], left=4.65, top=1.55, width=3.2, col_widths=[1.5, 0.9, 0.8], font_size=11)
    add_card(slide, 8.15, 1.55, 4.6, 2.25, "Annotation quality",
             "Author-directed LLM-assisted annotation\n"
             "12 chunk passes over 1,700 rows\n"
             "200 rows double-annotated: κ = 0.953\n"
             "9 rows human-audited (8 train / 1 test)\n"
             "141 agreed rows accepted",
             accent=GREEN, heading_size=13, body_size=10)
    add_bullets(slide, 0.55, 4.55, 12.2, 2.1, [
        "All 1,700 rows were annotated with LLM assistance; 200 double-annotated; 9 human-audited.",
        "Document-level split: no act in two partitions; test never used for selection.",
        "Labels are LLM-generated, not legal gold; near-duplicate leakage is a documented limitation.",
    ], size=12, spacing=6)
    add_footer(slide, len(prs.slides))
    add_notes(slide, "0:30 — I annotated all 1,700 rows with LLM assistance using a written "
                     "policy and 20 few-shot examples. 200 rows were independently "
                     "double-annotated (κ = 0.953); I manually audited 9 disagreement/uncertain "
                     "rows. Labels are LLM-generated, not legal gold. The test set was never "
                     "used for selection.")

    # 5. Pipeline and preprocessing
    slide = prs.slides.add_slide(blank)
    set_background(slide)
    add_title(slide, "Pipeline and text preprocessing",
              "Raw Adilet JSONL → clean sentence pool → annotation → split → model → evaluation")
    add_image(slide, "architecture.png", 0.55, 1.45, 12.2, 4.2,
              caption="End-to-end pipeline and the ruBERT input path")
    add_bullets(slide, 0.55, 6.05, 12.2, 0.9, [
        "ruBERT: title + sentence → WordPiece → max 256 tokens, dynamic padding, attention mask.",
        "TF-IDF: word 1–2 grams + character 3–5 grams; zero-shot: Russian NLI verbalisations.",
    ], size=11, spacing=4)
    add_footer(slide, len(prs.slides))
    add_notes(slide, "0:55 — Walk the diagram left to right. Explain that spans come from "
                     "the rule module, while the transformer predicts modality. Mention the "
                     "tokenizer details: WordPiece, 256 tokens, padding and attention masks.")

    # 6. Four approaches
    slide = prs.slides.add_slide(blank)
    set_background(slide)
    add_title(slide, "Four approaches on the same split",
              "One dataset, one test set, four increasingly expensive methods")
    cards = [
        ("Rules", "Lexical patterns\nno training\ntransparent\n0 params", BLUE),
        ("Zero-shot NLI", "MiniLMv2-L6 MNLI\nshort Russian labels\nprior correction\nthreshold 0.36", AMBER),
        ("TF-IDF + LogReg", "word + char n-grams\n72,074 features\nC = 3\nclass-balanced", GREEN),
        ("ruBERT-tiny2", "29.2M params\n3 seeds\nclass weights\nlabel smoothing", RED),
    ]
    for index, (heading, body, color) in enumerate(cards):
        add_card(slide, 0.55 + index * 3.15, 1.65, 2.95, 2.55, heading, body,
                 accent=color, heading_size=14, body_size=10)
    add_text(slide, 0.55, 4.65, 12.2, 1.5,
             "Protocol: train on the training partition only; select hyperparameters/checkpoints on validation; "
             "evaluate the test partition once.\n"
             "Baseline: the rule system. Learned models must beat it on macro-F1.",
             size=14, color=NAVY)
    add_footer(slide, len(prs.slides))
    add_notes(slide, "0:55 — Explain why these four: rules are the transparent baseline; "
                     "zero-shot is the low-resource neural baseline; TF-IDF is the classical "
                     "ML baseline; ruBERT is the proposed model. All use the same split.")

    # 7. Training methodology
    slide = prs.slides.add_slide(blank)
    set_background(slide)
    add_title(slide, "Training methodology",
              "Small transformer, CPU-only, three seeds, early stopping on validation macro-F1")
    add_table(slide, [
        ["Setting", "Value"],
        ["Optimizer", "AdamW"],
        ["Learning rate", "2e-5"],
        ["Batch size", "16"],
        ["Epochs", "10 (early stop, patience 3)"],
        ["Max length", "256 tokens"],
        ["Scheduler", "linear warmup 10%"],
        ["Regularization", "weight decay 0.01, label smoothing 0.05"],
        ["Class weights", "inverse square root"],
        ["Seeds", "42, 43, 44"],
    ], left=0.55, top=1.55, width=6.0, col_widths=[2.0, 4.0], font_size=10)
    add_image(slide, "rubert_train_loss.png", 6.85, 1.50, 5.9, 3.6,
              caption="Training loss per epoch for three seeds")
    add_text(slide, 6.85, 5.55, 5.9, 0.9,
             "Hardware: Ryzen 7 5800HS, 16 threads, 15 GB RAM, CPU only.\n"
             "Training: ≈28 min for 3 seeds; inference: 5.7 ms/row (one seed).",
             size=11, color=SLATE)
    add_footer(slide, len(prs.slides))
    add_notes(slide, "0:40 — Name the optimizer, LR, batch size, epochs, scheduler, "
                     "regularization and seeds. Point at the loss curve: all three seeds "
                     "converge; no exploding gradients. Mention CPU-only training time.")

    # 8. Validation and checkpoint selection
    slide = prs.slides.add_slide(blank)
    set_background(slide)
    add_title(slide, "Validation curves and checkpoint selection",
              "The test set is untouched until the final evaluation")
    add_image(slide, "rubert_val_macro_f1.png", 0.55, 1.50, 7.2, 4.2,
              caption="Validation macro-F1 per epoch; stars mark selected checkpoints")
    add_table(slide, [
        ["Seed", "Best epoch", "Val macro-F1", "Val acc."],
        ["42", "8", "0.866", "0.863"],
        ["43", "6", "0.879", "0.875"],
        ["44", "9", "0.867", "0.863"],
    ], left=8.05, top=1.70, width=4.7, col_widths=[0.8, 1.2, 1.4, 1.3], font_size=10)
    add_text(slide, 8.05, 3.65, 4.7, 1.8,
             "Checkpoint rule: highest validation macro-F1, patience 3.\n"
             "Seed 43 stopped early at epoch 9; best checkpoint epoch 6.\n"
             "Final prediction: mean softmax over the three selected checkpoints.",
             size=11, color=NAVY)
    add_footer(slide, len(prs.slides))
    add_notes(slide, "0:40 — Explain that validation selects the checkpoint. The test set "
                     "is not used. Seed 43 is the best single seed at 0.879; the 3-seed "
                     "ensemble is more stable.")

    # 9. Results
    slide = prs.slides.add_slide(blank)
    set_background(slide)
    add_title(slide, "Results on the held-out test set",
              "254 sentences from 29 acts; macro-F1 with document-level 95% bootstrap intervals")
    add_table(slide, [
        ["Model", "Acc.", "Macro-F1 (95% CI)", "W-F1"],
        ["Majority", "0.350", "—", "0.182"],
        ["Rules", "0.795", "0.804 (0.749–0.848)", "0.791"],
        ["TF-IDF", "0.787", "0.788 (0.741–0.834)", "0.788"],
        ["Zero-shot", "0.425", "0.384 (0.326–0.438)", "0.418"],
        ["ruBERT (3 seeds)", "0.878", "0.884 (0.832–0.927)", "0.877"],
    ], left=0.55, top=1.55, width=7.2, col_widths=[2.0, 1.1, 3.1, 1.0], font_size=10)
    add_image(slide, "model_macro_f1.png", 8.0, 1.45, 4.8, 3.6,
              caption="Macro-F1 with bootstrap intervals")
    add_bullets(slide, 0.55, 4.75, 12.2, 1.9, [
        "ruBERT beats rules by +8.0 macro-F1 points (McNemar p = 0.00075).",
        "ruBERT beats TF-IDF by +9.6 points (p = 0.0038); rules vs TF-IDF is not significant (p = 0.908).",
        "Zero-shot is far behind: permission F1 = 0.075; it never learns the class.",
    ], size=12, spacing=7)
    add_footer(slide, len(prs.slides))
    add_notes(slide, "0:55 — Lead with the headline: 0.884 macro-F1. Compare against the "
                     "rule baseline and TF-IDF. Emphasize that the differences are tested "
                     "with McNemar, not just eyeballed.")

    # 10. Per-class and confusion
    slide = prs.slides.add_slide(blank)
    set_background(slide)
    add_title(slide, "Where the model succeeds and fails",
              "Per-class F1 and the ruBERT test confusion matrix")
    add_image(slide, "per_class_f1.png", 0.55, 1.50, 6.1, 4.0,
              caption="Per-class F1: four models")
    add_image(slide, "rubert_confusion_matrix.png", 6.85, 1.50, 5.9, 4.0,
              caption="ruBERT: gold (rows) vs predicted (columns)")
    add_text(slide, 0.55, 5.80, 12.2, 0.9,
             "Prohibition is nearly solved (F1 0.958); permission is strong (0.918). "
             "The hard boundary is OBLIGATION ↔ OTHER: 12 obligations are read as descriptions "
             "and 7 descriptions as obligations.",
             size=12, color=NAVY)
    add_footer(slide, len(prs.slides))
    add_notes(slide, "0:55 — Explain the confusion matrix. The main errors are "
                     "OBLIGATION→OTHER and OTHER→OBLIGATION. Prohibition and permission "
                     "are much easier. Mention per-class F1, not just accuracy.")

    # 11. Error analysis
    slide = prs.slides.add_slide(blank)
    set_background(slide)
    add_title(slide, "Error analysis and qualitative examples",
              "31 ruBERT errors vs 51 rule errors on the same 254 test rows")
    add_bullets(slide, 0.55, 1.55, 5.4, 4.8, [
        "OBLIGATION → OTHER: 12 — implicit duties, procedural descriptions.",
        "OTHER → OBLIGATION: 7 — calculation rules and consequence clauses.",
        "PERMISSION → OTHER: 4 — passive possibility is easy to under-label.",
        "OBLIGATION → PERMISSION: 2 — right vs duty boundary.",
        "PROHIBITION is robust: only 1 error.",
    ], size=13, spacing=9)
    add_card(slide, 6.25, 1.55, 6.5, 1.55,
             "Error: OBLIGATION → OTHER (0.68)",
             "«Регистрация лиц ... производится ... в срок, не превышающий "
             "тридцати календарных дней ...» — implicit duty read as procedure.",
             accent=RED, heading_size=12, body_size=9)
    add_card(slide, 6.25, 3.25, 6.5, 1.55,
             "Error: OTHER → OBLIGATION (0.72)",
             "«Просрочка в доставке багажа исчисляется с двадцати четырех часов ...» "
             "— calculation rule, not a duty.",
             accent=RED, heading_size=12, body_size=9)
    add_card(slide, 6.25, 4.95, 6.5, 1.55,
             "Correct: OBLIGATION (0.84)",
             "«Ведомственные архивы обязаны обеспечить перевод архивных документов ...» "
             "— explicit «обязаны обеспечить».",
             accent=GREEN, heading_size=12, body_size=9)
    add_footer(slide, len(prs.slides))
    add_notes(slide, "0:55 — Show one correct and two incorrect examples. Explain that "
                     "the errors are semantic boundaries, not random noise. The last "
                     "example is a policy-ambiguous passive construction.")

    # 12. Spans, external test, demo
    slide = prs.slides.add_slide(blank)
    set_background(slide)
    add_title(slide, "Spans, external test and live demo",
              "Modality is the strong result; span extraction is exploratory")
    add_table(slide, [
        ["Span", "Positive", "Exact", "Token F1"],
        ["Actor", "96", "0.323", "0.509"],
        ["Deadline", "25", "0.160", "0.563"],
        ["Penalty", "1", "0.000", "0.583"],
    ], left=0.55, top=1.55, width=4.8, col_widths=[1.5, 1.1, 1.0, 1.2], font_size=10)
    add_table(slide, [
        ["External test", "Macro-F1"],
        ["Rules", "0.696"],
        ["TF-IDF", "0.614"],
        ["Zero-shot", "0.365"],
        ["ruBERT", "0.742"],
    ], left=0.55, top=3.55, width=4.8, col_widths=[3.2, 1.6], font_size=10)
    demo = (
        "[ext_02] Статья 27. Права и обязанности ...\n"
        "Запрещается незаконное вмешательство ...\n"
        "model: rubert-3seed(3)\n"
        "tokens: 38 / 256   truncated=False\n"
        "prediction: PROHIBITION  confidence=0.894\n"
        "top-3: PROHIBITION=0.894, PERMISSION=0.045,\n"
        "       OTHER=0.041\n"
        "actor: IMPLICIT | deadline: NONE | penalty: NONE"
    )
    box = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(5.75),
                                 Inches(1.55), Inches(7.0), Inches(3.55))
    box.fill.solid()
    box.fill.fore_color.rgb = NAVY
    box.line.fill.background()
    add_text(slide, 5.95, 1.72, 6.6, 3.2, demo, size=10,
             color=RGBColor(226, 232, 240), font="Courier New")
    add_text(slide, 0.55, 5.85, 12.2, 0.8,
             "Live demo: 10 examples, 8 correct. The two failures are implicit/passive duties; "
             "the demo is designed to discuss them, not hide them.",
             size=12, color=NAVY)
    add_footer(slide, len(prs.slides))
    add_notes(slide, "0:55 — Show the span table: modality is strong, spans are weak. "
                     "External test: ranking holds, ruBERT 0.742. Run the live demo; "
                     "if it fails, use the terminal output on this slide. The two failures "
                     "are implicit/passive duties.")

    # 13. Conclusion and limitations
    slide = prs.slides.add_slide(blank)
    set_background(slide)
    add_title(slide, "Conclusion, limitations and next steps",
              "A small domain-specific transformer is worth the annotation effort")
    add_bullets(slide, 0.55, 1.55, 6.2, 4.8, [
        "ruBERT-tiny2 (3 seeds) is best: 0.884 macro-F1.",
        "Rules are a strong zero-training baseline: 0.804.",
        "TF-IDF is close to rules (0.788), not significantly different.",
        "Zero-shot NLI is not competitive (0.384): permission F1 = 0.075.",
        "Fair baselines, document-level split, bootstrap CIs, McNemar tests.",
    ], size=13, spacing=9)
    add_card(slide, 7.05, 1.55, 5.7, 2.4, "Limitations",
             "LLM labels; only 9 rows human-audited\n"
             "Russian only; sentence-level\n"
             "Actor/deadline spans are heuristic\n"
             "Penalties are rare in sentence samples\n"
             "Near-duplicate leakage not measured",
             accent=AMBER, heading_size=13, body_size=10)
    add_card(slide, 7.05, 4.15, 5.7, 2.0, "Next steps",
             "Audit more rows; add near-duplicate check\n"
             "Dependency parsing or LLM span extraction\n"
             "Consequence articles for penalties\n"
             "Kazakh/English transfer",
             accent=GREEN, heading_size=13, body_size=10)
    add_text(slide, 0.55, 6.55, 12.2, 0.4, "Thank you — questions?",
             size=16, bold=True, color=BLUE)
    add_footer(slide, len(prs.slides))
    add_notes(slide, "0:40 — Close with the main result and the honest limitations. "
                     "The project is a fair comparison, not a claim of legal-grade "
                     "accuracy. Invite questions on data, training, metrics and errors.")

    return prs


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    prs = build()
    prs.save(PPTX)
    print(f"Saved {PPTX} ({len(prs.slides)} slides)")

    profile = "file:///tmp/opencode/lo_slides_profile"
    command = [
        "soffice", "--headless", f"-env:UserInstallation={profile}",
        "--convert-to", "pdf", "--outdir", str(OUT_DIR), str(PPTX),
    ]
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode != 0:
        print(result.stdout)
        print(result.stderr)
        return result.returncode
    print(f"Saved {PDF} ({PDF.stat().st_size / 1024:.0f} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
