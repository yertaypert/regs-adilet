#!/usr/bin/env python3
"""Build a standalone one-slide ruBERT architecture deck and PDF."""
from __future__ import annotations

import subprocess
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "slides"
PPTX = OUT_DIR / "rubert_architecture.pptx"
PDF = OUT_DIR / "rubert_architecture.pdf"

NAVY = RGBColor(15, 23, 42)
BLUE = RGBColor(29, 78, 216)
SLATE = RGBColor(71, 85, 105)
LIGHT = RGBColor(241, 245, 249)
MID = RGBColor(226, 232, 240)
WHITE = RGBColor(255, 255, 255)
GREEN = RGBColor(22, 163, 74)
AMBER = RGBColor(245, 158, 11)


def add_text(slide, left, top, width, height, text, size=14, bold=False,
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


def add_title(slide, title, subtitle):
    add_text(slide, 0.55, 0.28, 12.2, 0.65, title, size=26, bold=True)
    add_text(slide, 0.55, 0.90, 12.2, 0.35, subtitle, size=12, color=SLATE)
    line = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.55), Inches(1.25),
                                  Inches(12.2), Inches(0.035))
    line.fill.solid()
    line.fill.fore_color.rgb = BLUE
    line.line.fill.background()


def add_card(slide, left, top, width, height, heading, body, accent=BLUE,
             heading_size=13, body_size=10):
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
    add_text(slide, left + 0.18, top + 0.10, width - 0.28, 0.28, heading,
             size=heading_size, bold=True)
    add_text(slide, left + 0.18, top + 0.44, width - 0.28, height - 0.52, body,
             size=body_size, color=SLATE)


def add_box(slide, left, top, width, height, text, accent=BLUE, size=10):
    shape = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left),
                                   Inches(top), Inches(width), Inches(height))
    shape.fill.solid()
    shape.fill.fore_color.rgb = LIGHT
    shape.line.color.rgb = accent
    frame = shape.text_frame
    frame.word_wrap = True
    frame.margin_left = Inches(0.05)
    frame.margin_right = Inches(0.05)
    frame.margin_top = Inches(0.03)
    frame.margin_bottom = Inches(0.03)
    frame.vertical_anchor = MSO_ANCHOR.MIDDLE
    paragraph = frame.paragraphs[0]
    paragraph.alignment = PP_ALIGN.CENTER
    run = paragraph.add_run()
    run.text = text
    run.font.size = Pt(size)
    run.font.name = "Arial"
    run.font.color.rgb = NAVY


def add_arrow(slide, left, top):
    arrow = slide.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(left), Inches(top),
                                   Inches(0.24), Inches(0.26))
    arrow.fill.solid()
    arrow.fill.fore_color.rgb = BLUE
    arrow.line.fill.background()


def add_footer(slide):
    add_text(slide, 0.55, 7.15, 8.0, 0.25,
             "Adilet legal extraction · NLP course project · 2026",
             size=9, color=SLATE)
    add_text(slide, 12.2, 7.15, 0.6, 0.25, "1", size=9, color=SLATE,
             align=PP_ALIGN.RIGHT)


def build() -> Presentation:
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    slide.background.fill.solid()
    slide.background.fill.fore_color.rgb = WHITE

    add_title(slide, "ruBERT-tiny2 architecture",
              "3-layer BERT encoder → 4-class legal-modality head")

    # Main flow: five stages.
    y = 1.55
    h = 1.55
    boxes = [
        (0.55, 1.55, "Input\narticle_title + sentence"),
        (2.40, 1.55, "WordPiece\ntokenizer\nmax 256 tokens"),
        (4.25, 1.80, "3× Transformer layers\n312 hidden · 12 heads\nFFN 600"),
        (6.35, 1.55, "[CLS] pooled vector\n→ 4-class head"),
        (8.20, 1.55, "Softmax → label\n+ confidence"),
    ]
    for left, width, text in boxes:
        add_box(slide, left, y, width, h, text)
    for left in (2.12, 3.97, 6.07, 7.92):
        add_arrow(slide, left, y + 0.64)

    # Model details panel.
    add_card(slide, 10.05, 1.55, 2.75, 2.60, "Model details",
             "cointegrated/rubert-tiny2\n"
             "29,195,020 parameters\n"
             "116.8 MB fp32\n"
             "3 layers · 312 hidden\n"
             "12 heads · FFN 600\n"
             "vocab 83,828\n"
             "max input 256 tokens\n"
             "all parameters fine-tuned\n"
             "3 seeds averaged",
             accent=BLUE, heading_size=12, body_size=9)

    # Tokenization example strip.
    strip = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.55),
                                   Inches(3.35), Inches(9.25), Inches(0.80))
    strip.fill.solid()
    strip.fill.fore_color.rgb = LIGHT
    strip.line.color.rgb = MID
    add_text(slide, 0.75, 3.45, 8.85, 0.26,
             "[CLS] Заголовок статьи : Статья 27 . ... [SEP]",
             size=10, color=NAVY, font="Courier New")
    add_text(slide, 0.75, 3.72, 8.85, 0.24,
             "token IDs + attention mask · dynamic padding · truncation at 256 tokens",
             size=8.5, color=SLATE)

    # Bottom row: tokenization, loss, why.
    add_card(slide, 0.55, 4.35, 4.00, 1.45, "Tokenization",
             "[CLS] title [SEP] sentence [SEP]\n"
             "token IDs + attention mask\n"
             "dynamic padding\n"
             "truncation at 256 tokens",
             accent=GREEN, heading_size=12, body_size=9)
    add_card(slide, 4.75, 4.35, 3.90, 1.45, "Training objective",
             "cross-entropy loss\n"
             "inverse-square-root class weights\n"
             "label smoothing 0.05\n"
             "4 classes",
             accent=AMBER, heading_size=12, body_size=9)
    add_card(slide, 8.85, 4.35, 3.95, 1.45, "Why this model",
             "contextual enough for implicit duties\n"
             "29.2M params — CPU-friendly\n"
             "5.7 ms/row (one seed)\n"
             "spans are rule-based",
             accent=BLUE, heading_size=12, body_size=9)
    add_text(slide, 0.55, 6.00, 12.2, 0.35,
             "The transformer predicts modality; actor, deadline and penalty spans are extracted by the rule module.",
             size=10, color=SLATE)
    add_footer(slide)

    slide.notes_slide.notes_text_frame.text = (
        "1 minute — ruBERT architecture. "
        "Input is the article title plus the sentence. WordPiece tokenizer, max 256 tokens, "
        "token IDs, attention mask, dynamic padding and truncation. "
        "Encoder: 3 transformer layers, hidden size 312, 12 attention heads, FFN 600, "
        "vocabulary 83,828, 29,195,020 parameters. "
        "The [CLS] pooled vector goes to a linear 4-class head and softmax. "
        "Loss: cross-entropy with inverse-square-root class weights and label smoothing 0.05. "
        "All parameters are fine-tuned; three seeds are averaged by mean softmax. "
        "Why: contextual model for implicit duties, small enough for CPU-only training; "
        "5.7 ms per row for one seed. Spans come from the rule module. "
        "Likely question: why 256 tokens? Sentence-level inputs are short; longer texts are truncated."
    )
    return prs


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    prs = build()
    prs.save(PPTX)
    print(f"Saved {PPTX} ({len(prs.slides)} slide)")

    profile = "file:///tmp/opencode/lo_arch_profile"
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
