#!/usr/bin/env python3
"""Draw the end-to-end pipeline and ruBERT input-flow diagram."""
from __future__ import annotations

import textwrap
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

OUT = Path("results/figures/architecture.png")


def box(ax, x, y, w, h, text, color):
    patch = FancyBboxPatch(
        (x - w / 2, y - h / 2), w, h,
        boxstyle="round,pad=0.02,rounding_size=0.02",
        linewidth=1.1, edgecolor="#334155", facecolor=color,
    )
    ax.add_patch(patch)
    ax.text(x, y, textwrap.fill(text, 16), ha="center", va="center",
            fontsize=8.5, color="#0f172a", wrap=True)


def arrow(ax, x1, y1, x2, y2):
    ax.add_patch(FancyArrowPatch(
        (x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=12,
        linewidth=1.2, color="#475569",
    ))


def main() -> int:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(14.6, 6.2))
    ax.set_xlim(0, 14.6)
    ax.set_ylim(0, 6.2)
    ax.axis("off")

    top_y = 4.6
    boxes = [
        (1.0, "AdiletCodex\nJSONL"),
        (2.8, "Clean, filter,\nexact dedupe"),
        (4.6, "Sentence pool\n1,700 / 194 acts"),
        (6.4, "LLM annotation\n+ human audit"),
        (8.2, "Document-level\n70/15/15 split"),
        (10.0, "Four models\n(rules, NLI, TF-IDF, ruBERT)"),
        (11.8, "Evaluation\nmacro-F1, CI, McNemar"),
        (13.4, "Demo / JSON\noutput"),
    ]
    colors = ["#e2e8f0", "#dbeafe", "#dcfce7", "#fef3c7", "#fce7f3",
              "#ede9fe", "#cffafe", "#f1f5f9"]
    for index, (x, text) in enumerate(boxes):
        box(ax, x, top_y, 1.55, 1.05, text, colors[index])
        if index:
            arrow(ax, boxes[index - 1][0] + 0.78, top_y, x - 0.78, top_y)

    ax.text(0.45, 5.9, "End-to-end pipeline", fontsize=13, fontweight="bold",
            color="#0f172a")

    bottom_y = 2.1
    model_boxes = [
        (1.7, "Input\narticle title + sentence"),
        (4.3, "WordPiece tokenizer\nmax 256, padding, attention mask"),
        (7.1, "ruBERT-tiny2 encoder\n29,195,020 parameters"),
        (9.8, "4-class head\nsoftmax"),
        (12.2, "Label + confidence\n+ rule-based spans"),
    ]
    for index, (x, text) in enumerate(model_boxes):
        box(ax, x, bottom_y, 2.3, 1.2, text, "#e0f2fe")
        if index:
            arrow(ax, model_boxes[index - 1][0] + 1.16, bottom_y, x - 1.16, bottom_y)

    ax.text(0.45, 3.35, "ruBERT path", fontsize=12, fontweight="bold",
            color="#0f172a")
    ax.text(0.45, 0.55,
            "Actor, deadline and penalty spans are extracted by the rule module; "
            "the transformer predicts modality only.",
            fontsize=8.5, color="#475569")

    fig.tight_layout()
    fig.savefig(OUT, dpi=200, bbox_inches="tight")
    print(f"Saved {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
