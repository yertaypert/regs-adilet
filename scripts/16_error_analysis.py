#!/usr/bin/env python3
"""Build a compact error analysis for a model's test predictions."""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", type=Path,
                        default=Path("experiments/rules/test/predictions.csv"))
    parser.add_argument("--output", type=Path, default=Path("results/error_analysis.md"))
    parser.add_argument("--per-pair", type=int, default=3)
    args = parser.parse_args()

    rows = read_rows(args.predictions)
    errors = [row for row in rows if row["gold_label"] != row["predicted_label"]]
    pairs: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    for row in errors:
        pairs[(row["gold_label"], row["predicted_label"])].append(row)
    pair_counts = Counter({pair: len(items) for pair, items in pairs.items()})

    lines = [
        f"# Error analysis — {args.predictions}",
        "",
        f"Rows: {len(rows)}; errors: {len(errors)} "
        f"({len(errors) / max(1, len(rows)):.1%}).",
        "",
        "## Confusion pairs",
        "",
        "| Gold | Predicted | Count |",
        "|---|---|---:|",
    ]
    for (gold, predicted), count in pair_counts.most_common():
        lines.append(f"| {gold} | {predicted} | {count} |")
    lines.append("")
    for (gold, predicted), count in pair_counts.most_common():
        lines.append(f"## {gold} → {predicted} ({count})")
        lines.append("")
        for row in pairs[(gold, predicted)][: args.per_pair]:
            text = " ".join(row["text"].split())
            lines.append(f"- {text[:320]}")
        lines.append("")

    # Shortcut cues that may explain errors.
    cue_words = ["обязан", "долж", "подлеж", "запрещ", "не вправе", "не допуск",
                 "вправе", "имеет право", "может", "не может", "не подлеж"]
    cue_stats = []
    for cue in cue_words:
        subset = [row for row in rows if cue in row["text"].lower()]
        if not subset:
            continue
        correct = sum(1 for row in subset if row["gold_label"] == row["predicted_label"])
        cue_stats.append((cue, len(subset), correct / len(subset)))
    lines.append("## Accuracy by cue")
    lines.append("")
    lines.append("| Cue | Rows | Accuracy |")
    lines.append("|---|---:|---:|")
    for cue, count, accuracy in cue_stats:
        lines.append(f"| `{cue}` | {count} | {accuracy:.3f} |")
    lines.append("")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(lines), encoding="utf-8")
    print(f"Errors: {len(errors)} / {len(rows)}")
    print("Top pairs:", pair_counts.most_common(6))
    print(f"Saved {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
