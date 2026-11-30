#!/usr/bin/env python3
"""Combine external-test metrics from all available models."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

PATHS = {
    "rules": Path("experiments/rules/external/metrics.json"),
    "tfidf": Path("experiments/tfidf/external/metrics.json"),
    "zero_shot": Path("experiments/zero_shot_external_calibrated/test/metrics.json"),
    "rubert": Path("experiments/rubert/external/metrics.json"),
}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("results/external_comparison.md"))
    args = parser.parse_args()

    results = {}
    for name, path in PATHS.items():
        if path.is_file():
            results[name] = json.loads(path.read_text(encoding="utf-8"))
        else:
            print(f"Missing: {path}")

    lines = [
        "# External test (re-annotated legacy 250 rows)",
        "",
        "| Model | n | Accuracy | Macro-F1 | Weighted-F1 |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, result in results.items():
        lines.append(
            f"| {name} | {result['examples']} | {result['accuracy']:.3f} | "
            f"{result['macro_f1']:.3f} | {result['weighted_f1']:.3f} |"
        )
    lines.append("")
    lines.append("Label distribution: OBLIGATION 61 / PROHIBITION 9 / PERMISSION 24 / OTHER 156.")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
