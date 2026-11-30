#!/usr/bin/env python3
"""Aggregate validation/test metrics for all approaches and run McNemar tests."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from adilet.evaluate import (  # noqa: E402
    bootstrap_ci,
    evaluate_predictions,
    mcnemar_exact,
)
from adilet.schema import LABELS, NORMATIVE_LABELS  # noqa: E402

MODELS = ("rules", "zero_shot", "tfidf", "rubert")
MODEL_DIRS = {
    "rules": "rules",
    "zero_shot": "zero_shot_calibrated",
    "tfidf": "tfidf",
    "rubert": "rubert",
}


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def majority_baseline(train: list[dict[str, str]], rows: list[dict[str, str]]) -> list[str]:
    counts = Counter(row["label"] for row in train)
    majority = counts.most_common(1)[0][0]
    return [majority] * len(rows)


def normative_binary(rows: list[dict[str, str]], predictions: list[str]) -> dict[str, float]:
    from sklearn.metrics import f1_score, precision_score, recall_score
    true = [row["label"] in NORMATIVE_LABELS for row in rows]
    pred = [label in NORMATIVE_LABELS for label in predictions]
    return {
        "precision": float(precision_score(true, pred, zero_division=0)),
        "recall": float(recall_score(true, pred, zero_division=0)),
        "f1": float(f1_score(true, pred, zero_division=0)),
    }


def load_model_predictions(experiments: Path, model: str, partition: str,
                           split_rows: list[dict[str, str]]) -> dict[str, str] | None:
    path = experiments / MODEL_DIRS.get(model, model) / partition / "predictions.csv"
    if not path.is_file():
        return None
    rows = read_csv(path)
    expected = {row["example_id"] for row in split_rows}
    actual = {row["example_id"] for row in rows}
    if expected != actual:
        print(f"WARNING: {model}/{partition} predictions do not match split IDs "
              f"({len(expected - actual)} missing, {len(actual - expected)} extra)")
    return {row["example_id"]: row["predicted_label"] for row in rows}


def build_table(experiments: Path, split_dir: Path, partition: str) -> list[dict[str, Any]]:
    split_rows = read_csv(split_dir / f"{partition}.csv")
    train_rows = read_csv(split_dir / "train.csv")
    results: list[dict[str, Any]] = []

    # Majority baseline.
    majority = majority_baseline(train_rows, split_rows)
    result = evaluate_predictions(split_rows, majority, "majority", partition)
    result["normative_binary"] = normative_binary(split_rows, majority)
    results.append(result)

    for model in MODELS:
        pred_map = load_model_predictions(experiments, model, partition, split_rows)
        if pred_map is None:
            print(f"Skipping missing model: {model}/{partition}")
            continue
        predictions = [pred_map[row["example_id"]] for row in split_rows]
        result = evaluate_predictions(split_rows, predictions, model, partition)
        result["normative_binary"] = normative_binary(split_rows, predictions)
        results.append(result)
    return results


def markdown_table(results: list[dict[str, Any]], partition: str) -> str:
    lines = [
        f"### {partition}",
        "",
        "| Model | n | Accuracy | Macro-F1 (95% CI) | Weighted-F1 | Normative P/R/F1 |",
        "|---|---:|---:|---|---:|---|",
    ]
    for result in results:
        if result["model"] == "majority":
            ci = "—"
        else:
            boot = result["bootstrap"]["macro_f1"]
            ci = f"{result['macro_f1']:.3f} ({boot['lower']:.3f}–{boot['upper']:.3f})"
        nb = result["normative_binary"]
        lines.append(
            f"| {result['model']} | {result['examples']} | {result['accuracy']:.3f} | "
            f"{ci} | {result['weighted_f1']:.3f} | "
            f"{nb['precision']:.2f}/{nb['recall']:.2f}/{nb['f1']:.2f} |"
        )
    return "\n".join(lines) + "\n"


def per_class_table(results: list[dict[str, Any]], partition: str) -> str:
    lines = [
        f"### Per-class F1 — {partition}",
        "",
        "| Model | " + " | ".join(LABELS) + " |",
        "|---|" + "|".join(["---:"] * len(LABELS)) + "|",
    ]
    for result in results:
        report = result["classification_report"]
        cells = []
        for label in LABELS:
            value = report.get(label, {}).get("f1-score", 0.0)
            cells.append(f"{value:.3f}")
        lines.append(f"| {result['model']} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiments", type=Path, default=Path("experiments"))
    parser.add_argument("--split-dir", type=Path, default=Path("data/annotations/splits"))
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    all_results: dict[str, list[dict[str, Any]]] = {}
    for partition in ("validation", "test"):
        all_results[partition] = build_table(args.experiments, args.split_dir, partition)
        (args.output_dir / f"metrics_{partition}.json").write_text(
            json.dumps(all_results[partition], ensure_ascii=False, indent=2), encoding="utf-8"
        )

    # Flat comparison CSV.
    rows = []
    for partition, results in all_results.items():
        for result in results:
            boot = result.get("bootstrap", {}).get("macro_f1", {})
            rows.append({
                "partition": partition,
                "model": result["model"],
                "examples": result["examples"],
                "accuracy": result["accuracy"],
                "macro_f1": result["macro_f1"],
                "macro_f1_lower": boot.get("lower", ""),
                "macro_f1_upper": boot.get("upper", ""),
                "weighted_f1": result["weighted_f1"],
                "normative_precision": result["normative_binary"]["precision"],
                "normative_recall": result["normative_binary"]["recall"],
                "normative_f1": result["normative_binary"]["f1"],
            })
    with (args.output_dir / "comparison.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    # McNemar tests on test, pairwise against rules.
    test_rows = read_csv(args.split_dir / "test.csv")
    pred_maps = {
        model: load_model_predictions(args.experiments, model, "test", test_rows)
        for model in MODELS
    }
    pred_maps = {model: values for model, values in pred_maps.items() if values is not None}
    mcnemar: dict[str, Any] = {}
    truth = [row["label"] for row in test_rows]
    model_names = list(pred_maps)
    for index, model_a in enumerate(model_names):
        for model_b in model_names[index + 1:]:
            pred_a = [pred_maps[model_a][row["example_id"]] for row in test_rows]
            pred_b = [pred_maps[model_b][row["example_id"]] for row in test_rows]
            mcnemar[f"{model_a}_vs_{model_b}"] = mcnemar_exact(truth, pred_a, pred_b)
    (args.output_dir / "mcnemar.json").write_text(
        json.dumps(mcnemar, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    md = ["# Model comparison", ""]
    for partition in ("validation", "test"):
        md.append(markdown_table(all_results[partition], partition))
        md.append(per_class_table(all_results[partition], partition))
    md.append("### McNemar tests (test set)\n")
    md.append("```json")
    md.append(json.dumps(mcnemar, ensure_ascii=False, indent=2))
    md.append("```")
    (args.output_dir / "comparison.md").write_text("\n".join(md), encoding="utf-8")
    print((args.output_dir / "comparison.md").read_text(encoding="utf-8"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
