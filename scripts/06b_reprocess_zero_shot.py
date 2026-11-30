#!/usr/bin/env python3
"""Recalibrate saved zero-shot scores with a validation-selected decision rule.

The raw NLI model is biased toward OBLIGATION. We divide the class scores by
the training priors (prior correction) and predict OTHER when its corrected
score exceeds a threshold tuned on validation. This is a legitimate calibration
step because it uses validation labels only.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from adilet.evaluate import evaluate_predictions, save_metrics  # noqa: E402
from adilet.schema import LABELS  # noqa: E402


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def scores_matrix(rows: list[dict[str, str]]) -> np.ndarray:
    return np.array([
        [float(row[f"score_{label.lower()}"]) for label in LABELS]
        for row in rows
    ])


def priors_from_train(path: Path) -> np.ndarray:
    rows = read_rows(path)
    total = len(rows)
    counts = {label: sum(1 for row in rows if row["label"] == label) for label in LABELS}
    return np.array([counts[label] / total for label in LABELS])


def apply_rule(scores: np.ndarray, threshold: float, priors: np.ndarray) -> list[str]:
    adjusted = scores / priors
    other_index = LABELS.index("OTHER")
    normative = [index for index, label in enumerate(LABELS) if label != "OTHER"]
    predictions: list[str] = []
    for row in adjusted:
        if row[other_index] >= threshold:
            predictions.append("OTHER")
        else:
            predictions.append(LABELS[max(normative, key=lambda index: row[index])])
    return predictions


def tune_threshold(rows: list[dict[str, str]], scores: np.ndarray,
                   priors: np.ndarray) -> tuple[float, float]:
    from sklearn.metrics import f1_score
    true = [row["gold_label"] for row in rows]
    best = (-1.0, 0.0)
    for step in range(0, 101):
        threshold = step / 100
        predictions = apply_rule(scores, threshold, priors)
        value = float(f1_score(true, predictions, labels=list(LABELS),
                               average="macro", zero_division=0))
        if value > best[0]:
            best = (value, threshold)
    return best[1], best[0]


def write_predictions(path: Path, rows: list[dict[str, str]],
                      predictions: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0].keys())
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row, prediction in zip(rows, predictions):
            output = dict(row)
            output["predicted_label"] = prediction
            output["correct"] = str(prediction == row["gold_label"])
            writer.writerow(output)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=Path, default=Path("experiments/zero_shot"))
    parser.add_argument("--output-dir", type=Path,
                        default=Path("experiments/zero_shot_calibrated"))
    parser.add_argument("--train", type=Path, default=Path("data/annotations/splits/train.csv"))
    parser.add_argument("--split-dir", type=Path, default=Path("data/annotations/splits"))
    args = parser.parse_args()

    priors = priors_from_train(args.train)
    print("Training priors:", dict(zip(LABELS, priors.round(3).tolist())))

    val_rows = read_rows(args.input_dir / "validation" / "predictions.csv")
    val_scores = scores_matrix(val_rows)
    threshold, val_f1 = tune_threshold(val_rows, val_scores, priors)
    print(f"Selected threshold={threshold:.2f} (validation macro-F1={val_f1:.4f})")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for partition, rows, scores in [
        ("validation", val_rows, val_scores),
        ("test", read_rows(args.input_dir / "test" / "predictions.csv"), None),
    ]:
        if scores is None:
            scores = scores_matrix(rows)
        predictions = apply_rule(scores, threshold, priors)
        result = evaluate_predictions(rows, predictions, "zero_shot", partition)
        result["threshold"] = threshold
        result["decision_rule"] = "prior_corrected_other_threshold"
        result["train_priors"] = dict(zip(LABELS, priors.tolist()))
        write_predictions(args.output_dir / partition / "predictions.csv", rows, predictions)
        save_metrics(args.output_dir / partition / "metrics.json", result)
        print(
            f"{partition}: n={result['examples']} acc={result['accuracy']:.4f} "
            f"macroF1={result['macro_f1']:.4f} weightedF1={result['weighted_f1']:.4f}"
        )
    (args.output_dir / "threshold.json").write_text(
        json.dumps({
            "threshold": threshold,
            "decision_rule": "prior_corrected_other_threshold",
            "train_priors": dict(zip(LABELS, priors.tolist())),
        }, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"Saved to {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
