"""Evaluation utilities: metrics, cluster bootstrap and McNemar tests."""
from __future__ import annotations

import json
import math
import random
from collections import defaultdict
from pathlib import Path
from typing import Any, Sequence

from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

from .schema import LABELS


def metrics(y_true: Sequence[str], y_pred: Sequence[str]) -> dict[str, Any]:
    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must have the same length")
    present = sorted(set(y_true))
    report = classification_report(
        y_true, y_pred, labels=list(LABELS), zero_division=0, output_dict=True
    )
    return {
        "examples": len(y_true),
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, labels=list(LABELS), average="macro", zero_division=0),
        "macro_f1_present_classes": f1_score(
            y_true, y_pred, labels=present, average="macro", zero_division=0
        ),
        "weighted_f1": f1_score(y_true, y_pred, average="weighted", zero_division=0),
        "labels_present": present,
        "labels_absent": [label for label in LABELS if label not in present],
        "label_counts": {label: sum(1 for value in y_true if value == label) for label in LABELS},
        "classification_report": report,
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=list(LABELS)).tolist(),
    }


def _resample_groups(groups: Sequence[str], rng: random.Random) -> list[int]:
    unique = sorted(set(groups))
    sampled = [rng.choice(unique) for _ in unique]
    by_group: dict[str, list[int]] = defaultdict(list)
    for index, group in enumerate(groups):
        by_group[group].append(index)
    indices: list[int] = []
    for group in sampled:
        indices.extend(by_group[group])
    return indices


def bootstrap_ci(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    groups: Sequence[str],
    metric: str = "macro_f1",
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, float]:
    """Cluster bootstrap by document, resampling whole documents."""
    if not (len(y_true) == len(y_pred) == len(groups)):
        raise ValueError("Inputs must have the same length")
    rng = random.Random(seed)
    scores: list[float] = []
    for _ in range(n_boot):
        indices = _resample_groups(groups, rng)
        true = [y_true[i] for i in indices]
        pred = [y_pred[i] for i in indices]
        if metric == "accuracy":
            value = accuracy_score(true, pred)
        elif metric == "weighted_f1":
            value = f1_score(true, pred, average="weighted", zero_division=0)
        else:
            value = f1_score(true, pred, labels=list(LABELS), average="macro", zero_division=0)
        scores.append(float(value))
    scores.sort()
    return {
        "mean": sum(scores) / len(scores),
        "lower": scores[int(0.025 * len(scores))],
        "upper": scores[int(0.975 * len(scores)) - 1],
        "n_boot": n_boot,
    }


def mcnemar_exact(
    y_true: Sequence[str],
    pred_a: Sequence[str],
    pred_b: Sequence[str],
) -> dict[str, Any]:
    """Exact McNemar test comparing two classifiers on the same rows."""
    if not (len(y_true) == len(pred_a) == len(pred_b)):
        raise ValueError("Inputs must have the same length")
    correct_a = [a == t for a, t in zip(pred_a, y_true)]
    correct_b = [b == t for b, t in zip(pred_b, y_true)]
    b = sum(1 for a, c in zip(correct_a, correct_b) if a and not c)
    c = sum(1 for a, d in zip(correct_a, correct_b) if not a and d)
    n = b + c
    if n == 0:
        p_value = 1.0
    else:
        tail = sum(math.comb(n, k) for k in range(0, min(b, c) + 1)) / (2 ** n)
        p_value = min(1.0, 2 * tail)
    return {"a_correct_b_wrong": b, "a_wrong_b_correct": c, "p_value": p_value}


def evaluate_predictions(
    rows: list[dict[str, Any]],
    predictions: Sequence[str],
    model_name: str,
    partition: str,
    groups: Sequence[str] | None = None,
) -> dict[str, Any]:
    y_true = [
        str(row.get("label") or row.get("gold_label") or "").strip().upper()
        for row in rows
    ]
    groups = list(groups) if groups is not None else [str(row["doc_id"]) for row in rows]
    result = metrics(y_true, predictions)
    result.update({
        "model": model_name,
        "partition": partition,
        "bootstrap": {
            "macro_f1": bootstrap_ci(y_true, predictions, groups, "macro_f1"),
            "accuracy": bootstrap_ci(y_true, predictions, groups, "accuracy"),
            "weighted_f1": bootstrap_ci(y_true, predictions, groups, "weighted_f1"),
        },
    })
    return result


def save_metrics(path: Path, result: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
