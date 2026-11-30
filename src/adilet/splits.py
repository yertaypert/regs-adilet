"""Document-level stratified train/validation/test splitting."""
from __future__ import annotations

import csv
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

from .schema import LABELS, SPLIT_COLUMNS

SPLITS = ("train", "validation", "test")


def _counts(rows: Iterable[dict[str, Any]]) -> Counter[str]:
    return Counter(str(row["label"]).strip().upper() for row in rows)


def assign_documents(
    rows: list[dict[str, Any]],
    ratios: dict[str, float],
    seed: int = 42,
) -> dict[str, str]:
    """Assign whole documents to splits while approximating label targets.

    The objective is a normalized squared deviation from the target label and
    row counts. Whole documents are placed greedily, largest first.
    """
    if abs(sum(ratios.values()) - 1.0) > 1e-6:
        raise ValueError("Split ratios must sum to 1.0")
    unknown = sorted({str(row["label"]).strip().upper() for row in rows} - set(LABELS))
    if unknown:
        raise ValueError(f"Unknown labels: {unknown}")

    by_doc: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_doc[str(row["doc_id"])].append(row)

    total_rows = len(rows)
    total_labels = _counts(rows)
    target_rows = {split: ratios[split] * total_rows for split in SPLITS}
    target_labels = {
        split: {label: ratios[split] * total_labels[label] for label in LABELS}
        for split in SPLITS
    }

    rng = random.Random(seed)
    docs = list(by_doc)
    rng.shuffle(docs)
    docs.sort(key=lambda doc: len(by_doc[doc]), reverse=True)

    current_rows = {split: 0 for split in SPLITS}
    current_labels = {split: Counter() for split in SPLITS}
    assignment: dict[str, str] = {}

    def score(split: str, doc_rows: list[dict[str, Any]]) -> float:
        doc_counts = _counts(doc_rows)
        value = 0.0
        for label in LABELS:
            target = target_labels[split][label]
            if target <= 0:
                continue
            before = current_labels[split][label] - target
            after = before + doc_counts[label]
            value += (after * after - before * before) / max(1.0, target)
        target = target_rows[split]
        before = current_rows[split] - target
        after = before + len(doc_rows)
        value += 0.35 * (after * after - before * before) / max(1.0, target)
        return value

    for doc_id in docs:
        doc_rows = by_doc[doc_id]
        # Do not let a split with no documents remain empty when it has a target.
        best_split = min(SPLITS, key=lambda split: score(split, doc_rows))
        assignment[doc_id] = best_split
        current_rows[best_split] += len(doc_rows)
        current_labels[best_split].update(_counts(doc_rows))

    # Guarantee at least three documents in validation and test.
    for split in ("validation", "test"):
        while sum(1 for value in assignment.values() if value == split) < 3:
            donor = max(
                (doc for doc, value in assignment.items() if value == "train"),
                key=lambda doc: len(by_doc[doc]),
            )
            assignment[donor] = split
    return assignment


def split_rows(
    rows: list[dict[str, Any]],
    ratios: dict[str, float],
    seed: int = 42,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, str]]:
    assignment = assign_documents(rows, ratios, seed)
    out: dict[str, list[dict[str, Any]]] = {split: [] for split in SPLITS}
    for row in rows:
        out[assignment[str(row["doc_id"])]].append(row)
    return out, assignment


def split_summary(parts: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    for split, rows in parts.items():
        counts = _counts(rows)
        summary[split] = {
            "rows": len(rows),
            "documents": len({row["doc_id"] for row in rows}),
            "labels": {label: counts[label] for label in LABELS},
            "label_share": {
                label: round(counts[label] / max(1, len(rows)), 4) for label in LABELS
            },
        }
    return summary


def write_splits(
    parts: dict[str, list[dict[str, Any]]],
    out_dir: Path,
    assignment: dict[str, str],
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for split, rows in parts.items():
        with (out_dir / f"{split}.csv").open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=SPLIT_COLUMNS, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)
    with (out_dir / "split_manifest.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["doc_id", "split"])
        for doc_id, split in sorted(assignment.items()):
            writer.writerow([doc_id, split])
    (out_dir / "split_summary.json").write_text(
        json.dumps(split_summary(parts), ensure_ascii=False, indent=2), encoding="utf-8"
    )
