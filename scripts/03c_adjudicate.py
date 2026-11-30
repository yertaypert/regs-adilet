#!/usr/bin/env python3
"""Merge double annotations, compute Cohen's kappa and build the human audit file."""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from adilet.schema import ANNOTATION_COLUMNS, LABELS  # noqa: E402


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def read_jsonl(path: Path) -> dict[str, dict]:
    result: dict[str, dict] = {}
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            result[str(row["example_id"])] = row
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--annotations", type=Path,
                        default=Path("data/annotations/annotations_1700.csv"))
    parser.add_argument("--double-dir", type=Path, default=Path("data/annotations/double"))
    parser.add_argument("--audit-output", type=Path,
                        default=Path("data/annotations/audit_150.csv"))
    parser.add_argument("--output", type=Path,
                        default=Path("data/annotations/annotations_1700_adjudicated.csv"))
    parser.add_argument("--agreement-output", type=Path,
                        default=Path("data/annotations/double_agreement.json"))
    parser.add_argument("--audit-size", type=int, default=150)
    parser.add_argument("--seed", type=int, default=2028)
    args = parser.parse_args()

    rows = read_rows(args.annotations)
    double: dict[str, dict] = {}
    for path in sorted(args.double_dir.glob("*_labels.jsonl")):
        double.update(read_jsonl(path))
    print(f"Double annotations found: {len(double)}")

    pairs: list[tuple[str, str]] = []
    span_stats = {"actor": [0, 0], "deadline": [0, 0], "penalty": [0, 0]}
    for row in rows:
        second = double.get(row["example_id"])
        row["second_label"] = ""
        row["second_confidence"] = ""
        row["second_rationale"] = ""
        row["human_label"] = ""
        row["human_notes"] = ""
        if not second:
            row["review_status"] = "llm"
            continue
        second_label = str(second.get("label", "")).strip().upper()
        row["second_label"] = second_label if second_label in LABELS else ""
        row["second_confidence"] = str(second.get("confidence", "")).strip().lower()
        row["second_rationale"] = str(second.get("rationale", "")).strip()
        if row["label"] in LABELS and second_label in LABELS:
            pairs.append((row["label"], second_label))
            if row["label"] == second_label:
                row["review_status"] = "double_llm"
                for key in span_stats:
                    gold = (row.get(f"{key}_text") or "").strip()
                    pred = str(second.get(f"{key}_text", "")).strip()
                    if gold:
                        span_stats[key][0] += 1
                        if gold == pred:
                            span_stats[key][1] += 1
            else:
                row["review_status"] = "disagreement"
        else:
            row["review_status"] = "llm"

    kappa = None
    if pairs:
        from sklearn.metrics import cohen_kappa_score, confusion_matrix
        first = [pair[0] for pair in pairs]
        second = [pair[1] for pair in pairs]
        kappa = float(cohen_kappa_score(first, second))
        matrix = confusion_matrix(first, second, labels=list(LABELS)).tolist()
    else:
        matrix = []

    agreement = {
        "double_rows": len(pairs),
        "cohen_kappa": kappa,
        "agreement_rate": (
            sum(1 for a, b in pairs if a == b) / len(pairs) if pairs else None
        ),
        "labels": list(LABELS),
        "confusion_matrix_first_vs_second": matrix,
        "first_label_counts": dict(Counter(a for a, _ in pairs)),
        "second_label_counts": dict(Counter(b for _, b in pairs)),
        "span_exact_match_rate_on_agreed_labels": {
            key: (value[1] / value[0] if value[0] else None)
            for key, value in span_stats.items()
        },
    }
    args.agreement_output.write_text(
        json.dumps(agreement, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # Audit sample: all disagreements first, then a random/uncertain fill.
    disagreements = [row for row in rows if row["review_status"] == "disagreement"]
    agree_rows = [row for row in rows if row["review_status"] == "double_llm"]
    rng = random.Random(args.seed)
    agree_rows.sort(key=lambda row: {"low": 0, "medium": 1, "high": 2}.get(
        row.get("confidence", "high"), 3
    ))
    audit = list(disagreements)
    if len(audit) < args.audit_size:
        audit.extend(agree_rows[: args.audit_size - len(audit)])
    if len(audit) < args.audit_size:
        llm_rows = [row for row in rows if row["review_status"] == "llm"]
        rng.shuffle(llm_rows)
        audit.extend(llm_rows[: args.audit_size - len(audit)])
    rng.shuffle(audit)

    audit_fields = [
        "example_id", "text", "paragraph_text", "article_title",
        "first_label", "first_confidence", "first_rationale",
        "second_label", "second_confidence", "second_rationale",
        "agree", "priority", "suggested_label", "human_label", "human_notes",
    ]
    with args.audit_output.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=audit_fields, extrasaction="ignore")
        writer.writeheader()
        for row in audit:
            writer.writerow({
                "example_id": row["example_id"],
                "text": row["text"],
                "paragraph_text": row["paragraph_text"],
                "article_title": row["article_title"],
                "first_label": row["label"],
                "first_confidence": row["confidence"],
                "first_rationale": row["rationale"],
                "second_label": row["second_label"],
                "second_confidence": row["second_confidence"],
                "second_rationale": row["second_rationale"],
                "agree": str(row["label"] == row["second_label"]),
                "priority": "1_disagreement" if row["label"] != row["second_label"] else "2_agreement",
                "suggested_label": row["label"] if row["label"] == row["second_label"] else "",
                "human_label": "",
                "human_notes": "",
            })

    with args.output.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=ANNOTATION_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

    print(json.dumps(agreement, ensure_ascii=False, indent=2))
    print(f"Audit rows: {len(audit)} -> {args.audit_output}")
    print(f"Adjudicated table: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
