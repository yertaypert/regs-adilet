#!/usr/bin/env python3
"""Apply the filled human audit file to the adjudicated annotation table."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from adilet.schema import LABELS  # noqa: E402


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--annotations", type=Path,
                        default=Path("data/annotations/annotations_1700_adjudicated.csv"))
    parser.add_argument("--audit", type=Path, default=Path("data/annotations/audit_150.csv"))
    parser.add_argument("--output", type=Path,
                        default=Path("data/annotations/annotations_1700_final.csv"))
    parser.add_argument("--report", type=Path,
                        default=Path("data/annotations/audit_report.json"))
    args = parser.parse_args()

    rows = read_rows(args.annotations)
    audit = {row["example_id"]: row for row in read_rows(args.audit)}
    by_id = {row["example_id"]: row for row in rows}

    changes = []
    human_counts: Counter[str] = Counter()
    first_agree = 0
    second_agree = 0
    audited = 0
    for example_id, audit_row in audit.items():
        human = (audit_row.get("human_label") or "").strip().upper()
        if human not in LABELS:
            continue
        if example_id not in by_id:
            continue
        row = by_id[example_id]
        audited += 1
        human_counts[human] += 1
        first = (row.get("label") or "").strip().upper()
        second = (row.get("second_label") or "").strip().upper()
        if human == first:
            first_agree += 1
        if human == second:
            second_agree += 1
        if human != first:
            changes.append({
                "example_id": example_id,
                "old": first,
                "new": human,
                "first_rationale": row.get("rationale", ""),
                "human_notes": audit_row.get("human_notes", ""),
                "text": row.get("text", "")[:240],
            })
        row["label"] = human
        row["human_label"] = human
        row["human_notes"] = audit_row.get("human_notes", "")
        row["review_status"] = "human_audited"

    with args.output.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    report = {
        "audited_rows": audited,
        "human_label_counts": dict(human_counts),
        "agreement_with_first": first_agree / audited if audited else None,
        "agreement_with_second": second_agree / audited if audited else None,
        "label_changes": len(changes),
        "changes": changes,
        "final_label_counts": dict(Counter(row["label"] for row in rows)),
        "review_status_counts": dict(Counter(row.get("review_status", "") for row in rows)),
    }
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if key != "changes"},
                     ensure_ascii=False, indent=2))
    print(f"Saved {args.output} and {args.report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
