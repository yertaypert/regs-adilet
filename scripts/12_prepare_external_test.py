#!/usr/bin/env python3
"""Prepare the legacy 250 rows for re-annotation as an external test set."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

CHUNK_COLUMNS = ["example_id", "text", "paragraph_text", "article_title", "title", "doc_id"]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path,
                        default=Path("archive/down/annotation_annotated.csv"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/annotations/external"))
    parser.add_argument("--chunks", type=int, default=2)
    args = parser.parse_args()

    with args.input.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = [
            row for row in csv.DictReader(handle)
            if (row.get("example_id") or "").strip()
            and (row.get("text") or "").strip()
            and (row.get("doc_id") or "").strip()
        ]
    # Deduplicate by example_id, keeping the first occurrence.
    seen: set[str] = set()
    unique = []
    for row in rows:
        if row["example_id"] in seen:
            continue
        seen.add(row["example_id"])
        unique.append(row)
    rows = unique

    args.out_dir.mkdir(parents=True, exist_ok=True)
    chunk_size = (len(rows) + args.chunks - 1) // args.chunks
    manifest: dict[str, list[str]] = {}
    for index in range(0, len(rows), chunk_size):
        chunk = rows[index:index + chunk_size]
        name = f"external_{index // chunk_size + 1:02d}"
        with (args.out_dir / f"{name}.csv").open(
            "w", encoding="utf-8-sig", newline=""
        ) as handle:
            writer = csv.DictWriter(handle, fieldnames=CHUNK_COLUMNS, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(chunk)
        manifest[name] = [row["example_id"] for row in chunk]
    (args.out_dir / "manifest.json").write_text(
        json.dumps({"rows": len(rows), "chunks": manifest}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"Prepared {len(rows)} external rows in {len(manifest)} chunks")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
