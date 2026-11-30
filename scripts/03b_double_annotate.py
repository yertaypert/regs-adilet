#!/usr/bin/env python3
"""Select a stratified 200-row sample for independent double annotation."""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from adilet.schema import LABELS  # noqa: E402

CHUNK_COLUMNS = ["example_id", "text", "paragraph_text", "article_title", "title", "doc_id"]


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def balanced_by_document(rows: list[dict[str, str]], limit: int,
                         rng: random.Random) -> list[dict[str, str]]:
    by_doc: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        by_doc[row["doc_id"]].append(row)
    docs = list(by_doc)
    rng.shuffle(docs)
    for group in by_doc.values():
        rng.shuffle(group)
    selected: list[dict[str, str]] = []
    depth = 0
    while len(selected) < limit:
        progressed = False
        for doc in docs:
            group = by_doc[doc]
            if depth < len(group):
                selected.append(group[depth])
                progressed = True
                if len(selected) >= limit:
                    break
        if not progressed:
            break
        depth += 1
    return selected


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--annotations", type=Path,
                        default=Path("data/annotations/annotations_1700.csv"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/annotations/double"))
    parser.add_argument("--target", type=int, default=200)
    parser.add_argument("--per-class", type=int, default=50)
    parser.add_argument("--chunks", type=int, default=4)
    parser.add_argument("--seed", type=int, default=2027)
    args = parser.parse_args()

    rows = read_rows(args.annotations)
    rows = [row for row in rows if row.get("label") in LABELS]
    rng = random.Random(args.seed)
    by_label: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        by_label[row["label"]].append(row)

    selected: list[dict[str, str]] = []
    for label in LABELS:
        take = min(args.per_class, len(by_label[label]))
        selected.extend(balanced_by_document(by_label[label], take, rng))
    if len(selected) < args.target:
        selected_ids = {row["example_id"] for row in selected}
        remaining = [row for row in rows if row["example_id"] not in selected_ids]
        selected.extend(balanced_by_document(remaining, args.target - len(selected), rng))
    selected = selected[:args.target]
    rng.shuffle(selected)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    chunk_size = max(1, (len(selected) + args.chunks - 1) // args.chunks)
    manifest = {"rows": len(selected), "chunks": {}}
    for index in range(0, len(selected), chunk_size):
        chunk = selected[index:index + chunk_size]
        name = f"double_{index // chunk_size + 1:02d}"
        with (args.out_dir / f"{name}.csv").open(
            "w", encoding="utf-8-sig", newline=""
        ) as handle:
            writer = csv.DictWriter(handle, fieldnames=CHUNK_COLUMNS, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(chunk)
        manifest["chunks"][name] = [row["example_id"] for row in chunk]

    (args.out_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Selected {len(selected)} rows for double annotation")
    print(f"Label distribution: {dict(Counter(row['label'] for row in selected))}")
    print(f"Chunks: {list(manifest['chunks'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
