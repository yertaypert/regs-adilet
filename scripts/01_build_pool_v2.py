#!/usr/bin/env python3
"""Build a clean, balanced 1,700-row candidate pool from AdiletCodex.

The output labels are blank. `candidate_group` and `candidate_cues` are sampling
metadata only and must never be copied into `label`.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from adilet.schema import POOL_COLUMNS  # noqa: E402
from adilet.text import (  # noqa: E402
    digit_ratio,
    has_cyrillic,
    is_enumerated_action,
    is_pure_editorial,
    load_records,
    looks_like_table,
    normalize_whitespace,
    split_long_unit,
    split_sentences,
    stable_id,
    strip_leading_editorial_note,
)

CUE_PATTERNS = {
    "PROHIBITION": re.compile(
        r"\b(?:запрещается|запрещено|запрещен[аоы]?|запрет\w*|"
        r"не\s+допускается|не\s+допускают|не\s+вправе|"
        r"не\s+разрешается|не\s+может\s+быть)\b",
        re.IGNORECASE,
    ),
    "OBLIGATION": re.compile(
        r"\b(?:обязан(?:а|о|ы)?|обязуется|долж(?:ен|на|но|ны)|"
        r"подлеж(?:ит|ат)|необходимо|требуется|возлагается|"
        r"обязательств\w*|обязанност\w*)\b",
        re.IGNORECASE,
    ),
    "PERMISSION": re.compile(
        r"\b(?:вправе|имеет\s+право|имеют\s+право|предоставляется\s+право|"
        r"разрешается|допускается|может|могут)\b",
        re.IGNORECASE,
    ),
}

EXCLUDED_COLUMNS = [
    "doc_id", "title", "article_id", "article_no", "article_title",
    "paragraph_id", "reason", "text", "url",
]


def read_prior_doc_ids(path: Path, splits: set[str]) -> set[str]:
    if not path.is_file():
        return set()
    result: set[str] = set()
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames or not {"doc_id", "split"}.issubset(reader.fieldnames):
            raise ValueError(f"{path} must contain doc_id and split columns")
        for row in reader:
            if (row.get("split") or "").strip().lower() in splits:
                doc_id = (row.get("doc_id") or "").strip()
                if doc_id:
                    result.add(doc_id)
    return result


def read_prior_example_ids(paths: list[Path]) -> set[str]:
    result: set[str] = set()
    for path in paths:
        if not path.is_file():
            continue
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            for row in csv.DictReader(handle):
                value = (row.get("example_id") or "").strip()
                if value:
                    result.add(value)
    return result


def classify_sampling_stratum(text: str, article_title: str) -> tuple[str, list[str]]:
    cues = [name for name, pattern in CUE_PATTERNS.items() if pattern.search(text)]
    if is_enumerated_action(text, article_title):
        cues.append("IMPLICIT_DUTY_HEADING")
    if "PROHIBITION" in cues:
        group = "PROHIBITION_CANDIDATE"
    elif "OBLIGATION" in cues or "IMPLICIT_DUTY_HEADING" in cues:
        group = "OBLIGATION_CANDIDATE"
    elif "PERMISSION" in cues:
        group = "PERMISSION_CANDIDATE"
    else:
        group = "RANDOM_CONTROL"
    return group, cues


def balanced_sample_by_document(
    rows: list[dict[str, Any]], limit: int, rng: random.Random
) -> list[dict[str, Any]]:
    """Round-robin over doc_id so one long act cannot dominate a stratum."""
    if limit <= 0 or len(rows) <= limit:
        return list(rows)
    by_doc: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_doc[row["doc_id"]].append(row)
    doc_ids = list(by_doc)
    rng.shuffle(doc_ids)
    for group in by_doc.values():
        rng.shuffle(group)
    selected: list[dict[str, Any]] = []
    depth = 0
    while len(selected) < limit:
        progressed = False
        for doc_id in doc_ids:
            group = by_doc[doc_id]
            if depth < len(group):
                selected.append(group[depth])
                progressed = True
                if len(selected) >= limit:
                    break
        if not progressed:
            break
        depth += 1
    return selected


def select_pool(
    candidates: dict[str, list[dict[str, Any]]],
    quotas: dict[str, int],
    target: int,
    seed: int,
) -> list[dict[str, Any]]:
    selected: list[dict[str, Any]] = []
    selected_ids: set[str] = set()
    used_ids: set[str] = set()
    for group in ("PROHIBITION_CANDIDATE", "OBLIGATION_CANDIDATE",
                  "PERMISSION_CANDIDATE", "RANDOM_CONTROL"):
        rng = random.Random(seed + sum(map(ord, group)))
        for row in balanced_sample_by_document(candidates[group], quotas[group], rng):
            if row["example_id"] not in selected_ids:
                selected.append(row)
                selected_ids.add(row["example_id"])
                used_ids.add(row["example_id"])
    if len(selected) < target:
        remaining = [
            row for rows in candidates.values() for row in rows
            if row["example_id"] not in used_ids
        ]
        rng = random.Random(seed + 991)
        selected.extend(balanced_sample_by_document(remaining, target - len(selected), rng))
    rng = random.Random(seed)
    rng.shuffle(selected)
    return selected[:target]


def write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build the v2 Adilet annotation pool.")
    parser.add_argument("--input", type=Path, default=Path("data/raw/adiletcodex.jsonl.gz"))
    parser.add_argument("--output", type=Path, default=Path("data/annotations/pool_v2.csv"))
    parser.add_argument("--excluded-output", type=Path, default=None)
    parser.add_argument("--summary-output", type=Path, default=None)
    parser.add_argument("--lang", default="rus")
    parser.add_argument("--target", type=int, default=1700)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--min-sentence-chars", type=int, default=40)
    parser.add_argument("--max-sentence-chars", type=int, default=1000)
    parser.add_argument("--max-paragraph-chars", type=int, default=8000)
    parser.add_argument("--max-digit-ratio", type=float, default=0.25)
    parser.add_argument("--exclude-manifest", type=Path,
                        default=Path("archive/down2/adilet_model_data_package/adilet_model_data/split_manifest.csv"))
    parser.add_argument("--exclude-splits", nargs="+", default=["train", "validation", "test"])
    parser.add_argument("--exclude-annotated-csv", type=Path, action="append", default=None)
    parser.add_argument("--obligation-quota", type=int, default=460)
    parser.add_argument("--prohibition-quota", type=int, default=420)
    parser.add_argument("--permission-quota", type=int, default=420)
    parser.add_argument("--random-quota", type=int, default=400)
    args = parser.parse_args()
    if args.exclude_annotated_csv is None:
        args.exclude_annotated_csv = [Path("archive/down/annotation_annotated.csv")]
    return args


def main() -> int:
    args = parse_args()
    if not args.input.is_file():
        print(f"ERROR: input not found: {args.input}", file=sys.stderr)
        print("Run: uv run python scripts/download_data.py", file=sys.stderr)
        return 2
    quotas = {
        "PROHIBITION_CANDIDATE": args.prohibition_quota,
        "OBLIGATION_CANDIDATE": args.obligation_quota,
        "PERMISSION_CANDIDATE": args.permission_quota,
        "RANDOM_CONTROL": args.random_quota,
    }
    if any(value < 0 for value in quotas.values()):
        print("ERROR: quotas must be non-negative", file=sys.stderr)
        return 2

    excluded_docs = read_prior_doc_ids(args.exclude_manifest, {s.lower() for s in args.exclude_splits})
    excluded_examples = read_prior_example_ids(args.exclude_annotated_csv)
    print(f"Excluded prior documents: {len(excluded_docs)}")
    print(f"Excluded prior annotated example_ids: {len(excluded_examples)}")

    candidates: dict[str, list[dict[str, Any]]] = {key: [] for key in quotas}
    excluded: list[dict[str, Any]] = []
    counts = Counter()
    reasons = Counter()
    seen_text: set[str] = set()
    seen_ids: set[str] = set()

    for _, record in load_records(args.input):
        counts["article_records_total"] += 1
        if str(record.get("lang") or "").strip().lower() != args.lang.lower():
            continue
        counts["article_records_language"] += 1
        doc_id = str(record.get("doc_id") or "").strip()
        if not doc_id:
            reasons["missing_doc_id"] += 1
            continue
        if doc_id in excluded_docs:
            counts["records_excluded_prior_docs"] += 1
            continue
        paragraphs = record.get("paragraphs") or []
        if not isinstance(paragraphs, list):
            reasons["paragraphs_not_list"] += 1
            continue
        article_title = str(record.get("article_title") or "")

        for paragraph_index, paragraph in enumerate(paragraphs, start=1):
            counts["paragraphs_seen"] += 1
            if not isinstance(paragraph, dict):
                reasons["paragraph_not_dict"] += 1
                continue
            original = str(paragraph.get("text") or "").strip()
            if not original:
                reasons["empty_paragraph"] += 1
                continue
            cleaned, note, footnote_only = strip_leading_editorial_note(original)
            if footnote_only:
                reasons["pure_editorial_paragraph"] += 1
                excluded.append({
                    "doc_id": doc_id, "title": record.get("title", ""),
                    "article_id": record.get("article_id", ""),
                    "article_no": record.get("article_no", ""),
                    "article_title": article_title,
                    "paragraph_id": paragraph.get("id", ""),
                    "reason": "pure_editorial_paragraph", "text": original,
                    "url": record.get("url", ""),
                })
                continue
            cleaned = normalize_whitespace(cleaned)
            if len(cleaned) > args.max_paragraph_chars:
                reasons["paragraph_too_long"] += 1
                continue
            if looks_like_table(original):
                reasons["table_or_multiline_paragraph"] += 1
                continue
            if is_pure_editorial(cleaned):
                reasons["pure_editorial_paragraph"] += 1
                continue
            if not has_cyrillic(cleaned):
                reasons["no_cyrillic"] += 1
                continue
            if digit_ratio(cleaned) > args.max_digit_ratio:
                reasons["numeric_paragraph"] += 1
                continue

            sentence_index = 0
            for sentence in split_sentences(cleaned):
                for unit in split_long_unit(sentence, args.max_sentence_chars):
                    sentence_index += 1
                    unit = normalize_whitespace(unit)
                    if len(unit) < args.min_sentence_chars:
                        reasons["sentence_too_short"] += 1
                        continue
                    if len(unit) > args.max_sentence_chars:
                        reasons["sentence_too_long"] += 1
                        continue
                    if is_pure_editorial(unit):
                        reasons["pure_editorial_sentence"] += 1
                        continue
                    if looks_like_table(unit):
                        reasons["table_or_multiline_sentence"] += 1
                        continue
                    if not has_cyrillic(unit):
                        reasons["no_cyrillic"] += 1
                        continue
                    if digit_ratio(unit) > args.max_digit_ratio:
                        reasons["numeric_sentence"] += 1
                        continue
                    text_key = unit.casefold()
                    if text_key in seen_text:
                        reasons["duplicate_text"] += 1
                        continue
                    seen_text.add(text_key)
                    example_id = stable_id(
                        doc_id, record.get("article_id"), paragraph.get("id") or paragraph_index,
                        sentence_index, unit,
                    )
                    if example_id in excluded_examples or example_id in seen_ids:
                        reasons["previously_annotated_or_duplicate_id"] += 1
                        continue
                    seen_ids.add(example_id)
                    group, cues = classify_sampling_stratum(unit, article_title)
                    row = {
                        "example_id": example_id,
                        "doc_id": doc_id,
                        "doc_type": record.get("doc_type", ""),
                        "title": record.get("title", ""),
                        "lang": args.lang.lower(),
                        "chapter": record.get("chapter", ""),
                        "section": record.get("section", ""),
                        "part": record.get("part", ""),
                        "article_id": record.get("article_id", ""),
                        "article_no": record.get("article_no", ""),
                        "article_title": article_title,
                        "paragraph_id": paragraph.get("id", ""),
                        "paragraph_number": paragraph.get("number", ""),
                        "sentence_index": sentence_index,
                        "text": unit,
                        "paragraph_text": cleaned,
                        "preprocessing_note": note,
                        "url": record.get("url", ""),
                        "candidate_group": group,
                        "candidate_cues": ";".join(cues),
                        "label": "",
                        "actor_text": "",
                        "deadline_text": "",
                        "penalty_text": "",
                        "confidence": "",
                        "rationale": "",
                        "annotator_notes": "",
                    }
                    candidates[group].append(row)
                    counts["candidate_sentences_total"] += 1

    selected = select_pool(candidates, quotas, args.target, args.seed)
    if not selected:
        print("ERROR: no candidates produced", file=sys.stderr)
        return 1

    output = args.output
    excluded_output = args.excluded_output or output.with_name(output.stem + "_excluded.csv")
    summary_output = args.summary_output or output.with_name(output.stem + "_summary.json")
    write_csv(output, selected, POOL_COLUMNS)
    write_csv(excluded_output, excluded, EXCLUDED_COLUMNS)

    selected_counts = Counter(row["candidate_group"] for row in selected)
    lengths = sorted(len(row["text"]) for row in selected)
    summary = {
        "input": str(args.input),
        "language": args.lang,
        "target": args.target,
        "actual_rows": len(selected),
        "distinct_doc_ids": len({row["doc_id"] for row in selected}),
        "excluded_prior_documents": len(excluded_docs),
        "excluded_prior_example_ids": len(excluded_examples),
        "candidate_pool_sizes": {key: len(value) for key, value in candidates.items()},
        "selected_sampling_strata": dict(selected_counts),
        "quotas": quotas,
        "counts": dict(counts),
        "rejection_reasons": dict(reasons),
        "text_length": {
            "min": lengths[0],
            "median": lengths[len(lengths) // 2],
            "p95": lengths[int(len(lengths) * 0.95)],
            "max": lengths[-1],
        },
        "labels_assigned": 0,
        "note": "candidate_group/candidate_cues are sampling metadata, NOT labels.",
    }
    summary_output.parent.mkdir(parents=True, exist_ok=True)
    summary_output.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"Language records: {counts['article_records_language']}")
    print(f"Candidate sentences: {counts['candidate_sentences_total']}")
    for group, rows in candidates.items():
        print(f"  {group}: available={len(rows)} quota={quotas[group]} selected={selected_counts[group]}")
    print(f"Selected: {len(selected)} / {args.target} across {summary['distinct_doc_ids']} documents")
    print(f"Text length: min={lengths[0]} median={lengths[len(lengths)//2]} max={lengths[-1]}")
    print(f"Saved: {output}")
    print(f"Excluded log: {excluded_output}")
    print(f"Summary: {summary_output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
