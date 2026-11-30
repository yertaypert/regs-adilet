#!/usr/bin/env python3
"""Command-line demo: extract modality, actor, deadline and penalty from text.

Examples:
    PYTHONPATH=src python -m adilet.extract --text "Запрещается ..."
    PYTHONPATH=src python -m adilet.extract --file sentences.txt --jsonl
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .rules import extract_all


def predict_rules(text: str) -> dict[str, str]:
    result = extract_all(text)
    return {
        "modality": result["label"],
        "trigger": result["trigger"],
        "actor": result["actor_text"],
        "deadline": result["deadline_text"],
        "penalty": result["penalty_text"],
        "evidence": text,
    }


def predict_tfidf(text: str, model_path: Path) -> dict[str, str]:
    import joblib
    model = joblib.load(model_path)
    label = str(model.predict([text])[0])
    spans = extract_all(text)
    return {
        "modality": label,
        "trigger": spans["trigger"],
        "actor": spans["actor_text"],
        "deadline": spans["deadline_text"],
        "penalty": spans["penalty_text"],
        "evidence": text,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Adilet extraction demo")
    parser.add_argument("--text", help="One sentence to analyse")
    parser.add_argument("--file", type=Path, help="UTF-8 file with one sentence per line")
    parser.add_argument("--model", choices=["rules", "tfidf"], default="rules")
    parser.add_argument("--model-path", type=Path,
                        default=Path("experiments/tfidf/tfidf_logreg.joblib"))
    parser.add_argument("--jsonl", action="store_true", help="Print one JSON object per line")
    args = parser.parse_args()

    if args.text:
        texts = [args.text]
    elif args.file:
        texts = [line.strip() for line in args.file.read_text(encoding="utf-8").splitlines()
                 if line.strip()]
    else:
        parser.error("Provide --text or --file")

    for text in texts:
        if args.model == "tfidf":
            result = predict_tfidf(text, args.model_path)
        else:
            result = predict_rules(text)
        if args.jsonl:
            print(json.dumps(result, ensure_ascii=False))
        else:
            print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
