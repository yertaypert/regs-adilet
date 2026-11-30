#!/usr/bin/env python3
"""Live demo: modality, confidence, top-3 scores, tokenization and spans.

Examples:
    uv run python demo/run_demo.py
    uv run python demo/run_demo.py --text "Запрещается ..."
    uv run python demo/run_demo.py --model rules
    uv run python demo/run_demo.py --jsonl --output demo/expected_output.jsonl
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from adilet.rules import extract_all  # noqa: E402
from adilet.schema import LABELS  # noqa: E402

MAX_LENGTH = 256


def load_examples(path: Path) -> list[dict[str, Any]]:
    examples = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                examples.append(json.loads(line))
    return examples


def build_text(example: dict[str, Any]) -> str:
    title = (example.get("article_title") or "").strip()
    text = (example.get("text") or "").strip()
    return f"Заголовок статьи: {title}. Нормативный текст: {text}" if title else text


def load_rubert(seed_root: Path):
    seed_dirs = sorted(path for path in seed_root.glob("seed_*") if path.is_dir())
    if not seed_dirs:
        return None, None, []
    tokenizer = AutoTokenizer.from_pretrained(seed_dirs[0])
    models = [
        AutoModelForSequenceClassification.from_pretrained(path).eval()
        for path in seed_dirs
    ]
    return tokenizer, models, seed_dirs


def predict_rubert(example: dict[str, Any], tokenizer, models) -> dict[str, Any]:
    text = build_text(example)
    encoded = tokenizer(
        text, truncation=True, max_length=MAX_LENGTH, return_tensors="pt"
    )
    input_ids = encoded["input_ids"][0]
    token_count = int(encoded["attention_mask"][0].sum())
    tokens = tokenizer.convert_ids_to_tokens(input_ids.tolist())
    probabilities = []
    with torch.no_grad():
        for model in models:
            logits = model(**encoded).logits
            probabilities.append(torch.softmax(logits, dim=-1)[0])
    mean_probs = torch.stack(probabilities).mean(dim=0)
    top = torch.topk(mean_probs, k=3)
    top3 = [
        {"label": LABELS[index], "score": round(float(score), 4)}
        for score, index in zip(top.values.tolist(), top.indices.tolist())
    ]
    label = top3[0]["label"]
    return {
        "label": label,
        "confidence": top3[0]["score"],
        "top3": top3,
        "tokens": {
            "count": token_count,
            "max_length": MAX_LENGTH,
            "truncated": bool(encoded["attention_mask"][0].sum() == MAX_LENGTH),
            "first_tokens": tokens[:24],
        },
    }


def run(example: dict[str, Any], model_mode: str, tokenizer, models) -> dict[str, Any]:
    text = (example.get("text") or "").strip()
    if model_mode == "rubert" and tokenizer is not None:
        prediction = predict_rubert(example, tokenizer, models)
        model_name = f"rubert-3seed({len(models)})"
    else:
        rule = extract_all(text)
        prediction = {
            "label": rule["label"],
            "confidence": None,
            "top3": [],
            "tokens": {
                "count": len(text.split()),
                "max_length": None,
                "truncated": False,
                "first_tokens": text.split()[:24],
            },
        }
        model_name = "rules"
    spans = extract_all(text)
    expected = example.get("expected_label")
    return {
        "id": example.get("id", "cli"),
        "source": example.get("source", "cli"),
        "article_title": example.get("article_title", ""),
        "text": text,
        "model": model_name,
        "tokens": prediction["tokens"],
        "prediction": {
            "label": prediction["label"],
            "confidence": prediction["confidence"],
            "top3": prediction["top3"],
        },
        "spans": {
            "actor": spans["actor_text"],
            "deadline": spans["deadline_text"],
            "penalty": spans["penalty_text"],
        },
        "expected_label": expected,
        "correct": (prediction["label"] == expected) if expected else None,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Adilet extraction demo")
    parser.add_argument("--file", type=Path, default=ROOT / "demo/examples.jsonl")
    parser.add_argument("--text", help="One sentence to analyse")
    parser.add_argument("--article-title", default="", help="Optional title for --text")
    parser.add_argument("--model", choices=["rubert", "rules"], default="rubert")
    parser.add_argument("--jsonl", action="store_true", help="Print JSONL")
    parser.add_argument("--output", type=Path, help="Write JSONL to this path")
    args = parser.parse_args()

    if args.text:
        examples = [{
            "id": "cli", "source": "cli", "article_title": args.article_title,
            "text": args.text, "expected_label": None,
        }]
    else:
        if not args.file.is_file():
            parser.error(f"Examples file not found: {args.file}")
        examples = load_examples(args.file)

    tokenizer = models = None
    if args.model == "rubert":
        tokenizer, models, seed_dirs = load_rubert(ROOT / "models/rubert-tiny2-legal")
        if tokenizer is None:
            print("WARNING: no ruBERT checkpoints found; falling back to rules.",
                  file=sys.stderr)
        else:
            print(f"Loaded ruBERT seeds: {[path.name for path in seed_dirs]}",
                  file=sys.stderr)

    outputs = [run(example, args.model, tokenizer, models) for example in examples]
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("w", encoding="utf-8") as handle:
            for output in outputs:
                handle.write(json.dumps(output, ensure_ascii=False) + "\n")
        print(f"Wrote {len(outputs)} predictions to {args.output}")

    for output in outputs:
        if args.jsonl:
            print(json.dumps(output, ensure_ascii=False))
        else:
            print("=" * 78)
            print(f"[{output['id']}] {output['article_title']}")
            print(output["text"])
            print(f"model: {output['model']}")
            print(f"tokens: {output['tokens']['count']} / {output['tokens']['max_length']}"
                  f" truncated={output['tokens']['truncated']}")
            print(f"prediction: {output['prediction']['label']}")
            if output["prediction"]["confidence"] is not None:
                print(f"confidence: {output['prediction']['confidence']:.4f}")
                print("top-3: " + ", ".join(
                    f"{item['label']}={item['score']:.3f}"
                    for item in output["prediction"]["top3"]
                ))
            print(f"actor: {output['spans']['actor']}")
            print(f"deadline: {output['spans']['deadline']}")
            print(f"penalty: {output['spans']['penalty']}")
            if output["expected_label"]:
                print(f"expected: {output['expected_label']} | correct={output['correct']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
