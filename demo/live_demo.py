#!/usr/bin/env python3
"""Interactive live demo for the defense.

Paste one Russian legal sentence at a time. The script loads the three ruBERT
seeds once, then prints tokenization, label, confidence, top-3 and spans.

Commands:
    :examples       list bundled examples
    :example N      run bundled example N (also accepts the example id)
    :paste          paste a multi-line paragraph; finish with a line containing .
    :file PATH      run every non-empty line of a text file
    :help           show this help
    :quit / :q      exit
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from adilet.rules import (  # noqa: E402
    extract_actor,
    extract_all,
    extract_deadline,
    extract_penalty,
)
from adilet.schema import LABELS  # noqa: E402

SEP = "=" * 78
THIN = "-" * 78


class LiveDemo:
    def __init__(self, model_mode: str, model_root: Path, examples: list[dict],
                 max_length: int = 256):
        self.model_mode = model_mode
        self.model_root = model_root
        self.examples = examples
        self.max_length = max_length
        self.tokenizer = None
        self.models: list[Any] = []
        self.seed_names: list[str] = []

    def load(self) -> None:
        if self.model_mode == "rules":
            return
        seed_dirs = sorted(path for path in self.model_root.glob("seed_*")
                           if path.is_dir())
        if not seed_dirs:
            print("WARNING: no ruBERT checkpoints found; using the rule baseline.",
                  file=sys.stderr)
            self.model_mode = "rules"
            return
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(seed_dirs[0])
            self.models = [
                AutoModelForSequenceClassification.from_pretrained(path).eval()
                for path in seed_dirs
            ]
            self.seed_names = [path.name for path in seed_dirs]
        except Exception as exc:  # noqa: BLE001
            print(f"WARNING: could not load ruBERT checkpoints ({exc}); "
                  "using the rule baseline.", file=sys.stderr)
            self.model_mode = "rules"
            self.tokenizer = None
            self.models = []

    def predict(self, text: str, title: str = "") -> dict[str, Any]:
        text = text.strip()
        title = title.strip()
        start = time.perf_counter()

        if self.model_mode == "rubert" and self.tokenizer is not None:
            model_text = (
                f"Заголовок статьи: {title}. Нормативный текст: {text}"
                if title else text
            )
            encoded = self.tokenizer(
                model_text, truncation=True, max_length=self.max_length,
                return_tensors="pt",
            )
            token_count = int(encoded["attention_mask"][0].sum())
            truncated = token_count >= self.max_length
            with torch.no_grad():
                probabilities = [
                    torch.softmax(model(**encoded).logits, dim=-1)[0]
                    for model in self.models
                ]
            mean_probs = torch.stack(probabilities).mean(dim=0)
            top = torch.topk(mean_probs, k=3)
            label = LABELS[int(top.indices[0])]
            confidence = float(top.values[0])
            top3 = [
                (LABELS[int(index)], float(score))
                for score, index in zip(top.values.tolist(), top.indices.tolist())
            ]
            spans = {
                "actor": extract_actor(text, label),
                "deadline": extract_deadline(text),
                "penalty": extract_penalty(text),
            }
            max_length = self.max_length
            mode = f"ruBERT {len(self.models)}-seed ensemble"
        else:
            rule = extract_all(text)
            label = rule["label"]
            confidence = None
            top3 = []
            spans = {
                "actor": rule["actor_text"],
                "deadline": rule["deadline_text"],
                "penalty": rule["penalty_text"],
            }
            token_count = len(text.split())
            truncated = False
            max_length = None
            mode = "rules"

        elapsed_ms = (time.perf_counter() - start) * 1000
        return {
            "label": label,
            "confidence": confidence,
            "top3": top3,
            "spans": spans,
            "token_count": token_count,
            "max_length": max_length,
            "truncated": truncated,
            "latency_ms": elapsed_ms,
            "mode": mode,
        }

    def print_result(self, text: str, title: str, result: dict[str, Any],
                     expected: str | None = None) -> None:
        print()
        print(SEP)
        if title:
            print(f"TITLE  {title}")
        print("INPUT")
        print(text)
        print(THIN)
        print("PREDICTION")
        confidence = (
            f"{result['confidence']:.3f}"
            if result["confidence"] is not None else "n/a"
        )
        print(f"{result['label']:<12} confidence {confidence}")
        if result["top3"]:
            print("top-3: " + " | ".join(
                f"{label} {score:.3f}" for label, score in result["top3"]
            ))
        if result["max_length"] is None:
            print(f"tokens: {result['token_count']} words")
        else:
            print(
                f"tokens: {result['token_count']} / {result['max_length']}"
                f"    truncated={result['truncated']}"
            )
        spans = result["spans"]
        print(
            f"spans: actor={spans['actor']} | deadline={spans['deadline']}"
            f" | penalty={spans['penalty']}"
        )
        if expected:
            correct = result["label"] == expected
            print(f"expected: {expected} | correct={correct}")
        print(f"latency: {result['latency_ms']:.1f} ms")
        if result["confidence"] is not None and result["confidence"] < 0.5:
            print("note: low confidence")
        print(SEP)

    def run_text(self, text: str, title: str = "",
                 expected: str | None = None) -> None:
        result = self.predict(text, title)
        self.print_result(text, title, result, expected)

    def list_examples(self) -> None:
        if not self.examples:
            print("No bundled examples found.")
            return
        print("\nBundled examples:")
        for index, example in enumerate(self.examples, start=1):
            print(
                f"{index:2d}. [{example.get('expected_label', '?'):<11}] "
                f"{example.get('text', '')[:110]}"
            )
        print("Run one with: :example 2")

    def run_example(self, argument: str) -> None:
        example = None
        if argument.isdigit():
            index = int(argument) - 1
            if 0 <= index < len(self.examples):
                example = self.examples[index]
        else:
            example = next(
                (item for item in self.examples if item.get("id") == argument),
                None,
            )
        if example is None:
            print(f"No example {argument!r}. Use :examples to list them.")
            return
        self.run_text(
            example.get("text", ""),
            example.get("article_title", ""),
            expected=example.get("expected_label"),
        )

    def run_file(self, path_text: str) -> None:
        path = Path(path_text.strip().strip('"').strip("'")).expanduser()
        if not path.is_absolute():
            path = ROOT / path
        if not path.is_file():
            print(f"File not found: {path}")
            return
        lines = path.read_text(encoding="utf-8").splitlines()
        count = 0
        for line in lines:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            title = ""
            text = line
            if "||" in line:
                title, text = [part.strip() for part in line.split("||", 1)]
            self.run_text(text, title)
            count += 1
        print(f"\nProcessed {count} line(s) from {path}")

    def paste(self) -> None:
        print("Paste text; finish with a line containing only '.'")
        lines: list[str] = []
        while True:
            try:
                line = input()
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if line.strip() == ".":
                break
            lines.append(line)
        text = " ".join(part.strip() for part in lines if part.strip()).strip()
        if text:
            self.run_text(text)
        else:
            print("No text pasted.")

    def repl(self) -> None:
        print("Adilet live demo")
        if self.model_mode == "rubert":
            print(f"Model: ruBERT {len(self.models)}-seed ensemble "
                  f"({', '.join(self.seed_names)})")
        else:
            print("Model: rules")
        print("Commands: :examples, :example N, :paste, :file PATH, :help, :quit")
        print("Paste one Russian legal sentence and press Enter.\n")
        while True:
            try:
                raw = input("> ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if not raw:
                continue
            if raw in (":q", ":quit", ":exit"):
                break
            if raw == ":help":
                print(__doc__)
            elif raw == ":examples":
                self.list_examples()
            elif raw.startswith(":example "):
                self.run_example(raw.split(None, 1)[1].strip())
            elif raw == ":paste":
                self.paste()
            elif raw.startswith(":file "):
                self.run_file(raw.split(None, 1)[1].strip())
            elif raw.startswith(":"):
                print("Unknown command. Use :help.")
            else:
                self.run_text(raw)


def load_examples(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    examples = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                examples.append(json.loads(line))
    return examples


def main() -> int:
    parser = argparse.ArgumentParser(description="Interactive Adilet live demo")
    parser.add_argument("--model", choices=["rubert", "rules"], default="rubert")
    parser.add_argument("--model-root", type=Path,
                        default=ROOT / "models/rubert-tiny2-legal")
    parser.add_argument("--examples", type=Path,
                        default=ROOT / "demo/live_examples.jsonl")
    parser.add_argument("--file", type=Path,
                        help="Run every line of a text file and exit")
    parser.add_argument("--max-length", type=int, default=256)
    args = parser.parse_args()

    demo = LiveDemo(
        model_mode=args.model,
        model_root=args.model_root,
        examples=load_examples(args.examples),
        max_length=args.max_length,
    )
    demo.load()

    if args.file:
        demo.run_file(str(args.file))
    else:
        demo.repl()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
