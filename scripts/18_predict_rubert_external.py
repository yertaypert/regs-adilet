#!/usr/bin/env python3
"""Evaluate the fine-tuned ruBERT seed ensemble on the external 250-row set."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from adilet.evaluate import evaluate_predictions, save_metrics  # noqa: E402
from adilet.schema import LABELS  # noqa: E402


def build_text(row: pd.Series) -> str:
    title = str(row.get("article_title", "") or "").strip()
    text = str(row.get("text", "") or "").strip()
    return f"Заголовок статьи: {title}. Нормативный текст: {text}" if title else text


class EvalDataset(Dataset):
    def __init__(self, frame: pd.DataFrame, tokenizer, max_length: int):
        self.texts = [build_text(row) for _, row in frame.iterrows()]
        self.encodings = tokenizer(
            self.texts, truncation=True, padding=False, max_length=max_length
        )

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        return {
            key: torch.tensor(value[index], dtype=torch.long)
            for key, value in self.encodings.items()
        }


def predict(model_dir: Path, frame: pd.DataFrame, max_length: int,
            batch_size: int, device: torch.device) -> np.ndarray:
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir).to(device).eval()
    dataset = EvalDataset(frame, tokenizer, max_length)

    def collate(batch):
        return tokenizer.pad(batch, padding=True, return_tensors="pt")

    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, collate_fn=collate)
    probabilities = []
    with torch.no_grad():
        for batch in loader:
            batch = {key: value.to(device) for key, value in batch.items()}
            logits = model(**batch).logits
            probabilities.append(torch.softmax(logits, dim=-1).cpu().numpy())
    return np.vstack(probabilities)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path,
                        default=Path("data/annotations/splits/external_test_250.csv"))
    parser.add_argument("--model-root", type=Path,
                        default=Path("models/rubert-tiny2-legal"))
    parser.add_argument("--output-dir", type=Path, default=Path("experiments/rubert/external"))
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()

    frame = pd.read_csv(args.data, dtype=str, keep_default_na=False)
    seed_dirs = sorted(path for path in args.model_root.glob("seed_*") if path.is_dir())
    if not seed_dirs:
        print(f"ERROR: no seed_* models in {args.model_root}", file=sys.stderr)
        return 2
    print(f"Seed models: {[path.name for path in seed_dirs]}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    probabilities = np.mean(
        [predict(path, frame, args.max_length, args.batch_size, device)
         for path in seed_dirs],
        axis=0,
    )
    predictions = [LABELS[index] for index in probabilities.argmax(axis=1)]
    result = evaluate_predictions(frame.to_dict("records"), predictions, "rubert", "external")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output = frame.copy()
    output["gold_label"] = output["label"]
    output["predicted_label"] = predictions
    output["confidence"] = probabilities.max(axis=1)
    output["correct"] = output["gold_label"].eq(output["predicted_label"])
    for index, label in enumerate(LABELS):
        output[f"prob_{label.lower()}"] = probabilities[:, index]
    output.to_csv(args.output_dir / "predictions.csv", index=False, encoding="utf-8-sig")
    save_metrics(args.output_dir / "metrics.json", result)
    (args.output_dir / "metadata.json").write_text(
        json.dumps({"seeds": [path.name for path in seed_dirs],
                    "ensemble": "mean softmax over seeds"},
                   ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"External: n={result['examples']} acc={result['accuracy']:.4f} "
          f"macroF1={result['macro_f1']:.4f} weightedF1={result['weighted_f1']:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
