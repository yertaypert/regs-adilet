#!/usr/bin/env python3
"""Fine-tune ruBERT-tiny2 for 4-way Russian legal modality classification.

Training uses only the training partition. The validation partition selects the
checkpoint; the test partition is evaluated once. Multiple seeds are averaged
as a lightweight ensemble.
"""
from __future__ import annotations

import argparse
import copy
import json
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from adilet.schema import LABELS  # noqa: E402

LABEL2ID = {label: index for index, label in enumerate(LABELS)}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_text(row: pd.Series) -> str:
    title = str(row.get("article_title", "") or "").strip()
    text = str(row.get("text", "") or "").strip()
    return f"Заголовок статьи: {title}. Нормативный текст: {text}" if title else text


class LegalDataset(Dataset):
    def __init__(self, frame: pd.DataFrame, tokenizer, max_length: int):
        self.texts = [build_text(row) for _, row in frame.iterrows()]
        self.labels = [LABEL2ID[str(label)] for label in frame["label"]]
        self.encodings = tokenizer(
            self.texts, truncation=True, padding=False, max_length=max_length
        )

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        item = {
            key: torch.tensor(value[index], dtype=torch.long)
            for key, value in self.encodings.items()
        }
        item["labels"] = torch.tensor(self.labels[index], dtype=torch.long)
        return item


def collate_batch(batch, tokenizer):
    labels = torch.stack([item.pop("labels") for item in batch])
    padded = tokenizer.pad(batch, padding=True, return_tensors="pt")
    padded["labels"] = labels
    return padded


def predict_probabilities(model, loader, device) -> tuple[list[int], np.ndarray]:
    model.eval()
    y_true: list[int] = []
    probabilities: list[np.ndarray] = []
    with torch.no_grad():
        for batch in loader:
            labels = batch.pop("labels").cpu().numpy().tolist()
            batch = {key: value.to(device) for key, value in batch.items()}
            logits = model(**batch).logits
            probs = torch.softmax(logits, dim=-1)
            y_true.extend(labels)
            probabilities.append(probs.cpu().numpy())
    return y_true, np.vstack(probabilities)


def macro_f1(y_true: list[int], y_pred: list[int]) -> float:
    return float(f1_score(y_true, y_pred, labels=list(range(len(LABELS))),
                          average="macro", zero_division=0))


def train_one_seed(seed: int, train_df: pd.DataFrame, val_df: pd.DataFrame,
                   test_df: pd.DataFrame, args, device: torch.device):
    set_seed(seed)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model,
        num_labels=len(LABELS),
        id2label={index: label for index, label in enumerate(LABELS)},
        label2id=LABEL2ID,
    ).to(device)

    train_ds = LegalDataset(train_df, tokenizer, args.max_length)
    val_ds = LegalDataset(val_df, tokenizer, args.max_length)
    test_ds = LegalDataset(test_df, tokenizer, args.max_length)
    collate = lambda batch: collate_batch(batch, tokenizer)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=collate)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate)

    counts = train_df["label"].value_counts().reindex(LABELS, fill_value=0).to_numpy(dtype=np.float32)
    weights = 1.0 / np.sqrt(np.maximum(counts, 1.0))
    weights = weights / weights.mean()
    class_weights = torch.tensor(weights, dtype=torch.float32, device=device)
    print(f"[seed {seed}] class weights: {dict(zip(LABELS, weights.round(3).tolist()))}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=0.01)
    total_steps = max(1, len(train_loader) * args.epochs)
    scheduler = get_linear_schedule_with_warmup(
        optimizer, max(1, int(0.1 * total_steps)), total_steps
    )
    criterion = torch.nn.CrossEntropyLoss(weight=class_weights, label_smoothing=args.label_smoothing)

    best = {"macro_f1": -1.0, "epoch": 0, "state": None}
    history: list[dict[str, float]] = []
    epochs_without_improvement = 0

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        for batch in train_loader:
            labels = batch.pop("labels").to(device)
            batch = {key: value.to(device) for key, value in batch.items()}
            optimizer.zero_grad(set_to_none=True)
            logits = model(**batch).logits
            loss = criterion(logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            total_loss += loss.item()

        y_true, probabilities = predict_probabilities(model, val_loader, device)
        y_pred = probabilities.argmax(axis=1).tolist()
        val_macro = macro_f1(y_true, y_pred)
        val_acc = accuracy_score(y_true, y_pred)
        mean_loss = total_loss / max(1, len(train_loader))
        history.append({
            "epoch": epoch, "train_loss": mean_loss,
            "validation_macro_f1": val_macro, "validation_accuracy": val_acc,
        })
        print(f"[seed {seed}] epoch {epoch:02d}/{args.epochs} loss={mean_loss:.4f} "
              f"val_macro_f1={val_macro:.4f} val_acc={val_acc:.4f}")

        if val_macro > best["macro_f1"]:
            best = {
                "macro_f1": val_macro,
                "epoch": epoch,
                "state": copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()}),
            }
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= args.patience:
                print(f"[seed {seed}] early stopping at epoch {epoch}")
                break

    if best["state"] is None:
        raise RuntimeError("Training produced no checkpoint")
    model.load_state_dict(best["state"])
    y_val_true, val_probs = predict_probabilities(model, val_loader, device)
    y_test_true, test_probs = predict_probabilities(model, test_loader, device)

    model_dir = Path(args.model_dir) / f"seed_{seed}"
    model.save_pretrained(model_dir)
    tokenizer.save_pretrained(model_dir)
    pd.DataFrame(history).to_csv(model_dir / "training_history.csv", index=False)
    return {
        "seed": seed,
        "best_epoch": best["epoch"],
        "validation_macro_f1": best["macro_f1"],
        "val_true": y_val_true,
        "val_probs": val_probs,
        "test_true": y_test_true,
        "test_probs": test_probs,
    }


def write_predictions(path: Path, frame: pd.DataFrame, probabilities: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    predictions = probabilities.argmax(axis=1)
    out = frame.copy()
    out["gold_label"] = out["label"]
    out["predicted_label"] = [LABELS[index] for index in predictions]
    out["confidence"] = probabilities.max(axis=1)
    out["correct"] = out["gold_label"].eq(out["predicted_label"])
    for index, label in enumerate(LABELS):
        out[f"prob_{label.lower()}"] = probabilities[:, index]
    out.to_csv(path, index=False, encoding="utf-8-sig")


def evaluate(y_true: list[int], probabilities: np.ndarray, name: str) -> dict:
    y_pred = probabilities.argmax(axis=1).tolist()
    report = classification_report(
        y_true, y_pred, labels=list(range(len(LABELS))), target_names=list(LABELS),
        zero_division=0, output_dict=True,
    )
    return {
        "model": name,
        "examples": len(y_true),
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": macro_f1(y_true, y_pred),
        "weighted_f1": f1_score(y_true, y_pred, average="weighted", zero_division=0),
        "classification_report": report,
        "confusion_matrix": confusion_matrix(
            y_true, y_pred, labels=list(range(len(LABELS)))
        ).tolist(),
        "label_counts": {
            LABELS[index]: int(sum(1 for value in y_true if value == index))
            for index in range(len(LABELS))
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split-dir", type=Path, default=Path("data/annotations/splits"))
    parser.add_argument("--output-dir", type=Path, default=Path("experiments/rubert"))
    parser.add_argument("--model-dir", type=Path, default=Path("models/rubert-tiny2-legal"))
    parser.add_argument("--model", default="cointegrated/rubert-tiny2")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--label-smoothing", type=float, default=0.05)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42])
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    args = parser.parse_args()

    train_df = pd.read_csv(args.split_dir / "train.csv", dtype=str, keep_default_na=False)
    val_df = pd.read_csv(args.split_dir / "validation.csv", dtype=str, keep_default_na=False)
    test_df = pd.read_csv(args.split_dir / "test.csv", dtype=str, keep_default_na=False)
    for name, frame in (("train", train_df), ("validation", val_df), ("test", test_df)):
        unknown = sorted(set(frame["label"]) - set(LABELS))
        if unknown:
            raise ValueError(f"Unknown labels in {name}: {unknown}")
        if frame["label"].eq("").any():
            raise ValueError(f"Blank labels in {name}")

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    print(f"Device: {device} | model: {args.model} | seeds: {args.seeds}")

    runs = []
    for seed in args.seeds:
        runs.append(train_one_seed(seed, train_df, val_df, test_df, args, device))

    val_probs = np.mean([run["val_probs"] for run in runs], axis=0)
    test_probs = np.mean([run["test_probs"] for run in runs], axis=0)
    val_true = runs[0]["val_true"]
    test_true = runs[0]["test_true"]

    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    write_predictions(output / "validation" / "predictions.csv", val_df, val_probs)
    write_predictions(output / "test" / "predictions.csv", test_df, test_probs)
    (output / "validation").mkdir(exist_ok=True)
    (output / "test").mkdir(exist_ok=True)
    val_metrics = evaluate(val_true, val_probs, "rubert")
    test_metrics = evaluate(test_true, test_probs, "rubert")
    (output / "validation" / "metrics.json").write_text(
        json.dumps(val_metrics, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (output / "test" / "metrics.json").write_text(
        json.dumps(test_metrics, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    metadata = {
        "model": args.model,
        "seeds": args.seeds,
        "best_epochs": {run["seed"]: run["best_epoch"] for run in runs},
        "per_seed_validation_macro_f1": {
            run["seed"]: run["validation_macro_f1"] for run in runs
        },
        "hyperparameters": {
            "epochs": args.epochs, "batch_size": args.batch_size,
            "max_length": args.max_length, "learning_rate": args.learning_rate,
            "weight_decay": args.weight_decay, "label_smoothing": args.label_smoothing,
            "patience": args.patience,
        },
        "ensemble": "mean softmax over seeds",
    }
    (output / "metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Validation: acc={val_metrics['accuracy']:.4f} macroF1={val_metrics['macro_f1']:.4f}")
    print(f"Test: acc={test_metrics['accuracy']:.4f} macroF1={test_metrics['macro_f1']:.4f}")
    print(f"Saved to {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
