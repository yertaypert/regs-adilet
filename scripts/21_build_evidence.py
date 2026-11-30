#!/usr/bin/env python3
"""Build the tracked evidence pack: histories, plots, matrices and records."""
from __future__ import annotations

import csv
import hashlib
import json
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from adilet.schema import LABELS  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
HIST_SRC = ROOT / "models" / "rubert-tiny2-legal"
HIST_OUT = ROOT / "results" / "training_history"
FIG_DIR = ROOT / "results" / "figures"
RESULTS = ROOT / "results"
SEEDS = (42, 43, 44)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def copy_histories() -> dict[int, pd.DataFrame]:
    HIST_OUT.mkdir(parents=True, exist_ok=True)
    histories: dict[int, pd.DataFrame] = {}
    for seed in SEEDS:
        source = HIST_SRC / f"seed_{seed}" / "training_history.csv"
        if not source.is_file():
            raise FileNotFoundError(source)
        target = HIST_OUT / f"seed_{seed}.csv"
        shutil.copy2(source, target)
        histories[seed] = pd.read_csv(target)
    return histories


def plot_training_curves(histories: dict[int, pd.DataFrame]) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    specs = [
        ("train_loss", "rubert_train_loss.png", "Training loss", "Cross-entropy loss"),
        ("validation_macro_f1", "rubert_val_macro_f1.png",
         "Validation macro-F1", "Macro-F1"),
        ("validation_accuracy", "rubert_val_accuracy.png",
         "Validation accuracy", "Accuracy"),
    ]
    for column, filename, title, ylabel in specs:
        plt.figure(figsize=(7.2, 4.2))
        for seed, frame in histories.items():
            plt.plot(frame["epoch"], frame[column], marker="o", linewidth=1.8,
                     label=f"seed {seed}")
            best = frame.loc[frame[column].idxmax()]
            plt.scatter([best["epoch"]], [best[column]], marker="*", s=150,
                        zorder=5, label=f"seed {seed} best")
        plt.xlabel("Epoch")
        plt.ylabel(ylabel)
        plt.title(title)
        plt.xticks(sorted({int(x) for frame in histories.values()
                           for x in frame["epoch"]}))
        plt.grid(alpha=0.3)
        plt.legend(fontsize=8, ncol=2)
        plt.tight_layout()
        plt.savefig(FIG_DIR / filename, dpi=200)
        plt.close()


def load_metrics() -> dict[str, dict]:
    rows = json.loads((RESULTS / "metrics_test.json").read_text(encoding="utf-8"))
    return {row["model"]: row for row in rows}


def write_confusion_matrix(model: str, data: dict) -> None:
    matrix = np.array(data["confusion_matrix"], dtype=int)
    with (RESULTS / f"confusion_matrix_{model}.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as handle:
        writer = csv.writer(handle)
        writer.writerow(["gold \\ predicted"] + list(LABELS))
        for label, row in zip(LABELS, matrix):
            writer.writerow([label] + row.tolist())

    fig, ax = plt.subplots(figsize=(6.0, 5.0))
    image = ax.imshow(matrix, cmap="Blues")
    ax.set_xticks(range(len(LABELS)))
    ax.set_yticks(range(len(LABELS)))
    ax.set_xticklabels(LABELS, rotation=30, ha="right")
    ax.set_yticklabels(LABELS)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Gold")
    ax.set_title(f"{model} — test confusion matrix (n={data['examples']})")
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            value = matrix[i, j]
            ax.text(j, i, str(value), ha="center", va="center",
                    color="white" if value > matrix.max() / 2 else "black",
                    fontsize=10)
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(FIG_DIR / f"{model}_confusion_matrix.png", dpi=200)
    plt.close(fig)


def plot_per_class(metrics: dict[str, dict]) -> None:
    models = ["rules", "zero_shot", "tfidf", "rubert"]
    x = np.arange(len(LABELS))
    width = 0.2
    fig, ax = plt.subplots(figsize=(8.4, 4.4))
    for index, model in enumerate(models):
        values = [metrics[model]["classification_report"][label]["f1-score"]
                  for label in LABELS]
        ax.bar(x + (index - 1.5) * width, values, width, label=model)
    ax.set_xticks(x)
    ax.set_xticklabels(LABELS)
    ax.set_ylabel("F1")
    ax.set_ylim(0, 1.05)
    ax.set_title("Per-class F1 on the held-out test set")
    ax.legend(ncol=4, fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "per_class_f1.png", dpi=200)
    plt.close(fig)


def plot_model_macro_f1(metrics: dict[str, dict]) -> None:
    models = ["rules", "zero_shot", "tfidf", "rubert"]
    means = [metrics[m]["macro_f1"] for m in models]
    lower = [metrics[m]["macro_f1"] - metrics[m]["bootstrap"]["macro_f1"]["lower"]
             for m in models]
    upper = [metrics[m]["bootstrap"]["macro_f1"]["upper"] - metrics[m]["macro_f1"]
             for m in models]
    fig, ax = plt.subplots(figsize=(7.4, 4.2))
    bars = ax.bar(models, means, yerr=[lower, upper], capsize=5, color="#4c72b0")
    for bar, value in zip(bars, means):
        ax.text(bar.get_x() + bar.get_width() / 2, value + 0.015,
                f"{value:.3f}", ha="center", va="bottom", fontsize=9)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Macro-F1")
    ax.set_title("Test macro-F1 with document-level 95% bootstrap intervals")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "model_macro_f1.png", dpi=200)
    plt.close(fig)


def checkpoint_manifest(histories: dict[int, pd.DataFrame]) -> dict:
    entries = []
    for seed in SEEDS:
        model_dir = HIST_SRC / f"seed_{seed}"
        weights = model_dir / "model.safetensors"
        frame = histories[seed]
        best = frame.loc[frame["validation_macro_f1"].idxmax()]
        model = AutoModelForSequenceClassification.from_pretrained(model_dir)
        params = sum(parameter.numel() for parameter in model.parameters())
        entries.append({
            "seed": seed,
            "path": str(model_dir.relative_to(ROOT)),
            "best_epoch": int(best["epoch"]),
            "best_validation_macro_f1": float(best["validation_macro_f1"]),
            "best_validation_accuracy": float(best["validation_accuracy"]),
            "parameters": int(params),
            "model_size_bytes": weights.stat().st_size,
            "sha256": sha256(weights),
        })
    return {
        "base_model": "cointegrated/rubert-tiny2",
        "ensemble": "mean softmax over seeds 42, 43, 44",
        "checkpoints": entries,
        "note": "Weights are git-ignored. Retrain with scripts/08_train_rubert.py "
                "--seeds 42 43 44 --learning-rate 2e-5.",
    }


def measure_inference() -> dict:
    frame = pd.read_csv(ROOT / "data/annotations/splits/test.csv",
                        dtype=str, keep_default_na=False)

    def build(row):
        title = str(row.get("article_title", "") or "").strip()
        text = str(row.get("text", "") or "").strip()
        return f"Заголовок статьи: {title}. Нормативный текст: {text}" if title else text

    tokenizer = AutoTokenizer.from_pretrained(HIST_SRC / "seed_42")
    model = AutoModelForSequenceClassification.from_pretrained(HIST_SRC / "seed_42").eval()
    texts = [build(row) for _, row in frame.iterrows()]
    encodings = tokenizer(texts, truncation=True, padding=True, max_length=256,
                          return_tensors="pt")
    start = time.perf_counter()
    with torch.no_grad():
        model(**encodings)
    elapsed = time.perf_counter() - start
    rows = len(texts)

    tfidf = joblib.load(ROOT / "experiments/tfidf/tfidf_logreg.joblib")
    tfidf_texts = [f"{row.article_title}. {row.text}" for row in frame.itertuples()]
    start = time.perf_counter()
    tfidf.predict(tfidf_texts)
    tfidf_elapsed = time.perf_counter() - start

    return {
        "hardware": {
            "cpu": "AMD Ryzen 7 5800HS with Radeon Graphics",
            "cpu_threads": 16,
            "ram_gb": 15,
            "gpu": "none (CPU only)",
        },
        "framework": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "transformers": __import__("transformers").__version__,
            "scikit_learn": __import__("sklearn").__version__,
        },
        "training": {
            "three_seed_wall_clock_minutes_approx": 28,
            "per_seed_minutes_approx": 9,
            "peak_rss_gb_observed": 2.1,
        },
        "inference_single_seed": {
            "rows": rows,
            "seconds": round(elapsed, 4),
            "ms_per_row": round(1000 * elapsed / rows, 3),
            "rows_per_second": round(rows / elapsed, 1),
        },
        "inference_three_seed_estimate": {
            "ms_per_row": round(3 * 1000 * elapsed / rows, 3),
            "rows_per_second": round(rows / (3 * elapsed), 1),
        },
        "tfidf": {
            "features": int(len(tfidf.named_steps["features"].get_feature_names_out())),
            "seconds": round(tfidf_elapsed, 4),
            "ms_per_row": round(1000 * tfidf_elapsed / rows, 3),
            "rows_per_second": round(rows / tfidf_elapsed, 1),
        },
    }


def main() -> int:
    histories = copy_histories()
    plot_training_curves(histories)
    metrics = load_metrics()
    for model in ("rubert", "rules"):
        write_confusion_matrix(model, metrics[model])
    plot_per_class(metrics)
    plot_model_macro_f1(metrics)
    (RESULTS / "checkpoints.json").write_text(
        json.dumps(checkpoint_manifest(histories), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (RESULTS / "efficiency.json").write_text(
        json.dumps(measure_inference(), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"Histories: {HIST_OUT}")
    print(f"Figures: {FIG_DIR}")
    print(f"Checkpoints: {RESULTS / 'checkpoints.json'}")
    print(f"Efficiency: {RESULTS / 'efficiency.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
