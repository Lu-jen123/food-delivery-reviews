"""Label the whole corpus with a trained model.

Usage (from the repo root):

    uv run predict                                # best available model
    uv run predict --model models/baseline.joblib # force the TF-IDF baseline
    uv run predict --model models/distilbert      # force a fine-tuned transformer

"Best available" = the fine-tuned DistilBERT in models/distilbert/ if it exists
(it scores higher), otherwise the TF-IDF baseline in models/baseline.joblib.

Writes data/processed/predictions.csv: every review plus one 0/1 column per
category and a `model` column saying which model produced it.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from food_delivery_reviews.labels import LABELS

CORPUS = Path("data/processed/reviews.csv")
PREDICTIONS = Path("data/processed/predictions.csv")
TRANSFORMER_DIR = Path("models/distilbert")
BASELINE_PATH = Path("models/baseline.joblib")


class Classifier:
    """One interface for both model types: .predict_proba(texts) -> (n, 6) array."""

    def __init__(self, path: Path):
        self.path = Path(path)
        if self.path.is_dir():
            import torch
            from transformers import AutoModelForSequenceClassification, AutoTokenizer

            from food_delivery_reviews.transformer import pick_device

            self.kind = "transformer"
            self.device = pick_device()
            self.tokenizer = AutoTokenizer.from_pretrained(self.path)
            self.model = AutoModelForSequenceClassification.from_pretrained(self.path).to(self.device).eval()
            th = json.loads((self.path / "thresholds.json").read_text())
            self.thresholds = np.array([th[lab] for lab in LABELS])
            self._torch = torch
        else:
            import joblib

            self.kind = "tfidf"
            self.model = joblib.load(self.path)
            self.thresholds = np.full(len(LABELS), 0.5)

    @property
    def name(self) -> str:
        return f"{self.kind}:{self.path.name}"

    def predict_proba(self, texts: list[str], batch_size: int = 64) -> np.ndarray:
        texts = [str(t) for t in texts]
        if self.kind == "tfidf":
            return self.model.predict_proba(texts)
        out = []
        with self._torch.no_grad():
            for i in range(0, len(texts), batch_size):
                enc = self.tokenizer(
                    texts[i : i + batch_size],
                    truncation=True,
                    max_length=128,
                    padding=True,
                    return_tensors="pt",
                ).to(self.device)
                out.append(self._torch.sigmoid(self.model(**enc).logits).cpu().numpy())
        return np.concatenate(out)

    def predict(self, texts: list[str]) -> np.ndarray:
        return (self.predict_proba(texts) >= self.thresholds).astype(int)


def default_model_path() -> Path:
    if TRANSFORMER_DIR.exists():
        return TRANSFORMER_DIR
    if BASELINE_PATH.exists():
        return BASELINE_PATH
    raise FileNotFoundError(
        "No trained model found. Run `uv run baseline` or `uv run train-transformer` first."
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Label the full corpus with a trained model")
    parser.add_argument("--model", type=Path, default=None)
    args = parser.parse_args()

    clf = Classifier(args.model or default_model_path())
    df = pd.read_csv(CORPUS)
    print(f"Labeling {len(df)} reviews with {clf.name} ...")
    preds = clf.predict(df["text"].tolist())
    for j, lab in enumerate(LABELS):
        df[lab] = preds[:, j]
    df["model"] = clf.name
    df.to_csv(PREDICTIONS, index=False)
    print(f"Saved {PREDICTIONS}")
    print(df.groupby("app")[LABELS].mean().round(3).to_string())


if __name__ == "__main__":
    main()
