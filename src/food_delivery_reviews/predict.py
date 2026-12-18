"""Label the whole corpus with a trained model.

Usage (from the repo root):

    uv run predict                                # best available model
    uv run predict --model models/baseline.joblib # force the TF-IDF baseline
    uv run predict --model models/distilbert      # force a fine-tuned transformer

"Best available" = the fine-tuned DistilBERT v2 in models/distilbert_v2/ if it
exists (best gold score), then models/distilbert/, otherwise the TF-IDF baseline
in models/baseline.joblib. Model weights are not in git (too large), so on a fresh
checkout the baseline is trained on the fly (a few seconds).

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
# preferred order: best model first
TRANSFORMER_DIRS = [Path("models/distilbert_v2"), Path("models/distilbert")]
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


def default_model_path(train_if_missing: bool = False) -> Path:
    for path in TRANSFORMER_DIRS:
        if (path / "thresholds.json").exists():
            return path
    if not BASELINE_PATH.exists() and train_if_missing:
        train_baseline()
    if BASELINE_PATH.exists():
        return BASELINE_PATH
    raise FileNotFoundError(
        "No trained model found. Run `uv run baseline` or `uv run train-transformer` first."
    )


def train_baseline() -> None:
    """Fit the TF-IDF baseline on the committed LLM labels and save it (used on a fresh checkout)."""
    import joblib

    from food_delivery_reviews.baseline import build_model
    from food_delivery_reviews.evaluate import LLM_LABELS, train_val_split

    train, _ = train_val_split(pd.read_csv(LLM_LABELS))
    BASELINE_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(build_model().fit(train["text"], train[LABELS].values), BASELINE_PATH)


def label_corpus(clf: Classifier, path: Path = PREDICTIONS) -> pd.DataFrame:
    df = pd.read_csv(CORPUS)
    preds = clf.predict(df["text"].tolist())
    for j, lab in enumerate(LABELS):
        df[lab] = preds[:, j]
    df["model"] = clf.name
    df.to_csv(path, index=False)
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="Label the full corpus with a trained model")
    parser.add_argument("--model", type=Path, default=None)
    args = parser.parse_args()

    clf = Classifier(args.model or default_model_path(train_if_missing=True))
    print(f"Labeling the corpus with {clf.name} ...")
    df = label_corpus(clf)
    print(f"Saved {len(df)} rows to {PREDICTIONS}")
    print(df.groupby("app")[LABELS].mean().round(3).to_string())


if __name__ == "__main__":
    main()
