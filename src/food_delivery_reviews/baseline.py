"""Baseline: TF-IDF features + one logistic regression per category.

Usage (from the repo root, after `uv run label-llm`):

    uv run baseline                      # train on all LLM-labeled training reviews
    uv run baseline --train-size 500     # learning-curve experiment: use only 500

What it does:
- turns each review into a TF-IDF vector of words and word pairs (bag of n-grams:
  word order beyond two words is lost, which is the weakness DistilBERT should fix);
- trains 6 independent logistic regressions (one yes/no classifier per category,
  "one-vs-rest"), so a review can get several labels;
- scores on the validation split (LLM labels) and, if it exists, the hand-labeled
  gold set; writes results/baseline.json and models/baseline.joblib.
"""

import argparse
from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import Pipeline

from food_delivery_reviews.evaluate import (
    LLM_LABELS,
    SEED,
    format_scores,
    load_gold,
    save_results,
    score,
    train_val_split,
)
from food_delivery_reviews.labels import LABELS

MODEL_PATH = Path("models/baseline.joblib")


def build_model(C: float = 4.0) -> Pipeline:
    return Pipeline(
        [
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, lowercase=True)),
            # class_weight="balanced": rare categories get more weight, which helps macro-F1
            ("clf", OneVsRestClassifier(LogisticRegression(C=C, class_weight="balanced", max_iter=2000))),
        ]
    )


def run(
    labeled: pd.DataFrame, gold: pd.DataFrame | None, train_size: int | None = None, C: float = 4.0
) -> tuple[dict, Pipeline]:
    train, val = train_val_split(labeled)
    if train_size:
        train = train.sample(min(train_size, len(train)), random_state=SEED)
    model = build_model(C).fit(train["text"], train[LABELS].values)
    results = {
        "model": "tfidf_logreg",
        "C": C,
        "train_size": len(train),
        "val": score(val[LABELS].values, model.predict(val["text"])),
    }
    if gold is not None:
        results["gold"] = score(gold[LABELS].values, model.predict(gold["text"]))
    return results, model


def main() -> None:
    parser = argparse.ArgumentParser(description="TF-IDF + logistic regression baseline")
    parser.add_argument("--labels", type=Path, default=LLM_LABELS)
    parser.add_argument("--train-size", type=int, default=None)
    parser.add_argument("--C", type=float, default=4.0, help="inverse regularization strength")
    args = parser.parse_args()

    labeled = pd.read_csv(args.labels)
    gold = load_gold()
    results, model = run(labeled, gold, args.train_size, args.C)

    print(format_scores("validation (LLM labels)", results["val"]))
    if "gold" in results:
        print(format_scores("gold (hand labels)", results["gold"]))
    else:
        print("No gold labels yet (data/labels/gold_labels.csv): run `uv run label-gold`.")

    name = "baseline" if not args.train_size else f"baseline_n{args.train_size}"
    print(f"Saved {save_results(name, results)}")
    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(model, MODEL_PATH)


if __name__ == "__main__":
    main()
