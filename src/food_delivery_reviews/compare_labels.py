"""Compare any set of predicted labels with the hand-labeled gold set.

Usage (from the repo root):

    uv run compare-labels results/zero_shot_claude_gold.csv --name zero_shot_claude

Input: a CSV with review_id and one 0/1 column per category (e.g. the output of
`uv run label-llm --input data/labels/gold_sample.csv --output ...`).

Writes:
- results/<name>.json          macro-F1 etc. on gold (same format as the models) plus
                               Cohen's kappa per category (agreement beyond chance)
- results/<name>_disagreements.csv   every gold review where the two label sets differ,
                               for re-checking by hand

Because the LLM labels in this project come from the same zero-shot prompt that
produced the training labels, this score answers two questions at once:
how good is zero-shot LLM classification, and how good are our training labels?
"""

import argparse
from pathlib import Path

import pandas as pd
from sklearn.metrics import cohen_kappa_score

from food_delivery_reviews.evaluate import GOLD_LABELS, format_scores, save_results, score
from food_delivery_reviews.labels import LABELS, vector_to_labels


def compare(gold: pd.DataFrame, pred: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    merged = gold.merge(pred[["review_id", *LABELS]], on="review_id", suffixes=("", "_pred"), how="inner")
    if len(merged) != len(gold):
        raise ValueError(f"predictions cover {len(merged)} of {len(gold)} gold reviews")
    y_true = merged[LABELS].values
    y_pred = merged[[f"{lab}_pred" for lab in LABELS]].values
    results = {"gold": score(y_true, y_pred)}
    results["kappa"] = {
        lab: float(cohen_kappa_score(y_true[:, j], y_pred[:, j])) for j, lab in enumerate(LABELS)
    }

    rows = []
    for (_, r), t, p in zip(merged.iterrows(), y_true, y_pred):
        if (t != p).any():
            rows.append(
                {
                    "review_id": r["review_id"],
                    "app": r["app"],
                    "stars": r["stars"],
                    "gold_labels": ", ".join(vector_to_labels(t)) or "(none)",
                    "pred_labels": ", ".join(vector_to_labels(p)) or "(none)",
                    "only_gold": ", ".join(vector_to_labels(t & ~p)),
                    "only_pred": ", ".join(vector_to_labels(p & ~t)),
                    "text": r["text"],
                }
            )
    return results, pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Score predicted labels against the gold set")
    parser.add_argument("predictions", type=Path)
    parser.add_argument("--name", default=None, help="results file name (default: predictions file stem)")
    args = parser.parse_args()

    name = args.name or args.predictions.stem
    pred = pd.read_csv(args.predictions)
    gold = pd.read_csv(GOLD_LABELS)
    results, disagreements = compare(gold, pred)
    results["model"] = str(pred["label_model"].iloc[0]) if "label_model" in pred else name
    print(format_scores("gold (hand labels)", results["gold"]))
    print("Cohen's kappa: " + "  ".join(f"{k}={v:.2f}" for k, v in results["kappa"].items()))
    print(f"Saved {save_results(name, results)}")
    path = Path("results") / f"{name}_disagreements.csv"
    disagreements.to_csv(path, index=False)
    print(f"{len(disagreements)} of {len(gold)} reviews differ -> {path}")


if __name__ == "__main__":
    main()
