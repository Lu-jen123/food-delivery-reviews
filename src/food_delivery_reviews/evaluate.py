"""Shared evaluation code, so every model is scored the same way.

- `train_val_split`: the fixed 80/20 split of the LLM-labeled reviews. All models
  (TF-IDF, DistilBERT, ...) train on the same train part and are tuned on the same
  validation part.
- `load_gold`: the hand-labeled gold set, the final test set.
- `score`: macro-F1 (the main metric), micro-F1 and per-class precision / recall / F1.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_recall_fscore_support
from sklearn.model_selection import train_test_split

from food_delivery_reviews.labels import LABELS

LLM_LABELS = Path("data/labels/llm_labels.csv")
GOLD_LABELS = Path("data/labels/gold_labels.csv")
RESULTS_DIR = Path("results")
SEED = 5910


def train_val_split(df: pd.DataFrame, val_frac: float = 0.2) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Deterministic split: sort by review_id first so file order does not matter."""
    df = df.sort_values("review_id").reset_index(drop=True)
    train, val = train_test_split(df, test_size=val_frac, random_state=SEED)
    return train.reset_index(drop=True), val.reset_index(drop=True)


def load_gold(path: Path = GOLD_LABELS) -> pd.DataFrame | None:
    """The gold set, or None if it has not been hand-labeled yet."""
    if not path.exists():
        return None
    return pd.read_csv(path)


def score(y_true, y_pred) -> dict:
    """Multi-label scores. y_true, y_pred: arrays of shape (n_reviews, n_labels) with 0/1."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    p, r, f, support = precision_recall_fscore_support(y_true, y_pred, average=None, zero_division=0)
    return {
        "n": len(y_true),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "micro_f1": float(f1_score(y_true, y_pred, average="micro", zero_division=0)),
        "exact_match": float((y_true == y_pred).all(axis=1).mean()),
        "per_class": {
            lab: {
                "precision": float(p[i]),
                "recall": float(r[i]),
                "f1": float(f[i]),
                "support": int(support[i]),
            }
            for i, lab in enumerate(LABELS)
        },
    }


def format_scores(name: str, s: dict) -> str:
    lines = [
        f"{name}: n={s['n']}  macro-F1={s['macro_f1']:.3f}  micro-F1={s['micro_f1']:.3f}  exact={s['exact_match']:.3f}"
    ]
    for lab, m in s["per_class"].items():
        lines.append(
            f"    {lab:<17} P={m['precision']:.2f} R={m['recall']:.2f} F1={m['f1']:.2f} (n={m['support']})"
        )
    return "\n".join(lines)


def save_results(name: str, results: dict) -> Path:
    RESULTS_DIR.mkdir(exist_ok=True)
    path = RESULTS_DIR / f"{name}.json"
    path.write_text(json.dumps(results, indent=2))
    return path
