"""Run all model experiments, then collect every results/*.json into one table.

Usage (from the repo root):

    uv run experiments            # run everything (~20-40 min on a laptop), then summarize
                                  # (runs whose results/<name>.json exists are skipped)
    uv run experiments --force    # rerun everything
    uv run experiments --only-summary

Experiments:
1. TF-IDF baseline, full training set + learning curve (200 / 400 / 800 reviews)
2. DistilBERT full fine-tune, full training set + learning curve (200 / 400 / 800)
3. DistilBERT with a frozen encoder (only the classifier head is trained):
   how much of the gain comes from fine-tuning the transformer itself?

The summary is written to results/summary.csv and results/summary.md.
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd

from food_delivery_reviews.evaluate import RESULTS_DIR

SIZES = [200, 400, 800]

# command name (as in pyproject.toml) -> module that implements it
MODULES = {
    "baseline": "food_delivery_reviews.baseline",
    "train-transformer": "food_delivery_reviews.transformer",
}

V2 = ["--epochs", "10", "--lr", "5e-5", "--pos-weight", "--min-steps", "500", "--patience", "3"]

# (results name, command); a run is skipped when results/<name>.json already exists
COMMANDS = [
    ("baseline", ["baseline"]),
    *[(f"baseline_n{n}", ["baseline", "--train-size", str(n)]) for n in SIZES],
    ("distilbert", ["train-transformer"]),
    ("distilbert_frozen", ["train-transformer", "--freeze-encoder", "--epochs", "6", "--lr", "1e-3"]),
    *[(f"distilbert_n{n}", ["train-transformer", "--train-size", str(n)]) for n in SIZES],
    # v2: the first runs were undertrained (val F1 still rising after 4 epochs, only
    # 52 updates for 200 reviews). More epochs with early stopping, at least 500
    # updates, a higher learning rate, and pos_weight for the rare categories.
    *[
        (
            f"distilbert_v2{'' if n is None else f'_n{n}'}",
            ["train-transformer", *V2, *([] if n is None else ["--train-size", str(n)])],
        )
        for n in [None, *SIZES]
    ],
]


def summarize(results_dir: Path = RESULTS_DIR) -> pd.DataFrame:
    rows = []
    for path in sorted(results_dir.glob("*.json")):
        r = json.loads(path.read_text())
        if "val" not in r and "gold" not in r:
            continue
        row = {"run": path.stem, "model": r.get("model"), "train_size": r.get("train_size")}
        if "val" in r:
            row["val_macro_f1"] = r["val"]["macro_f1"]
            row["val_micro_f1"] = r["val"]["micro_f1"]
        for split in ("gold", "gold_tuned"):
            if split in r:
                row[f"{split}_macro_f1"] = r[split]["macro_f1"]
                row[f"{split}_micro_f1"] = r[split]["micro_f1"]
        rows.append(row)
    table = pd.DataFrame(rows).sort_values(["model", "train_size"]).round(3)
    table.to_csv(results_dir / "summary.csv", index=False)
    (results_dir / "summary.md").write_text(table.to_markdown(index=False) + "\n")
    return table


# ---------- report figures ----------

# fixed color per model family (validated categorical palette, light mode)
MODEL_STYLE = {
    "tfidf": ("TF-IDF + logistic regression", "#6a4ce2"),
    "v1": ("DistilBERT v1 (4 epochs)", "#ee7fac"),
    "v2": ("DistilBERT v2", "#008a17"),
}
ZERO_SHOT_COLOR = "#191919"


def _load(name: str, results_dir: Path) -> dict | None:
    path = results_dir / f"{name}.json"
    return json.loads(path.read_text()) if path.exists() else None


def _style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#bbbbbb")
    ax.tick_params(colors="#444444")
    ax.set_axisbelow(True)


def fig_model_comparison(results_dir: Path, path: Path) -> None:
    """Horizontal bars: gold macro-F1 of each final model."""
    import matplotlib.pyplot as plt

    runs = [
        ("baseline", "TF-IDF + logistic regression"),
        ("distilbert_frozen", "DistilBERT, frozen encoder"),
        ("distilbert", "DistilBERT v1 (4 epochs)"),
        ("distilbert_v2", "DistilBERT v2 (10 epochs, pos_weight)"),
        ("zero_shot_claude", "Zero-shot Claude (no training)"),
    ]
    rows = [(label, r["gold"]["macro_f1"]) for name, label in runs if (r := _load(name, results_dir))]
    fig, ax = plt.subplots(figsize=(7, 3.2), dpi=200)
    labels, vals = zip(*rows)
    ax.barh(range(len(vals)), vals, height=0.6, color="#257de0")
    for i, v in enumerate(vals):
        ax.text(v + 0.01, i, f"{v:.3f}", va="center", fontsize=8, color="#191919")
    ax.set_yticks(range(len(vals)), labels)
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xlabel("Macro-F1 on 153 hand-labeled gold reviews")
    ax.set_title("Model comparison", loc="left", fontsize=11)
    ax.grid(axis="x", color="#eeeeee", linewidth=0.8)
    _style(ax)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fig_learning_curve(results_dir: Path, path: Path) -> None:
    """Gold macro-F1 vs. number of LLM-labeled training reviews, one line per model family."""
    import matplotlib.pyplot as plt

    families = {
        "tfidf": ["baseline_n200", "baseline_n400", "baseline_n800", "baseline"],
        "v1": ["distilbert_n200", "distilbert_n400", "distilbert_n800", "distilbert"],
        "v2": ["distilbert_v2_n200", "distilbert_v2_n400", "distilbert_v2_n800", "distilbert_v2"],
    }
    fig, ax = plt.subplots(figsize=(7, 4), dpi=200)
    for fam, names in families.items():
        pts = [(r["train_size"], r["gold"]["macro_f1"]) for n in names if (r := _load(n, results_dir))]
        if not pts:
            continue
        label, color = MODEL_STYLE[fam]
        x, y = zip(*pts)
        ax.plot(x, y, color=color, linewidth=2, marker="o", markersize=6, label=label)
    zs = _load("zero_shot_claude", results_dir)
    if zs:
        ax.axhline(zs["gold"]["macro_f1"], color=ZERO_SHOT_COLOR, linestyle="--", linewidth=1)
        ax.text(
            200,
            zs["gold"]["macro_f1"] + 0.015,
            f"Zero-shot Claude ({zs['gold']['macro_f1']:.3f})",
            fontsize=8,
        )
    ax.set_xticks([200, 400, 800, 1600])
    ax.set_xlim(100, 1700)
    ax.set_ylim(0, 1)
    ax.set_xlabel("LLM-labeled training reviews")
    ax.set_ylabel("Gold macro-F1")
    ax.set_title("Learning curves", loc="left", fontsize=11, pad=24)
    ax.grid(axis="y", color="#eeeeee", linewidth=0.8)
    ax.legend(frameon=False, loc="lower right", fontsize=8)
    _style(ax)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fig_per_class(results_dir: Path, path: Path) -> None:
    """Grouped bars: gold F1 per category for TF-IDF, DistilBERT v2 and zero-shot Claude."""
    import matplotlib.pyplot as plt
    import numpy as np

    from food_delivery_reviews.analysis import LABEL_NAMES
    from food_delivery_reviews.labels import LABELS

    series = [
        ("baseline", "TF-IDF + logistic regression", MODEL_STYLE["tfidf"][1]),
        ("distilbert_v2", "DistilBERT v2", MODEL_STYLE["v2"][1]),
        ("zero_shot_claude", "Zero-shot Claude", "#6b6b6b"),
    ]
    series = [(n, lab, c, r) for n, lab, c in series if (r := _load(n, results_dir))]
    fig, ax = plt.subplots(figsize=(7.5, 4.2), dpi=200)
    y = np.arange(len(LABELS))
    h = 0.8 / max(len(series), 1)
    for i, (_, label, color, r) in enumerate(series):
        vals = [r["gold"]["per_class"][lab]["f1"] for lab in LABELS]
        pos = y - 0.4 + h * (i + 0.5)
        ax.barh(pos, vals, height=h * 0.85, color=color, label=label)
        for p, v in zip(pos, vals):
            ax.text(v + 0.01, p, f"{v:.2f}", va="center", fontsize=6.5, color="#444444")
    support = series[0][3]["gold"]["per_class"] if series else {}
    ax.set_yticks(y, [f"{LABEL_NAMES[lab]} (n={support[lab]['support']})" for lab in LABELS])
    ax.invert_yaxis()
    ax.set_xlim(0, 1.05)
    ax.set_xlabel("F1 on the gold set")
    ax.set_title("Per-category F1", loc="left", fontsize=11, pad=24)
    ax.grid(axis="x", color="#eeeeee", linewidth=0.8)
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, fontsize=8)
    _style(ax)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def make_figures(results_dir: Path = RESULTS_DIR) -> None:
    out = results_dir / "figures"
    out.mkdir(parents=True, exist_ok=True)
    fig_model_comparison(results_dir, out / "model_comparison.png")
    fig_learning_curve(results_dir, out / "learning_curve.png")
    fig_per_class(results_dir, out / "per_class_f1.png")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run all experiments and summarize")
    parser.add_argument("--only-summary", action="store_true")
    parser.add_argument("--force", action="store_true", help="rerun experiments that already have results")
    args = parser.parse_args()

    if not args.only_summary:
        for name, cmd in COMMANDS:
            if not args.force and (RESULTS_DIR / f"{name}.json").exists():
                print(f"skip {name}: results/{name}.json exists (use --force to rerun)")
                continue
            print(f"\n=== uv run {' '.join(cmd)} ===", flush=True)
            if cmd[0] == "train-transformer":
                cmd = [*cmd, "--run-name", name]
            subprocess.run([sys.executable, "-m", MODULES[cmd[0]], *cmd[1:]], check=True)
    print(summarize().to_string(index=False))
    make_figures()
    print("Figures in results/figures/")


if __name__ == "__main__":
    main()
