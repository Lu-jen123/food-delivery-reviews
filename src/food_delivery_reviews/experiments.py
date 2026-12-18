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


if __name__ == "__main__":
    main()
