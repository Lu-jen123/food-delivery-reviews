"""Terminal tool for hand-labeling the gold test set.

Usage (from the repo root, after `uv run prepare-data`):

    uv run label-gold

For each review it shows the text and the six categories with numbers. Type the
numbers that apply, separated by spaces (e.g. `1 3`), then Enter.

    Enter alone / 0   no category applies
    b                 go back one review and redo it
    s                 skip for now (come back later)
    q                 save and quit (rerun to continue where you stopped)

Your answers are saved to data/labels/gold_labels.csv after every review, so you
can stop at any time. Read docs/labeling_guide.md first, and do NOT look at the
LLM labels while doing this, otherwise the comparison is not fair.
"""

import argparse
import textwrap
from pathlib import Path

import pandas as pd

from food_delivery_reviews.labels import LABELS

SAMPLE = Path("data/labels/gold_sample.csv")
OUTPUT = Path("data/labels/gold_labels.csv")


def parse_answer(answer: str) -> list[str] | str:
    """'1 3' -> ['delivery', 'food_quality']; '' -> []; 'q'/'b'/'s' -> command.

    Raises ValueError on anything else.
    """
    answer = answer.strip().lower()
    if answer in {"q", "b", "s"}:
        return answer
    if answer in {"", "0"}:
        return []
    nums = answer.replace(",", " ").split()
    picked = []
    for n in nums:
        if not n.isdigit() or not 1 <= int(n) <= len(LABELS):
            raise ValueError(f"'{n}' is not a number from 1 to {len(LABELS)}")
        picked.append(LABELS[int(n) - 1])
    return sorted(set(picked), key=LABELS.index)


def load_done(path: Path) -> pd.DataFrame:
    if path.exists():
        return pd.read_csv(path)
    return pd.DataFrame(columns=["review_id", "app", "stars", "text", *LABELS])


def save(rows: dict[str, dict], sample: pd.DataFrame, path: Path) -> None:
    order = [rid for rid in sample["review_id"] if rid in rows]
    pd.DataFrame([rows[rid] for rid in order]).to_csv(path, index=False)


# short reminders shown next to each number; full definitions are in labels.py
HINTS = {
    "delivery": "late / never arrived / courier problems",
    "order_accuracy": "missing or wrong items",
    "food_quality": "cold, spilled, bad food",
    "fees_pricing": "fees, prices, charges, subscriptions",
    "customer_service": "support, refunds denied, account banned",
    "app_issues": "crashes, login, payment, tracking, UI",
}


def menu() -> str:
    return "\n".join(f"  {i}. {name:<17} {HINTS[name]}" for i, name in enumerate(LABELS, 1))


def main() -> None:
    parser = argparse.ArgumentParser(description="Hand-label the gold test set")
    parser.add_argument("--sample", type=Path, default=SAMPLE)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()

    sample = pd.read_csv(args.sample)
    rows = {r["review_id"]: r for r in load_done(args.output).to_dict("records")}
    todo = [r for r in sample.to_dict("records") if r["review_id"] not in rows]
    history: list[str] = []
    i = 0
    while i < len(todo):
        rev = todo[i]
        print("\n" + "=" * 70)
        print(f"[{len(rows) + 1}/{len(sample)}]  app={rev['app']}  stars={rev['stars']}")
        print(textwrap.fill(str(rev["text"]), 70))
        print("-" * 70)
        print(menu())
        try:
            answer = parse_answer(input("labels (e.g. '1 3', Enter=none, b/s/q) > "))
        except ValueError as err:
            print(f"  ! {err}")
            continue
        except EOFError:
            answer = "q"
        if answer == "q":
            break
        if answer == "s":
            todo.append(todo.pop(i))
            continue
        if answer == "b":
            if history:
                prev = history.pop()
                rows.pop(prev)
                i -= 1
                save(rows, sample, args.output)
            continue
        rows[rev["review_id"]] = {
            "review_id": rev["review_id"],
            "app": rev["app"],
            "stars": rev["stars"],
            "text": rev["text"],
            **{lab: int(lab in answer) for lab in LABELS},
        }
        history.append(rev["review_id"])
        save(rows, sample, args.output)
        print(f"  saved: {answer or 'none'}")
        i += 1

    save(rows, sample, args.output)
    print(f"\n{len(rows)}/{len(sample)} labeled, saved to {args.output}")


if __name__ == "__main__":
    main()
