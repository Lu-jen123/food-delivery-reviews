"""Label reviews with a large LLM (Claude) using the labeling guide.

Usage (from the repo root, after `uv run prepare-data`):

    uv run label-llm                                  # label data/labels/llm_sample.csv
    uv run label-llm --input data/labels/gold_sample.csv \
        --output results/zero_shot_gold.csv           # zero-shot predictions on the gold set

Needs an Anthropic API key: put ANTHROPIC_API_KEY=... in a `.env` file in the repo
root (it is git-ignored), or run `ant auth login` once.

How it works:
- reviews are sent in batches of 20 per request (cheaper than one call per review);
- the model must answer in a fixed JSON format (structured outputs), so we never
  have to parse free text;
- every finished batch is appended to a cache file (<output>.jsonl), so if the run
  stops halfway you can rerun the same command and it continues where it left off.

The same `label_batch` function is reused later as the zero-shot LLM baseline.
"""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Literal

import anthropic
import pandas as pd
from dotenv import load_dotenv
from pydantic import BaseModel
from tqdm import tqdm

from food_delivery_reviews.labels import CATEGORIES, LABELS

DEFAULT_MODEL = "claude-opus-5-5"
BATCH_SIZE = 20

Label = Literal[tuple(LABELS)]  # the model can only answer with our six names


class ReviewLabels(BaseModel):
    id: int
    labels: list[Label]


class BatchLabels(BaseModel):
    results: list[ReviewLabels]


def build_system_prompt() -> str:
    cats = "\n".join(f"- {name}: {desc}" for name, desc in CATEGORIES.items())
    return f"""You label Google Play reviews of food-delivery apps (DoorDash, Uber Eats, Grubhub) \
with the complaint categories the reviewer raises. This is multi-label: give every category \
that applies, or an empty list if none applies.

Categories:
{cats}

Rules:
1. Refunds: the original problem gets its own label; how support handled the refund is \
customer_service. A refund that was simply given is not a complaint.
2. Money lost because of a bug (charged but order failed): app_issues + fees_pricing.
3. Couriers or restaurants reviewing the app: use the same definitions. Low courier pay \
fits no category. App freezing while accepting orders is app_issues. Account deactivated \
by support is customer_service.
4. Restaurant selection, delivery area, missing features: no category.
5. Vague anger with nothing specific ("worst app ever"): no category.
6. Praise that mentions a past problem that was fixed: no category.
7. Non-English or meaningless text: no category.
Only label what the reviewer actually complains about; do not infer from the star rating.

You get a numbered list of reviews. Return one result per review, using the same id."""


def format_batch(texts: list[str]) -> str:
    return "\n\n".join(f"[{i}] {t}" for i, t in enumerate(texts))


def label_batch(client: anthropic.Anthropic, texts: list[str], model: str) -> list[list[str]]:
    """Return a list of label-name lists, one per input text."""
    response = client.beta.messages.parse(
        model=model,
        max_tokens=16000,
        system=build_system_prompt(),
        messages=[{"role": "user", "content": format_batch(texts)}],
        output_format=BatchLabels,
        output_config={"effort": "low"},  # simple classification: low effort is enough
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",  # if a request is declined, the API retries it on another model
    )
    if response.stop_reason == "refusal" or response.parsed_output is None:
        raise RuntimeError(f"no labels returned (stop_reason={response.stop_reason})")
    by_id = {r.id: sorted(set(r.labels), key=LABELS.index) for r in response.parsed_output.results}
    missing = set(range(len(texts))) - set(by_id)
    if missing:
        raise RuntimeError(f"model skipped review ids {sorted(missing)}")
    return [by_id[i] for i in range(len(texts))]


def load_cache(path: Path) -> dict[str, list[str]]:
    if not path.exists():
        return {}
    done = {}
    for line in path.read_text().splitlines():
        rec = json.loads(line)
        done[rec["review_id"]] = rec["labels"]
    return done


def to_table(df: pd.DataFrame, done: dict[str, list[str]], model: str) -> pd.DataFrame:
    out = df[["review_id", "app", "stars", "text"]].copy()
    out = out[out["review_id"].isin(done)]
    for lab in LABELS:
        out[lab] = [int(lab in done[r]) for r in out["review_id"]]
    out["label_model"] = model
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Label reviews with an LLM")
    parser.add_argument("--input", type=Path, default=Path("data/labels/llm_sample.csv"))
    parser.add_argument("--output", type=Path, default=Path("data/labels/llm_labels.csv"))
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--limit", type=int, default=None, help="only label the first N (for a test run)")
    parser.add_argument("--workers", type=int, default=4, help="parallel requests")
    args = parser.parse_args()

    load_dotenv()
    client = anthropic.Anthropic()

    df = pd.read_csv(args.input)
    if args.limit:
        df = df.head(args.limit)
    cache_path = args.output.with_suffix(".jsonl")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    done = load_cache(cache_path)
    todo = df[~df["review_id"].isin(done)]
    print(f"{len(df)} reviews, {len(done)} already labeled, {len(todo)} to go (model={args.model})")

    batches = [todo.iloc[i : i + BATCH_SIZE] for i in range(0, len(todo), BATCH_SIZE)]
    failed = 0
    with ThreadPoolExecutor(args.workers) as pool, cache_path.open("a") as cache:
        futures = {pool.submit(label_batch, client, b["text"].tolist(), args.model): b for b in batches}
        for fut in tqdm(as_completed(futures), total=len(futures), unit="batch"):
            batch = futures[fut]
            try:
                labels = fut.result()
            except (anthropic.APIError, RuntimeError) as err:
                failed += 1
                tqdm.write(f"batch failed, rerun to retry: {err}")
                continue
            for rid, labs in zip(batch["review_id"], labels):
                done[rid] = labs
                cache.write(json.dumps({"review_id": rid, "labels": labs}) + "\n")
            cache.flush()

    table = to_table(df, done, args.model)
    table.to_csv(args.output, index=False)
    print(
        f"Saved {len(table)} labeled reviews to {args.output}"
        + (f" ({failed} batches failed)" if failed else "")
    )
    print("Label frequency:")
    print(table[LABELS].mean().round(3).to_string())


if __name__ == "__main__":
    main()
