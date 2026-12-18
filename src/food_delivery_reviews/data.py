"""Clean the scraped reviews and draw the samples we label.

Usage (from the repo root, after `uv run scrape`):

    uv run prepare-data

Steps:
1. read data/raw/<app>.csv for every app and stack them into one table;
2. clean: drop empty / duplicate / very short reviews, parse dates;
3. save the full corpus to data/processed/reviews.csv;
4. draw two disjoint samples from it:
   - data/labels/gold_sample.csv   (150 reviews, you hand-label these: the test set)
   - data/labels/llm_sample.csv    (2000 reviews, labeled by an LLM: the training set)

Both samples over-weight low-star reviews, because that is where complaints are.
The samples use a fixed random seed, so re-running gives the same reviews.
"""

import argparse
from pathlib import Path

import pandas as pd

RAW_DIR = Path("data/raw")
PROCESSED = Path("data/processed/reviews.csv")
LABEL_DIR = Path("data/labels")
SEED = 5910

# Share of each sample drawn from each star group. 1-2 stars hold most complaints,
# but we keep some 3-5 star reviews so the models also see "no complaint" text.
STAR_MIX = {(1, 2): 0.70, (3, 3): 0.15, (4, 5): 0.15}

MIN_WORDS = 4  # "bad app" or "ok" carry no reason, so we skip them


def load_raw(raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    files = sorted(raw_dir.glob("*.csv"))
    if not files:
        raise FileNotFoundError(f"No CSV files in {raw_dir}. Run `uv run scrape` first.")
    return pd.concat([pd.read_csv(f) for f in files], ignore_index=True)


def clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["text"] = df["text"].fillna("").astype(str).str.strip()
    df = df[df["text"].str.split().str.len() >= MIN_WORDS]
    df = df.drop_duplicates(subset="review_id")
    df = df.drop_duplicates(subset=["app", "text"])  # copy-pasted spam reviews
    df["date"] = pd.to_datetime(df["date"])
    df["stars"] = df["stars"].astype(int)
    df["app_version"] = df["app_version"].astype("string")
    return df.sort_values(["app", "date"]).reset_index(drop=True)


def stratified_sample(df: pd.DataFrame, n: int, seed: int = SEED) -> pd.DataFrame:
    """Draw n reviews following STAR_MIX, split evenly across apps."""
    apps = sorted(df["app"].unique())
    parts = []
    for (lo, hi), share in STAR_MIX.items():
        for app in apps:
            pool = df[(df["app"] == app) & df["stars"].between(lo, hi)]
            k = min(len(pool), round(n * share / len(apps)))
            parts.append(pool.sample(k, random_state=seed))
    sample = pd.concat(parts)
    # rounding can leave us a few short: top up at random from what is left
    if len(sample) < n:
        rest = df.drop(sample.index)
        sample = pd.concat([sample, rest.sample(min(len(rest), n - len(sample)), random_state=seed)])
    return sample.sample(frac=1, random_state=seed)  # shuffle so apps are mixed


def make_samples(df: pd.DataFrame, n_gold: int, n_llm: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    gold = stratified_sample(df, n_gold)
    llm = stratified_sample(df.drop(gold.index), n_llm)  # disjoint from gold
    cols = ["review_id", "app", "stars", "date", "app_version", "text"]
    return gold[cols].reset_index(drop=True), llm[cols].reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Clean reviews and draw labeling samples")
    parser.add_argument("--n-gold", type=int, default=150)
    parser.add_argument("--n-llm", type=int, default=2000)
    args = parser.parse_args()

    df = clean(load_raw())
    PROCESSED.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(PROCESSED, index=False)
    print(f"Corpus: {len(df)} reviews -> {PROCESSED}")
    print(df.groupby("app")["stars"].describe()[["count", "mean"]])

    gold, llm = make_samples(df, args.n_gold, args.n_llm)
    LABEL_DIR.mkdir(parents=True, exist_ok=True)
    gold.to_csv(LABEL_DIR / "gold_sample.csv", index=False)
    llm.to_csv(LABEL_DIR / "llm_sample.csv", index=False)
    print(f"Gold sample: {len(gold)}  LLM sample: {len(llm)}  -> {LABEL_DIR}/")


if __name__ == "__main__":
    main()
