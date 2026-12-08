"""Download Google Play reviews for the three food-delivery apps.

Usage (from the repo root):

    uv run scrape --per-app 500          # quick test
    uv run scrape --per-app 20000        # full dataset

Each app is saved to data/raw/<app>.csv with one review per row.
"""

import argparse
import time
from pathlib import Path

import pandas as pd
from google_play_scraper import Sort, reviews

# Google Play package names. You can check one by opening the app's page on
# play.google.com: it is the "id=" part of the URL.
APPS = {
    "doordash": "com.dd.doordash",
    "ubereats": "com.ubercab.eats",
    "grubhub": "com.grubhub.android",
}

# The columns we keep from each review (the library returns a few more).
COLUMNS = {
    "reviewId": "review_id",
    "content": "text",
    "score": "stars",
    "at": "date",
    "thumbsUpCount": "thumbs_up",
    "reviewCreatedVersion": "app_version",
}

DATA_DIR = Path("data/raw")


def scrape_app(app_id: str, n_reviews: int, batch_size: int = 200) -> pd.DataFrame:
    """Fetch up to n_reviews of the newest English (US) reviews for one app.

    Google Play returns reviews in pages. The library hands us a
    "continuation token" after each page, which we pass back to get the next one.
    """
    rows = []
    token = None
    while len(rows) < n_reviews:
        batch, token = reviews(
            app_id,
            lang="en",
            country="us",
            sort=Sort.NEWEST,
            count=min(batch_size, n_reviews - len(rows)),
            continuation_token=token,
        )
        rows.extend(batch)
        print(f"  {app_id}: {len(rows)} reviews", flush=True)
        if not batch or token is None or token.token is None:
            break  # no more reviews available
        time.sleep(0.5)  # be polite to Google's servers

    df = pd.DataFrame(rows)
    if df.empty:
        return pd.DataFrame(columns=list(COLUMNS.values()))
    return df[list(COLUMNS)].rename(columns=COLUMNS)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--per-app", type=int, default=500, help="reviews to fetch per app")
    parser.add_argument(
        "--apps", nargs="+", choices=list(APPS), default=list(APPS), help="which apps to scrape"
    )
    parser.add_argument("--out-dir", type=Path, default=DATA_DIR)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for name in args.apps:
        print(f"Scraping {name} ...")
        df = scrape_app(APPS[name], args.per_app)
        df.insert(0, "app", name)
        path = args.out_dir / f"{name}.csv"
        df.to_csv(path, index=False)
        print(f"Saved {len(df)} reviews to {path}")


if __name__ == "__main__":
    main()
