# Why do users complain? Food-delivery app review analysis

Final project for the 5910 deep learning course. We collect Google Play reviews of
**DoorDash**, **Uber Eats** and **Grubhub**, classify the reason behind each
negative review (late delivery, wrong order, refunds, app bugs, fees, ...), and
compare how complaints differ between the three apps and change over time.

Planned models, from simplest to strongest:

1. TF-IDF + logistic regression (baseline)
2. BiLSTM (PyTorch)
3. Fine-tuned DistilBERT / BERT (PyTorch + Hugging Face)
4. LLM zero-shot classification (for comparison)

Results will be shown in a Streamlit dashboard.

## Setup

You need [uv](https://docs.astral.sh/uv/getting-started/installation/). Then, from the repo root:

```bash
uv sync          # creates .venv and installs everything from uv.lock
```

## Get the data

```bash
uv run scrape --per-app 500       # quick test, ~1 minute
uv run scrape --per-app 20000     # full dataset
```

This writes `data/raw/doordash.csv`, `data/raw/ubereats.csv` and
`data/raw/grubhub.csv` with the columns
`app, review_id, text, stars, date, thumbs_up, app_version`.
Raw data is not committed to git; rerun the script to regenerate it.

## Run the tests

```bash
uv run pytest
```

## Project layout

```
src/food_delivery_reviews/   Python package (scraper now; models and analysis later)
tests/                       unit tests
data/raw/                    scraped reviews (git-ignored)
data/processed/              cleaned / split data (git-ignored)
data/labels/                 hand labels and LLM labels (committed, they are small)
notebooks/                   exploration notebooks
```
