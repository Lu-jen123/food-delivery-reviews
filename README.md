# Why do users complain? Food-delivery app review analysis

Final project for the 5910 deep learning course. We collect Google Play reviews of
**DoorDash**, **Uber Eats** and **Grubhub**, classify the complaint reasons in each
review (multi-label, 6 categories), and compare how complaints differ between the
three apps and change over time.

Complaint categories (definitions in `src/food_delivery_reviews/labels.py`, rules
and examples in [`docs/labeling_guide.md`](docs/labeling_guide.md)):
`delivery`, `order_accuracy`, `food_quality`, `fees_pricing`, `customer_service`,
`app_issues`.

Models, from simplest to strongest:

1. TF-IDF + logistic regression (baseline)
2. Fine-tuned DistilBERT (PyTorch + Hugging Face, own training loop)
3. Zero-shot LLM classification (accuracy vs. cost reference)

Results will be shown in a Streamlit dashboard.

## Setup

You need [uv](https://docs.astral.sh/uv/getting-started/installation/). Then, from the repo root:

```bash
uv sync          # creates .venv and installs everything from uv.lock
```

For LLM labeling you also need a Claude API key: run `ant auth login`, or put
`ANTHROPIC_API_KEY=...` in a file named `.env` in the repo root (git-ignored).

## Pipeline

```bash
uv run scrape --per-app 6000      # 1. download ~18k reviews -> data/raw/<app>.csv   (~10 min)
uv run prepare-data               # 2. clean -> data/processed/reviews.csv,
                                  #    draw data/labels/gold_sample.csv (150) and llm_sample.csv (2000)
uv run label-llm --limit 40       # 3a. small test run of LLM labeling (2 requests)
uv run label-llm                  # 3b. label all 2000 -> data/labels/llm_labels.csv (resumable)
uv run label-gold                 # 4. hand-label the 150 gold reviews in the terminal
uv run baseline                   # 5. TF-IDF + logistic regression -> results/baseline.json
```

Step 4 can be done any time after step 2, and can be stopped and resumed.
Scores are macro-F1 / per-class F1 on a fixed validation split of the LLM labels
and on the hand-labeled gold set.

Note: the committed `data/labels/llm_labels.csv` was labeled by Claude inside
Claude Code rather than through step 3, see
[`docs/llm_labels_provenance.md`](docs/llm_labels_provenance.md).

## Models and experiments

```bash
uv run train-transformer          # fine-tune DistilBERT (downloads ~260 MB the first time)
uv run experiments                # all runs below, then results/summary.md (~20-40 min on a laptop)
uv run experiments --only-summary # just rebuild the summary table
```

`uv run experiments` runs: the TF-IDF baseline and DistilBERT on the full training
set and on 200 / 400 / 800 reviews (learning curves), and DistilBERT with a frozen
encoder (only the classifier head is trained). A GPU (NVIDIA or Apple silicon) is
used automatically if present.

## Analysis and dashboard

```bash
uv run predict                         # label all 14k reviews with the best trained model
uv run analyze                         # tables -> results/analysis/, report figures -> results/figures/
uv run streamlit run app/dashboard.py  # open the dashboard in the browser
```

`predict` uses `models/distilbert/` if it exists, otherwise the TF-IDF baseline.
The dashboard has five tabs: live classification of any review text, complaint
shares by app (filter by stars and dates), weekly trends, complaint rates per app
version (spikes after releases), and the model comparison table.

## Run the tests

```bash
uv run pytest
```

## Project layout

```
src/food_delivery_reviews/
  scrape.py       Google Play scraper
  data.py         cleaning + labeling samples
  labels.py       the 6 categories (single source of truth)
  llm_label.py    LLM labeling (also used later as the zero-shot baseline)
  hand_label.py   terminal tool for the gold set
  evaluate.py     shared split + metrics
  baseline.py     TF-IDF + logistic regression
  transformer.py  DistilBERT fine-tuning (PyTorch training loop)
  experiments.py  runs all experiments, writes results/summary.md
  predict.py      labels the full corpus with a trained model
  analysis.py     app comparison, weekly trends, version spikes, report figures
app/dashboard.py  Streamlit dashboard
docs/             labeling guide
tests/            unit tests (offline, no network or API key needed)
data/raw/         scraped reviews (git-ignored, regenerate with `uv run scrape`)
data/processed/   cleaned corpus (git-ignored)
data/labels/      samples, LLM labels and hand labels (committed, they are small)
results/          metrics JSON files (committed)
models/           trained models (git-ignored)
```

## Data source

Public Google Play Store reviews (US, English) of
[DoorDash](https://play.google.com/store/apps/details?id=com.dd.doordash),
[Uber Eats](https://play.google.com/store/apps/details?id=com.ubercab.eats) and
[Grubhub](https://play.google.com/store/apps/details?id=com.grubhub.android),
collected with [google-play-scraper](https://github.com/JoMingyu/google-play-scraper).
