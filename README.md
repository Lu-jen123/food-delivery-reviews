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

Macro-F1 on the 153 hand-labeled gold reviews (full table: `results/summary.md`):

| Model | Gold macro-F1 |
|---|---|
| TF-IDF + logistic regression | 0.699 |
| DistilBERT, first run (4 epochs) | 0.683 |
| DistilBERT v2 (longer training, pos_weight) | **0.789** |
| Zero-shot Claude (no training) | 0.846 |

Results will be shown in a Streamlit dashboard.

## Setup

You need [uv](https://docs.astral.sh/uv/getting-started/installation/). Then, from the repo root:

```bash
uv sync          # creates .venv and installs everything from uv.lock
```

For LLM labeling you also need a Claude API key: run `ant auth login`, or put
`ANTHROPIC_API_KEY=...` in a file named `.env` in the repo root (git-ignored).

## Quick start (fresh checkout)

The scraped corpus, all labels and all results are committed, so you can look at
everything without scraping or training:

```bash
uv sync
uv run streamlit run app/dashboard.py   # dashboard in the browser
uv run pytest                           # 41 offline tests
```

Trained model weights are **not** in git (DistilBERT is ~260 MB), but the corpus
labels produced by DistilBERT v2 are (`data/processed/predictions.csv`), so the
dashboard's analysis tabs show the final results. For the live "Classify a review"
tab a fresh checkout trains the TF-IDF baseline on the fly (a few seconds). To use
DistilBERT v2 there too:

```bash
uv run train-transformer --run-name distilbert_v2 --epochs 10 --lr 5e-5 \
    --pos-weight --min-steps 500 --patience 3    # ~5 min on a laptop GPU, longer on CPU
uv run predict                                   # picks models/distilbert_v2 automatically
uv run analyze
```

## Full pipeline (to rebuild everything from scratch)

```bash
uv run scrape --per-app 6000      # 1. download (gives different reviews on a later date!) ~18k reviews -> data/raw/<app>.csv   (~10 min)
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
uv run compare-labels results/zero_shot_claude_gold.csv --name zero_shot_claude
                                  # score zero-shot Claude labels on the gold set
```

The zero-shot predictions in `results/zero_shot_claude_gold.csv` were made by Claude
inside Claude Code (no API key was available); with a key,
`uv run label-llm --input data/labels/gold_sample.csv --output results/zero_shot_claude_gold.csv`
produces the same file through the API.

`uv run experiments` runs: the TF-IDF baseline and DistilBERT on the full training
set and on 200 / 400 / 800 reviews (learning curves), DistilBERT with a frozen
encoder (only the classifier head is trained), and the improved "v2" DistilBERT
training (more epochs with early stopping, higher learning rate, pos_weight for
rare categories) on the same sizes. Runs whose `results/<name>.json` exists are
skipped; `--force` reruns them. A GPU (NVIDIA or Apple silicon) is
used automatically if present.

## Analysis and dashboard

```bash
uv run predict                         # label all 14k reviews with the best trained model
uv run analyze                         # tables -> results/analysis/, report figures -> results/figures/
uv run streamlit run app/dashboard.py  # open the dashboard in the browser
```

`predict` uses the best model it finds: `models/distilbert_v2/`, then
`models/distilbert/`, otherwise the TF-IDF baseline (trained on the fly if missing).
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
  compare_labels.py  scores any label set on the gold set, lists disagreements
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
