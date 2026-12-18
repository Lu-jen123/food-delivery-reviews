import random

import pandas as pd
import pytest

from food_delivery_reviews.labels import LABELS

PHRASES = {
    "delivery": "the driver was two hours late",
    "order_accuracy": "my drink was missing from the bag",
    "food_quality": "the fries were cold and soggy",
    "fees_pricing": "the service fees are way too high",
    "customer_service": "support refused to give me a refund",
    "app_issues": "the app keeps crashing at checkout",
}


@pytest.fixture
def fake_reviews() -> pd.DataFrame:
    """600 synthetic reviews across 3 apps and 1-5 stars."""
    rng = random.Random(0)
    rows = []
    for i in range(600):
        rows.append(
            {
                "app": ["doordash", "ubereats", "grubhub"][i % 3],
                "review_id": f"r{i}",
                "text": f"review number {i} says {rng.choice(list(PHRASES.values()))}",
                "stars": rng.randint(1, 5),
                "date": f"2026-{rng.randint(1, 12):02d}-15 10:00:00",
                "thumbs_up": 0,
                "app_version": "1.0",
            }
        )
    return pd.DataFrame(rows)


@pytest.fixture
def fake_labeled() -> pd.DataFrame:
    """Synthetic labeled reviews where each label has an obvious keyword phrase."""
    rng = random.Random(1)
    rows = []
    for i in range(400):
        chosen = [lab for lab in LABELS if rng.random() < 0.25]
        text = " and ".join(PHRASES[lab] for lab in chosen) or "great app love it"
        rows.append({"review_id": f"l{i}", "text": text, **{lab: int(lab in chosen) for lab in LABELS}})
    return pd.DataFrame(rows)
