import numpy as np

from food_delivery_reviews import baseline, evaluate
from food_delivery_reviews.labels import LABELS


def test_score_perfect_and_empty():
    y = np.array([[1, 0, 0, 0, 0, 1], [0, 1, 0, 0, 0, 0]])
    s = evaluate.score(y, y)
    assert s["exact_match"] == 1.0
    assert s["per_class"]["delivery"]["f1"] == 1.0
    s0 = evaluate.score(y, np.zeros_like(y))
    assert s0["micro_f1"] == 0.0


def test_split_is_deterministic(fake_labeled):
    a, _ = evaluate.train_val_split(fake_labeled)
    b, _ = evaluate.train_val_split(fake_labeled.sample(frac=1, random_state=3))
    assert a["review_id"].tolist() == b["review_id"].tolist()


def test_baseline_learns_keywords(fake_labeled):
    results, model = baseline.run(fake_labeled, gold=fake_labeled.head(50))
    assert results["val"]["macro_f1"] > 0.9
    assert "gold" in results
    pred = model.predict(["the app keeps crashing at checkout"])[0]
    assert pred[LABELS.index("app_issues")] == 1


def test_train_size_option(fake_labeled):
    results, _ = baseline.run(fake_labeled, gold=None, train_size=100)
    assert results["train_size"] == 100
    assert "gold" not in results
