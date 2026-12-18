import pytest

from food_delivery_reviews import compare_labels
from food_delivery_reviews.labels import LABELS


def test_compare_counts_disagreements(fake_labeled):
    gold = fake_labeled.head(20).assign(app="doordash", stars=1)
    pred = gold.copy()
    pred.loc[0, "delivery"] = 1 - pred.loc[0, "delivery"]
    results, dis = compare_labels.compare(gold, pred)
    assert len(dis) == 1
    assert results["gold"]["n"] == 20
    assert set(results["kappa"]) == set(LABELS)
    assert "delivery" in dis.iloc[0]["only_gold"] + dis.iloc[0]["only_pred"]


def test_compare_requires_full_coverage(fake_labeled):
    gold = fake_labeled.head(20).assign(app="doordash", stars=1)
    with pytest.raises(ValueError):
        compare_labels.compare(gold, gold.head(10))
