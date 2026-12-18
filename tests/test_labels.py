import pytest

from food_delivery_reviews.labels import LABELS, labels_to_vector, vector_to_labels


def test_six_categories():
    assert len(LABELS) == 6


def test_round_trip():
    names = ["delivery", "app_issues"]
    vec = labels_to_vector(names)
    assert vec == [1, 0, 0, 0, 0, 1]
    assert vector_to_labels(vec) == names


def test_unknown_label_raises():
    with pytest.raises(ValueError):
        labels_to_vector(["late"])
