import joblib

from food_delivery_reviews import baseline, predict


def test_classifier_wraps_baseline(fake_labeled, tmp_path):
    _, model = baseline.run(fake_labeled, gold=None)
    path = tmp_path / "baseline.joblib"
    joblib.dump(model, path)
    clf = predict.Classifier(path)
    assert clf.kind == "tfidf"
    out = clf.predict(["the fries were cold and soggy", "great app love it"])
    assert out.shape == (2, 6)
    assert out[0, predict.LABELS.index("food_quality")] == 1
