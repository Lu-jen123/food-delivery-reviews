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


def test_fresh_checkout_trains_baseline(fake_labeled, tmp_path, monkeypatch):
    labels = tmp_path / "llm_labels.csv"
    fake_labeled.to_csv(labels, index=False)
    monkeypatch.setattr("food_delivery_reviews.evaluate.LLM_LABELS", labels)
    monkeypatch.setattr(predict, "TRANSFORMER_DIRS", [tmp_path / "none"])
    monkeypatch.setattr(predict, "BASELINE_PATH", tmp_path / "models" / "baseline.joblib")
    path = predict.default_model_path(train_if_missing=True)
    assert path.exists()
    assert predict.Classifier(path).kind == "tfidf"
