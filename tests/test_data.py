from food_delivery_reviews import data


def test_clean_drops_short_and_duplicates(fake_reviews):
    df = fake_reviews.copy()
    df.loc[0, "text"] = "ok"  # too short
    df.loc[1, "text"] = df.loc[2, "text"]  # same text, different app -> kept
    df.loc[4, "text"] = df.loc[1, "text"]  # same text, same app as row 1 -> dropped
    out = data.clean(df)
    assert "r0" not in set(out["review_id"])
    assert len(out) == len(df) - 2


def test_samples_are_disjoint_and_sized(fake_reviews):
    df = data.clean(fake_reviews)
    gold, llm = data.make_samples(df, n_gold=60, n_llm=300)
    assert len(gold) == 60
    assert len(llm) == 300
    assert not set(gold["review_id"]) & set(llm["review_id"])


def test_samples_overweight_low_stars(fake_reviews):
    df = data.clean(fake_reviews)
    gold, _ = data.make_samples(df, n_gold=90, n_llm=90)
    assert (gold["stars"] <= 2).mean() > 0.6
