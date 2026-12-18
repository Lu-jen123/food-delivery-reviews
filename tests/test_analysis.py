import pandas as pd

from food_delivery_reviews import analysis
from food_delivery_reviews.labels import LABELS


def make_preds(fake_reviews):
    df = fake_reviews.copy()
    df["date"] = pd.to_datetime(df["date"])
    for i, lab in enumerate(LABELS):
        df[lab] = (df.index % (i + 2) == 0).astype(int)
    df["any_complaint"] = df[LABELS].max(axis=1)
    return df


def test_complaint_share_and_mix(fake_reviews):
    df = make_preds(fake_reviews)
    share = analysis.complaint_share(df)
    assert set(share.index) == {"doordash", "ubereats", "grubhub"}
    assert share["n_reviews"].sum() == len(df)
    mix = analysis.mix_among_complaints(df)
    assert (mix.sum(axis=1).round(6) == 1).all()


def test_weekly_trend_drops_small_weeks(fake_reviews):
    df = make_preds(fake_reviews)
    trend = analysis.weekly_trend(df, min_reviews=1000)
    assert trend.empty
    trend = analysis.weekly_trend(df, min_reviews=1)
    assert set(trend["category"]) == set(LABELS)


def test_version_spike_detected(fake_reviews):
    df = make_preds(fake_reviews)
    df["app_version"] = "1.0"
    bad = (df["app"] == "doordash") & (df.index < 150)
    df.loc[bad, "app_version"] = "1.10"
    df.loc[bad, "app_issues"] = 1
    versions = analysis.version_rates(df, min_reviews=10)
    dd = versions[versions["app"] == "doordash"]
    assert dd["app_version"].tolist() == ["1.0", "1.10"]  # numeric order, not string order
    sp = analysis.spikes(versions)
    assert ((sp["app_version"] == "1.10") & (sp["category"] == "app_issues")).any()


def test_figures_render(fake_reviews, tmp_path):
    df = make_preds(fake_reviews)
    analysis.fig_app_share(analysis.complaint_share(df), tmp_path / "a.png")
    analysis.fig_weekly_trend(analysis.weekly_trend(df, min_reviews=1), tmp_path / "b.png")
    assert (tmp_path / "a.png").stat().st_size > 1000
