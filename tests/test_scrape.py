"""Offline test for the scraper: fakes Google Play so no network is needed."""

from datetime import datetime

from food_delivery_reviews import scrape


class FakeToken:
    def __init__(self, token):
        self.token = token


def fake_reviews(app_id, count, continuation_token=None, **kwargs):
    page = 0 if continuation_token is None else continuation_token.token
    batch = [
        {
            "reviewId": f"{page}-{i}",
            "content": "Food arrived cold",
            "score": 1,
            "at": datetime(2026, 1, 1),
            "thumbsUpCount": 0,
            "reviewCreatedVersion": "1.0",
            "userName": "someone",  # extra field that should be dropped
        }
        for i in range(count)
    ]
    next_token = FakeToken(page + 1 if page < 2 else None)  # 3 pages total
    return batch, next_token


def test_scrape_app_paginates_and_renames(monkeypatch):
    monkeypatch.setattr(scrape, "reviews", fake_reviews)
    df = scrape.scrape_app("com.example", n_reviews=50, batch_size=20)
    assert len(df) == 50
    assert list(df.columns) == list(scrape.COLUMNS.values())


def test_scrape_app_stops_when_reviews_run_out(monkeypatch):
    monkeypatch.setattr(scrape, "reviews", fake_reviews)
    df = scrape.scrape_app("com.example", n_reviews=1000, batch_size=10)
    assert len(df) == 30  # only 3 pages exist
