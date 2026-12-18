"""Offline tests for the LLM labeler: the API client is faked."""

from types import SimpleNamespace

import pandas as pd
import pytest

from food_delivery_reviews import llm_label
from food_delivery_reviews.llm_label import BatchLabels, ReviewLabels


class FakeMessages:
    def __init__(self, parsed, stop_reason="end_turn"):
        self.parsed = parsed
        self.stop_reason = stop_reason
        self.calls = []

    def parse(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(parsed_output=self.parsed, stop_reason=self.stop_reason)


def fake_client(parsed, stop_reason="end_turn"):
    return SimpleNamespace(beta=SimpleNamespace(messages=FakeMessages(parsed, stop_reason)))


def test_label_batch_orders_by_id_and_dedupes():
    parsed = BatchLabels(
        results=[
            ReviewLabels(id=1, labels=["app_issues", "delivery", "delivery"]),
            ReviewLabels(id=0, labels=[]),
        ]
    )
    client = fake_client(parsed)
    out = llm_label.label_batch(client, ["great", "late and crashes"], "m")
    assert out == [[], ["delivery", "app_issues"]]
    assert "[1] late and crashes" in client.beta.messages.calls[0]["messages"][0]["content"]


def test_label_batch_rejects_missing_ids():
    parsed = BatchLabels(results=[ReviewLabels(id=0, labels=[])])
    with pytest.raises(RuntimeError):
        llm_label.label_batch(fake_client(parsed), ["a", "b"], "m")


def test_label_batch_raises_on_refusal():
    with pytest.raises(RuntimeError):
        llm_label.label_batch(fake_client(None, "refusal"), ["a"], "m")


def test_invalid_label_name_rejected():
    with pytest.raises(ValueError):
        ReviewLabels(id=0, labels=["late"])


def test_cache_round_trip(tmp_path):
    path = tmp_path / "x.jsonl"
    path.write_text('{"review_id": "a", "labels": ["delivery"]}\n{"review_id": "b", "labels": []}\n')
    done = llm_label.load_cache(path)
    df = pd.DataFrame({"review_id": ["a", "b", "c"], "app": "x", "stars": 1, "text": "t"})
    table = llm_label.to_table(df, done, "m")
    assert list(table["review_id"]) == ["a", "b"]
    assert table["delivery"].tolist() == [1, 0]


def test_prompt_mentions_every_category():
    prompt = llm_label.build_system_prompt()
    for name in llm_label.LABELS:
        assert name in prompt
