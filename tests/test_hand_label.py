import pandas as pd
import pytest

from food_delivery_reviews import hand_label


def test_parse_numbers():
    assert hand_label.parse_answer("3 1") == ["delivery", "food_quality"]
    assert hand_label.parse_answer("1,1") == ["delivery"]


def test_parse_none_and_commands():
    assert hand_label.parse_answer("") == []
    assert hand_label.parse_answer("0") == []
    assert hand_label.parse_answer(" Q ") == "q"


@pytest.mark.parametrize("bad", ["7", "x", "1 9"])
def test_parse_rejects_bad_input(bad):
    with pytest.raises(ValueError):
        hand_label.parse_answer(bad)


def test_session_saves_and_resumes(tmp_path, monkeypatch):
    sample = pd.DataFrame(
        {"review_id": ["a", "b", "c"], "app": "doordash", "stars": 1, "text": ["late", "cold", "fees"]}
    )
    sample_path, out_path = tmp_path / "s.csv", tmp_path / "g.csv"
    sample.to_csv(sample_path, index=False)
    argv = ["label-gold", "--sample", str(sample_path), "--output", str(out_path)]

    # first session: label a, redo it with 'b', label a again, then quit
    answers = iter(["1", "b", "1 2", "q"])
    monkeypatch.setattr("builtins.input", lambda _: next(answers))
    monkeypatch.setattr("sys.argv", argv)
    hand_label.main()
    saved = pd.read_csv(out_path)
    assert saved["review_id"].tolist() == ["a"]
    assert saved.loc[0, ["delivery", "order_accuracy"]].tolist() == [1, 1]

    # second session continues with b and c
    answers = iter(["3", ""])
    monkeypatch.setattr("builtins.input", lambda _: next(answers))
    hand_label.main()
    saved = pd.read_csv(out_path)
    assert saved["review_id"].tolist() == ["a", "b", "c"]
    assert saved.loc[2, hand_label.LABELS].sum() == 0
