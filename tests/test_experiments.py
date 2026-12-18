import json

from food_delivery_reviews import experiments


def test_summarize_collects_runs(tmp_path):
    s = {"macro_f1": 0.5, "micro_f1": 0.6}
    (tmp_path / "a.json").write_text(json.dumps({"model": "m", "train_size": 10, "val": s}))
    (tmp_path / "b.json").write_text(json.dumps({"model": "m", "train_size": 20, "val": s, "gold": s}))
    (tmp_path / "other.json").write_text(json.dumps({"note": "no val"}))
    table = experiments.summarize(tmp_path)
    assert table["run"].tolist() == ["a", "b"]
    assert table.loc[1, "gold_macro_f1"] == 0.5
    assert (tmp_path / "summary.md").exists()


def test_commands_use_known_modules():
    assert all(cmd[0] in experiments.MODULES for cmd in experiments.COMMANDS)
