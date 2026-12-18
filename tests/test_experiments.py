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
    assert all(cmd[0] in experiments.MODULES for _, cmd in experiments.COMMANDS)
    names = [name for name, _ in experiments.COMMANDS]
    assert len(names) == len(set(names))


def test_existing_results_are_skipped(tmp_path, monkeypatch):
    for name, _ in experiments.COMMANDS[:-1]:
        (tmp_path / f"{name}.json").write_text("{}")
    calls = []
    monkeypatch.setattr(experiments, "RESULTS_DIR", tmp_path)
    monkeypatch.setattr(experiments.subprocess, "run", lambda cmd, check: calls.append(cmd))
    monkeypatch.setattr(experiments, "summarize", lambda: __import__("pandas").DataFrame())
    monkeypatch.setattr("sys.argv", ["experiments"])
    experiments.main()
    assert len(calls) == 1
    assert calls[0][-2:] == ["--run-name", experiments.COMMANDS[-1][0]]
