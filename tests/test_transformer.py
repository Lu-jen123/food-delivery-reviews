"""Offline tests for the transformer code: a tiny randomly initialized DistilBERT
and a fake tokenizer, so nothing is downloaded."""

import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import DistilBertConfig, DistilBertForSequenceClassification

from food_delivery_reviews import transformer
from food_delivery_reviews.labels import LABELS


class FakeTokenizer:
    """Maps each word to a hashed id; enough to exercise the data pipeline."""

    def __call__(self, texts, truncation, max_length, padding, return_tensors):
        ids = torch.zeros(len(texts), max_length, dtype=torch.long)
        mask = torch.zeros_like(ids)
        for i, t in enumerate(texts):
            toks = [1 + hash(w) % 97 for w in t.split()][:max_length]
            ids[i, : len(toks)] = torch.tensor(toks)
            mask[i, : len(toks)] = 1
        return {"input_ids": ids, "attention_mask": mask}


def tiny_model():
    cfg = DistilBertConfig(
        vocab_size=100,
        dim=32,
        hidden_dim=64,
        n_layers=1,
        n_heads=2,
        max_position_embeddings=32,
        num_labels=len(LABELS),
        problem_type="multi_label_classification",
    )
    return DistilBertForSequenceClassification(cfg)


def test_dataset_shapes():
    ds = transformer.ReviewDataset(["a b c", "d"], np.zeros((2, 6)), FakeTokenizer(), max_len=8)
    assert len(ds) == 2
    item = ds[0]
    assert item["input_ids"].shape == (8,)
    assert item["attention_mask"].sum() == 3
    assert item["labels"].dtype == torch.float32


def test_train_loop_reduces_loss(fake_labeled):
    torch.manual_seed(0)
    df = fake_labeled.head(160)
    ds = transformer.ReviewDataset(df["text"].tolist(), df[LABELS].values, FakeTokenizer(), max_len=32)
    loader = DataLoader(ds, batch_size=16, shuffle=True)
    eval_loader = DataLoader(ds, batch_size=32)
    model, history = transformer.train_loop(
        tiny_model(), loader, eval_loader, df[LABELS].values, torch.device("cpu"), epochs=6, lr=3e-3
    )
    assert history[-1]["train_loss"] < history[0]["train_loss"]
    probs = transformer.predict_proba(model, eval_loader, torch.device("cpu"))
    assert probs.shape == (160, 6)
    assert 0 <= probs.min() and probs.max() <= 1


def test_tune_thresholds_finds_separating_cutoff():
    y = np.tile(np.array([[1], [0]]), (50, 6))
    probs = np.where(y == 1, 0.3, 0.1)  # positives only reach 0.3, so 0.5 would miss them
    th = transformer.tune_thresholds(y, probs)
    assert np.all((th > 0.1) & (th <= 0.3))


def test_build_model_uses_eager_attention_on_mps(monkeypatch):
    seen = {}

    def fake_from_pretrained(name, **kwargs):
        seen.update(kwargs)
        return tiny_model()

    monkeypatch.setattr(
        transformer.AutoModelForSequenceClassification, "from_pretrained", fake_from_pretrained
    )
    transformer.build_model("x", device=torch.device("mps"))
    assert seen["attn_implementation"] == "eager"
    transformer.build_model("x", device=torch.device("cpu"))
    assert seen["attn_implementation"] is None


def test_pos_weight_and_min_steps():
    y = np.array([[1, 0], [0, 0], [0, 0], [0, 1]] * 5)
    w = transformer.compute_pos_weight(y)
    assert torch.allclose(w, torch.tensor([3.0**0.5, 3.0**0.5]))
    assert transformer.epochs_for(n_batches=13, epochs=10, min_steps=500) == 39
    assert transformer.epochs_for(n_batches=100, epochs=10, min_steps=500) == 10


def test_train_loop_with_pos_weight_and_early_stop(fake_labeled):
    torch.manual_seed(0)
    df = fake_labeled.head(64)
    ds = transformer.ReviewDataset(df["text"].tolist(), df[LABELS].values, FakeTokenizer(), max_len=32)
    loader = DataLoader(ds, batch_size=16)
    _, history = transformer.train_loop(
        tiny_model(),
        loader,
        loader,
        df[LABELS].values,
        torch.device("cpu"),
        epochs=30,
        lr=1e-9,  # nothing is learned, so early stopping must kick in
        pos_weight=transformer.compute_pos_weight(df[LABELS].values),
        patience=2,
    )
    assert len(history) < 30
