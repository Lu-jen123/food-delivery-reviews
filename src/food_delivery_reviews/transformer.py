"""Fine-tune DistilBERT for multi-label complaint classification (PyTorch).

Usage (from the repo root, after `uv run label-llm`):

    uv run train-transformer                         # full fine-tune, 4 epochs
    uv run train-transformer --train-size 400        # learning-curve experiment
    uv run train-transformer --freeze-encoder        # experiment: train only the classifier head
    uv run train-transformer --model-name bert-base-uncased   # try a bigger encoder

The first run downloads the pretrained model (~260 MB) from Hugging Face.
Runs on an NVIDIA GPU, an Apple-silicon GPU (MPS) or the CPU, whichever exists.

How it works:
- each review is cut into word pieces (tokens), at most 128 of them;
- DistilBERT turns the tokens into one 768-number vector per review (the [CLS] token);
- a linear layer maps that vector to 6 scores (logits), one per category;
- loss = binary cross-entropy on each of the 6 outputs separately (multi-label:
  each category is its own yes/no question), optimized with AdamW and a learning
  rate that warms up and then decays linearly;
- after every epoch we score the validation split and keep the best epoch;
- finally a separate probability threshold is tuned per category on validation
  (0.5 is not always best for rare categories), and the model is scored on the
  validation split and, if present, the hand-labeled gold set.

Writes results/<run-name>.json and models/<run-name>/ (weights + tokenizer + thresholds).
"""

import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

from food_delivery_reviews.evaluate import (
    LLM_LABELS,
    SEED,
    format_scores,
    load_gold,
    save_results,
    score,
    train_val_split,
)
from food_delivery_reviews.labels import LABELS

MODELS_DIR = Path("models")


def pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class ReviewDataset(Dataset):
    """Tokenizes all texts once up front; returns dicts the model can take directly."""

    def __init__(self, texts: list[str], labels: np.ndarray | None, tokenizer, max_len: int = 128):
        self.enc = tokenizer(
            [str(t) for t in texts],
            truncation=True,
            max_length=max_len,
            padding="max_length",
            return_tensors="pt",
        )
        self.labels = None if labels is None else torch.tensor(labels, dtype=torch.float32)

    def __len__(self) -> int:
        return self.enc["input_ids"].shape[0]

    def __getitem__(self, i: int) -> dict:
        item = {"input_ids": self.enc["input_ids"][i], "attention_mask": self.enc["attention_mask"][i]}
        if self.labels is not None:
            item["labels"] = self.labels[i]
        return item


def build_model(model_name: str, freeze_encoder: bool = False, device: torch.device | None = None):
    # Apple-silicon GPUs (MPS) cannot run PyTorch's fused attention with dropout during
    # training, so on MPS we use the plain ("eager") attention implementation instead.
    attn = "eager" if device is not None and device.type == "mps" else None
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        attn_implementation=attn,
        num_labels=len(LABELS),
        problem_type="multi_label_classification",  # -> BCEWithLogitsLoss inside the model
        id2label=dict(enumerate(LABELS)),
        label2id={lab: i for i, lab in enumerate(LABELS)},
    )
    if freeze_encoder:
        for param in model.base_model.parameters():
            param.requires_grad = False
    return model


@torch.no_grad()
def predict_proba(model, loader: DataLoader, device: torch.device) -> np.ndarray:
    model.eval()
    probs = []
    for batch in loader:
        logits = model(
            input_ids=batch["input_ids"].to(device), attention_mask=batch["attention_mask"].to(device)
        ).logits
        probs.append(torch.sigmoid(logits).cpu().numpy())
    return np.concatenate(probs)


def train_loop(
    model,
    train_loader: DataLoader,
    val_loader: DataLoader,
    y_val: np.ndarray,
    device: torch.device,
    epochs: int = 4,
    lr: float = 3e-5,
    weight_decay: float = 0.01,
    warmup_frac: float = 0.1,
    pos_weight: torch.Tensor | None = None,
    patience: int | None = None,
) -> tuple[object, list[dict]]:
    """Plain PyTorch training loop. Returns the best model (by val macro-F1) and per-epoch history.

    pos_weight: per-category weight on positive examples in the BCE loss (>1 makes
        missing a rare category cost more); None = plain BCE.
    patience: stop early when val macro-F1 has not improved for this many epochs.
    """
    model.to(device)
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=None if pos_weight is None else pos_weight.to(device))
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    total_steps = epochs * len(train_loader)
    scheduler = get_linear_schedule_with_warmup(optimizer, int(warmup_frac * total_steps), total_steps)

    best_f1, best_state, best_epoch, history = -1.0, None, 0, []
    for epoch in range(1, epochs + 1):
        model.train()
        start, running = time.time(), 0.0
        for batch in train_loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            logits = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).logits
            loss = loss_fn(logits, batch["labels"])  # BCE-with-logits averaged over reviews x categories
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            running += loss.item()
        val_scores = score(y_val, predict_proba(model, val_loader, device) >= 0.5)
        history.append(
            {
                "epoch": epoch,
                "train_loss": running / len(train_loader),
                "val_macro_f1": val_scores["macro_f1"],
                "seconds": round(time.time() - start, 1),
            }
        )
        print(
            f"epoch {epoch}: train loss {history[-1]['train_loss']:.4f}  "
            f"val macro-F1 {val_scores['macro_f1']:.3f}  ({history[-1]['seconds']}s)"
        )
        if val_scores["macro_f1"] > best_f1:
            best_f1, best_state, best_epoch = val_scores["macro_f1"], copy.deepcopy(model.state_dict()), epoch
        elif patience and epoch - best_epoch >= patience:
            print(f"early stop: no improvement for {patience} epochs")
            break
    model.load_state_dict(best_state)
    return model, history


def compute_pos_weight(y: np.ndarray, power: float = 0.5) -> torch.Tensor:
    """(negatives / positives) ** power per category. power=0.5 softens the full ratio."""
    pos = y.sum(axis=0).clip(min=1)
    neg = len(y) - pos
    return torch.tensor((neg / pos) ** power, dtype=torch.float32)


def epochs_for(n_batches: int, epochs: int, min_steps: int) -> int:
    """Raise the epoch count so small training sets still get at least min_steps updates."""
    return max(epochs, -(-min_steps // max(n_batches, 1)))


def tune_thresholds(y_true: np.ndarray, probs: np.ndarray) -> np.ndarray:
    """For each category pick the probability cut-off (0.1 ... 0.9) with the best F1 on validation."""
    grid = np.arange(0.1, 0.91, 0.05)
    best = np.full(len(LABELS), 0.5)
    for j in range(len(LABELS)):
        f1s = [f1_score(y_true[:, j], probs[:, j] >= t, zero_division=0) for t in grid]
        best[j] = grid[int(np.argmax(f1s))]
    return best


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune a transformer for complaint classification")
    parser.add_argument("--labels", type=Path, default=LLM_LABELS)
    parser.add_argument("--model-name", default="distilbert-base-uncased")
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-len", type=int, default=128)
    parser.add_argument("--train-size", type=int, default=None)
    parser.add_argument("--freeze-encoder", action="store_true")
    parser.add_argument("--pos-weight", action="store_true", help="up-weight positives of rare categories")
    parser.add_argument("--min-steps", type=int, default=0, help="train at least this many batches")
    parser.add_argument("--patience", type=int, default=None, help="early-stopping patience in epochs")
    parser.add_argument("--run-name", default=None, help="name for results/ and models/ (default: derived)")
    args = parser.parse_args()

    torch.manual_seed(SEED)
    device = pick_device()
    run_name = args.run_name or "_".join(
        filter(
            None,
            [
                args.model_name.split("/")[-1].split("-")[0],
                "frozen" if args.freeze_encoder else None,
                f"n{args.train_size}" if args.train_size else None,
            ],
        )
    )
    print(f"run={run_name}  device={device}")

    train, val = train_val_split(pd.read_csv(args.labels))
    if args.train_size:
        train = train.sample(min(args.train_size, len(train)), random_state=SEED)
    gold = load_gold()

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    model = build_model(args.model_name, args.freeze_encoder, device)
    make = lambda df, shuffle: DataLoader(
        ReviewDataset(df["text"].tolist(), df[LABELS].values, tokenizer, args.max_len),
        batch_size=args.batch_size,
        shuffle=shuffle,
    )
    train_loader, val_loader = make(train, True), make(val, False)
    y_val = val[LABELS].values

    epochs = epochs_for(len(train_loader), args.epochs, args.min_steps)
    pos_weight = compute_pos_weight(train[LABELS].values) if args.pos_weight else None
    if pos_weight is not None:
        print("pos_weight:", dict(zip(LABELS, pos_weight.numpy().round(2).tolist())))
    model, history = train_loop(
        model,
        train_loader,
        val_loader,
        y_val,
        device,
        epochs,
        args.lr,
        pos_weight=pos_weight,
        patience=args.patience,
    )

    val_probs = predict_proba(model, val_loader, device)
    thresholds = tune_thresholds(y_val, val_probs)
    results = {
        "model": args.model_name,
        "freeze_encoder": args.freeze_encoder,
        "train_size": len(train),
        "epochs": args.epochs,
        "lr": args.lr,
        "max_epochs": epochs,
        "pos_weight": args.pos_weight,
        "min_steps": args.min_steps,
        "patience": args.patience,
        "history": history,
        "thresholds": dict(zip(LABELS, thresholds.round(2).tolist())),
        "val": score(y_val, val_probs >= 0.5),
        "val_tuned": score(y_val, val_probs >= thresholds),  # optimistic: thresholds tuned on val
    }
    print(format_scores("validation (LLM labels), threshold 0.5", results["val"]))
    if gold is not None:
        gold_probs = predict_proba(model, make(gold, False), device)
        results["gold"] = score(gold[LABELS].values, gold_probs >= 0.5)
        results["gold_tuned"] = score(gold[LABELS].values, gold_probs >= thresholds)
        print(format_scores("gold (hand labels), threshold 0.5", results["gold"]))
        print(format_scores("gold (hand labels), tuned thresholds", results["gold_tuned"]))
    print(f"Saved {save_results(run_name, results)}")

    out = MODELS_DIR / run_name
    model.save_pretrained(out)
    tokenizer.save_pretrained(out)
    (out / "thresholds.json").write_text(json.dumps(results["thresholds"], indent=2))
    print(f"Saved model to {out}/")


if __name__ == "__main__":
    main()
