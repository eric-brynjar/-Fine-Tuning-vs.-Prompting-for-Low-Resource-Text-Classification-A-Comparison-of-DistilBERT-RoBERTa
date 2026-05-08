"""RoBERTa on SST-2: supervised fine-tuning / frozen head, or zero-shot MLM prompt (no classifier training).

Training subsets come from ``data/subsets/sst2_indices_seed42.json``; the validation split is always the full dev set.
"""
from __future__ import annotations

import argparse
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
from datasets import Dataset
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from transformers import DataCollatorWithPadding, Trainer, TrainingArguments

from data import load_sst2, load_subset_indices, select_train_subset
from models import (
    MethodName,
    ModelConfig,
    build_mlm_model,
    build_roberta_config,
    build_sequence_model,
    build_tokenizer,
    prompt_text,
    verbalizer_token_ids,
)


SubsetName = Literal["subset_100", "subset_500", "subset_1000", "subset_full"]


@dataclass(frozen=True)
class TrainConfig:
    model: Literal["roberta"]
    method: MethodName
    subset: SubsetName
    seed: int
    learning_rate: float
    batch_size: int
    epochs: int
    weight_decay: float = 0.0


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _load_model_config(_name: Literal["roberta"]) -> ModelConfig:
    return build_roberta_config()


def _device() -> torch.device:
    # mps... cuda...cpu (Apple Silicon, then NVIDIA, else CPU).
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def _binary_macro_scores(labels: np.ndarray, preds: np.ndarray) -> dict[str, float]:
    """Accuracy and macro-averaged precision, recall, F1 (binary SST-2)."""
    labels = np.asarray(labels).astype(np.int64)
    preds = np.asarray(preds).astype(np.int64)
    acc = float(accuracy_score(labels, preds))
    p, r, f1, _ = precision_recall_fscore_support(
        labels, preds, average="macro", zero_division=0
    )
    return {
        "accuracy": acc,
        "precision_macro": float(p),
        "recall_macro": float(r),
        "f1_macro": float(f1),
    }


def evaluate_prompt_mlm(
    cfg: TrainConfig,
    model_config: ModelConfig,
    train_ds_sub: Dataset,
    val_ds_raw: Dataset,
) -> dict[str, Any]:
    """MLM zero-shot: compare logits at ``[MASK]`` for verbalizer tokens (great vs terrible)."""
    set_seed(cfg.seed)
    tokenizer = build_tokenizer(model_config)
    model = build_mlm_model(model_config)
    device = _device()
    model.to(device)
    model.eval()

    pos_id, neg_id = verbalizer_token_ids(tokenizer)
    mask_id = tokenizer.mask_token_id
    if mask_id is None:
        raise ValueError("Tokenizer missing mask_token_id")

    sentences = val_ds_raw["sentence"]
    labels = val_ds_raw["label"]
    batch_size = cfg.batch_size
    all_preds: list[int] = []
    all_labels: list[int] = []

    start_eval = time.time()
    with torch.inference_mode():
        for i in range(0, len(sentences), batch_size):
            batch_sents = sentences[i : i + batch_size]
            batch_labels = labels[i : i + batch_size]
            texts = [prompt_text(s, tokenizer) for s in batch_sents]
            enc = tokenizer(
                texts,
                padding="max_length",
                truncation=True,
                max_length=model_config.max_length,
                return_tensors="pt",
            )
            enc = {k: v.to(device) for k, v in enc.items()}
            logits = model(**enc).logits
            input_ids = enc["input_ids"]
            bsz = input_ids.shape[0]
            for b in range(bsz):
                row = input_ids[b]
                mask_positions = (row == mask_id).nonzero(as_tuple=False)
                if mask_positions.numel() == 0:
                    continue
                mid = int(mask_positions[0, 0].item())
                token_logits = logits[b, mid]
                score_pos = float(token_logits[pos_id].item())
                score_neg = float(token_logits[neg_id].item())
                # Higher logit = more likely masked token under MLM.
                pred = 1 if score_pos > score_neg else 0
                all_preds.append(pred)
                all_labels.append(int(batch_labels[b]))

    eval_time = time.time() - start_eval
    if not all_labels:
        scores = {
            "accuracy": 0.0,
            "precision_macro": 0.0,
            "recall_macro": 0.0,
            "f1_macro": 0.0,
        }
    else:
        scores = _binary_macro_scores(
            np.array(all_labels), np.array(all_preds)
        )
    return {
        **scores,
        "train_time_sec": 0.0,
        "eval_time_sec": eval_time,
        "num_train_examples": len(train_ds_sub),
    }


def train_and_evaluate(cfg: TrainConfig) -> dict[str, Any]:
    set_seed(cfg.seed)

    ds = load_sst2()
    train_ds_raw = ds["train"]
    val_ds_raw = ds["validation"]

    # Which train rows belong to each subset is fixed in JSON; cfg.seed is for RNG only.
    index_path = Path("data/subsets/sst2_indices_seed42.json")
    index_map = load_subset_indices(index_path)
    indices = index_map[cfg.subset]
    train_ds_sub = select_train_subset(train_ds_raw, indices)

    model_config = _load_model_config(cfg.model)

    if cfg.method == "prompt":
        # No Trainer; MLM forward on val only (train_time_sec left 0; eval_time_sec set below).
        return evaluate_prompt_mlm(cfg, model_config, train_ds_sub, val_ds_raw)

    tokenizer = build_tokenizer(model_config)

    tokenized_train = train_ds_sub.map(
        lambda batch: tokenizer(
            batch["sentence"],
            padding="max_length",
            truncation=True,
            max_length=model_config.max_length,
        ),
        batched=True,
    )
    tokenized_val = val_ds_raw.map(
        lambda batch: tokenizer(
            batch["sentence"],
            padding="max_length",
            truncation=True,
            max_length=model_config.max_length,
        ),
        batched=True,
    )

    tokenized_train = tokenized_train.rename_column("label", "labels")
    tokenized_val = tokenized_val.rename_column("label", "labels")
    tokenized_train.set_format("torch", columns=["input_ids", "attention_mask", "labels"])
    tokenized_val.set_format("torch", columns=["input_ids", "attention_mask", "labels"])

    model = build_sequence_model(model_config, cfg.method)

    if cfg.method == "frozen":
        # Train only the head; encoder stays in eval mode (no dropout in the frozen stack).
        def _roberta_eval_before_forward(module: torch.nn.Module, *_args: object) -> None:
            module.eval()

        model.roberta.register_forward_pre_hook(_roberta_eval_before_forward)

    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        preds = np.argmax(logits, axis=-1)
        return _binary_macro_scores(labels, preds)

    training_args = TrainingArguments(
        output_dir="outputs/tmp",
        num_train_epochs=cfg.epochs,
        per_device_train_batch_size=cfg.batch_size,
        per_device_eval_batch_size=cfg.batch_size,
        learning_rate=cfg.learning_rate,
        weight_decay=cfg.weight_decay,
        eval_strategy="epoch",
        logging_strategy="epoch",
        # Epoch checkpoints so ``load_best_model_at_end`` can restore peak eval (not last epoch).
        save_strategy="epoch",
        save_total_limit=max(4, cfg.epochs),
        load_best_model_at_end=True,
        metric_for_best_model="eval_accuracy",
        greater_is_better=True,
        seed=cfg.seed,
        report_to=[],
    )

    # Frozen encoder has requires_grad False; only the head is optimized.
    optimizer = torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad),
        lr=cfg.learning_rate,
        weight_decay=cfg.weight_decay,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_train,
        eval_dataset=tokenized_val,
        data_collator=data_collator,
        processing_class=tokenizer,
        compute_metrics=compute_metrics,
        optimizers=(optimizer, None),
    )

    start = time.time()
    trainer.train()
    train_time = time.time() - start

    eval_metrics = trainer.evaluate()
    out: dict[str, Any] = {
        "accuracy": float(eval_metrics.get("eval_accuracy", 0.0)),
        "precision_macro": float(eval_metrics.get("eval_precision_macro", 0.0)),
        "recall_macro": float(eval_metrics.get("eval_recall_macro", 0.0)),
        "f1_macro": float(eval_metrics.get("eval_f1_macro", 0.0)),
        "train_time_sec": float(train_time),
        "num_train_examples": len(train_ds_sub),
    }
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Train/eval: fine_tune, frozen, or prompt (MLM zero-shot).")
    parser.add_argument("--model", choices=["roberta"], default="roberta")
    parser.add_argument("--method", choices=["fine_tune", "frozen", "prompt"], default="fine_tune")
    parser.add_argument(
        "--subset",
        choices=["subset_100", "subset_500", "subset_1000", "subset_full"],
        default="subset_100",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    args = parser.parse_args()

    cfg = TrainConfig(
        model=args.model,
        method=args.method,  # type: ignore[arg-type]
        subset=args.subset,  # type: ignore[arg-type]
        seed=args.seed,
        learning_rate=args.learning_rate,
        batch_size=args.batch_size,
        epochs=args.epochs,
        weight_decay=args.weight_decay,
    )

    metrics = train_and_evaluate(cfg)
    et = metrics.get("eval_time_sec")
    extra = f" eval_sec={et:.1f}" if et is not None else ""
    print(
        f"model={cfg.model} method={cfg.method} subset={cfg.subset} seed={cfg.seed} "
        f"acc={metrics['accuracy']:.4f} f1_macro={metrics.get('f1_macro', float('nan')):.4f} "
        f"time_sec={metrics['train_time_sec']:.1f}{extra}"
    )


if __name__ == "__main__":
    main()
