"""DistilBERT on SST-2: same train subsets as RoBERTa (`data/subsets/sst2_indices_seed42.json`).

CLI: `python distilbert_experiment.py`  
Or: `python experiments.py distilbert` (same grid helper).
"""
from __future__ import annotations

import argparse
import os
import random
import time
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from transformers import (
    AutoModelForMaskedLM,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
)

from data import load_sst2, load_subset_indices, select_train_subset

# Set DISTILBERT_FORCE_CPU=1 to force CPU (optional).
if os.environ.get("DISTILBERT_FORCE_CPU", "").lower() in ("1", "true", "yes"):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

ROOT = Path(__file__).resolve().parent
SUBSET_INDEX_PATH = ROOT / "data" / "subsets" / "sst2_indices_seed42.json"

PROMPT = "This movie was [MASK]. {sentence}"
MAX_LENGTH = 128
LEARNING_RATE = 2e-5
BATCH_SIZE = 16
EPOCHS = 3


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def size_to_subset_name(size: int | str) -> str:
    if size in (100, "100"):
        return "subset_100"
    if size in (500, "500"):
        return "subset_500"
    if size in (1000, "1000"):
        return "subset_1000"
    if size in ("full", "subset_full"):
        return "subset_full"
    raise ValueError(f"Unsupported subset size: {size}")


def load_sst2_subset(size: int | str):
    ds = load_sst2()
    train_ds = ds["train"]
    val_ds = ds["validation"]
    subset_map = load_subset_indices(SUBSET_INDEX_PATH)
    subset_name = size_to_subset_name(size)
    train = select_train_subset(train_ds, subset_map[subset_name])
    return train, val_ds, subset_name


def build_fine_tune_model():
    return AutoModelForSequenceClassification.from_pretrained(
        "distilbert-base-uncased",
        num_labels=2,
    )


def build_frozen_encoder():
    model = AutoModelForSequenceClassification.from_pretrained(
        "distilbert-base-uncased",
        num_labels=2,
    )
    for param in model.distilbert.parameters():
        param.requires_grad = False
    return model


def build_prompt_model():
    return AutoModelForMaskedLM.from_pretrained("distilbert-base-uncased")


def compute_prompt_prediction(logits, mask_index, tokenizer):
    # At [MASK]: compare softmax probs for "terrible" vs "great" (RoBERTa code uses raw logits).
    probs = torch.softmax(logits[mask_index], dim=-1)
    terrible_id = tokenizer.convert_tokens_to_ids("terrible")
    great_id = tokenizer.convert_tokens_to_ids("great")
    score = torch.tensor(
        [
            probs[terrible_id],
            probs[great_id],
        ]
    )
    return score.argmax().item()


def run_prompt_zeroshot(model, dataset, tokenizer):
    model.eval()
    predictions = []
    gold = []
    start_eval = time.perf_counter()

    for example in dataset:
        text = PROMPT.format(sentence=example["sentence"]).replace(
            "[MASK]", tokenizer.mask_token
        )
        inputs = tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            padding="max_length",
            max_length=MAX_LENGTH,
        )
        with torch.no_grad():
            outputs = model(**inputs)
        logits = outputs.logits[0]
        input_ids = inputs["input_ids"][0].tolist()
        if tokenizer.mask_token_id not in input_ids:
            continue
        mask_index = input_ids.index(tokenizer.mask_token_id)
        pred = compute_prompt_prediction(logits, mask_index, tokenizer)
        predictions.append(pred)
        gold.append(example["label"])

    eval_time = time.perf_counter() - start_eval
    accuracy = accuracy_score(gold, predictions)
    precision, recall, f1, _ = precision_recall_fscore_support(
        gold,
        predictions,
        average="macro",
        zero_division=0,
    )
    return {
        "eval_accuracy": accuracy,
        "eval_precision_macro": precision,
        "eval_recall_macro": recall,
        "eval_f1_macro": f1,
        "train_time_sec": 0.0,
        "eval_time_sec": eval_time,
    }


def tokenize(example, tokenizer):
    return tokenizer(
        example["sentence"],
        truncation=True,
        padding="max_length",
        max_length=MAX_LENGTH,
    )


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    accuracy = accuracy_score(labels, preds)
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels,
        preds,
        average="macro",
        zero_division=0,
    )
    return {
        "accuracy": accuracy,
        "precision_macro": precision,
        "recall_macro": recall,
        "f1_macro": f1,
    }


def train_model(model, train, val):
    # Train all epochs, then evaluate once (no per-epoch eval or best-checkpoint reload).
    args = TrainingArguments(
        output_dir=str(ROOT / "outputs" / "distilbert_tmp"),
        learning_rate=LEARNING_RATE,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE,
        gradient_accumulation_steps=2,
        num_train_epochs=EPOCHS,
        eval_strategy="no",
        save_strategy="no",
        report_to=[],
    )
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train,
        eval_dataset=val,
        compute_metrics=compute_metrics,
    )
    start_train = time.perf_counter()
    trainer.train()
    train_time = time.perf_counter() - start_train
    start_eval = time.perf_counter()
    metrics = trainer.evaluate()
    eval_time = time.perf_counter() - start_eval
    metrics["train_time_sec"] = train_time
    metrics["eval_time_sec"] = eval_time
    return metrics


def run_experiment(method: str, size, seed: int):
    set_seed(seed)
    tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")
    train, val, subset_name = load_sst2_subset(size)

    if method == "fine_tune":
        model = build_fine_tune_model()
        train = train.map(lambda x: tokenize(x, tokenizer), batched=True)
        val = val.map(lambda x: tokenize(x, tokenizer), batched=True)
        train = train.rename_column("label", "labels")
        val = val.rename_column("label", "labels")
        train.set_format(
            type="torch",
            columns=["input_ids", "attention_mask", "labels"],
        )
        val.set_format(
            type="torch",
            columns=["input_ids", "attention_mask", "labels"],
        )
        metrics = train_model(model, train, val)
        return metrics, subset_name

    if method == "frozen":
        model = build_frozen_encoder()
        train = train.map(lambda x: tokenize(x, tokenizer), batched=True)
        val = val.map(lambda x: tokenize(x, tokenizer), batched=True)
        train = train.rename_column("label", "labels")
        val = val.rename_column("label", "labels")
        train.set_format(
            type="torch",
            columns=["input_ids", "attention_mask", "labels"],
        )
        val.set_format(
            type="torch",
            columns=["input_ids", "attention_mask", "labels"],
        )
        metrics = train_model(model, train, val)
        return metrics, subset_name

    if method == "prompt":
        model = build_prompt_model()
        metrics = run_prompt_zeroshot(model, val, tokenizer)
        return metrics, subset_name

    raise ValueError("Unknown method")


def _coerce_sizes(sizes: Sequence[int | str] | None) -> list[int | str]:
    if sizes is None:
        return [100, 500, 1000]
    out: list[int | str] = []
    for s in sizes:
        if isinstance(s, int):
            out.append(s)
            continue
        sl = str(s).strip().lower()
        if sl == "full":
            out.append("full")
        else:
            out.append(int(sl, 10))
    return out


def _data_size_csv(size: int | str, subset_name: str) -> int | str:
    if subset_name == "subset_full":
        return "full"
    if isinstance(size, int):
        return size
    if str(size).lower() == "full":
        return "full"
    return int(size)


def run_distilbert_grid(
    output_csv: Path | None = None,
    *,
    methods: Sequence[str] | None = None,
    sizes: Sequence[int | str] | None = None,
    seeds: Sequence[int] | None = None,
    run_tag: str = "",
    append: bool = False,
) -> Path:
    """Run many DistilBERT jobs and write one CSV.

    Default grid: fine_tune + frozen on 100/500/1000 × seeds 0,42,1337, plus one prompt run
    on the dev set. Pass ``methods`` / ``sizes`` / ``seeds`` to narrow it.
    ``run_tag`` adds an extra column on each row if you need a label (e.g. reruns).
    """
    out = output_csv or (ROOT / "distilbert_results.csv")
    method_list = list(methods) if methods is not None else ["fine_tune", "frozen", "prompt"]
    dataset_sizes = _coerce_sizes(sizes)
    seed_list = list(seeds) if seeds is not None else [0, 42, 1337]

    results: list[dict] = []

    for method in method_list:
        if method == "prompt":
            print("\nRunning: prompt | size=NA | seed=NA")
            # Subset size/seed unused; prompt only runs on full dev set.
            metrics, _ = run_experiment(method, 100, 0)
            result_row: dict = {
                "model": "distilbert",
                "method": method,
                "subset": "validation_only",
                "data_size": "NA",
                "seed": "NA",
                "learning_rate": "",
                "accuracy": metrics.get("eval_accuracy"),
                "precision_macro": metrics.get("eval_precision_macro"),
                "recall_macro": metrics.get("eval_recall_macro"),
                "f1_macro": metrics.get("eval_f1_macro"),
                "train_time_sec": metrics.get("train_time_sec"),
                "eval_time_sec": metrics.get("eval_time_sec"),
            }
            if run_tag:
                result_row["run_tag"] = run_tag
            print(result_row)
            results.append(result_row)
        else:
            for size in dataset_sizes:
                for seed in seed_list:
                    print(f"\nRunning: {method} | size={size} | seed={seed}")
                    metrics, subset_name = run_experiment(method, size, seed)
                    ds_csv = _data_size_csv(size, subset_name)
                    result_row = {
                        "model": "distilbert",
                        "method": method,
                        "subset": subset_name,
                        "data_size": ds_csv,
                        "seed": seed,
                        "learning_rate": LEARNING_RATE,
                        "accuracy": metrics.get("eval_accuracy"),
                        "precision_macro": metrics.get("eval_precision_macro"),
                        "recall_macro": metrics.get("eval_recall_macro"),
                        "f1_macro": metrics.get("eval_f1_macro"),
                        "train_time_sec": metrics.get("train_time_sec"),
                        "eval_time_sec": metrics.get("eval_time_sec"),
                    }
                    if run_tag:
                        result_row["run_tag"] = run_tag
                    print(result_row)
                    results.append(result_row)

    new_df = pd.DataFrame(results)
    out.parent.mkdir(parents=True, exist_ok=True)
    if append and out.is_file():
        old = pd.read_csv(out)
        df = pd.concat([old, new_df], ignore_index=True, sort=False)
    else:
        df = new_df
    df.to_csv(out, index=False)
    print(f"\nSaved results to {out} ({len(results)} new run(s))")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="DistilBERT SST-2 grid (partner experiment)")
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=ROOT / "distilbert_results.csv",
        help="Where to write results CSV",
    )
    parser.add_argument(
        "--methods",
        nargs="+",
        choices=("fine_tune", "frozen", "prompt"),
        default=None,
        metavar="METHOD",
        help="Methods to run (default: fine_tune frozen prompt). Example: fine_tune frozen",
    )
    parser.add_argument(
        "--sizes",
        nargs="+",
        default=None,
        metavar="SIZE",
        help="Train sizes for fine_tune/frozen: 100 500 1000 full (default: 100 500 1000)",
    )
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=None,
        metavar="SEED",
        help="Seeds for supervised runs (default: 0 42 1337). Ignored for prompt.",
    )
    parser.add_argument(
        "--run-tag",
        default="",
        help="Optional label stored in column run_tag on each new row (e.g. full_train)",
    )
    parser.add_argument(
        "--append",
        action="store_true",
        help="Append new rows to existing CSV instead of replacing the file",
    )
    args = parser.parse_args()
    run_distilbert_grid(
        args.output,
        methods=args.methods,
        sizes=args.sizes,
        seeds=args.seeds,
        run_tag=(args.run_tag or "").strip(),
        append=args.append,
    )


if __name__ == "__main__":
    main()
