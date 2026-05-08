#!/usr/bin/env python3
"""Roll up experiment CSVs into average accuracy (and std) for plotting.

What it does:
  - Read each row from `roberta_results.csv` and `distilbert_results.csv`.
  - For every combo of model, method, and training subset size, average accuracy
    across the three random seeds (0, 42, 1337).
  - Write two files:
      `subset_averages.csv` — one row per combo (long format, good for tables).
      `subset_averages_wide.csv` — one row per model+method, with a column per
      subset size (100, 500, 1000, full), good (line/bar charts)

Special case: DistilBERT “prompt” only has one validation score in the CSV (no seeds).
  We copy that same number into every subset column so the prompt line is flat on plots.

Usage:
  python aggregate_subset_results.py
"""
from __future__ import annotations

import csv
import statistics
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
# Final run tables produced by `experiments.py` and `distilbert_experiment.py`
INPUT_FILES = [ROOT / "roberta_results.csv", ROOT / "distilbert_results.csv"]
# Training sizes we report (nested prefixes of the shuffled train split; full = all train)
SUBSETS = ("subset_100", "subset_500", "subset_1000", "subset_full")
# How to order methods when sorting rows
METHOD_ORDER = ["fine_tune", "frozen", "prompt"]


def load_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main() -> None:
    # Map (model, method, subset_name) -> list of accuracies, one per seed
    keyed: dict[tuple[str, str, str], list[float]] = defaultdict(list)

    for path in INPUT_FILES:
        for r in load_rows(path):
            subset = (r.get("subset") or "").strip()
            method = (r.get("method") or "").strip()
            seed = (r.get("seed") or "").strip()
            acc_s = (r.get("accuracy") or "").strip()
            if not acc_s or subset not in SUBSETS:
                continue
            # Skip rows without a numeric seed (e.g. prompt-only rows handled below)
            if seed in ("", "NA") or not seed.isdigit():
                continue
            keyed[(r["model"], method, subset)].append(float(acc_s))

    def method_key(m: str) -> int:
        return METHOD_ORDER.index(m) if m in METHOD_ORDER else 99

    # One summary row per (model, method, subset): mean and std over seeds
    agg: list[dict[str, object]] = []
    for key in sorted(keyed.keys(), key=lambda x: (x[0], method_key(x[1]), x[2])):
        model, method, subset = key
        accs = keyed[key]
        agg.append(
            {
                "model": model,
                "method": method,
                "subset": subset,
                "n_seeds": len(accs),
                "accuracy_mean": statistics.mean(accs),
                "accuracy_std": statistics.stdev(accs) if len(accs) > 1 else 0.0,
            }
        )

    # DistilBERT prompt: a single dev accuracy, no seed sweep — replicate for each subset column
    distilbert_prompt_acc: float | None = None
    for path in INPUT_FILES:
        for r in load_rows(path):
            if r.get("model") != "distilbert" or r.get("method") != "prompt":
                continue
            if (r.get("subset") or "").strip() == "validation_only":
                distilbert_prompt_acc = float(r["accuracy"])
                break
        if distilbert_prompt_acc is not None:
            break
    if distilbert_prompt_acc is not None:
        for sub in SUBSETS:
            agg.append(
                {
                    "model": "distilbert",
                    "method": "prompt",
                    "subset": sub,
                    "n_seeds": 1,
                    "accuracy_mean": distilbert_prompt_acc,
                    "accuracy_std": 0.0,
                }
            )

    def subset_order(s: str) -> int:
        return SUBSETS.index(s) if s in SUBSETS else 99

    agg.sort(
        key=lambda r: (
            str(r["model"]),
            method_key(str(r["method"])),
            subset_order(str(r["subset"])),
        )
    )

    # Long CSV: easy to read row-by-row
    long_path = ROOT / "subset_averages.csv"
    fields = ["model", "method", "subset", "n_seeds", "accuracy_mean", "accuracy_std"]
    with long_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for row in agg:
            w.writerow(
                {
                    **{k: row[k] for k in ("model", "method", "subset", "n_seeds")},
                    "accuracy_mean": f"{row['accuracy_mean']:.6f}",
                    "accuracy_std": f"{row['accuracy_std']:.6f}",
                }
            )

    # Wide CSV: one column per subset size (for plotting scripts)
    wide_map: dict[tuple[str, str], dict[str, float]] = defaultdict(dict)
    for row in agg:
        if row["subset"] not in SUBSETS:
            continue
        wide_map[(str(row["model"]), str(row["method"]))][str(row["subset"])] = float(
            row["accuracy_mean"]
        )

    wide_rows = []
    for (model, method) in sorted(wide_map.keys(), key=lambda x: (x[0], method_key(x[1]))):
        m = wide_map[(model, method)]
        wide_rows.append(
            {
                "model": model,
                "method": method,
                "subset_100": f"{m['subset_100']:.6f}",
                "subset_500": f"{m['subset_500']:.6f}",
                "subset_1000": f"{m['subset_1000']:.6f}",
                "subset_full": f"{m['subset_full']:.6f}",
            }
        )

    wide_path = ROOT / "subset_averages_wide.csv"
    with wide_path.open("w", newline="", encoding="utf-8") as f:
        wf = csv.DictWriter(
            f,
            fieldnames=[
                "model",
                "method",
                "subset_100",
                "subset_500",
                "subset_1000",
                "subset_full",
            ],
        )
        wf.writeheader()
        wf.writerows(wide_rows)

    print(f"Wrote {long_path} ({len(agg)} rows)")
    print(f"Wrote {wide_path} ({len(wide_rows)} rows)")


if __name__ == "__main__":
    main()
