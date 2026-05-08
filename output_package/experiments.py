"""RoBERTa SST-2 experiments: tune learning rates, run the full method×subset×seed grid, optional aggregate/plot.

Also exposes `distilbert` to delegate to `distilbert_experiment.run_distilbert_grid`.
Main CSV default: `results.csv`; tuning output: `outputs/roberta_tuned.json`.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from train import TrainConfig, train_and_evaluate


OUTPUT_DIR = Path("outputs")
RESULTS_CSV = Path("results.csv")
DISTILBERT_RESULTS_CSV = Path("distilbert_results.csv")
TUNED_JSON = OUTPUT_DIR / "roberta_tuned.json"

SUBSETS = ["subset_100", "subset_500", "subset_1000", "subset_full"]
SEEDS = [0, 42, 1337]
METHODS = ["fine_tune", "frozen", "prompt"]

TUNE_SUBSET = "subset_500"
TUNE_SEED = 42
TUNE_EPOCHS = 3
TUNE_BATCH = 16

LR_GRID_FINE = [1e-5, 2e-5, 5e-5]
LR_GRID_FROZEN = [1e-5, 2e-5, 5e-5, 1e-4, 5e-4, 1e-3]

# Column order for appending rows to results CSV (must stay fixed).
RESULT_COLUMNS = [
    "model",
    "method",
    "subset",
    "data_size",
    "seed",
    "learning_rate",
    "accuracy",
    "precision_macro",
    "recall_macro",
    "f1_macro",
    "train_time_sec",
    "eval_time_sec",
]


def _init_results_csv(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(columns=RESULT_COLUMNS).to_csv(path, index=False)


def _append_result_row(path: Path, row: dict) -> None:
    pd.DataFrame([row], columns=RESULT_COLUMNS).to_csv(
        path, mode="a", header=False, index=False
    )


def _completed_keys(path: Path) -> set[tuple[str, str, int]]:
    """Which (method, subset, seed) runs are already logged — used with --resume."""
    if not path.is_file():
        return set()
    df = pd.read_csv(path)
    if df.empty or "method" not in df.columns:
        return set()
    keys: set[tuple[str, str, int]] = set()
    for _, r in df.iterrows():
        keys.add((str(r["method"]), str(r["subset"]), int(r["seed"])))
    return keys


def _prepare_results_csv(results_path: Path, *, resume: bool) -> set[tuple[str, str, int]]:
    """Fresh start: empty CSV. Otherwise with --resume, keep file and return keys to skip."""
    results_path.parent.mkdir(parents=True, exist_ok=True)
    if resume and results_path.is_file():
        df = pd.read_csv(results_path)
        if len(df) > 0:
            completed = _completed_keys(results_path)
            print(f"Resuming from {results_path} ({len(completed)} runs already saved).")
            return completed
    _init_results_csv(results_path)
    return set()


def _prompt_continue_next_run(n_done: int, n_total: int, results_path: Path) -> bool:
    """Interactive mode: wait for Enter between runs; q quits (CSV keeps partial progress)."""
    try:
        s = input(
            f"Saved {n_done}/{n_total} runs to {results_path}. "
            "Press Enter for the next run, or q to quit: "
        ).strip().lower()
    except EOFError:
        return False
    if s in ("q", "quit"):
        return False
    return True


def _subset_to_size_key(subset: str) -> str | int:
    if subset == "subset_full":
        return "full"
    return int(subset.replace("subset_", ""))


def tune_roberta(output_json: Path | None = None) -> dict:
    """Grid-search LR on subset_500 (seed 42) for fine_tune and frozen; prompt is not tuned."""
    best: dict = {"fine_tune": None, "frozen": None, "prompt": {}}

    for method, grid in [("fine_tune", LR_GRID_FINE), ("frozen", LR_GRID_FROZEN)]:
        best_acc = -1.0
        best_lr = grid[0]
        for lr in grid:
            cfg = TrainConfig(
                model="roberta",
                method=method,  # type: ignore[arg-type]
                subset=TUNE_SUBSET,  # type: ignore[arg-type]
                seed=TUNE_SEED,
                learning_rate=lr,
                batch_size=TUNE_BATCH,
                epochs=TUNE_EPOCHS,
                weight_decay=0.0,
            )
            m = train_and_evaluate(cfg)
            acc = float(m["accuracy"])
            print(f"[tune] {method} lr={lr} acc={acc:.4f}")
            if acc > best_acc:
                best_acc = acc
                best_lr = lr
        best[method] = {"learning_rate": best_lr, "val_accuracy_tune": best_acc}
        print(f"[tune] best {method}: lr={best_lr} acc={best_acc:.4f}")

    out = output_json or TUNED_JSON
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(best, indent=2) + "\n")
    print(f"Wrote {out}")
    return best


def load_tuned_or_defaults() -> dict:
    if TUNED_JSON.is_file():
        return json.loads(TUNED_JSON.read_text())
    return {
        "fine_tune": {"learning_rate": 2e-5},
        "frozen": {"learning_rate": 2e-5},
        "prompt": {},
    }


def run_grid(
    tuned: dict | None = None,
    *,
    results_path: Path = RESULTS_CSV,
    skip_tune: bool = False,
    interactive: bool = False,
    resume: bool = False,
) -> bool:
    if tuned is None:
        tuned = load_tuned_or_defaults() if skip_tune else tune_roberta()

    lr_ft = float(tuned["fine_tune"]["learning_rate"])
    lr_fr = float(tuned["frozen"]["learning_rate"])
    # Those two LRs are fixed for every subset×seed in the grid (prompt ignores LR).

    completed = _prepare_results_csv(results_path, resume=resume)
    n_total = len(METHODS) * len(SUBSETS) * len(SEEDS)
    if len(completed) >= n_total:
        print(f"Nothing to do: {results_path} already has {n_total} runs.")
        return True

    n_in_file = len(completed)
    for method in METHODS:
        lr = 0.0
        if method == "fine_tune":
            lr = lr_ft
        elif method == "frozen":
            lr = lr_fr
        for subset in SUBSETS:
            for seed in SEEDS:
                key = (method, subset, seed)
                if key in completed:
                    print(f"skip (already in csv): {method} {subset} seed={seed}")
                    continue

                cfg = TrainConfig(
                    model="roberta",
                    method=method,  # type: ignore[arg-type]
                    subset=subset,  # type: ignore[arg-type]
                    seed=seed,
                    learning_rate=lr if method != "prompt" else 0.0,
                    batch_size=TUNE_BATCH,
                    # Prompt path does not train; epochs value is unused (train.py ignores for prompt).
                    epochs=TUNE_EPOCHS if method != "prompt" else 1,
                    weight_decay=0.0,
                )
                m = train_and_evaluate(cfg)
                row = {
                    "model": "roberta",
                    "method": method,
                    "subset": subset,
                    "data_size": _subset_to_size_key(subset),
                    "seed": seed,
                    "learning_rate": lr if method != "prompt" else "",
                    "accuracy": m["accuracy"],
                    "precision_macro": m.get("precision_macro", ""),
                    "recall_macro": m.get("recall_macro", ""),
                    "f1_macro": m.get("f1_macro", ""),
                    "train_time_sec": m["train_time_sec"],
                    "eval_time_sec": m.get("eval_time_sec", ""),
                }
                _append_result_row(results_path, row)
                completed.add(key)
                n_in_file = len(completed)
                print(
                    f"{method} {subset} seed={seed} acc={m['accuracy']:.4f} "
                    f"train_t={m['train_time_sec']:.1f} ({n_in_file}/{n_total} saved)"
                )
                if interactive and n_in_file < n_total:
                    if not _prompt_continue_next_run(n_in_file, n_total, results_path):
                        print(
                            "Stopped early. Resume with:\n"
                            "  python3 experiments.py run --skip-tune --interactive --resume"
                        )
                        return False

    print(f"Finished {results_path} ({n_in_file} rows)")
    return True


def aggregate_results(csv_path: Path = RESULTS_CSV) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    if "method" not in df.columns:
        raise ValueError("Invalid CSV")
    df["accuracy"] = pd.to_numeric(df["accuracy"], errors="coerce")
    agg: dict[str, tuple[str, str]] = {
        "mean_acc": ("accuracy", "mean"),
        "std_acc": ("accuracy", "std"),
        "n": ("accuracy", "count"),
    }
    for col, prefix in (
        ("precision_macro", "prec"),
        ("recall_macro", "rec"),
        ("f1_macro", "f1"),
    ):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
            agg[f"mean_{prefix}"] = (col, "mean")
            agg[f"std_{prefix}"] = (col, "std")
    g = df.groupby(["method", "subset"], as_index=False).agg(**agg)
    g["std_acc"] = g["std_acc"].fillna(0.0)
    for c in g.columns:
        if c.startswith("std_") and c != "std_acc":
            g[c] = g[c].fillna(0.0)
    out = OUTPUT_DIR / "results_aggregate.csv"
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    g.to_csv(out, index=False)
    print(g)
    print(f"Wrote {out}")
    return g


def plot_accuracy(csv_path: Path = RESULTS_CSV) -> None:
    import matplotlib.pyplot as plt
    import seaborn as sns

    df = pd.read_csv(csv_path)
    order = ["subset_100", "subset_500", "subset_1000", "subset_full"]
    df = df[df["subset"].isin(order)]
    df["accuracy"] = pd.to_numeric(df["accuracy"], errors="coerce")
    summary = (
        df.groupby(["method", "subset"], as_index=False)
        .agg(mean_acc=("accuracy", "mean"))
    )
    summary["subset"] = pd.Categorical(
        summary["subset"], categories=order, ordered=True
    )
    summary = summary.sort_values(["method", "subset"])

    plt.figure(figsize=(8, 5))
    sns.lineplot(
        data=summary,
        x="subset",
        y="mean_acc",
        hue="method",
        marker="o",
        sort=False,
    )
    plt.xticks(rotation=15)
    plt.ylabel("Mean validation accuracy")
    plt.xlabel("Training subset")
    plt.tight_layout()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    fig_path = OUTPUT_DIR / "accuracy_by_subset.png"
    plt.savefig(fig_path, dpi=150)
    plt.close()
    print(f"Wrote {fig_path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "RoBERTa SST-2: tune LRs, run grid, aggregate, plot. "
            "Use `distilbert` for DistilBERT runs (see distilbert_experiment)."
        )
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_tune = sub.add_parser("tune", help="Tune LR on subset_500 for fine_tune and frozen.")
    p_tune.add_argument("--output-json", type=Path, default=TUNED_JSON)

    p_run = sub.add_parser(
        "run",
        help="Full method×subset×seed grid; tune first unless --skip-tune.",
    )
    p_run.add_argument("--skip-tune", action="store_true", help="Use outputs/roberta_tuned.json or defaults.")
    p_run.add_argument("--results", type=Path, default=RESULTS_CSV)
    p_run.add_argument(
        "--interactive",
        "-i",
        action="store_true",
        help="After each run, wait for Enter before the next (lets CPU cool; q to quit).",
    )
    p_run.add_argument(
        "--resume",
        action="store_true",
        help="Keep existing results.csv and only run missing (method, subset, seed) rows.",
    )

    p_agg = sub.add_parser("aggregate", help="Mean/std accuracy per method and subset.")
    p_agg.add_argument("--results", type=Path, default=RESULTS_CSV)

    p_plot = sub.add_parser("plot", help="Line plot of mean accuracy vs subset.")
    p_plot.add_argument("--results", type=Path, default=RESULTS_CSV)

    p_db = sub.add_parser(
        "distilbert",
        help="DistilBERT grid (default CSV: distilbert_results.csv; subset lists from data/).",
    )
    p_db.add_argument(
        "--output",
        "-o",
        type=Path,
        default=DISTILBERT_RESULTS_CSV,
        help="Output CSV path (default: distilbert_results.csv)",
    )
    p_db.add_argument(
        "--methods",
        nargs="+",
        choices=("fine_tune", "frozen", "prompt"),
        default=None,
        metavar="METHOD",
        help="Methods to run (default: fine_tune frozen prompt). Example: fine_tune frozen --sizes full",
    )
    p_db.add_argument(
        "--sizes",
        nargs="+",
        default=None,
        metavar="SIZE",
        help="Train sizes for fine_tune/frozen: 100 500 1000 full (default: 100 500 1000)",
    )
    p_db.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=None,
        metavar="SEED",
        help="Seeds for supervised runs (default: 0 42 1337)",
    )
    p_db.add_argument(
        "--run-tag",
        default="",
        help="Optional label in column run_tag on each new row (e.g. full_train)",
    )
    p_db.add_argument(
        "--append",
        action="store_true",
        help="Append new rows to existing CSV instead of replacing the file",
    )

    p_all = sub.add_parser("all", help="tune + run + aggregate + plot")
    p_all.add_argument(
        "--interactive",
        "-i",
        action="store_true",
        help="Same as run --interactive for the grid phase.",
    )
    p_all.add_argument(
        "--resume",
        action="store_true",
        help="Same as run --resume for the grid phase.",
    )

    args = parser.parse_args()

    if args.cmd == "tune":
        tune_roberta(output_json=getattr(args, "output_json", None))

    elif args.cmd == "run":
        run_grid(
            tuned=None,
            results_path=args.results,
            skip_tune=args.skip_tune,
            interactive=args.interactive,
            resume=args.resume,
        )

    elif args.cmd == "aggregate":
        aggregate_results(args.results)

    elif args.cmd == "plot":
        plot_accuracy(args.results)

    elif args.cmd == "distilbert":
        from distilbert_experiment import run_distilbert_grid

        run_distilbert_grid(
            args.output,
            methods=args.methods,
            sizes=args.sizes,
            seeds=args.seeds,
            run_tag=(args.run_tag or "").strip(),
            append=args.append,
        )

    elif args.cmd == "all":
        tune_roberta()
        tuned = json.loads(TUNED_JSON.read_text())
        grid_ok = run_grid(
            tuned=tuned,
            results_path=RESULTS_CSV,
            interactive=args.interactive,
            resume=args.resume,
        )
        if grid_ok:
            aggregate_results()
            plot_accuracy()
        else:
            print("Skipping aggregate/plot (grid did not complete).")


if __name__ == "__main__":
    main()
