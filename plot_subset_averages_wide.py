#!/usr/bin/env python3
"""Line chart: mean accuracy vs training subset from ``subset_averages_wide.csv``.

Grouped bars for the same table: ``plot_subset_averages_bars.py``. DistilBERT prompt has one
validation accuracy copied into every subset column in the aggregate step, so that line is flat.

Requires matplotlib. Default output: ``figures/subset_averages_wide.png``.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DEFAULT_CSV = ROOT / "subset_averages_wide.csv"
DEFAULT_OUT = ROOT / "figures" / "subset_averages_wide.png"

# Ordinal x: 100 → 500 → 1000 → full train.
X_POS = (0, 1, 2, 3)
X_LABELS = ("100", "500", "1000", "full")
COLS = ("subset_100", "subset_500", "subset_1000", "subset_full")
SIZES = X_LABELS  # alias for plot_subset_averages_bars tick labels

METHOD_LABEL = {
    "fine_tune": "Fine-tune",
    "frozen": "Frozen",
    "prompt": "Prompt",
}


def series_label(model: str, method: str) -> str:
    m = "RoBERTa" if model == "roberta" else "DistilBERT"
    return f"{m} · {METHOD_LABEL.get(method, method)}"


def load_wide(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_png(rows: list[dict[str, str]], path: Path, dpi: int) -> None:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8.2, 4.6), layout="constrained")
    cmap = plt.get_cmap("tab10")
    for i, row in enumerate(rows):
        ys = [float(row[c]) for c in COLS]
        ax.plot(
            X_POS,
            ys,
            marker="o",
            linewidth=2,
            markersize=7,
            color=cmap(i % 10),
            label=series_label(row["model"], row["method"]),
        )

    ax.set_xlabel("Training examples (subset size)")
    ax.set_ylabel("Accuracy (mean over seeds)")
    ax.set_title("Adaptation strategies vs subset size")
    ax.set_xticks(X_POS)
    ax.set_xticklabels(list(X_LABELS))
    ax.set_ylim(0.45, 0.95)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(
        loc="center left",
        bbox_to_anchor=(1.02, 0.5),
        fontsize=8,
        frameon=False,
        borderaxespad=0,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--csv",
        type=Path,
        default=DEFAULT_CSV,
        help=f"Wide averages CSV (default: {DEFAULT_CSV})",
    )
    p.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help=f"PNG output path (default: {DEFAULT_OUT})",
    )
    p.add_argument("--dpi", type=int, default=150, help="PNG DPI (default: 150)")
    args = p.parse_args()

    rows = load_wide(args.csv)
    if not rows:
        raise SystemExit(f"No rows in {args.csv}")

    target = args.output if args.output is not None else DEFAULT_OUT
    if target.suffix.lower() != ".png":
        target = target.with_suffix(".png")

    try:
        write_png(rows, target, args.dpi)
    except ImportError:
        print(
            "matplotlib is required. Install with: pip install matplotlib",
            file=sys.stderr,
        )
        sys.exit(1)

    print(f"Wrote {target}")


if __name__ == "__main__":
    main()
