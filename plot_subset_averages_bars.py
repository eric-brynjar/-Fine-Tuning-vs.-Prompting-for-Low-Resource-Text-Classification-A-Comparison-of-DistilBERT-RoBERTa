#!/usr/bin/env python3
"""Grouped bars: mean accuracy vs training subset (same wide CSV as ``plot_subset_averages_wide``).

Requires matplotlib. Default output: ``figures/subset_averages_bars.png``.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from plot_subset_averages_wide import (
    COLS,
    DEFAULT_CSV,
    ROOT,
    SIZES,
    load_wide,
    series_label,
)

DEFAULT_OUT = ROOT / "figures" / "subset_averages_bars.png"

# fine_tune = darkest, frozen = mid, prompt = lightest (red vs green family by encoder).
DISTILBERT_SHADES = ("#7f1d1d", "#dc2626", "#fca5a5")
ROBERTA_SHADES = ("#14532d", "#16a34a", "#86efac")
METHOD_SHADE_INDEX = {"fine_tune": 0, "frozen": 1, "prompt": 2}


def bar_fill_colors(rows: list[dict[str, str]]) -> list[str]:
    colors: list[str] = []
    for row in rows:
        idx = METHOD_SHADE_INDEX.get(row.get("method", ""), 0) % 3
        if row.get("model") == "distilbert":
            colors.append(DISTILBERT_SHADES[idx])
        else:
            colors.append(ROBERTA_SHADES[idx])
    return colors

BAR_W_MPL = 0.10
GAP_INNER_MPL = 0.0
GAP_MODEL_MPL = 0.08


def bar_left_edges_mpl(rows: list[dict[str, str]]) -> tuple[list[float], float, float]:
    """Offsets and width in matplotlib units; cluster is centered on each x tick."""
    if not rows:
        return [], BAR_W_MPL, 0.0
    w = BAR_W_MPL
    edges: list[float] = []
    pos = 0.0
    for i, row in enumerate(rows):
        edges.append(pos)
        if i < len(rows) - 1:
            pos += w
            if row["model"] != rows[i + 1]["model"]:
                pos += GAP_MODEL_MPL
            else:
                pos += GAP_INNER_MPL
    total_width = edges[-1] + w
    shift = -total_width / 2
    left_edges = [e + shift for e in edges]
    return left_edges, w, total_width


def write_bars_png(rows: list[dict[str, str]], path: Path, dpi: int) -> None:
    import matplotlib.pyplot as plt
    import numpy as np

    x = np.arange(len(SIZES), dtype=float)
    left_edges, bar_w, _total_w = bar_left_edges_mpl(rows)

    fig, ax = plt.subplots(figsize=(10.5, 5.65), layout="constrained")
    fill_colors = bar_fill_colors(rows)

    containers = []
    for i, row in enumerate(rows):
        ys = [float(row[c]) for c in COLS]
        c = ax.bar(
            x + left_edges[i],
            ys,
            bar_w,
            label=series_label(row["model"], row["method"]),
            color=fill_colors[i],
            edgecolor="white",
            linewidth=0.4,
        )
        containers.append(c)

    ax.set_xlabel("Training examples (subset size)")
    ax.set_ylabel("Accuracy (mean over seeds)")
    ax.set_title("Mean accuracy by training subset size")
    ax.set_xticks(x)
    ax.set_xticklabels([str(s) for s in SIZES])
    ax.set_ylim(0.45, 0.95)
    ax.grid(True, axis="y", linestyle="--", alpha=0.35)

    db_i = [i for i, r in enumerate(rows) if r.get("model") == "distilbert"]
    rb_i = [i for i, r in enumerate(rows) if r.get("model") == "roberta"]
    h_db = [containers[i] for i in db_i]
    l_db = [series_label(rows[i]["model"], rows[i]["method"]) for i in db_i]
    h_rb = [containers[i] for i in rb_i]
    l_rb = [series_label(rows[i]["model"], rows[i]["method"]) for i in rb_i]

    leg_db = ax.legend(
        h_db,
        l_db,
        title="DistilBERT",
        loc="upper center",
        bbox_to_anchor=(0.28, -0.11),
        ncol=1,
        fontsize=8,
        frameon=False,
        title_fontsize=9,
        labelspacing=0.65,
        handlelength=1.15,
        borderaxespad=0.0,
    )
    ax.add_artist(leg_db)
    ax.legend(
        h_rb,
        l_rb,
        title="RoBERTa",
        loc="upper center",
        bbox_to_anchor=(0.72, -0.11),
        ncol=1,
        fontsize=8,
        frameon=False,
        title_fontsize=9,
        labelspacing=0.65,
        handlelength=1.15,
        borderaxespad=0.0,
    )

    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--csv", type=Path, default=DEFAULT_CSV)
    p.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help=f"PNG output path (default: {DEFAULT_OUT})",
    )
    p.add_argument("--dpi", type=int, default=150)
    args = p.parse_args()

    rows = load_wide(args.csv)
    if not rows:
        raise SystemExit(f"No rows in {args.csv}")

    target = args.output if args.output is not None else DEFAULT_OUT
    if target.suffix.lower() != ".png":
        target = target.with_suffix(".png")

    try:
        write_bars_png(rows, target, args.dpi)
    except ImportError:
        print(
            "matplotlib is required. Install with: pip install matplotlib",
            file=sys.stderr,
        )
        sys.exit(1)

    print(f"Wrote {target}")


if __name__ == "__main__":
    main()
