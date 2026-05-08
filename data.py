from __future__ import annotations

import argparse
import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Literal

import numpy as np
from datasets import Dataset, DatasetDict, load_dataset

SUBSET_SEED = 42
DEFAULT_SUBSET_SIZES = (100, 500, 1000)


@dataclass(frozen=True)
class SubsetSpec:
    name: str
    size: int | Literal["full"]


def load_sst2() -> DatasetDict:
    """Load SST-2 from GLUE. Dev set stays as-is; we only subsample train later."""
    return load_dataset("glue", "sst2")


def _shuffled_indices(n: int, seed: int) -> list[int]:
    rng = random.Random(seed)
    idx = list(range(n))
    rng.shuffle(idx)
    return idx


def build_subset_index_map(
    train_size: int,
    subset_sizes: Iterable[int] = DEFAULT_SUBSET_SIZES,
    *,
    seed: int = SUBSET_SEED,
) -> dict[str, list[int]]:
    """Shuffle train row indices once (fixed seed), then take first 100, 500, 1000, or all.

    Keys like `subset_500` point to row indices in the original train split.
    """
    order = _shuffled_indices(train_size, seed)
    out: dict[str, list[int]] = {}
    for k in subset_sizes:
        if k > train_size:
            raise ValueError(f"subset size {k} > train size {train_size}")
        out[f"subset_{k}"] = order[:k]
    out["subset_full"] = order
    return out


def save_subset_indices(index_map: dict[str, list[int]], path: Path, *, seed: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "dataset": "glue/sst2",
        "seed": seed,
        "subsets": {k: v for k, v in index_map.items()},
    }
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def load_subset_indices(path: Path) -> dict[str, list[int]]:
    payload = json.loads(path.read_text())
    subsets = payload.get("subsets", {})
    if not isinstance(subsets, dict) or not subsets:
        raise ValueError(f"Invalid subset index file: {path}")
    return {str(k): list(v) for k, v in subsets.items()}


def select_train_subset(train_ds: Dataset, indices: list[int]) -> Dataset:
    return train_ds.select(indices)


def label_distribution(ds: Dataset) -> dict[int, int]:
    labels = np.asarray(ds["label"], dtype=int)
    unique, counts = np.unique(labels, return_counts=True)
    return {int(k): int(v) for k, v in zip(unique, counts)}


def main() -> None:
    parser = argparse.ArgumentParser(description="SST-2 loading and subset utilities")
    parser.add_argument(
        "--write-subsets",
        action="store_true",
        help="Create and write deterministic subset indices to disk.",
    )
    parser.add_argument(
        "--subsets-path",
        type=Path,
        default=Path("data/subsets/sst2_indices_seed42.json"),
        help="Where to read/write subset indices JSON.",
    )
    parser.add_argument(
        "--print-stats",
        action="store_true",
        help="Print dataset sizes and label distributions for each subset.",
    )
    parser.add_argument("--seed", type=int, default=SUBSET_SEED)
    args = parser.parse_args()

    ds = load_sst2()
    train_ds = ds["train"]
    val_ds = ds["validation"]

    if args.write_subsets:
        index_map = build_subset_index_map(
            len(train_ds), DEFAULT_SUBSET_SIZES, seed=args.seed
        )
        save_subset_indices(index_map, args.subsets_path, seed=args.seed)

    if args.print_stats:
        index_map = load_subset_indices(args.subsets_path)
        print(f"train={len(train_ds)} val={len(val_ds)}")
        for name in ["subset_100", "subset_500", "subset_1000", "subset_full"]:
            idxs = index_map[name]
            sub = select_train_subset(train_ds, idxs)
            dist = label_distribution(sub)
            print(f"{name}: n={len(sub)} label_dist={dist}")


if __name__ == "__main__":
    main()

