## Submission note + how to run evaluation

### What happened

During our original runs, we computed evaluation metrics but did **not** save a dedicated “test outputs” artifact (e.g., `test_metrics.json` and/or `test_predictions.csv`) at run-time. We discovered the `output.zip` packaging requirement too late to re-run evaluation and regenerate clean, test-only artifacts before the deadline.

Also note: the included experiment scripts evaluate on the SST-2 **validation** split by default (they use the `validation` split as the evaluation set). The CSVs in this zip reflect those evaluation runs.

### What’s included in this `output.zip`

- Result CSVs from our runs:
  - `distilbert_results.csv`, `distilbert_results (1).csv`, `distilbert_results (2).csv`
  - `roberta_results.csv`
- Aggregation code: `aggregate_subset_results.py`
- plot scripts: `plot_subset_averages_bars.py`, `plot_subset_averages_wide.py`

Not included (by requirement):
- Any dataset files
- Any model checkpoints / large weights

### How to reproduce the reported summary numbers 

From the folder where you unzipped `output.zip`:

```bash
cd output_package
python3 aggregate_subset_results.py
```

This writes:
- `subset_averages.csv`
- `subset_averages_wide.csv`

### How to reproduce runs from scratch (slow; requires data/model downloads)

To rerun experiments (which downloads SST-2 via HuggingFace `datasets` and downloads pretrained models), use the code in `source.zip` and run:

```bash
python3 experiments.py run --skip-tune
python3 experiments.py distilbert
```

Then run `python3 aggregate_subset_results.py` to regenerate the same aggregate tables.
