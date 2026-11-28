# Milestone 2: evaluation and baselines

```
data/        SciFact claim splits, corpus, manifest, and the generated pairs_*.jsonl files
code/        all scripts
output/      prediction files and scores
report/      the Milestone 2 report (LaTeX and PDF)
train_logs/  per-run training logs from Colab (settings, dev score per epoch)
```

| File | What it is |
| --- | --- |
| `scoring.md` | the metric (macro F1), formulas, and how to run `code/score.py` |
| `simple-baseline.md` | the majority class baseline and its scores |
| `strong-baseline.md` | the fine-tuned RoBERTa baseline, settings, and scores |
| `results.md` | all results with notes (tables from `code/make_results.py` and `code/overlap_analysis.py`) |
| `code/prepare_scifact.py` | rebuilds our splits from the official SciFact release |
| `code/make_pairs.py` | turns claims into (claim, abstract) pairs with labels |
| `code/score.py` | the evaluation script |
| `code/test_score.py` | checks `score.py` against scikit-learn |
| `code/simple-baseline.py` | majority class baseline |
| `code/strong_baseline.py` | RoBERTa training and prediction |
| `code/make_results.py` | collects all prediction files into results tables |
| `code/overlap_analysis.py` | accuracy split by whether the test abstract was seen in training |
| `code/run_all.sh` | rebuilds data, runs the simple baseline, scores everything |

## Quick start

Needs Python 3.10+ with `numpy`, `torch`, `transformers`, and `scikit-learn` (only for
`test_score.py`). Run everything from this folder.

```bash
bash code/run_all.sh
```

This checks `data/` against the Milestone 1 checksums, writes the pair files, tests the scorer,
runs the majority baseline, scores every prediction file in `output/`, and rebuilds the
results tables in `output/results_tables.md` and `output/overlap_analysis.txt`.

Training the strong baseline needs a GPU. See `strong-baseline.md` for the commands.
We trained on a Google Colab A100.
