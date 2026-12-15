# Code

Run every command below from the top folder of this package (the one that holds `data/`,
`code/` and `output/`). Each was checked there and reproduces the files in `data/` and `output/`
byte for byte, except the GPU training runs, which we ran on Google Colab.

## Requirements

- Python 3. Scoring, the simple baseline, the ensemble and every analysis script except
  `error_analysis.py` use only the standard library.
- `scikit-learn` for `test_score.py`, and `tokenizers` for `error_analysis.py`.
- `torch` and `transformers` for `strong_baseline.py`; also `peft` for `qwen_baseline.py`.
  These need a GPU in practice (we used Colab T4 and A100 GPUs).

## Scripts

| Script | What it does | Milestone |
| --- | --- | --- |
| `score.py` | the evaluation script: macro F1, accuracy, per-label scores, confusion matrix | 2 |
| `test_score.py` | checks `score.py` against scikit-learn on random cases | 2 |
| `prepare_scifact.py` | downloads SciFact and builds our train/dev/test claim splits | 2 |
| `make_pairs.py` | turns claims into claim/abstract pairs with labels and overlap groups | 2 |
| `simple-baseline.py` | majority-class baseline | 2 |
| `strong_baseline.py` | fine-tunes a RoBERTa classifier on (claim, title + abstract), or predicts with one | 2 |
| `make_results.py` | results tables over all prediction files | 2 |
| `overlap_analysis.py` | accuracy per overlap group and gold label; label-echo check | 2 |
| `run_all.sh` | the Milestone 2 pipeline in one script (written for the repository layout) | 2 |
| `make_overlap_splits.py` | builds the no-overlap and random-removal training sets | 3 |
| `overlap_removal_colab.ipynb` | trains the 9 overlap-removal runs on Colab | 3 |
| `analyze_overlap_removal.py` | results of the overlap-removal experiment | 3 |
| `make_edit_sheet.py` | samples test pairs into the claim-edit sheet | 3 |
| `build_edit_pairs.py` | turns the filled-in sheet into `pairs_edits.jsonl` | 3 |
| `edit_pilot_colab.ipynb` | predicts on the original and edited claims on Colab | 3 |
| `analyze_edits.py` | how predictions change under each edit type | 3 |
| `negation_cue.py` | whether a negation word alone pushes predictions to Refutes | 3 |
| `error_analysis.py` | error categories with examples, and errors one system fixes or adds | final |
| `seed_ensemble.py` | averages the probabilities of several runs | final |
| `qwen_baseline.py` | Qwen2.5-1.5B-Instruct: zero/few-shot prompting and LoRA fine-tuning | final |
| `qwen_colab.ipynb` | runs all Qwen experiments on Colab | final |
| `analyze_qwen.py` | Qwen results next to the baseline (runs in the repository layout only) | final |
| `make_package.py` | builds this zip from the repository | final |

## Rebuilding the data

```bash
python code/prepare_scifact.py --out data --verify    # downloads SciFact, checks every file's SHA-256
python code/make_pairs.py --data data
python code/make_overlap_splits.py --m2-data data --out data/overlap_removal
python code/build_edit_pairs.py --sheet data/claim_edits/edit_sheet.csv --m2-data data \
    --out data/claim_edits/pairs_edits.jsonl
```

## Scoring and analysis (no GPU)

```bash
python code/score.py --gold output/gold/test_gold.jsonl \
    --pred output/predictions/strong_roberta-large-mnli_seed1_test.jsonl
python code/score.py --gold output/gold/test_gold.jsonl \
    --pred output/predictions/strong_roberta-large-mnli_seed1_test.jsonl --by train_abstract_overlap
python code/test_score.py

python code/simple-baseline.py --train data/pairs_train.jsonl --input data/pairs_test.jsonl \
    --output output/predictions/simple_baseline_test.jsonl
python code/make_results.py --data data --output output/predictions > output/analysis/results_tables.md
python code/overlap_analysis.py --data data --output output/predictions > output/analysis/overlap_analysis.txt
python code/seed_ensemble.py --gold output/gold/test_gold.jsonl \
    --inputs output/predictions/strong_roberta-large-mnli_seed{1,2,3}_test.jsonl \
    --output output/predictions/ensemble_roberta-large-mnli_test.jsonl

python code/analyze_overlap_removal.py --m2 . --output output/overlap_removal \
    > output/analysis/overlap_removal_results.txt
python code/analyze_edits.py --edits data/claim_edits/pairs_edits.jsonl \
    --sheet data/claim_edits/edit_sheet.csv --m2-data data --pred-dir output/claim_edits \
    > output/analysis/edit_pilot_results.txt
python code/negation_cue.py --m2-data data --edits data/claim_edits/pairs_edits.jsonl \
    --pred-dir output/claim_edits > output/analysis/negation_cue.txt

python code/error_analysis.py --gold data/pairs_test.jsonl --sheet data/claim_edits/edit_sheet.csv \
    --preds output/predictions/strong_roberta-large-mnli_seed{1,2,3}_test.jsonl \
    > output/analysis/error_analysis.txt
```

Add `--compare output/overlap_removal/strong_roberta-large-mnli_seed{1,2,3}_nooverlap_test.jsonl`
to the last command to get `error_analysis_vs_nooverlap.txt`.

## Training (GPU)

The strong baseline, one run per seed (1, 2, 3). It keeps the checkpoint with the best dev
macro F1, then writes dev and test predictions as `strong_<model>_seed<n>_{dev,test}.jsonl`:

```bash
python code/strong_baseline.py train --model roberta-large-mnli --lr 2e-5 --epochs 5 --seed 1 \
    --test --output-dir output/predictions
python code/strong_baseline.py train --model roberta-base --lr 2e-5 --epochs 5 --seed 1 \
    --test --output-dir output/predictions
python code/strong_baseline.py predict --checkpoint roberta-large-mnli --input data/pairs_test.jsonl \
    --output output/predictions/zeroshot_roberta-large-mnli_test.jsonl
```

The overlap-removal runs add `--train data/overlap_removal/<file>` and a `--tag`. The
claim edits are predicted with `strong_baseline.py predict --checkpoint <saved run> --input
data/claim_edits/pairs_edits.jsonl`. The two Milestone 3 notebooks run these on Colab.

Qwen (from `qwen_colab.ipynb`, which runs all of it):

```bash
python code/qwen_baseline.py prompt --shots 0 --train data/pairs_train.jsonl \
    --dev data/pairs_dev.jsonl --test-file data/pairs_test.jsonl \
    --edits data/claim_edits/pairs_edits.jsonl --output-dir output/qwen
python code/qwen_baseline.py train --lr 2e-4 --seed 1 --test --train data/pairs_train.jsonl \
    --dev data/pairs_dev.jsonl --test-file data/pairs_test.jsonl \
    --edits data/claim_edits/pairs_edits.jsonl --output-dir output/qwen
```

Prompting uses `--shots 0`, `3` or `6` (with `--seed` choosing the demos). LoRA fine-tuning picks
the learning rate (1e-4 or 2e-4) on dev with seed 1, then runs seeds 1 to 3.
