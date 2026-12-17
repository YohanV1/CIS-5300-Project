# Output

## Scoring

From the top folder of this package (Python 3, no packages needed):

```bash
python code/score.py --gold output/gold/test_gold.jsonl \
    --pred output/predictions/strong_roberta-large-mnli_seed1_test.jsonl
```

Output:

```
Macro F1: 73.4
Accuracy: 74.9  (254/339)

label      precision  recall     F1  support
Supports        79.0    68.1   73.2      138
Refutes         62.3    67.6   64.9       71
NEI             78.3    86.2   82.1      130

Confusion matrix (rows = gold, columns = predicted)
            Supports   Refutes       NEI
Supports          94        24        20
Refutes           12        48        11
NEI               13         5       112
```

Add `--by train_abstract_overlap` to also score the unseen, same_label and diff_label groups,
and `--json <file>` to save the scores. `--gold` also accepts the full pairs files in `data/`.

## File format

Every prediction file is JSON Lines with one line per pair: `id` (as in `data/`), the predicted
`label` (Supports, Refutes or NEI) and, for the models, `probs` (the probability of each label).
Each `_dev` / `_test` file has one line per pair of that split.

## Folders

```
gold/            gold labels: dev_gold.jsonl, test_gold.jsonl (id, label, train_abstract_overlap)
                 and edits_gold.jsonl (id, label, variant, edit_of, original_label)
predictions/     dev and test predictions of every system in the main results table:
                   simple_baseline                     majority class (NEI)
                   zeroshot_roberta-large-mnli         MNLI model with no training on SciFact
                   strong_roberta-base_seed{1,2,3}     fine-tuned roberta-base
                   strong_roberta-large-mnli_seed{1,2,3}  fine-tuned roberta-large-mnli (strong baseline)
                   ensemble_roberta-large-mnli         mean of the three roberta-large-mnli seeds
overlap_removal/ roberta-large-mnli trained on each training set, seeds 1-3, dev and test:
                   t4full (all 803 train pairs), nooverlap, randdrop (data/overlap_removal/)
claim_edits/     predictions of the seed-1 models on the 176 edits (_edited) and on the test
                 pairs they came from (_original)
qwen/            Qwen2.5-1.5B-Instruct predictions (dev, test, edits) and run logs: zero-shot (zs),
                 3 and 6 demos (fs3, fs6), LoRA fine-tuned (ft); nooverlap/ has the LoRA runs
                 trained without the overlapping abstracts and the random-removal control
scores/          score.py --json output for each file in predictions/
analysis/        the text the analysis scripts print (see code/README.md for the commands):
                   results_tables.md              main results and scores by overlap group
                   overlap_analysis.txt           accuracy per group and label; label-echo check
                   overlap_removal_results.txt    overlap-removal experiment
                   edit_pilot_results.txt         claim edits
                   negation_cue.txt               negation-word check
                   error_analysis.txt             error categories of the strong baseline
                   error_analysis_vs_nooverlap.txt  errors the no-overlap model fixes or adds
                   ensemble_scores.txt            each seed and the ensemble, dev and test
                   qwen_results.txt               Qwen next to the baseline: scores, groups, edits
                   error_analysis_vs_qwen.txt     errors Qwen LoRA fixes or adds
train_logs/      per-epoch training logs (loss, dev scores, settings) of every fine-tuned run
```

## Main results (test macro F1 %, mean ± sd over seeds 1-3)

| System | Test macro F1 | unseen acc | same_label acc | diff_label acc |
| --- | ---: | ---: | ---: | ---: |
| Majority class (NEI) | 18.5 | 39.0 | 58.6 | 10.3 |
| roberta-large-mnli, zero-shot | 36.8 | 41.9 | 56.0 | 24.1 |
| roberta-base, fine-tuned | 53.6 ± 0.2 | 60.5 ± 0.8 | 80.5 ± 4.9 | 38.3 ± 2.9 |
| roberta-large-mnli, fine-tuned | 74.4 ± 1.7 | 72.1 ± 6.4 | 93.7 ± 0.5 | 59.4 ± 4.6 |
| Ensemble of the 3 seeds above | 75.0 | 71.3 | 93.1 | 63.2 |

Overlap removal (roberta-large-mnli, retrained on a Colab T4 so all three settings match):

| Training set | Test macro F1 | unseen acc | same_label acc | diff_label acc |
| --- | ---: | ---: | ---: | ---: |
| full (803 pairs) | 73.7 ± 0.2 | 72.8 ± 1.5 | 91.1 ± 4.4 | 59.8 ± 5.0 |
| random removal (552) | 69.4 ± 2.7 | 66.7 ± 3.7 | 94.0 ± 0.9 | 49.4 ± 4.6 |
| overlap removed (552) | 69.0 ± 2.7 | 68.6 ± 1.5 | 77.9 ± 1.8 | 66.3 ± 6.7 |

Qwen2.5-1.5B-Instruct (3 seeds or demo draws, one run for zero-shot):

| System | Test macro F1 | unseen acc | same_label acc | diff_label acc |
| --- | ---: | ---: | ---: | ---: |
| zero-shot | 57.6 | 64.7 | 78.4 | 60.9 |
| 3-shot | 68.2 ± 1.4 | 64.0 ± 1.9 | 74.4 ± 2.0 | 75.5 ± 0.7 |
| 6-shot | 69.7 ± 2.2 | 67.2 ± 3.5 | 73.3 ± 2.3 | 76.6 ± 1.8 |
| LoRA, full (803) | 82.8 ± 2.0 | 81.9 ± 0.8 | 93.7 ± 3.6 | 75.5 ± 2.4 |
| LoRA, random removal (552) | 80.0 ± 0.5 | 79.9 ± 2.2 | 94.0 ± 0.9 | 70.9 ± 4.8 |
| LoRA, overlap removed (552) | 75.9 ± 1.4 | 79.2 ± 1.5 | 84.5 ± 4.3 | 69.0 ± 2.3 |
