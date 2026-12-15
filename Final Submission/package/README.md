# Do Scientific Claim Verifiers Read the Evidence?

CIS 5300 term project by Binoy Patel, Amogh Channashetti and Yohan Vergis Vinu.

Task: given a scientific claim and the abstract it cites, predict whether the abstract
**Supports** the claim, **Refutes** it, or gives **NEI** (not enough information). The data is
SciFact (Wadden et al., 2020). The metric is macro F1 over the three labels.

Our question is whether a fine-tuned verifier actually reads the abstract. We test it three ways:

1. **Overlap groups.** Many test abstracts also appear in training with another claim. The
   fine-tuned model is far more accurate when the training label matches the test label than
   when it does not, and its mistakes on mismatched abstracts repeat the training label far more
   often than chance.
2. **Overlap removal.** Retraining without the overlapping training pairs, compared with removing
   the same number of pairs at random, closes most of that gap.
3. **Claim edits.** We edited 176 test claims (negations, entity or direction swaps, and
   paraphrases) and checked whether predictions change when the label does.

We also built a seed ensemble and an extension with a small general LLM (Qwen2.5-1.5B-Instruct).

## Folders

```
data/     every data file we used, with how it was built      (data/README.md)
code/     every script and Colab notebook, with how to run it  (code/README.md)
output/   predictions, gold labels, scores and analysis text   (output/README.md)
```

The final report and slides are submitted separately. All of this is also in our repository,
https://github.com/YohanV1/CIS-5300-Project (branch `final-submission`), where the scripts run
unchanged from their original folders.

## Main results (test, 339 claim/abstract pairs, macro F1 %)

| System | Test macro F1 |
| --- | ---: |
| Majority class (NEI) | 18.5 |
| roberta-large-mnli, zero-shot | 36.8 |
| roberta-base, fine-tuned (3 seeds) | 53.6 ± 0.2 |
| roberta-large-mnli, fine-tuned (3 seeds, our strong baseline) | 74.4 ± 1.7 |
| Ensemble of the 3 roberta-large-mnli seeds | 75.0 |

The ensemble gain is within the spread between seeds (73.4 to 76.4), so we do not treat it as a
real improvement. The Qwen results are in `output/qwen/` once those runs are done.

Quick check that the scorer and predictions work (Python 3, no packages needed), from this folder:

```bash
python code/score.py --gold output/gold/test_gold.jsonl \
    --pred output/predictions/strong_roberta-large-mnli_seed1_test.jsonl
```
