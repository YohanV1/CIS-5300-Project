# Scoring

## What we measure

Each test item is one claim paired with one abstract it cites. The gold label is one of
**Supports**, **Refutes**, or **NEI** (Not Enough Info). A system predicts one of these three
labels for every item. `code/score.py` compares the predictions to the gold labels.

Our main number is **macro F1**. We work out an F1 score for each label on its own, then take
the plain average of the three. We also report accuracy, precision, recall, and F1 for each
label, and a confusion matrix.

## Formulas

For a label $c$, let $TP_c$ be the items with gold label $c$ that the system labeled $c$,
$FP_c$ the items it labeled $c$ that have a different gold label, and $FN_c$ the items with
gold label $c$ that it gave a different label.

$$P_c = \frac{TP_c}{TP_c + FP_c} \qquad R_c = \frac{TP_c}{TP_c + FN_c} \qquad F1_c = \frac{2 \, P_c \, R_c}{P_c + R_c}$$

If a denominator is 0, that value is set to 0 (this is what scikit-learn does with
`zero_division=0`).

$$\text{Macro F1} = \frac{1}{3}\left(F1_{\text{Supports}} + F1_{\text{Refutes}} + F1_{\text{NEI}}\right)
\qquad \text{Accuracy} = \frac{\#\text{correct}}{N}$$

## Why macro F1

The labels are not balanced. In our test set, Refutes is 71 of 339 pairs (21%). A system can
get a decent accuracy while doing badly on Refutes, because Refutes is a small part of the
total. Macro F1 gives each label the same weight, so poor Refutes performance pulls the score
down. This matters for our project: the claim edits we plan (adding negation, flipping
increase and decrease) mostly turn Supports claims into Refutes claims, so Refutes is the
label we care most about.

A majority class system shows the gap. It gets 38.3% accuracy but only 18.5 macro F1.

## How to run

```bash
python code/score.py --gold data/pairs_test.jsonl --pred output/simple_baseline_test.jsonl
```

Real output:

```
Macro F1: 18.5
Accuracy: 38.3  (130/339)

label      precision  recall     F1  support
Supports         0.0     0.0    0.0      138
Refutes          0.0     0.0    0.0       71
NEI             38.3   100.0   55.4      130

Confusion matrix (rows = gold, columns = predicted)
            Supports   Refutes       NEI
Supports           0         0       138
Refutes            0         0        71
NEI                0         0       130
```

Options:

- `--json FILE` writes all the scores to a JSON file, so other scripts can collect them.
- `--by FIELD` also scores each group of a field in the gold file. For example,
  `--by train_abstract_overlap` gives separate scores for test pairs whose abstract never
  appears in training, appears with the same label, or appears only with a different label.

## Input format

Both files are JSON Lines. Each line needs an `id` and a `label`. Other fields are ignored,
so the gold file can be one of our `data/pairs_*.jsonl` files and the prediction file only
needs `{"id": ..., "label": ...}`. The script stops with a clear message if the two files do
not have the same set of ids, if an id appears twice, or if a label is not one of the three
allowed labels.

## Checking the script

`code/test_score.py` compares our numbers to scikit-learn (`f1_score(average="macro")`,
`precision_recall_fscore_support`, `accuracy_score`) on 500 random sets of predictions:

```bash
python code/test_score.py
```

```
OK: score.py matches scikit-learn on 500 random cases
```

## How this relates to the official SciFact metric

Wadden et al. (2020) score SciFact at the abstract level in two ways. *Label-only* checks if
the predicted Supports or Refutes label for an abstract is correct. *Label+Rationale* also
requires the system to find the right evidence sentences. In both, NEI is not a class the
system gets credit for; it only predicts which abstracts support or refute the claim.

Our setup is different. We give the model the abstract, we count NEI as a real third class,
and we do not ask for evidence sentences. So our macro F1 is not the same number as the
official SciFact scores, and the two should not be compared directly.

## References

- Wadden, D., Lin, S., Lo, K., Wang, L. L., van Zuylen, M., Cohan, A., and Hajishirzi, H. (2020).
  Fact or Fiction: Verifying Scientific Claims. EMNLP 2020.
  https://aclanthology.org/2020.emnlp-main.609/
- Wikipedia, "F-score". https://en.wikipedia.org/wiki/F-score
