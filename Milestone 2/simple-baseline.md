# Simple baseline: majority class

## What it does

`code/simple-baseline.py` counts the labels in the training pairs, finds the most common one,
and predicts that label for every pair in the input file. It never looks at the claim or the
abstract.

In our training pairs the counts are Supports 316, Refutes 170, NEI 317. So the majority label
is **NEI**, but only by one example over Supports. A slightly different split could make
Supports the majority, which would change the baseline's per-label numbers. (If two labels ever
tie, the script picks the first one in the order Supports, Refutes, NEI.)

## How to run

```bash
python code/simple-baseline.py --train data/pairs_train.jsonl --input data/pairs_test.jsonl --output output/simple_baseline_test.jsonl
```

```
Train label counts: {'Supports': 316, 'Refutes': 170, 'NEI': 317}
Majority label: NEI
Wrote 339 predictions to output/simple_baseline_test.jsonl
```

Sample output lines (`output/simple_baseline_test.jsonl`):

```
{"id": "1_31715818", "label": "NEI"}
{"id": "3_14717500", "label": "NEI"}
{"id": "5_13734012", "label": "NEI"}
```

To score it:

```bash
python code/score.py --gold data/pairs_test.jsonl --pred output/simple_baseline_test.jsonl
```

## Results

| Split | Pairs | Macro F1 | Accuracy | F1 Supports | F1 Refutes | F1 NEI |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Dev | 116 | 16.5 | 32.8 (38/116) | 0.0 | 0.0 | 49.4 |
| Test | 339 | 18.5 | 38.3 (130/339) | 0.0 | 0.0 | 55.4 |

Full score.py output on test:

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

## Note on the test count

Our M1 report said the test set has 340 pairs with 131 NEI. One official SciFact claim
(id 1245) lists the same abstract (7662395) twice, so M1 counted that NEI pair twice.
`code/make_pairs.py` keeps it once, which gives 339 pairs and 130 NEI. That is why the test
accuracy here is 38.3% (130/339) and not 38.5% (131/340). The macro F1 is 18.5 either way.
