# Results

All numbers are on our splits (dev = 116 pairs, test = 339 pairs). Fine-tuned rows are the mean
± standard deviation over seeds 1, 2, 3. The first two tables come from
`python code/make_results.py` and the rest from `python code/overlap_analysis.py`. Both run
locally on the prediction files in `output/` (`bash code/run_all.sh` runs them).

## Main table

| System | Seeds | Dev macro F1 | Test macro F1 | Test accuracy | Test F1 Supports | Test F1 Refutes | Test F1 NEI |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Majority class (NEI) | 1 | 16.5 | 18.5 | 38.3 | 0.0 | 0.0 | 55.4 |
| roberta-large-mnli, zero-shot | 1 | 35.6 | 36.8 | 42.2 | 13.5 | 42.7 | 54.2 |
| roberta-base, fine-tuned | 3 | 55.7 ± 1.4 | 53.6 ± 0.2 | 61.7 ± 2.1 | 61.7 ± 3.1 | 21.6 ± 4.7 | 77.6 ± 1.5 |
| roberta-large-mnli, fine-tuned | 3 | 75.9 ± 1.6 | 74.4 ± 1.7 | 76.2 ± 1.7 | 75.7 ± 2.6 | 64.1 ± 1.7 | 83.5 ± 1.8 |

Per-seed test macro F1: roberta-large-mnli 73.4 / 76.4 / 73.6, roberta-base 53.9 / 53.6 / 53.4.

## Split by whether the test abstract appears in training

Many test abstracts also appear in the training pairs, usually with a different claim.
`train_abstract_overlap` puts each test pair in one group:

- **unseen**: the abstract is not in any training pair (136 pairs)
- **same_label**: the abstract is in training, and at least one training pair with it has the same label (116 pairs)
- **diff_label**: the abstract is in training, but only with other labels (87 pairs)

| System | unseen (n=136) F1 / acc | same_label (n=116) F1 / acc | diff_label (n=87) F1 / acc |
| --- | ---: | ---: | ---: |
| Majority class (NEI) | 18.7 / 39.0 | 24.6 / 58.6 | 6.2 / 10.3 |
| roberta-large-mnli, zero-shot | 37.2 / 41.9 | 41.1 / 56.0 | 23.7 / 24.1 |
| roberta-base, fine-tuned | 50.3 ± 3.5 / 60.5 ± 0.8 | 66.1 ± 2.3 / 80.5 ± 4.9 | 38.7 ± 3.1 / 38.3 ± 2.9 |
| roberta-large-mnli, fine-tuned | 70.6 ± 7.1 / 72.1 ± 6.4 | 87.4 ± 1.7 / 93.7 ± 0.5 | 54.0 ± 4.8 / 59.4 ± 4.6 |

**Careful:** the three groups have different label mixes, so the raw numbers above are not a
fair comparison on their own.

| Group | Supports | Refutes | NEI |
| --- | ---: | ---: | ---: |
| unseen | 56 | 27 | 53 |
| same_label | 37 | 11 | 68 |
| diff_label | 45 | 33 | 9 |

## Same gold label, different overlap group

To remove the label-mix effect, here is accuracy for each gold label separately (mean over seeds).

| System | Gold label | unseen | same_label | diff_label |
| --- | --- | ---: | ---: | ---: |
| roberta-large-mnli, zero-shot | Supports | 11 (n=56) | 11 (n=37) | 2 (n=45) |
| | Refutes | 41 (n=27) | 36 (n=11) | 39 (n=33) |
| | NEI | 75 (n=53) | 84 (n=68) | 78 (n=9) |
| roberta-large-mnli, fine-tuned | Supports | 71 | 96 | 55 |
| | Refutes | 63 | 67 | 71 |
| | NEI | 77 | 97 | 41 |
| roberta-base, fine-tuned | Supports | 67 | 75 | 44 |
| | Refutes | 12 | 33 | 17 |
| | NEI | 79 | 91 | 85 |

For the fine-tuned large model, Supports and NEI pairs are much easier when training saw the
abstract with the same label, and much harder when training saw it with a different label.
The zero-shot model never saw our training data and shows no such pattern. Refutes does not
follow it for the large model (71 on diff_label vs 63 on unseen); that needs a closer look.

## What the wrong answers on diff_label look like

For each diff_label pair the model gets wrong, we check whether its prediction equals the label
of the most similar training claim on the same abstract.

A model that often swaps Supports and Refutes would sometimes do this by chance. So we also
work out what to **expect** from the same model's errors on unseen abstracts: for each wrong
diff_label pair with gold label g and training label x, we add the share of that model's
unseen-abstract errors on gold label g that went to x.

| System | Seed 1 | Seed 2 | Seed 3 | Observed | Expected |
| --- | ---: | ---: | ---: | ---: | ---: |
| roberta-large-mnli, zero-shot | 19/66 | | | 29% | 26% |
| roberta-base, fine-tuned | 41/54 | 44/56 | 44/51 | 80% | 40% |
| roberta-large-mnli, fine-tuned | 33/36 | 34/39 | 26/31 | 88% | 46% |

The fine-tuned models give the training claim's label about twice as often as their usual
error pattern predicts. The zero-shot model does not.

Most diff_label pairs (67 of 87) are a Supports/Refutes flip, and 51 of the 87 have a training
claim with word overlap (Jaccard) of at least 0.6. One example:

- test, Refutes: "The risk of male prisoners harming themselves is ten times that of female prisoners."
- train, Supports: "The risk of female prisoners harming themselves is ten times that of male prisoners."

These are small groups (some cells have 9 to 11 pairs), and the evidence is correlational. It
is a first look, not a final result. Next we plan to test it directly by changing the training
data, for example removing the training pairs that share an abstract with test pairs.
