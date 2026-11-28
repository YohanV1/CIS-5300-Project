# Strong baseline: fine-tuned RoBERTa on claim + abstract

## What the model is

`code/strong_baseline.py` fine-tunes a RoBERTa classifier. For each pair it reads:

- segment 1: the claim
- segment 2: the abstract's title followed by the full abstract

The two segments are joined as `<s> claim </s></s> title abstract </s>`. The model's vector for
the first token, $h_{\text{[CLS]}}$, goes through a small classification head:

$$p(y \mid \text{claim}, \text{abstract}) = \mathrm{softmax}(W \, h_{\text{[CLS]}} + b), \qquad y \in \{\text{Supports}, \text{Refutes}, \text{NEI}\}$$

and we train with cross-entropy loss. The prediction is the label with the highest probability.

We use two starting models:

1. **`roberta-base`** (125M parameters). A smaller model with a new, randomly started head.
   We use it as a quick check that the training code works.
2. **`roberta-large-mnli`** (355M parameters). RoBERTa-large that has already been fine-tuned on
   MultiNLI, a large dataset of sentence pairs labeled entailment / neutral / contradiction.
   SciFact is small (803 training pairs), so starting from a model that already knows a related
   task helps. This mirrors VeriSci, which also trains on extra data (FEVER) before SciFact.
   This is our **main strong baseline**.

The MNLI model already has a 3-way head. We map our labels onto it (Supports to entailment,
Refutes to contradiction, NEI to neutral). The script reads the index of each label from
`model.config.label2id` instead of assuming an order. For `roberta-large-mnli` this gives
`{'Supports': 2, 'Refutes': 0, 'NEI': 1}`.

Because of this mapping, the MNLI model can also be run **zero-shot**, with no SciFact
training at all. That is one extra row in the results.

## How it differs from VeriSci

VeriSci (Wadden et al., 2020) is a pipeline. It first picks the evidence sentences in the
abstract with one RoBERTa model, then a second RoBERTa model predicts the label from only
those sentences. Our model skips the sentence-picking step. It reads the whole abstract and
predicts only the label. This is simpler, and it is closer to how MultiVerS (Wadden et al.,
2022) reads the full abstract. The script also has an `--evidence gold_rationale` option that
feeds only the gold evidence sentences. We will use it later to check if errors come from
finding the evidence or from reading it.

## Truncation

RoBERTa reads at most 512 tokens. We use `truncation="only_second"`, so the claim is never
cut and only the end of the abstract is dropped when the pair is too long.

| Split | Pairs cut to 512 tokens |
| --- | ---: |
| Train | 172 / 803 (21%) |
| Dev | 22 / 116 (19%) |
| Test | 62 / 339 (18%) |

So about one pair in five loses the end of its abstract. Evidence near the end of a long
abstract can be lost, which is worth keeping in mind for the error analysis.

## Training setup

| Setting | Value |
| --- | --- |
| Optimizer | AdamW, weight decay 0.01 |
| Learning rate | 2e-5 (chosen on dev, see below) |
| Schedule | linear warmup over the first 10% of steps, then linear decay |
| Batch size | 8, with 2 steps of gradient accumulation (16 pairs per update) |
| Epochs | 5, keep the epoch with the best dev macro F1 |
| Max length | 512 tokens |
| Precision | fp16 on GPU |
| Seeds | 1, 2, 3 (we report mean and standard deviation) |
| Hardware | one NVIDIA A100 40GB on Google Colab; all 6 final runs took about 8 minutes in total |

**Choosing the learning rate.** We tried 1e-5 and 2e-5 for `roberta-large-mnli` with seed 1,
scoring only on dev. Test was not used.

```
=== roberta-large-mnli lr=1e-5
epoch 1: loss 1.0689  dev macro F1 59.3  acc 60.3  (12s)
epoch 2: loss 0.7383  dev macro F1 64.8  acc 65.5  (11s)
epoch 3: loss 0.4132  dev macro F1 68.0  acc 69.8  (11s)
epoch 4: loss 0.2038  dev macro F1 70.4  acc 72.4  (11s)
epoch 5: loss 0.1295  dev macro F1 69.8  acc 71.6  (11s)
best dev macro F1 70.4 at epoch 4
=== roberta-large-mnli lr=2e-5
epoch 1: loss 1.0427  dev macro F1 61.0  acc 60.3  (12s)
epoch 2: loss 0.5830  dev macro F1 66.8  acc 68.1  (11s)
epoch 3: loss 0.2675  dev macro F1 68.8  acc 69.8  (11s)
epoch 4: loss 0.1340  dev macro F1 73.0  acc 74.1  (11s)
epoch 5: loss 0.0398  dev macro F1 74.3  acc 75.0  (11s)
best dev macro F1 74.3 at epoch 5
```

2e-5 was better on dev, so we used it for all final runs, and for `roberta-base` as well.
The dev set is small (116 pairs), so this choice is based on limited evidence.

## How to run

Training needs a GPU. Run from the Milestone 2 folder:

```bash
# final strong baseline, one seed (we ran seeds 1, 2, 3)
python code/strong_baseline.py train --model roberta-large-mnli --lr 2e-5 --epochs 5 --seed 1 --test

# smaller model
python code/strong_baseline.py train --model roberta-base --lr 2e-5 --epochs 5 --seed 1 --test

# zero-shot MNLI model, no training
python code/strong_baseline.py predict --checkpoint roberta-large-mnli \
    --input data/pairs_test.jsonl --output output/zeroshot_roberta-large-mnli_test.jsonl

# label any pairs file with a saved checkpoint (the stress test will use this)
python code/strong_baseline.py predict --checkpoint checkpoints/roberta-large-mnli_seed1 \
    --input data/pairs_test.jsonl --output output/my_predictions.jsonl

# quick debug run on 32 pairs
python code/strong_baseline.py train --model roberta-base --limit 32 --epochs 1 --tag debug
```

We ran all of these on the Colab GPU. The debug run with default settings ran out of memory on
an 8 GB laptop, so a GPU is needed even for that.

Training writes:

- `checkpoints/<model>_seed<k>/`: the best checkpoint and `train_log.json` (settings, dev
  score per epoch, truncation counts)
- `output/strong_<model>_seed<k>_{dev,test}.jsonl`: predictions with the label and the
  probability of each label. The first line of `output/strong_roberta-large-mnli_seed1_test.jsonl`:
  `{"id": "1_31715818", "label": "NEI", "probs": {"Supports": 0.000945, "Refutes": 0.000286, "NEI": 0.998769}}`

Score them with `code/score.py` like any other prediction file.

## Results

Mean ± standard deviation over 3 seeds. Scores from `code/score.py`.

| System | Dev macro F1 | Test macro F1 | Test accuracy | Test F1 Supports | Test F1 Refutes | Test F1 NEI |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Majority class (NEI) | 16.5 | 18.5 | 38.3 | 0.0 | 0.0 | 55.4 |
| roberta-large-mnli, zero-shot | 35.6 | 36.8 | 42.2 | 13.5 | 42.7 | 54.2 |
| roberta-base, fine-tuned | 55.7 ± 1.4 | 53.6 ± 0.2 | 61.7 ± 2.1 | 61.7 ± 3.1 | 21.6 ± 4.7 | 77.6 ± 1.5 |
| **roberta-large-mnli, fine-tuned** | **75.9 ± 1.6** | **74.4 ± 1.7** | **76.2 ± 1.7** | **75.7 ± 2.6** | **64.1 ± 1.7** | **83.5 ± 1.8** |

Per-seed results:

| Model | Seed | Best epoch | Dev macro F1 | Test macro F1 |
| --- | ---: | ---: | ---: | ---: |
| roberta-large-mnli | 1 | 5 | 74.4 | 73.4 |
| roberta-large-mnli | 2 | 4 | 75.6 | 76.4 |
| roberta-large-mnli | 3 | 5 | 77.5 | 73.6 |
| roberta-base | 1 | 5 | 56.4 | 53.9 |
| roberta-base | 2 | 3 | 56.6 | 53.6 |
| roberta-base | 3 | 5 | 54.0 | 53.4 |

Note: seed 1 with the same settings scored 74.3 on dev in the learning-rate check and 74.4 in
the final run, with different numbers at earlier epochs. GPU training is not exactly repeatable,
and with only 803 training pairs small differences grow. This is why we report 3 seeds.

Full score.py output for `roberta-large-mnli` seed 1 on test:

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

**What the errors look like.** Summed over the 3 seeds, the fine-tuned large model makes 242
errors on test. Almost half (111) are Supports and Refutes swapped with each other: 72 Supports
pairs called Refutes, and 39 Refutes pairs called Supports. In these cases the model treats the
abstract as relevant but gets the direction of the finding wrong. This is exactly the kind of
error our planned claim edits target. The zero-shot model fails in a different way: it calls
most Supports pairs NEI (112 of 138), so the MNLI model alone does not treat a scientific
abstract as "entailing" a claim.

**Seen and unseen abstracts.** Many test abstracts also appear in training with a different
claim. The fine-tuned model does far better when training saw the abstract with the same label
(93.7% accuracy) than when it saw it only with a different label (59.4%). When it is wrong on
the second group, 88% of the time it gives the training claim's label, while its errors on
unseen abstracts would predict only 46%. See `results.md` for the full breakdown, including a
check that this is not just a difference in label mix between the groups.

## Comparing with published numbers

VeriSci reports 72.7 abstract-level Label+Rationale F1 when the gold abstracts are given.
Our numbers should **not** be compared to that directly. Their metric gives no credit for
NEI and also requires the right evidence sentences. Ours counts NEI as a class, does not
check evidence sentences, and uses our own split (their dev set is our test set). The scores
measure different things.
