# Do Scientific Claim Verifiers Read the Evidence?

CIS 5300 term project. Binoy Patel, Amogh Channashetti, Yohan Vergis Vinu.
Mentor: Grace (TA).

Task: given a scientific claim and one abstract it cites (SciFact), predict Supports,
Refutes, or NEI. Our question is whether fine-tuned verifiers actually read the claim against
the evidence, or lean on shortcuts.

## Folders

| Folder | What is in it |
| --- | --- |
| `Project Proposal/` | the proposal PDF |
| `Milestone 1/` | M1 report, `data.md`, and the data archive with our splits |
| `Milestone 2/` | evaluation script, baselines, results, and the M2 report. Start with `Milestone 2/README.md` |
| `Milestone 3/` | overlap-removal experiment: train splits and a Colab notebook. See `Milestone 3/README.md` |

## Where things stand

Milestone 2 is complete. Main numbers (test, 339 pairs, macro F1):

| System | Test macro F1 |
| --- | ---: |
| Majority class (NEI) | 18.5 |
| roberta-large-mnli, zero-shot | 36.8 |
| roberta-base, fine-tuned (3 seeds) | 53.6 ± 0.2 |
| roberta-large-mnli, fine-tuned (3 seeds) | 74.4 ± 1.7 |

Main finding so far (see `Milestone 2/results.md`): 203 of 339 test pairs use an abstract that
also appears in training with a different claim. When training saw the abstract only with a
different label, the fine-tuned model's accuracy drops to 59.4% (vs 93.7% with the same label
and 72.1% for new abstracts), and 88% of its errors there repeat the training claim's label,
against 46% expected from its errors on new abstracts. Our hypothesis is that the model partly
recalls the abstract's training label instead of reading the claim. This is correlational so
far, and it does not hold for Refutes.

## What Grace asked for (meeting on Nov 18)

- Run the negation and paraphrase pilot as early as possible, look at what fails, then go one
  step further: either a deep analysis of that failure or harder tests and interventions.
  Model comparison or plain error analysis is not enough for the final report.
- 50 hand-edited pairs per edit type is fine for the pilot; aim for about 100 per type in the
  final report.
- She was cautious about retraining on edited claims: it may just overfit. Any retraining needs
  a held-out check (for example, test on an edit type the model never trained on).
- Our strong baseline is a fine-tuned RoBERTa on claim + abstract, not a VeriSci
  reimplementation. She said starting from a reproduction is fine, but it must not be the end
  point.

## Next steps

1. **Pilot edits.** Hand-edit about 50 test pairs per type:
   - negation (label should flip)
   - meaning-preserving paraphrase, such as active/passive or reordering (label should stay)
   - swapping the two things a claim compares (usually flips the label; SciFact already has
     such pairs, e.g. male vs female prisoners)

   Draw about half from abstracts seen in training and half from new ones, so the pilot can
   test the recall hypothesis. Run them with `strong_baseline.py predict` and score with
   `score.py --by train_abstract_overlap`.
2. **Overlap removal.** Retrain without the training pairs whose abstract appears in test, plus
   a control that removes the same number of random pairs. If the model recalls abstracts, the
   gap between the overlap groups should mostly close.
3. **Explain Refutes**, which does not follow the pattern.

## Deadlines

- Milestone 3, Dec 7: one extension, a draft of the final presentation, and a scheduled mentor
  meeting
- Final, Dec 17: final report (ACL style), presentation, and a 7-minute video

## Running the code

See `Milestone 2/README.md`. Training needs a GPU; we used a Colab A100, where all six final
runs took about 8 minutes. Model checkpoints are not in the repo (about 1.4 GB each), so retrain
with the commands in `Milestone 2/strong-baseline.md`. The prediction files from our runs are
in `Milestone 2/output/`, so the analysis scripts work without retraining.
