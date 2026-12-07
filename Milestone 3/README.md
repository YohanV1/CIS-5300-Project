# Milestone 3

## Overlap-removal experiment

In Milestone 2, 203 of 339 test pairs use an abstract that also appears in the train pairs. The
fine-tuned model was much more accurate when the train label matched (`same_label`) and much less
accurate when it did not (`diff_label`). This experiment tests whether that comes from the model
recalling each abstract's train label: we retrain without the overlapping train pairs and compare
with a control that removes the same number of pairs at random.

```
code/make_overlap_splits.py     builds the train files below from Milestone 2/data
data/                           pairs_train_nooverlap.jsonl, pairs_train_randdrop_s{1,2,3}.jsonl
overlap_removal_colab.ipynb     trains all runs on a Colab T4 and saves outputs to Google Drive
```

| Setting | Train pairs | What is removed |
| --- | ---: | --- |
| `t4full` | 803 | nothing (Milestone 2 setup, retrained on the T4 so all settings match) |
| `nooverlap` | 552 | the 251 train pairs whose abstract is in a test pair (Supports 99, Refutes 69, NEI 83) |
| `randdrop` | 552 | 251 random pairs with the same label mix, only from pairs whose abstract is not in test; one draw per seed |

Dev and test are the Milestone 2 files, unchanged. Each setting is trained with seeds 1, 2, 3
(roberta-large-mnli, lr 2e-5, 5 epochs, batch 4 with 4 accumulation steps = 16 pairs per update).

**What we expect if the model recalls abstracts:** with `nooverlap`, accuracy on `same_label`
falls and accuracy on `diff_label` rises toward the `unseen` level, and wrong `diff_label`
predictions stop matching the nearest train claim's label more than chance. `randdrop` should
keep the Milestone 2 gaps. Compare `nooverlap` with `randdrop`, not with `t4full`, since both
lose the same amount of training data.

### Running it

1. Rebuild the train files (already committed, so only needed if `Milestone 2/data` changes):
   `python code/make_overlap_splits.py --m2-data "../Milestone 2/data" --out data`
2. Open `overlap_removal_colab.ipynb` in Colab (File > Upload notebook, or open it from GitHub),
   pick a T4 GPU runtime, and run all cells. It runs a short smoke test first, then the 9 runs
   (about an hour). Finished runs are saved to `MyDrive/cis5300_overlap_removal` and skipped
   if the notebook is re-run after a disconnect.
3. Download the prediction files into `output/` and the logs into `train_logs/`.
4. `python code/analyze_overlap_removal.py > output/overlap_removal_results.txt`

### Results

Test accuracy (%), mean over seeds 1–3 (full tables in `output/overlap_removal_results.txt`):

| Setting | Test macro F1 | unseen | same_label | diff_label |
| --- | ---: | ---: | ---: | ---: |
| full train (`t4full`) | 73.7 ± 0.2 | 72.8 | 91.1 | 59.8 |
| random removal (`randdrop`) | 69.4 ± 2.7 | 66.7 | 94.0 | 49.4 |
| overlap removed (`nooverlap`) | 69.0 ± 2.7 | 68.6 | 77.9 | 66.3 |

The two 552-pair settings have the same overall score, but removing the overlapping pairs shrinks
the gap between `same_label` and `diff_label` from 45 to 12 points, and `diff_label` accuracy
moves up to about the `unseen` level. The share of wrong `diff_label` predictions that repeat the
nearest train claim's label falls from 89% (`randdrop`) to 58% (`nooverlap`), against about 46%
expected from the models' errors on unseen abstracts. Refutes accuracy stays at about 55–62% in
every group and setting. The `t4full` runs match Milestone 2 (74.4 ± 1.7), so the T4 setup did
not change the baseline.

## Edit pilot

We edit test claims in three ways and check whether the model's prediction changes when the label
should change (negation, swap) and stays put when it should not (paraphrase). Grace suggested about
50 edits per type for the pilot.

```
code/make_edit_sheet.py    picks the test pairs and writes edits/edit_sheet.csv (already run)
edits/GUIDELINES.md        how to edit and label each type
edits/edit_sheet.csv       the edits, labels, skip reasons and per-row notes
code/build_edit_pairs.py   checks the sheet and writes data/pairs_edits.jsonl
edit_pilot_colab.ipynb     predicts on the edits and the original test pairs (Colab T4)
code/analyze_edits.py      results per edit type (see Workflow step 5)
code/negation_cue.py       label mix of claims with/without a negation word, and predictions on negation edits
```

**How the edits were made.** The edits and labels in `edit_sheet.csv` were reviewed against the
abstract by all three authors. Rows whose label could
not be decided are skipped with a `skip_reason`; rows whose `notes` start with `checked:` explain the
decision on a borderline case. The `annotator` column records how the rows were split for review. For the final report we plan an
independent second annotation to measure agreement.

| Edit type | Rows | Seen / unseen abstract | Source labels |
| --- | ---: | --- | --- |
| negation | 66 | 33 / 33 | Supports 46, Refutes 20 |
| paraphrase | 64 | 33 / 31 | Supports 31, Refutes 7, NEI 26 |
| swap | 59 | 36 / 23 | Supports 33, Refutes 26 |

Swap only uses claims with a comparison or direction word, so there are fewer of them and they lean
towards seen abstracts. Each claim is used at most once across all three types.

Workflow:

1. Import `edits/edit_sheet.csv` into a shared Google Sheet and fill in your rows following
   `edits/GUIDELINES.md`.
2. Download it as CSV over `edits/edit_sheet.csv` and run
   `python code/build_edit_pairs.py`. It prints progress per annotator and lists any rows to fix.
3. Commit and push `edits/edit_sheet.csv` and `data/pairs_edits.jsonl`.
4. Open `edit_pilot_colab.ipynb` in Colab (T4 GPU) and run it. It predicts on the edited pairs and
   on the original test pairs with the full-data checkpoint saved on Drive
   (`checkpoint_roberta-large-mnli_seed1_t4full`), and optionally retrains seed 1 of `nooverlap`
   and `randdrop` to predict with those too. Outputs go to `MyDrive/cis5300_edit_pilot`.
5. Put the downloaded `edits_*.jsonl` files into `output/edit_pilot/` and run
   `python code/analyze_edits.py --pred-dir output/edit_pilot > output/edit_pilot_results.txt`
   and `python code/negation_cue.py --pred-dir output/edit_pilot > output/negation_cue.txt`.

### Results

176 edits (62 negation, 62 paraphrase, 52 swap). Full tables in `output/edit_pilot_results.txt`
and `output/negation_cue.txt`. Full-data model (`t4full`, seed 1; its predictions on the original
test pairs match the training run exactly):

| Edit | n | Acc. on edits | Prediction changed | Stuck on old label |
| --- | ---: | ---: | ---: | ---: |
| paraphrase (label should stay) | 62 | 71.0 | 11.3 | – |
| negation, Supports → Refutes | 44 | 90.9 | 88.6 | 2.3 |
| negation, Refutes → Supports | 18 | 27.8 | 61.1 | 50.0 |
| swap, direction (increase ↔ decrease) | 37 | 78.4 | 59.5 | 17.1 |
| swap, entities (A vs B → B vs A) | 15 | 53.3 | 60.0 | 46.2 |

- **Negation words act as a Refutes cue.** Train claims with a negation word are Refutes 38% of
  the time vs 19% without one. When an edited claim contains a negation word but is actually
  Supports, the model predicts Refutes for 9 of 13. The 91% on Supports → Refutes negations is
  largely this cue, not reading.
- **Word order is mostly ignored.** Direction swaps change a word and are handled fairly well;
  entity swaps keep the same words in a different order and are often answered with the old label.
- **Paraphrases are stable** (11% of predictions change).
- Seen vs unseen abstracts and the `nooverlap` / `randdrop` models show no clear difference on the
  edits; with one seed and ~30 pairs per group these comparisons are inconclusive.

`analyze_edits.py` reports, per edit type and for seen vs unseen abstracts: accuracy on the
originals and on the edits, how often both are right, how often the prediction changed, and how
often a wrong prediction on a label-flipping edit is just the original label ("stuck"). It also
counts sheet rows whose `notes` start with `changed:`, which is how reviewers mark corrections.
