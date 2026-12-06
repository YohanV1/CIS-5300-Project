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
