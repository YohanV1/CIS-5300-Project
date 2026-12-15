# Data

All files are JSON Lines (one JSON object per line) unless noted.

## Source

SciFact (Wadden et al., 2020), downloaded from
https://scifact.s3-us-west-2.amazonaws.com/release/latest/data.tar.gz. Each claim was written by
an annotator from a citation sentence in a biomedical paper, and annotators then labeled each cited
abstract as supporting or contradicting the claim and marked the rationale sentences. The official
test set has no public labels, so we split it ourselves (seed 5300, see `split_manifest.json`):

| Our split | Claims | Claim/abstract pairs | Supports | Refutes | NEI | Taken from |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| train | 709 | 803 | 316 | 170 | 317 | official train |
| dev | 100 | 116 | 54 | 24 | 38 | official train |
| test | 300 | 339 | 138 | 71 | 130 | official dev |

Labels: an abstract with a SUPPORT evidence entry is **Supports**, one with CONTRADICT is
**Refutes**, and a cited abstract with no evidence entry is **NEI**. One test claim (1245) lists
the same abstract twice; we keep that pair once, so test has 130 NEI pairs, not 131.

## Files

```
corpus.jsonl               5183 abstracts: doc_id, title, abstract (list of sentences), structured
claims_{train,dev,test}.jsonl   claims as released: id, claim, evidence, cited_doc_ids
pairs_{train,dev,test}.jsonl    one line per (claim, cited abstract) pair; what the models read
split_manifest.json        source URL and checksum, split seed, counts, and SHA-256 of every file
```

Fields of a pairs line:

- `id` is `{claim_id}_{doc_id}`. Prediction files use the same ids.
- `claim`, `title`, `abstract` (sentences joined with spaces), `abstract_sentences`.
- `rationale_sentences`: indices of the evidence sentences (empty for NEI).
- `label`: Supports, Refutes or NEI.
- `train_abstract_overlap` (dev and test only): `unseen` if the abstract is in no train pair,
  `same_label` if some train pair on it has the same label, and `diff_label` if every train pair
  on it has another label. Test: 136 unseen, 116 same_label, 87 diff_label.
- `nearest_train_claim`: for overlapping abstracts, the train claim on the same abstract with the
  highest word overlap (Jaccard), and its label.

## overlap_removal/

Training sets for the overlap-removal experiment (Milestone 3). Dev and test are unchanged.

```
pairs_train_nooverlap.jsonl         552 pairs: train minus the 251 pairs whose abstract is in a test pair
pairs_train_randdrop_s{1,2,3}.jsonl 552 pairs: train minus 251 random pairs with the same label mix,
                                    drawn only from pairs whose abstract is not in test (one draw per seed)
```

## claim_edits/

176 edited test claims for the claim-edit test.

```
GUIDELINES.md       the editing rules we followed
edit_sheet.csv      the sheet we filled in: original and edited claim, new label, notes
pairs_edits.jsonl   the edits as pairs (same fields as above, plus edit_id, edit_of,
                    original_label, variant, swap_kind)
```

`variant` is `negation` (62 edits: the claim made to say the opposite, usually by adding or
removing a negation), `swap` (52: two compared entities, or the direction of an effect, swapped)
or `paraphrase` (62: same meaning, so the label should not change). `edit_of` is the id of the original test pair.

All of these files can be rebuilt from the SciFact release with the scripts in `code/`
(see `code/README.md`).
