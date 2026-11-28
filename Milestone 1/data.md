# Data

## Source

We are using SciFact (Wadden et al., 2020, "Fact or Fiction: Verifying Scientific Claims").

- Paper: https://aclanthology.org/2020.emnlp-main.609/
- GitHub: https://github.com/allenai/scifact
- Data download: https://scifact.s3-us-west-2.amazonaws.com/release/latest/data.tar.gz
- Original format docs: https://github.com/allenai/scifact/blob/master/doc/data.md

SciFact has 1,409 claims and a corpus of 5,183 abstracts. The official release has 809 training claims and 300 dev claims with labels, plus 300 test claims whose labels are not public. Since we can't evaluate on the official test set, we only use the 1,109 labeled claims and split them ourselves.

## Splits

| File | Claims | Where it comes from |
| --- | ---: | --- |
| `data/claims_train.jsonl` | 709 | Official train set, minus the 100 dev claims |
| `data/claims_dev.jsonl` | 100 | Held out from the official train set |
| `data/claims_test.jsonl` | 300 | Official dev set (used as our test set) |
| `data/corpus.jsonl` | 5,183 abstracts | Official corpus, shared by all splits |

Note that the file names refer to our splits, not the official SciFact ones. To make the dev set, we sorted the official training claims by ID, shuffled them with `random.Random(5300)`, and took the first 100. No claim ID appears in more than one split. `data/split_manifest.json` records the seed, split sizes, and checksums of the files, and `prepare_scifact.py` regenerates the splits from the official download.

## Labels

Each example is a claim paired with one of the abstracts it cites. The label comes from the evidence annotations:

- SUPPORT evidence -> Supports
- CONTRADICT evidence -> Refutes
- abstract is in `cited_doc_ids` but has no evidence entry -> Not Enough Info (NEI)

We only label cited abstracts this way. We don't treat every other abstract in the corpus as NEI.

Label counts per split (these count claim-abstract pairs, so they are larger than the number of claims since some claims cite more than one abstract):

| Split | Supports | Refutes | NEI | Total pairs |
| --- | ---: | ---: | ---: | ---: |
| Train | 316 | 170 | 317 | 803 |
| Dev | 54 | 24 | 38 | 116 |
| Test | 138 | 71 | 131 | 340 |

## Format

All files are JSON Lines (one JSON object per line), and we kept SciFact's original field names.

Claim files have these fields:
- `id`: claim ID (int)
- `claim`: the claim text
- `cited_doc_ids`: list of abstract IDs the claim cites
- `evidence`: maps an abstract ID to a list of rationales, where each rationale has a `label` (SUPPORT or CONTRADICT) and `sentences` (0-indexed sentence numbers in the abstract)

Example (from the SciFact docs):

```json
{"id": 263, "claim": "Citrullinated proteins externalized in neutrophil extracellular traps act indirectly to disrupt the inflammatory cycle.", "evidence": {"11328820": [{"sentences": [7, 9], "label": "CONTRADICT"}], "30041340": [{"sentences": [0, 1], "label": "CONTRADICT"}, {"sentences": [11], "label": "CONTRADICT"}]}, "cited_doc_ids": [11328820, 30041340, 14853989]}
```

This claim gives three pairs: abstracts 11328820 and 30041340 are Refutes, and 14853989 is NEI since it is cited but has no evidence.

Corpus records have `doc_id` (int), `title`, `abstract` (list of sentences), and `structured` (bool, whether the abstract has section headings).

## Stress test data

Later in the project we will make edited versions of claims from these splits (negation, flipping increase/decrease, changing scope, paraphrasing) while keeping the abstract the same, and label each one by hand. These don't exist yet, so they are not in this submission.
