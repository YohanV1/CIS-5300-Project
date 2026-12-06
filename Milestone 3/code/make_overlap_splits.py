"""Build the training sets for the overlap-removal experiment.

In Milestone 2, test pairs whose abstract also appears in the train pairs were much easier when
the train label matched and much harder when it did not. To test whether the model recalls the
abstract's train label, we retrain without those train pairs and compare with a control that
removes the same number of pairs at random.

Outputs (in --out):
  pairs_train_nooverlap.jsonl       train pairs minus every pair whose abstract is in a test pair
  pairs_train_randdrop_s{K}.jsonl   control, one per seed K: remove the same number of pairs
                                    with the same label mix, drawn only from pairs whose abstract
                                    is NOT in test. Same amount of data lost, all overlap kept.

Dev and test pairs are not changed.

Usage (from the Milestone 3 folder):
  python code/make_overlap_splits.py --m2-data "../Milestone 2/data" --out data
"""

import argparse
import collections
import json
import os
import random

LABELS = ["Supports", "Refutes", "NEI"]


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path, rows):
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def label_mix(rows):
    c = collections.Counter(r["label"] for r in rows)
    return {lab: c.get(lab, 0) for lab in LABELS}


def describe(name, rows, test_docs):
    mix = label_mix(rows)
    shared = sum(r["doc_id"] in test_docs for r in rows)
    print(f"{name:32s} {len(rows):4d} pairs  "
          + "  ".join(f"{lab}={mix[lab]}" for lab in LABELS)
          + f"  | abstract in test: {shared}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--m2-data", default="../Milestone 2/data")
    ap.add_argument("--out", default="data")
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    args = ap.parse_args()

    train = read_jsonl(os.path.join(args.m2_data, "pairs_train.jsonl"))
    test = read_jsonl(os.path.join(args.m2_data, "pairs_test.jsonl"))
    test_docs = {r["doc_id"] for r in test}

    overlap = [r for r in train if r["doc_id"] in test_docs]
    kept = [r for r in train if r["doc_id"] not in test_docs]
    removed_mix = label_mix(overlap)

    os.makedirs(args.out, exist_ok=True)
    describe("pairs_train (Milestone 2)", train, test_docs)
    describe("removed (abstract in test)", overlap, test_docs)

    assert not any(r["doc_id"] in test_docs for r in kept)
    write_jsonl(os.path.join(args.out, "pairs_train_nooverlap.jsonl"), kept)
    describe("pairs_train_nooverlap", kept, test_docs)

    # Control: drop the same number of pairs per label, only from pairs whose abstract is not in
    # test. Sorting by id first makes the draw depend only on the seed, not on file order.
    by_label = {lab: sorted((r for r in kept if r["label"] == lab), key=lambda r: r["id"])
                for lab in LABELS}
    for seed in args.seeds:
        rng = random.Random(5300 + seed)
        drop = set()
        for lab in LABELS:
            assert len(by_label[lab]) >= removed_mix[lab], f"not enough {lab} pairs to drop"
            drop.update(r["id"] for r in rng.sample(by_label[lab], removed_mix[lab]))
        rows = [r for r in train if r["id"] not in drop]
        assert len(rows) == len(kept)
        assert label_mix(rows) == label_mix(kept)
        assert sum(r["doc_id"] in test_docs for r in rows) == len(overlap)
        write_jsonl(os.path.join(args.out, f"pairs_train_randdrop_s{seed}.jsonl"), rows)
        describe(f"pairs_train_randdrop_s{seed}", rows, test_docs)


if __name__ == "__main__":
    main()
