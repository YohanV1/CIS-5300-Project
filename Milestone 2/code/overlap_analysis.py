"""Does the model do better on test abstracts it already saw in training?

For each test pair, data/pairs_test.jsonl records train_abstract_overlap:
  unseen      the abstract is in no train pair
  same_label  the abstract is in train, and some train pair with it has the same label
  diff_label  the abstract is in train, but only with other labels

The three groups have different label mixes, so we report accuracy for each
(group, gold label) cell. We also check, for the diff_label pairs a model gets wrong,
how often its prediction equals the label of the most similar train claim on that abstract.

Usage:
  python code/overlap_analysis.py --data data --output output
"""

import argparse
import collections
import json
import os
import statistics

LABELS = ["Supports", "Refutes", "NEI"]
GROUPS = ["unseen", "same_label", "diff_label"]
SYSTEMS = {
    "roberta-large-mnli, zero-shot": ["zeroshot_roberta-large-mnli_test.jsonl"],
    "roberta-base, fine-tuned": [f"strong_roberta-base_seed{k}_test.jsonl" for k in (1, 2, 3)],
    "roberta-large-mnli, fine-tuned": [f"strong_roberta-large-mnli_seed{k}_test.jsonl" for k in (1, 2, 3)],
}


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data")
    ap.add_argument("--output", default="output")
    args = ap.parse_args()

    gold = {r["id"]: r for r in read_jsonl(os.path.join(args.data, "pairs_test.jsonl"))}
    cells = {(g, lab): [i for i, r in gold.items() if r["train_abstract_overlap"] == g and r["label"] == lab]
             for g in GROUPS for lab in LABELS}

    print("Label mix per group")
    for g in GROUPS:
        c = collections.Counter(r["label"] for r in gold.values() if r["train_abstract_overlap"] == g)
        print(f"  {g:10s} " + "  ".join(f"{lab}={c[lab]}" for lab in LABELS))

    print("\nAccuracy (%) per gold label and group, mean over seeds")
    print(f"  {'system':32s} {'label':9s} " + " ".join(f"{g:>16s}" for g in GROUPS))
    for name, files in SYSTEMS.items():
        preds = [{r["id"]: r["label"] for r in read_jsonl(os.path.join(args.output, f))} for f in files]
        for lab in LABELS:
            row = []
            for g in GROUPS:
                ids = cells[(g, lab)]
                acc = statistics.mean(sum(p[i] == lab for i in ids) / len(ids) for p in preds)
                row.append(f"{100 * acc:5.0f} (n={len(ids):3d})")
            print(f"  {name:32s} {lab:9s} " + " ".join(f"{c:>16s}" for c in row))

    # A model that often swaps Supports and Refutes would sometimes "echo" the train label by
    # chance. So we compare with what we would expect from the same model's errors on unseen
    # abstracts: for each wrong diff_label pair with gold label g and train label x, add the
    # share of the model's errors on unseen pairs with gold label g that went to x.
    print("\ndiff_label errors whose prediction equals the nearest train claim's label")
    print("  (expected = what the model's error pattern on unseen abstracts would predict)")
    for name, files in SYSTEMS.items():
        parts, hit, tot, expected = [], 0, 0, 0.0
        for f in files:
            p = {r["id"]: r["label"] for r in read_jsonl(os.path.join(args.output, f))}
            unseen_errors = collections.defaultdict(collections.Counter)
            for i, r in gold.items():
                if r["train_abstract_overlap"] == "unseen" and p[i] != r["label"]:
                    unseen_errors[r["label"]][p[i]] += 1
            wrong = [i for i, r in gold.items() if r["train_abstract_overlap"] == "diff_label" and p[i] != r["label"]]
            echo = 0
            for i in wrong:
                x = gold[i]["nearest_train_claim"]["label"]
                echo += p[i] == x
                c = unseen_errors[gold[i]["label"]]
                expected += c[x] / sum(c.values())
            parts.append(f"{echo}/{len(wrong)}")
            hit, tot = hit + echo, tot + len(wrong)
        print(f"  {name:32s} " + "  ".join(parts) + f"  total {hit}/{tot} = {100 * hit / tot:.0f}%"
              f"  expected {expected:.1f} = {100 * expected / tot:.0f}%")


if __name__ == "__main__":
    main()
