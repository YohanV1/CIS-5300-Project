"""Does the model treat a negation word in the claim as a cue for Refutes?

Prints:
  1. label mix of train and test claims with and without a negation word
  2. for each model in --pred-dir, predictions on the negation edits, split by whether the edited
     claim contains a negation word and by its gold label

Negation words: not, no, cannot, never, neither, nor, without, fail(s), lack(s/ing), and n't.

Usage (from the Milestone 3 folder):
  python code/negation_cue.py --pred-dir output/edit_pilot > output/negation_cue.txt
"""

import argparse
import collections
import glob
import json
import os
import re

NEG = re.compile(r"\b(not|no|cannot|never|neither|nor|without|fails?|lack(s|ing)?)\b|n't\b", re.I)
LABELS = ["Supports", "Refutes", "NEI"]


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--m2-data", default="../Milestone 2/data")
    ap.add_argument("--edits", default="data/pairs_edits.jsonl")
    ap.add_argument("--pred-dir", default="output/edit_pilot")
    args = ap.parse_args()

    print("Label mix (%) of claims with and without a negation word")
    for split in ("train", "test"):
        rows = read_jsonl(os.path.join(args.m2_data, f"pairs_{split}.jsonl"))
        for has in (True, False):
            sub = [r for r in rows if bool(NEG.search(r["claim"])) == has]
            c = collections.Counter(r["label"] for r in sub)
            print(f"  {split:5s} {'with' if has else 'without':7s} negation  n={len(sub):4d}  "
                  + "  ".join(f"{lab}={100 * c[lab] / len(sub):3.0f}" for lab in LABELS))

    edits = [r for r in read_jsonl(args.edits) if r["variant"] == "negation"]
    for path in sorted(glob.glob(os.path.join(args.pred_dir, "edits_*_edited.jsonl"))):
        model = os.path.basename(path)[len("edits_"):-len("_edited.jsonl")]
        pred = {r["id"]: r["label"] for r in read_jsonl(path)}
        print(f"\n{model}: predictions on negation edits")
        for has in (True, False):
            for gold in ("Supports", "Refutes"):
                sub = [r for r in edits if bool(NEG.search(r["claim"])) == has and r["label"] == gold]
                if sub:
                    c = collections.Counter(pred[r["id"]] for r in sub)
                    print(f"  edited claim {'has' if has else 'lacks'} negation, gold {gold:8s} n={len(sub):2d}  "
                          "predicted " + "  ".join(f"{lab}={c[lab]}" for lab in LABELS))


if __name__ == "__main__":
    main()
