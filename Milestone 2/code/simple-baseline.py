"""Majority class baseline.

Finds the most common label in the training pairs and predicts it for every
pair in the input file. Ties are broken by the fixed order Supports, Refutes, NEI.

Usage:
  python code/simple-baseline.py --train data/pairs_train.jsonl \
      --input data/pairs_test.jsonl --output output/simple_baseline_test.jsonl
"""

import argparse
import json
import os
from collections import Counter

LABELS = ["Supports", "Refutes", "NEI"]


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", required=True, help="training pairs (JSONL with a 'label' field)")
    ap.add_argument("--input", required=True, help="pairs to label (JSONL with an 'id' field)")
    ap.add_argument("--output", required=True, help="where to write predictions (JSONL: id, label)")
    args = ap.parse_args()

    counts = Counter(r["label"] for r in read_jsonl(args.train))
    majority = max(LABELS, key=lambda lab: counts[lab])  # max keeps the first label on a tie
    print("Train label counts:", {lab: counts[lab] for lab in LABELS})
    print("Majority label:", majority)

    rows = read_jsonl(args.input)
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    with open(args.output, "w") as f:
        for r in rows:
            f.write(json.dumps({"id": r["id"], "label": majority}) + "\n")
    print(f"Wrote {len(rows)} predictions to {args.output}")


if __name__ == "__main__":
    main()
