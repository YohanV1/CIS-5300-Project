"""Seed ensemble: average the label probabilities of several runs and take the most likely label.

Each input is a prediction file written by strong_baseline.py or qwen_baseline.py, with
"probs" for every pair. No training is needed. With --gold, the script also prints the macro F1
of each input run and of the ensemble.

Usage (from the repository root):
  python "Final Submission/code/seed_ensemble.py" \\
      --inputs "Milestone 2/output/strong_roberta-large-mnli_seed"{1,2,3}"_test.jsonl" \\
      --gold "Milestone 2/data/pairs_test.jsonl" \\
      --output "Final Submission/output/ensemble/ensemble_roberta-large-mnli_test.jsonl"
"""

import argparse
import json
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "Milestone 2", "code"))
from score import LABELS, compute_scores  # noqa: E402


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--inputs", nargs="+", required=True, help="prediction files with probs, one per run")
    ap.add_argument("--output", required=True)
    ap.add_argument("--gold", help="gold pairs file, to print scores")
    args = ap.parse_args()

    runs = [{r["id"]: r for r in read_jsonl(p)} for p in args.inputs]
    ids = list(runs[0])
    assert all(set(run) == set(ids) for run in runs), "input files cover different pairs"

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    ensemble = {}
    with open(args.output, "w") as f:
        for i in ids:
            probs = {lab: sum(run[i]["probs"][lab] for run in runs) / len(runs) for lab in LABELS}
            label = max(LABELS, key=lambda lab: probs[lab])
            ensemble[i] = label
            f.write(json.dumps({"id": i, "label": label,
                                "probs": {lab: round(p, 6) for lab, p in probs.items()}}) + "\n")

    if args.gold:
        gold = {r["id"]: r["label"] for r in read_jsonl(args.gold)}
        for path, run in zip(args.inputs, runs):
            s = compute_scores([gold[i] for i in ids], [run[i]["label"] for i in ids])
            print(f"{os.path.basename(path):55s} macro F1 {100 * s['macro_f1']:.1f}  acc {100 * s['accuracy']:.1f}")
        s = compute_scores([gold[i] for i in ids], [ensemble[i] for i in ids])
        print(f"{'ensemble (mean of probabilities)':55s} macro F1 {100 * s['macro_f1']:.1f}  acc {100 * s['accuracy']:.1f}  "
              + "  ".join(f"F1 {lab} {100 * s['per_label'][lab]['f1']:.1f}" for lab in LABELS))
    print(f"wrote {len(ids)} predictions to {args.output}")


if __name__ == "__main__":
    main()
