"""Build the results tables from the prediction files in output/.

Rows: majority baseline, zero-shot roberta-large-mnli, and each fine-tuned model
(mean and standard deviation over seeds). A second table splits test macro F1 by
train_abstract_overlap (is the test abstract in the train pairs, and with which label).

Usage:
  python code/make_results.py --data data --output output > output/results_tables.md
"""

import argparse
import glob
import json
import os
import re
import statistics
import sys

sys.path.insert(0, os.path.dirname(__file__))
from score import LABELS, compute_scores  # noqa: E402

GROUPS = ["unseen", "same_label", "diff_label"]


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def score_file(gold, path):
    pred = {r["id"]: r["label"] for r in read_jsonl(path)}
    assert set(pred) == set(gold), f"{path}: ids do not match gold"
    ids = sorted(gold)
    out = {"all": compute_scores([gold[i]["label"] for i in ids], [pred[i] for i in ids])}
    for g in GROUPS:
        sub = [i for i in ids if gold[i].get("train_abstract_overlap") == g]
        if sub:
            out[g] = compute_scores([gold[i]["label"] for i in sub], [pred[i] for i in sub])
    return out


def fmt(values):
    values = [100 * v for v in values]
    if len(values) == 1:
        return f"{values[0]:.1f}"
    return f"{statistics.mean(values):.1f} ± {statistics.stdev(values):.1f}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data")
    ap.add_argument("--output", default="output")
    args = ap.parse_args()

    gold = {s: {r["id"]: r for r in read_jsonl(os.path.join(args.data, f"pairs_{s}.jsonl"))}
            for s in ["dev", "test"]}

    # name -> list of (dev_scores, test_scores), one entry per seed
    systems = {}
    fixed = [("Majority class (NEI)", "simple_baseline"),
             ("roberta-large-mnli, zero-shot", "zeroshot_roberta-large-mnli")]
    for name, stem in fixed:
        d, t = (os.path.join(args.output, f"{stem}_{s}.jsonl") for s in ["dev", "test"])
        if os.path.exists(d) and os.path.exists(t):
            systems[name] = [(score_file(gold["dev"], d), score_file(gold["test"], t))]

    for t in sorted(glob.glob(os.path.join(args.output, "strong_*_seed*_test.jsonl"))):
        m = re.match(r"strong_(.+)_seed(\d+)_test\.jsonl", os.path.basename(t))
        d = t.replace("_test.jsonl", "_dev.jsonl")
        name = f"{m.group(1)}, fine-tuned"
        systems.setdefault(name, []).append((score_file(gold["dev"], d), score_file(gold["test"], t)))

    print("| System | Seeds | Dev macro F1 | Test macro F1 | Test accuracy | "
          + " | ".join(f"Test F1 {lab}" for lab in LABELS) + " |")
    print("| --- | ---: | ---: | ---: | ---: | " + " | ".join("---:" for _ in LABELS) + " |")
    for name, runs in systems.items():
        cells = [fmt([d["all"]["macro_f1"] for d, _ in runs]),
                 fmt([t["all"]["macro_f1"] for _, t in runs]),
                 fmt([t["all"]["accuracy"] for _, t in runs])]
        cells += [fmt([t["all"]["per_label"][lab]["f1"] for _, t in runs]) for lab in LABELS]
        print(f"| {name} | {len(runs)} | " + " | ".join(cells) + " |")

    n = {g: sum(1 for r in gold["test"].values() if r["train_abstract_overlap"] == g) for g in GROUPS}
    print()
    print("Test macro F1 and accuracy, split by whether the test abstract appears in the train pairs.")
    print()
    print("| System | " + " | ".join(f"{g} (n={n[g]}) F1 / acc" for g in GROUPS) + " |")
    print("| --- | " + " | ".join("---:" for _ in GROUPS) + " |")
    for name, runs in systems.items():
        cells = [f"{fmt([t[g]['macro_f1'] for _, t in runs])} / {fmt([t[g]['accuracy'] for _, t in runs])}"
                 for g in GROUPS]
        print(f"| {name} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
