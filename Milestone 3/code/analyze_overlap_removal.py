"""Results for the overlap-removal experiment.

Reads the prediction files in --output (strong_roberta-large-mnli_seed{K}_{tag}_{split}.jsonl for
tag in t4full, nooverlap, randdrop) and prints:
  1. dev and test macro F1 / accuracy per setting, overall and by train_abstract_overlap group
  2. the Milestone 2 overlap analysis (accuracy per gold label and group, and how often wrong
     diff_label predictions repeat the nearest train claim's label) for the three settings

The overlap groups always refer to the FULL Milestone 2 train set, so for the nooverlap models
"same_label" and "diff_label" mean "this abstract was removed from training".

Usage (from the Milestone 3 folder):
  python code/analyze_overlap_removal.py --m2 "../Milestone 2" --output output > output/overlap_removal_results.txt
"""

import argparse
import os
import statistics
import sys

SETTINGS = {
    "full train (t4full)": "t4full",
    "random removal (randdrop)": "randdrop",
    "overlap removed (nooverlap)": "nooverlap",
}
GROUPS = ["all", "unseen", "same_label", "diff_label"]


def mean_sd(xs):
    return f"{statistics.mean(xs):5.1f}" + (f" ± {statistics.stdev(xs):3.1f}" if len(xs) > 1 else "")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--m2", default="../Milestone 2")
    ap.add_argument("--output", default="output")
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    args = ap.parse_args()

    sys.path.insert(0, os.path.join(args.m2, "code"))
    import overlap_analysis
    from score import compute_scores

    data = os.path.join(args.m2, "data")
    read = overlap_analysis.read_jsonl
    gold = {s: {r["id"]: r for r in read(os.path.join(data, f"pairs_{s}.jsonl"))} for s in ("dev", "test")}

    def files(tag, split):
        return [os.path.join(args.output, f"strong_roberta-large-mnli_seed{k}_{tag}_{split}.jsonl")
                for k in args.seeds]

    print("Macro F1 / accuracy (%), mean ± sd over seeds", " ".join(map(str, args.seeds)))
    print(f"{'setting':28s} {'dev F1':>11s}  " + "  ".join(f"{'test ' + g:>25s}" for g in GROUPS))
    for name, tag in SETTINGS.items():
        dev = []
        for path in files(tag, "dev"):
            p = {r["id"]: r["label"] for r in read(path)}
            dev.append(100 * compute_scores([r["label"] for r in gold["dev"].values()],
                                            [p[i] for i in gold["dev"]])["macro_f1"])
        cols = []
        for g in GROUPS:
            f1, acc = [], []
            for path in files(tag, "test"):
                p = {r["id"]: r["label"] for r in read(path)}
                ids = [i for i, r in gold["test"].items() if g == "all" or r["train_abstract_overlap"] == g]
                s = compute_scores([gold["test"][i]["label"] for i in ids], [p[i] for i in ids])
                f1.append(100 * s["macro_f1"])
                acc.append(100 * s["accuracy"])
            cols.append(f"{mean_sd(f1)} / {mean_sd(acc)}")
        print(f"{name:28s} {mean_sd(dev):>11s}  " + "  ".join(f"{c:>25s}" for c in cols))
    print()

    # Reuse the Milestone 2 analysis with our settings as the systems.
    overlap_analysis.SYSTEMS = {name: files(tag, "test") for name, tag in SETTINGS.items()}
    sys.argv = [sys.argv[0], "--data", data, "--output", "."]
    overlap_analysis.main()


if __name__ == "__main__":
    main()
