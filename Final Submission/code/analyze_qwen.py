"""Results for the Qwen extension, next to the RoBERTa baseline.

Reads the prediction files written by qwen_baseline.py (default: Final Submission/output/qwen)
and prints:
  1. dev / test macro F1, test accuracy and per-label test F1 for every system found
  2. settings compared on dev only: number of few-shot demos, and the LoRA learning rate
  3. how often each system predicts each label on test
  4. accuracy by overlap group, per gold label, and how often wrong different-label
     predictions repeat the nearest training claim's label (the Milestone 2 analysis)
  5. the claim-edit results (Milestone 3 analysis) and the negation-word check; every seed of
     the LoRA systems, the first run of the others

The LoRA runs trained without overlapping abstracts, and their random-removal control, are read
from --qwen-dir/nooverlap when present (tags nooverlap and randdrop).

Systems with several runs (seeds, or demo draws for few-shot) are reported as mean ± sd.
A system is skipped if its files are missing, so this can run while results come in.

Usage (from the repository root):
  python "Final Submission/code/analyze_qwen.py" > "Final Submission/output/qwen_results.txt"
"""

import argparse
import glob
import json
import os
import shutil
import statistics
import subprocess
import sys
import tempfile

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
M2 = os.path.join(ROOT, "Milestone 2")
M3 = os.path.join(ROOT, "Milestone 3")
sys.path.insert(0, os.path.join(M2, "code"))
from score import LABELS, compute_scores  # noqa: E402
import overlap_analysis  # noqa: E402

GROUPS = ["unseen", "same_label", "diff_label"]


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def mean_sd(xs):
    xs = [100 * x for x in xs]
    return f"{statistics.mean(xs):5.1f}" + (f" ± {statistics.stdev(xs):3.1f}" if len(xs) > 1 else "      ")


def systems(qdir):
    """name -> list of run prefixes; each prefix + _{dev,test,edits}.jsonl is one run."""
    base = os.path.join(M2, "output", "strong_roberta-large-mnli_seed{}")
    cands = {
        "roberta-large-mnli, fine-tuned (baseline)": [base.format(k) for k in (1, 2, 3)],
        "Qwen2.5-1.5B, zero-shot": [os.path.join(qdir, "qwen-zs")],
        "Qwen2.5-1.5B, 3-shot": [os.path.join(qdir, f"qwen-fs3_seed{k}") for k in (1, 2, 3)],
        "Qwen2.5-1.5B, 6-shot": [os.path.join(qdir, f"qwen-fs6_seed{k}") for k in (1, 2, 3)],
        "Qwen2.5-1.5B, LoRA fine-tuned": [os.path.join(qdir, f"qwen-ft_seed{k}") for k in (1, 2, 3)],
        "Qwen LoRA, random removal (552)": [os.path.join(qdir, "nooverlap", f"qwen-ft_seed{k}_randdrop")
                                            for k in (1, 2, 3)],
        "Qwen LoRA, overlap removed (552)": [os.path.join(qdir, "nooverlap", f"qwen-ft_seed{k}_nooverlap")
                                             for k in (1, 2, 3)],
    }
    out = {}
    for name, runs in cands.items():
        runs = [r for r in runs if os.path.exists(r + "_test.jsonl")]
        if runs:
            out[name] = runs
    return out


def preds(path):
    return {r["id"]: r["label"] for r in read_jsonl(path)}


def scores(gold, pred, ids=None):
    ids = ids if ids is not None else list(gold)
    return compute_scores([gold[i]["label"] for i in ids], [pred[i] for i in ids])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--qwen-dir", default=os.path.join(ROOT, "Final Submission", "output", "qwen"))
    args = ap.parse_args()

    gold = {s: {r["id"]: r for r in read_jsonl(os.path.join(M2, "data", f"pairs_{s}.jsonl"))}
            for s in ("dev", "test")}
    systs = systems(args.qwen_dir)

    print("1. Macro F1, accuracy and per-label F1 (%), mean ± sd over runs")
    print(f"  {'system':42s} {'runs':>4s} {'dev F1':>12s} {'test F1':>12s} {'test acc':>12s}"
          + "".join(f" {'F1 ' + lab:>12s}" for lab in LABELS))
    for name, runs in systs.items():
        dev = [scores(gold["dev"], preds(r + "_dev.jsonl"))["macro_f1"] for r in runs]
        test = [scores(gold["test"], preds(r + "_test.jsonl")) for r in runs]
        print(f"  {name:42s} {len(runs):4d} {mean_sd(dev):>12s} {mean_sd([t['macro_f1'] for t in test]):>12s}"
              f" {mean_sd([t['accuracy'] for t in test]):>12s}"
              + "".join(f" {mean_sd([t['per_label'][lab]['f1'] for t in test]):>12s}" for lab in LABELS))

    print("\n2. Settings compared on dev only (macro F1 %)")
    for k in (0, 3, 6):
        runs = ([os.path.join(args.qwen_dir, "qwen-zs")] if k == 0 else
                [os.path.join(args.qwen_dir, f"qwen-fs{k}_seed{s}") for s in (1, 2, 3)])
        runs = [r for r in runs if os.path.exists(r + "_dev.jsonl")]
        if runs:
            dev = [scores(gold["dev"], preds(r + "_dev.jsonl"))["macro_f1"] for r in runs]
            print(f"  prompting, {k} demos ({len(runs)} draw{'s' if len(runs) > 1 else ''}): {mean_sd(dev)}")
    for log in sorted(glob.glob(os.path.join(args.qwen_dir, "qwen-ft_seed*_log.json"))):
        d = json.load(open(log))
        print(f"  LoRA, lr {d['args']['lr']:g}, seed {d['args']['seed']}"
              f"{' (' + d['args']['tag'] + ')' if d['args']['tag'] else ''}: best dev macro F1 "
              f"{100 * d['best_dev_macro_f1']:.1f} at epoch {d['best_epoch']}; per epoch "
              + " ".join(f"{100 * h['dev_macro_f1']:.1f}" for h in d["history"]))

    print("\n3. Predicted label counts on test (mean over runs; gold: "
          + ", ".join(f"{lab} {sum(r['label'] == lab for r in gold['test'].values())}" for lab in LABELS) + ")")
    for name, runs in systs.items():
        counts = {lab: statistics.mean(sum(v == lab for v in preds(r + "_test.jsonl").values()) for r in runs)
                  for lab in LABELS}
        print(f"  {name:42s} " + "  ".join(f"{lab} {counts[lab]:5.1f}" for lab in LABELS))

    print("\n4. Test accuracy (%) by overlap group, mean ± sd over runs")
    print(f"  {'system':42s}" + "".join(f" {g:>14s}" for g in GROUPS))
    for name, runs in systs.items():
        cols = []
        for g in GROUPS:
            ids = [i for i, r in gold["test"].items() if r["train_abstract_overlap"] == g]
            cols.append(mean_sd([scores(gold["test"], preds(r + "_test.jsonl"), ids)["accuracy"] for r in runs]))
        print(f"  {name:42s}" + "".join(f" {c:>14s}" for c in cols))
    print()
    overlap_analysis.SYSTEMS = {name: [r + "_test.jsonl" for r in runs] for name, runs in systs.items()}
    argv = sys.argv
    sys.argv = [argv[0], "--data", os.path.join(M2, "data"), "--output", "/"]
    overlap_analysis.main()
    sys.argv = argv
    sys.stdout.flush()

    print("\n5. Claim edits (every seed of the LoRA systems; demo draw 1 or the single run otherwise)")
    tmp = tempfile.mkdtemp()
    try:
        for name, runs in systs.items():
            for run in (runs if "LoRA" in name else runs[:1]):
                if not os.path.exists(run + "_edits.jsonl"):
                    continue
                short = os.path.basename(run)
                shutil.copy(run + "_test.jsonl", os.path.join(tmp, f"edits_{short}_original.jsonl"))
                shutil.copy(run + "_edits.jsonl", os.path.join(tmp, f"edits_{short}_edited.jsonl"))
        # the baseline's edit predictions come from the Milestone 3 edit pilot (full-data model, seed 1)
        for which in ("original", "edited"):
            src = os.path.join(M3, "output", "edit_pilot", f"edits_t4full_seed1_{which}.jsonl")
            shutil.copy(src, os.path.join(tmp, f"edits_roberta-t4full_seed1_{which}.jsonl"))
        for script in ("analyze_edits.py", "negation_cue.py"):
            res = subprocess.run([sys.executable, os.path.join(M3, "code", script), "--pred-dir", tmp],
                                 cwd=M3, capture_output=True, text=True)
            print(res.stdout + res.stderr)
    finally:
        shutil.rmtree(tmp)


if __name__ == "__main__":
    main()
