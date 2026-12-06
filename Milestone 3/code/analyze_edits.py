"""Results for the edit pilot.

For each model we need two prediction files in --pred-dir:
  edits_{model}_original.jsonl   predictions on the original test pairs (Milestone 2 pairs_test)
  edits_{model}_edited.jsonl     predictions on the edited pairs (data/pairs_edits.jsonl)
Both must come from the same checkpoint, so each edited pair is compared with its own original.

For every edit type we report, overall and split by whether the abstract was seen in training:
  n            edited pairs
  acc orig     accuracy on the original pairs these edits come from
  acc edit     accuracy on the edited pairs
  both right   the model is right on the original AND on the edit (contrast-set consistency)
  changed      the model's prediction changed after the edit
  stuck        the edit is wrong AND the prediction equals the original pair's gold label
               (the model answered as if the claim had not been edited); only for edits whose
               gold label changed
Rows are also split by the label change (e.g. Supports->Refutes), because a model can handle one
direction and not the other. Paraphrases and swaps whose label should stay the same are where
"changed" should be low; negations and label-flipping swaps are where it should be high.

Usage (from the Milestone 3 folder):
  python code/analyze_edits.py --pred-dir output/edit_pilot > output/edit_pilot_results.txt
"""

import argparse
import collections
import csv
import glob
import json
import os

TYPES = ["negation", "swap", "paraphrase"]


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def pct(k, n):
    return f"{100 * k / n:5.1f}" if n else "    -"


def summarize(rows, orig, edit):
    n = len(rows)
    flips = [r for r in rows if r["label"] != r["original_label"]]
    return {
        "n": n,
        "acc orig": pct(sum(orig[r["edit_of"]] == r["original_label"] for r in rows), n),
        "acc edit": pct(sum(edit[r["id"]] == r["label"] for r in rows), n),
        "both right": pct(sum(orig[r["edit_of"]] == r["original_label"] and edit[r["id"]] == r["label"]
                              for r in rows), n),
        "changed": pct(sum(edit[r["id"]] != orig[r["edit_of"]] for r in rows), n),
        "stuck": pct(sum(edit[r["id"]] != r["label"] and edit[r["id"]] == r["original_label"] for r in flips),
                     len(flips)),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--edits", default="data/pairs_edits.jsonl")
    ap.add_argument("--sheet", default="edits/edit_sheet.csv", help="only used to count reviewer changes")
    ap.add_argument("--m2-data", default="../Milestone 2/data")
    ap.add_argument("--pred-dir", default="output/edit_pilot")
    args = ap.parse_args()

    edits = read_jsonl(args.edits)
    test = read_jsonl(os.path.join(args.m2_data, "pairs_test.jsonl"))
    test_claims = {(p["doc_id"], p["claim"]) for p in test}
    for r in edits:
        r["seen"] = "seen" if r["train_abstract_overlap"] != "unseen" else "unseen"
        # Some swaps reproduce another test claim on the same abstract word for word.
        r["duplicate"] = (r["doc_id"], r["claim"]) in test_claims

    print(f"{len(edits)} edited pairs; " + ", ".join(
        f"{t} {sum(r['variant'] == t for r in edits)}" for t in TYPES)
        + f"; {sum(r['duplicate'] for r in edits)} are word-for-word copies of another test claim")
    if os.path.exists(args.sheet):
        with open(args.sheet, newline="", encoding="utf-8-sig") as f:
            sheet = [r for r in csv.DictReader(f) if (r.get("edited_claim") or "").strip()
                     and not (r.get("skip_reason") or "").strip()]
        changed = sum((r.get("notes") or "").strip().lower().startswith("changed") for r in sheet)
        print(f"reviewer changes (notes starting with 'changed'): {changed} of {len(sheet)} "
              f"finished rows ({pct(changed, len(sheet)).strip()}%)")

    models = sorted(os.path.basename(p)[len("edits_"):-len("_edited.jsonl")]
                    for p in glob.glob(os.path.join(args.pred_dir, "edits_*_edited.jsonl")))
    if not models:
        raise SystemExit(f"no edits_*_edited.jsonl files in {args.pred_dir}")

    cols = ["n", "acc orig", "acc edit", "both right", "changed", "stuck"]
    for model in models:
        orig = {r["id"]: r["label"] for r in read_jsonl(os.path.join(args.pred_dir, f"edits_{model}_original.jsonl"))}
        edit = {r["id"]: r["label"] for r in read_jsonl(os.path.join(args.pred_dir, f"edits_{model}_edited.jsonl"))}
        missing = [r["id"] for r in edits if r["id"] not in edit or r["edit_of"] not in orig]
        if missing:
            raise SystemExit(f"{model}: {len(missing)} edited pairs have no prediction, e.g. {missing[0]}")

        print(f"\n=== {model} (all numbers in %, except n)")
        print(f"  {'edit type':12s} {'subset':22s} " + " ".join(f"{c:>10s}" for c in cols))
        for t in TYPES:
            rows = [r for r in edits if r["variant"] == t]
            subsets = [("all", rows), ("seen abstract", [r for r in rows if r["seen"] == "seen"]),
                       ("unseen abstract", [r for r in rows if r["seen"] == "unseen"])]
            by_change = collections.defaultdict(list)
            for r in rows:
                by_change[f"{r['original_label']}->{r['label']}"].append(r)
            subsets += sorted(by_change.items())
            if t == "swap":
                subsets.append(("no duplicates", [r for r in rows if not r["duplicate"]]))
                for kind in ("entities", "direction"):
                    subsets.append((f"swap_kind={kind}", [r for r in rows if r.get("swap_kind") == kind]))
            for name, sub in subsets:
                if not sub:
                    continue
                s = summarize(sub, orig, edit)
                print(f"  {t:12s} {name:22s} " + " ".join(f"{str(s[c]):>10s}" for c in cols))


if __name__ == "__main__":
    main()
