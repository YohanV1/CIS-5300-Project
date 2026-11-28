"""Score claim verification predictions against gold labels.

Both files are JSONL. Each line needs at least "id" and "label".
Labels must be one of: Supports, Refutes, NEI.

Headline metric: macro F1 = the plain average of the F1 for each of the three labels.
We also print accuracy, per-label precision / recall / F1, and a confusion matrix.

Usage:
  python code/score.py --gold data/pairs_test.jsonl --pred output/simple_baseline_test.jsonl
  python code/score.py --gold ... --pred ... --json output/scores/simple_baseline_test.json
  python code/score.py --gold ... --pred ... --by train_abstract_overlap
      (also score each group of a field in the gold file separately)
"""

import argparse
import json
import os
import sys

LABELS = ["Supports", "Refutes", "NEI"]


def read_jsonl(path, what):
    rows = []
    with open(path) as f:
        for n, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as e:
                sys.exit(f"{what} file {path}, line {n}: not valid JSON ({e})")
            for key in ("id", "label"):
                if key not in row:
                    sys.exit(f"{what} file {path}, line {n}: missing field '{key}'")
            if row["label"] not in LABELS:
                sys.exit(f"{what} file {path}, line {n}: label '{row['label']}' is not one of {LABELS}")
            rows.append(row)
    return rows


def to_dict(rows, what):
    out = {}
    for r in rows:
        if r["id"] in out:
            sys.exit(f"{what} file has duplicate id: {r['id']}")
        out[r["id"]] = r
    return out


def check_ids(gold, pred):
    missing = gold.keys() - pred.keys()
    extra = pred.keys() - gold.keys()
    if missing or extra:
        msg = []
        if missing:
            msg.append(f"{len(missing)} gold ids have no prediction, e.g. {sorted(missing)[:3]}")
        if extra:
            msg.append(f"{len(extra)} predicted ids are not in gold, e.g. {sorted(extra)[:3]}")
        sys.exit("ID mismatch between gold and pred: " + "; ".join(msg))


def compute_scores(gold_labels, pred_labels):
    """gold_labels and pred_labels are lists of label strings, in the same order."""
    # confusion[g][p] = number of items with gold label g predicted as p
    confusion = {g: {p: 0 for p in LABELS} for g in LABELS}
    for g, p in zip(gold_labels, pred_labels):
        confusion[g][p] += 1

    per_label = {}
    for lab in LABELS:
        tp = confusion[lab][lab]
        fp = sum(confusion[g][lab] for g in LABELS if g != lab)
        fn = sum(confusion[lab][p] for p in LABELS if p != lab)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_label[lab] = {"precision": precision, "recall": recall, "f1": f1, "support": tp + fn}

    n = len(gold_labels)
    correct = sum(confusion[lab][lab] for lab in LABELS)
    return {
        "n": n,
        "accuracy": correct / n if n else 0.0,
        "macro_f1": sum(per_label[lab]["f1"] for lab in LABELS) / len(LABELS),
        "per_label": per_label,
        "confusion": confusion,
    }


def format_scores(s, title=None):
    lines = []
    if title:
        lines.append(title)
    lines.append(f"Macro F1: {100 * s['macro_f1']:.1f}")
    lines.append(f"Accuracy: {100 * s['accuracy']:.1f}  ({round(s['accuracy'] * s['n'])}/{s['n']})")
    lines.append("")
    lines.append(f"{'label':10s} {'precision':>9s} {'recall':>7s} {'F1':>6s} {'support':>8s}")
    for lab in LABELS:
        r = s["per_label"][lab]
        lines.append(f"{lab:10s} {100 * r['precision']:9.1f} {100 * r['recall']:7.1f} "
                     f"{100 * r['f1']:6.1f} {r['support']:8d}")
    lines.append("")
    lines.append("Confusion matrix (rows = gold, columns = predicted)")
    lines.append(f"{'':10s}" + "".join(f"{p:>10s}" for p in LABELS))
    for g in LABELS:
        lines.append(f"{g:10s}" + "".join(f"{s['confusion'][g][p]:10d}" for p in LABELS))
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gold", required=True, help="gold JSONL with id and label")
    ap.add_argument("--pred", required=True, help="prediction JSONL with id and label")
    ap.add_argument("--json", help="write the scores to this JSON file")
    ap.add_argument("--by", help="also report scores for each value of this field in the gold file")
    args = ap.parse_args()

    gold = to_dict(read_jsonl(args.gold, "gold"), "gold")
    pred = to_dict(read_jsonl(args.pred, "pred"), "pred")
    check_ids(gold, pred)

    ids = sorted(gold)
    scores = compute_scores([gold[i]["label"] for i in ids], [pred[i]["label"] for i in ids])
    print(format_scores(scores))

    result = {"gold": args.gold, "pred": args.pred, **scores}
    if args.by:
        groups = {}
        for i in ids:
            groups.setdefault(str(gold[i].get(args.by)), []).append(i)
        result["by"] = {"field": args.by, "groups": {}}
        for value, members in sorted(groups.items()):
            g = compute_scores([gold[i]["label"] for i in members], [pred[i]["label"] for i in members])
            result["by"]["groups"][value] = g
            print()
            print(format_scores(g, title=f"--- {args.by} = {value} ---"))

    if args.json:
        os.makedirs(os.path.dirname(args.json) or ".", exist_ok=True)
        with open(args.json, "w") as f:
            json.dump(result, f, indent=2)
            f.write("\n")


if __name__ == "__main__":
    main()
