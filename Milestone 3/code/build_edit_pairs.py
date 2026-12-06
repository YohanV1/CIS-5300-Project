"""Turn the filled-in edit sheet into a pair file the model can read.

Each finished row (edited_claim filled in, no skip_reason) becomes a copy of its source test
pair with the claim and label replaced. Extra fields:
  id               {source_id}__{edit_id}
  variant          the edit type (negation, paraphrase, swap)
  edit_id, edit_of the sheet row and the source test pair id
  original_label   the source pair's gold label
  swap_kind        entities or direction (swap rows only)
train_abstract_overlap and nearest_train_claim are kept from the source pair.

The script checks every row and stops with a list of problems if any are found. It also prints
how far each annotator has got, so it can be run before the sheet is finished.

Usage (from the Milestone 3 folder):
  python code/build_edit_pairs.py --sheet edits/edit_sheet.csv --out data/pairs_edits.jsonl
"""

import argparse
import collections
import csv
import json
import os
import sys

LABELS = {"supports": "Supports", "refutes": "Refutes", "nei": "NEI", "not enough info": "NEI"}
SWAP_KINDS = {"entities", "direction"}
# What UTF-8 text (e.g. α, β, γ, curly quotes) turns into when a spreadsheet reads it with the wrong encoding.
MANGLED = ["Ã", "Â", "â€", "Î±", "Î²", "Î³", "Ï", "�"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sheet", default="edits/edit_sheet.csv")
    ap.add_argument("--m2-data", default="../Milestone 2/data")
    ap.add_argument("--out", default="data/pairs_edits.jsonl")
    args = ap.parse_args()

    with open(os.path.join(args.m2_data, "pairs_test.jsonl")) as f:
        test = {p["id"]: p for p in map(json.loads, f)}
    with open(args.sheet, newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))

    problems, out = [], []
    progress = collections.defaultdict(collections.Counter)
    for r in rows:
        r = {k: (v or "").strip() for k, v in r.items()}
        eid, etype = r["edit_id"], r["edit_type"]
        if r["skip_reason"]:
            progress[r["annotator"]]["skipped"] += 1
            continue
        if not r["edited_claim"]:
            progress[r["annotator"]]["todo"] += 1
            continue
        progress[r["annotator"]]["done"] += 1

        src = test.get(r["source_id"])
        label = LABELS.get(r["edited_label"].lower())
        if src is None:
            problems.append(f"{eid}: unknown source_id {r['source_id']}")
            continue
        if label is None:
            problems.append(f"{eid}: edited_label must be Supports, Refutes or NEI, got {r['edited_label']!r}")
        if any(bad in r["edited_claim"] for bad in MANGLED):
            problems.append(f"{eid}: edited_claim looks garbled by the spreadsheet encoding ({r['edited_claim']!r}); "
                            "save as 'CSV UTF-8'")
        if r["edited_claim"] == src["claim"]:
            problems.append(f"{eid}: edited_claim is the same as the original")
        if etype == "swap" and r["swap_kind"].lower() not in SWAP_KINDS:
            problems.append(f"{eid}: swap_kind must be entities or direction, got {r['swap_kind']!r}")
        if etype == "paraphrase" and label and label != src["label"]:
            problems.append(f"{eid}: a paraphrase should keep the label ({src['label']}), got {label}; "
                            "skip the row if the meaning changed")
        out.append(dict(src, id=f"{src['id']}__{eid}", claim=r["edited_claim"], label=label,
                        variant=etype, edit_id=eid, edit_of=src["id"], original_label=src["label"],
                        swap_kind=r["swap_kind"].lower() or None))

    print("Progress per annotator")
    for name in sorted(progress):
        c = progress[name]
        print(f"  {name:8s} done={c['done']:3d}  skipped={c['skipped']:3d}  todo={c['todo']:3d}")

    if problems:
        print(f"\n{len(problems)} problem(s), nothing written:")
        for p in problems:
            print("  " + p)
        sys.exit(1)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        for p in out:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")

    print("\nFinished edits per type (seen = abstract in train)")
    for etype in ("negation", "paraphrase", "swap"):
        ps = [p for p in out if p["variant"] == etype]
        seen = sum(p["train_abstract_overlap"] != "unseen" for p in ps)
        flips = collections.Counter(f"{p['original_label']}->{p['label']}" for p in ps)
        print(f"  {etype:10s} {len(ps):3d}  seen={seen} unseen={len(ps) - seen}  "
              + "  ".join(f"{k}={v}" for k, v in sorted(flips.items())))
    print(f"wrote {len(out)} pairs to {args.out}")


if __name__ == "__main__":
    main()
