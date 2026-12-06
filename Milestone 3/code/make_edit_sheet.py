"""Pick test pairs for the edit pilot and write the sheet we fill in by hand.

Three edit types (see edits/GUIDELINES.md):
  swap        swap the two things a claim compares, or reverse its direction (Supports/Refutes only)
  negation    negate the claim (Supports/Refutes only)
  paraphrase  reword without changing the meaning (any label)

Selection, test pairs only:
  - swap gets every Supports/Refutes pair whose claim has a comparison or direction word
    (than, compared, more, less, increases, reduces, ...), one pair per claim (59 pairs).
  - negation and paraphrase get up to --per-type pairs each, about half on abstracts seen in
    training (same_label or diff_label) and half on unseen abstracts, drawn at random.
    Paraphrase is about 60% Supports/Refutes and 40% NEI.
  - A claim (claim_id) is used by at most one edit type and at most once, so no claim is edited
    twice. We draw more than the 50 per type we need, so unsuitable claims can be skipped.
Rows are dealt out to annotators in turn within each edit type.

The sheet leaves out the overlap group and the model's predictions, so they cannot affect how
we edit or label.

Usage (from the Milestone 3 folder):
  python code/make_edit_sheet.py --m2-data "../Milestone 2/data" --out edits/edit_sheet.csv
"""

import argparse
import csv
import json
import os
import random
import re

COMPARISON = re.compile(
    r"\b(than|compared|versus|vs\.?|relative to|more|less|higher|lower|greater|fewer|"
    r"increases?|increased|decreases?|decreased|reduces?|reduced|elevated)\b", re.I)
ANNOTATORS = ["Amogh", "Binoy", "Yohan"]
COLUMNS = ["edit_id", "edit_type", "annotator", "source_id", "original_label", "original_claim",
           "edited_claim", "edited_label", "swap_kind", "skip_reason", "notes",
           "title", "evidence", "abstract"]


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def numbered(sentences, idx):
    return " ".join(f"[{i}] {sentences[i]}" for i in idx)


def pick(pool, n, used, rng):
    """Draw up to n pairs, half seen and half unseen, skipping claims already used."""
    out = []
    for seen in (True, False):
        group = [p for p in pool if (p["train_abstract_overlap"] != "unseen") == seen]
        rng.shuffle(group)
        want = n // 2 + (n % 2 if seen else 0)
        for p in group:
            if len([q for q in out if (q["train_abstract_overlap"] != "unseen") == seen]) >= want:
                break
            if p["claim_id"] not in used:
                used.add(p["claim_id"])
                out.append(p)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--m2-data", default="../Milestone 2/data")
    ap.add_argument("--out", default="edits/edit_sheet.csv")
    ap.add_argument("--per-type", type=int, default=66, help="pairs for negation and paraphrase")
    ap.add_argument("--seed", type=int, default=5300)
    args = ap.parse_args()

    test = sorted(read_jsonl(os.path.join(args.m2_data, "pairs_test.jsonl")), key=lambda p: p["id"])
    rng = random.Random(args.seed)
    used = set()

    chosen = {}
    sr = [p for p in test if p["label"] != "NEI"]
    chosen["swap"] = pick([p for p in sr if COMPARISON.search(p["claim"])], len(sr), used, rng)
    chosen["negation"] = pick(sr, args.per_type, used, rng)
    # Paraphrase: about 60% Supports/Refutes, 40% NEI. Without this it ends up mostly NEI, since
    # swap and negation already used many Supports/Refutes claims.
    n_sr = round(0.6 * args.per_type)
    chosen["paraphrase"] = (pick(sr, n_sr, used, rng)
                            + pick([p for p in test if p["label"] == "NEI"], args.per_type - n_sr, used, rng))

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    prefix = {"swap": "swp", "negation": "neg", "paraphrase": "par"}
    with open(args.out, "w", newline="", encoding="utf-8-sig") as f:  # BOM so Excel reads UTF-8
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        for etype in ("negation", "paraphrase", "swap"):
            rows = sorted(chosen[etype], key=lambda p: p["id"])
            rng.shuffle(rows)
            for k, p in enumerate(rows):
                sents = p["abstract_sentences"]
                w.writerow({
                    "edit_id": f"{prefix[etype]}_{k + 1:03d}",
                    "edit_type": etype,
                    "annotator": ANNOTATORS[k % len(ANNOTATORS)],
                    "source_id": p["id"],
                    "original_label": p["label"],
                    "original_claim": p["claim"],
                    "edited_claim": "", "edited_label": "", "swap_kind": "", "skip_reason": "", "notes": "",
                    "title": p["title"],
                    "evidence": numbered(sents, p["rationale_sentences"]) if p["rationale_sentences"] else "(none: NEI)",
                    "abstract": numbered(sents, range(len(sents))),
                })
            seen = sum(p["train_abstract_overlap"] != "unseen" for p in rows)
            labels = {lab: sum(p["label"] == lab for p in rows) for lab in ("Supports", "Refutes", "NEI")}
            print(f"{etype:10s} {len(rows):3d} pairs  seen={seen} unseen={len(rows) - seen}  "
                  + "  ".join(f"{k}={v}" for k, v in labels.items()))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
