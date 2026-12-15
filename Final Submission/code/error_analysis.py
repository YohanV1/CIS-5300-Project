"""Error analysis for a claim verifier on the SciFact test pairs.

Every wrong prediction is put in exactly one category, checked in this order:

  evidence cut off       the gold label is Supports/Refutes, but every gold rationale sentence lies
                         past the 512-token limit, so the model never saw the evidence
  recalls train label    the abstract is in training only with other labels (diff_label), and the
                         prediction equals the label of the most similar training claim on it
  polarity flip          Supports <-> Refutes: the model found the evidence but read it backwards
  missed evidence        gold Supports/Refutes predicted NEI
  spurious evidence      gold NEI predicted Supports/Refutes (a related but non-evidential abstract)

It also reports flags that cut across categories (claim has a number, claim has a negation word,
some rationale sentence is cut off, gold label flagged as doubtful in our edit-pilot review) with
the error rate of flagged vs other pairs, and prints examples of errors made by every seed.

With --compare, it lists the pairs a second system fixes or breaks relative to the first
(majority vote over each system's seeds). Prediction files are JSONL with "id" and "label",
as written by Milestone 2/code/strong_baseline.py.

Truncation is measured with the roberta-large-mnli tokenizer (pip install tokenizers; it is
downloaded from the Hugging Face hub on first use). It reproduces the 62/339 truncated test pairs
reported in Milestone 2/strong-baseline.md.

Usage (from the repository root):
  python "Final Submission/code/error_analysis.py" > "Final Submission/output/error_analysis.txt"
  python "Final Submission/code/error_analysis.py" --compare path/to/qwen_seed1_test.jsonl ...
"""

import argparse
import collections
import csv
import json
import os
import re

LABELS = ["Supports", "Refutes", "NEI"]
CATEGORIES = ["evidence cut off", "recalls train label", "polarity flip", "missed evidence",
              "spurious evidence"]
MAX_LEN = 512
# Same word list as Milestone 3/code/negation_cue.py
NEG = re.compile(r"\b(not|no|cannot|never|neither|nor|without|fails?|lack(s|ing)?)\b|n't\b", re.I)
NUM = re.compile(r"\d|\b(percent|half|double|twice|fold)\b", re.I)
DOUBTFUL = re.compile(r"label is doubtful|label contradicts|label is hard to reconcile", re.I)

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
M2 = os.path.join(ROOT, "Milestone 2")
DEFAULT_PREDS = [os.path.join(M2, "output", f"strong_roberta-large-mnli_seed{k}_test.jsonl")
                 for k in (1, 2, 3)]


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def read_preds(paths, gold):
    preds = []
    for path in paths:
        p = {r["id"]: r["label"] for r in read_jsonl(path)}
        missing = set(gold) - set(p)
        if missing:
            raise SystemExit(f"{path}: no prediction for {len(missing)} test pairs")
        preds.append(p)
    return preds


def truncation_info(gold, tokenizer_name):
    """For each pair: (input truncated?, some rationale sentence cut?, all rationale sentences cut?).

    Mirrors strong_baseline.py: input is claim / (title + " " + abstract sentences), and only the
    abstract side is truncated to MAX_LEN tokens including special tokens.
    """
    from tokenizers import Tokenizer
    tok = Tokenizer.from_pretrained(tokenizer_name)

    def length(claim, sents, title):
        return len(tok.encode(claim, title + " " + " ".join(sents)).ids)

    info = {}
    for i, r in gold.items():
        sents, claim, title = r["abstract_sentences"], r["claim"], r["title"]
        if length(claim, sents, title) <= MAX_LEN:
            info[i] = (False, False, False)
            continue
        cut_some, cut_all = False, bool(r["rationale_sentences"])
        for s in r["rationale_sentences"]:
            if length(claim, sents[:s + 1], title) > MAX_LEN:   # sentence s does not fit whole
                cut_some = True
            if length(claim, sents[:s], title) < MAX_LEN:       # some of sentence s fits
                cut_all = False
        info[i] = (True, cut_some, cut_all)
    return info


def doubtful_labels(sheet):
    if not sheet or not os.path.exists(sheet):
        return set()
    with open(sheet, encoding="utf-8-sig") as f:
        return {r["source_id"] for r in csv.DictReader(f) if DOUBTFUL.search(r["skip_reason"])}


def category(r, pred, trunc):
    gold = r["label"]
    if gold != "NEI" and trunc[2]:
        return "evidence cut off"
    if r["train_abstract_overlap"] == "diff_label" and pred == r["nearest_train_claim"]["label"]:
        return "recalls train label"
    if {gold, pred} == {"Supports", "Refutes"}:
        return "polarity flip"
    if pred == "NEI":
        return "missed evidence"
    return "spurious evidence"


def majority(preds, i):
    c = collections.Counter(p[i] for p in preds)
    return c.most_common(1)[0][0]


def show(r, preds, trunc, indent="    "):
    n = r["nearest_train_claim"]
    print(f"{indent}[{r['id']}] gold={r['label']}  pred={'/'.join(p[r['id']] for p in preds)}  "
          f"overlap={r['train_abstract_overlap']}")
    print(f"{indent}  claim: {r['claim']}")
    if r["train_abstract_overlap"] != "unseen" and n:
        print(f"{indent}  nearest train claim ({n['label']}): {n['claim']}")
    for s in r["rationale_sentences"][:2]:
        print(f"{indent}  evidence s{s}: {r['abstract_sentences'][s][:220]}")
    if not r["rationale_sentences"]:
        print(f"{indent}  title: {r['title'][:160]}")
    if trunc[1]:
        print(f"{indent}  (rationale {'fully' if trunc[2] else 'partly'} cut off at {MAX_LEN} tokens)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gold", default=os.path.join(M2, "data", "pairs_test.jsonl"))
    ap.add_argument("--preds", nargs="+", default=DEFAULT_PREDS,
                    help="prediction files of the analysed system, one per seed")
    ap.add_argument("--compare", nargs="+", help="prediction files of a second system, one per seed")
    ap.add_argument("--sheet", default=os.path.join(ROOT, "Milestone 3", "edits", "edit_sheet.csv"),
                    help="edit-pilot sheet; its skip reasons mark doubtful gold labels")
    ap.add_argument("--tokenizer", default="FacebookAI/roberta-large-mnli")
    ap.add_argument("--examples", type=int, default=3, help="examples per category")
    args = ap.parse_args()

    gold = {r["id"]: r for r in read_jsonl(args.gold)}
    preds = read_preds(args.preds, gold)
    trunc = truncation_info(gold, args.tokenizer)
    doubtful = doubtful_labels(args.sheet) & set(gold)
    k = len(preds)

    print(f"System: {', '.join(os.path.basename(p) for p in args.preds)}")
    print(f"Test pairs: {len(gold)}; input cut at {MAX_LEN} tokens: {sum(t[0] for t in trunc.values())}; "
          f"some rationale sentence cut: {sum(t[1] for t in trunc.values())}; "
          f"all rationale sentences cut: {sum(t[2] for t in trunc.values())}")

    errors = [[i for i, r in gold.items() if p[i] != r["label"]] for p in preds]
    always = [i for i in gold if all(p[i] != gold[i]["label"] for p in preds)]
    ever = [i for i in gold if any(p[i] != gold[i]["label"] for p in preds)]
    print(f"Errors per seed: {[len(e) for e in errors]} (mean {sum(map(len, errors)) / k:.1f}); "
          f"wrong in every seed: {len(always)}; wrong in at least one: {len(ever)}")

    print("\nConfusion matrix, mean over seeds (rows gold, columns predicted)")
    print(f"  {'':9s}" + "".join(f"{lab:>10s}" for lab in LABELS))
    for g in LABELS:
        row = [sum(p[i] == q for p in preds for i, r in gold.items() if r["label"] == g) / k for q in LABELS]
        print(f"  {g:9s}" + "".join(f"{x:10.1f}" for x in row))

    # Categories: over all errors (mean per seed) and over the errors every seed makes.
    per_seed = collections.Counter()
    for p, errs in zip(preds, errors):
        for i in errs:
            per_seed[category(gold[i], p[i], trunc[i])] += 1
    stable = collections.Counter()
    stable_ids = collections.defaultdict(list)
    for i in always:
        cats = {category(gold[i], p[i], trunc[i]) for p in preds}
        c = cats.pop() if len(cats) == 1 else "mixed across seeds"
        stable[c] += 1
        stable_ids[c].append(i)
    total = sum(map(len, errors))
    print("\nError categories")
    print(f"  {'category':22s} {'all errors, mean/seed':>24s} {'wrong in every seed':>22s}")
    for c in CATEGORIES + ["mixed across seeds"]:
        if c == "mixed across seeds" and not stable[c]:
            continue
        print(f"  {c:22s} {per_seed[c] / k:10.1f} ({100 * per_seed[c] / total:4.1f}%)"
              f" {stable[c]:12d} ({100 * stable[c] / len(always):4.1f}%)")

    # Flags that cut across categories: error rate of flagged pairs vs the rest.
    flags = {
        "rationale fully cut off": lambda r: trunc[r["id"]][2],
        "rationale partly/fully cut off": lambda r: trunc[r["id"]][1],
        "claim has a number": lambda r: bool(NUM.search(r["claim"])),
        "claim has a negation word": lambda r: bool(NEG.search(r["claim"])),
        "gold label flagged doubtful": lambda r: r["id"] in doubtful,
    }
    print("\nError rate (%) of flagged vs other test pairs, mean over seeds")
    print(f"  {'flag':32s} {'n':>4s} {'flagged':>9s} {'others':>8s}   wrong in every seed")
    for name, f in flags.items():
        on = [i for i, r in gold.items() if f(r)]
        off = [i for i in gold if i not in set(on)]
        rate = lambda ids: 100 * sum(p[i] != gold[i]["label"] for p in preds for i in ids) / (k * len(ids)) if ids else 0
        print(f"  {name:32s} {len(on):4d} {rate(on):9.1f} {rate(off):8.1f}   "
              f"{sum(i in set(on) for i in always)}/{len(always)}")
    neg_r = [i for i, r in gold.items() if NEG.search(r["claim"]) and r["label"] != "Refutes"]
    print(f"  negation-word claims whose gold label is not Refutes: predicted Refutes in "
          f"{sum(p[i] == 'Refutes' for p in preds for i in neg_r) / k:.1f} of {len(neg_r)} (mean/seed)")

    print(f"\nExamples (errors made by every seed, up to {args.examples} per category)")
    for c in CATEGORIES + ["mixed across seeds"]:
        if not stable_ids[c]:
            continue
        print(f"\n  == {c} ({len(stable_ids[c])})")
        for i in stable_ids[c][:args.examples]:
            show(gold[i], preds, trunc[i])
    if doubtful & set(always):
        print("\n  == wrong in every seed, gold label flagged doubtful in the edit-pilot review")
        for i in sorted(doubtful & set(always)):
            show(gold[i], preds, trunc[i])

    if args.compare:
        other = read_preds(args.compare, gold)
        base_ok = {i: majority(preds, i) == r["label"] for i, r in gold.items()}
        new_ok = {i: majority(other, i) == r["label"] for i, r in gold.items()}
        fixed = [i for i in gold if not base_ok[i] and new_ok[i]]
        broken = [i for i in gold if base_ok[i] and not new_ok[i]]
        print(f"\nComparison with {', '.join(os.path.basename(p) for p in args.compare)} (majority vote over seeds)")
        print(f"  first system right: {sum(base_ok.values())}, second system right: {sum(new_ok.values())}; "
              f"fixed by the second: {len(fixed)}, broken by the second: {len(broken)}")
        for name, ids, src in [("fixed", fixed, preds), ("broken", broken, other)]:
            c = collections.Counter(category(gold[i], majority(src, i), trunc[i]) for i in ids)
            print(f"  {name} by category of the wrong prediction: " +
                  ", ".join(f"{cat} {c[cat]}" for cat in CATEGORIES if c[cat]))
        for name, ids in [("fixed", fixed), ("broken", broken)]:
            print(f"\n  == {name} (up to {args.examples})")
            for i in ids[:args.examples]:
                show(gold[i], preds + other, trunc[i])
                print("      (first system's seeds, then the second's)")


if __name__ == "__main__":
    main()
