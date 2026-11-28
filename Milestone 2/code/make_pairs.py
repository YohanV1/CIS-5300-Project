"""Turn SciFact claim files into one row per (claim, cited abstract) pair.

Label rule:
  the abstract has SUPPORT evidence     -> Supports
  the abstract has CONTRADICT evidence  -> Refutes
  cited, but no evidence entry          -> NEI
Only cited abstracts are used. We never pair a claim with a random abstract.

Each output row also records two things we need for the analysis later:
  train_abstract_overlap  for dev/test rows, how this abstract shows up in the train pairs:
                            "unseen"      the abstract is not in any train pair
                            "same_label"  some train pair with this abstract has the same label
                            "diff_label"  the abstract is in train, but only with other labels
                          train rows get "train".
  nearest_train_claim     for dev/test rows, the most similar train claim that cites the same
                          abstract (word-set Jaccard), with its label. null if there is none.

Usage:
  python code/make_pairs.py --data data
"""

import argparse
import json
import os
import re

LABEL_MAP = {"SUPPORT": "Supports", "CONTRADICT": "Refutes"}

EXPECTED = {
    "train": {"Supports": 316, "Refutes": 170, "NEI": 317},
    "dev": {"Supports": 54, "Refutes": 24, "NEI": 38},
    # M1 reported NEI=131 / 340 pairs. Official claim 1245 lists abstract 7662395 twice in
    # cited_doc_ids, so M1 counted that NEI pair twice. We keep it once.
    "test": {"Supports": 138, "Refutes": 71, "NEI": 130},
}


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def words(text):
    return set(re.findall(r"\w+", text.lower()))


def jaccard(a, b):
    return len(a & b) / len(a | b) if a | b else 0.0


def build_pairs(claims, corpus):
    pairs = []
    for c in claims:
        # dict.fromkeys drops repeated doc ids but keeps their order
        for doc_id in dict.fromkeys(c["cited_doc_ids"]):
            doc = corpus[doc_id]
            groups = c["evidence"].get(str(doc_id), [])
            labels = {g["label"] for g in groups}
            if len(labels) > 1:
                raise ValueError(f"claim {c['id']} doc {doc_id} has mixed evidence labels: {labels}")
            label = LABEL_MAP[labels.pop()] if labels else "NEI"
            rationale = sorted({i for g in groups for i in g["sentences"]})
            pairs.append({
                "id": f"{c['id']}_{doc_id}",
                "claim_id": c["id"],
                "doc_id": doc_id,
                "claim": c["claim"],
                "title": doc["title"],
                "abstract": " ".join(doc["abstract"]),
                "abstract_sentences": doc["abstract"],
                "rationale_sentences": rationale,
                "label": label,
                "variant": "original",
            })
    return pairs


def add_train_overlap(pairs, train_pairs):
    by_doc = {}
    for p in train_pairs:
        by_doc.setdefault(p["doc_id"], []).append(p)
    for p in pairs:
        seen = by_doc.get(p["doc_id"], [])
        if not seen:
            p["train_abstract_overlap"] = "unseen"
            p["nearest_train_claim"] = None
            continue
        same = any(t["label"] == p["label"] for t in seen)
        p["train_abstract_overlap"] = "same_label" if same else "diff_label"
        w = words(p["claim"])
        best = max(seen, key=lambda t: jaccard(w, words(t["claim"])))
        p["nearest_train_claim"] = {
            "claim_id": best["claim_id"],
            "claim": best["claim"],
            "label": best["label"],
            "jaccard": round(jaccard(w, words(best["claim"])), 3),
        }


def count(pairs, key):
    out = {}
    for p in pairs:
        out[p[key]] = out.get(p[key], 0) + 1
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data")
    args = ap.parse_args()

    corpus = {d["doc_id"]: d for d in read_jsonl(os.path.join(args.data, "corpus.jsonl"))}
    splits = {s: build_pairs(read_jsonl(os.path.join(args.data, f"claims_{s}.jsonl")), corpus)
              for s in ["train", "dev", "test"]}

    for p in splits["train"]:
        p["train_abstract_overlap"] = "train"
        p["nearest_train_claim"] = None
    add_train_overlap(splits["dev"], splits["train"])
    add_train_overlap(splits["test"], splits["train"])

    for s, pairs in splits.items():
        labels = count(pairs, "label")
        ids = [p["id"] for p in pairs]
        assert len(ids) == len(set(ids)), f"duplicate pair ids in {s}"
        assert labels == EXPECTED[s], f"{s}: got {labels}, expected {EXPECTED[s]}"
        path = os.path.join(args.data, f"pairs_{s}.jsonl")
        with open(path, "w") as f:
            for p in pairs:
                f.write(json.dumps(p, ensure_ascii=False) + "\n")
        line = f"{s:5s} {len(pairs):4d} pairs  " + "  ".join(f"{k}={labels[k]}" for k in ["Supports", "Refutes", "NEI"])
        if s != "train":
            ov = count(pairs, "train_abstract_overlap")
            line += "  | abstract in train: " + "  ".join(f"{k}={ov.get(k, 0)}" for k in ["unseen", "same_label", "diff_label"])
        print(line)
    print("Counts match the expected table.")


if __name__ == "__main__":
    main()
