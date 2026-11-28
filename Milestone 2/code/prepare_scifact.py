"""Rebuild our local SciFact splits from the official release.

Our splits:
  claims_train.jsonl  709 claims from the official train set
  claims_dev.jsonl    100 claims held out from the official train set
  claims_test.jsonl   the official dev set (300 claims), used as our test set
  corpus.jsonl        the official corpus, unchanged

To pick the dev claims we sort the official train claims by id, shuffle them
with random.Random(5300), and take the first 100. The rest (in shuffled order)
become our train set.

Usage:
  python code/prepare_scifact.py --out data
  python code/prepare_scifact.py --out data --source path/to/data.tar.gz
  python code/prepare_scifact.py --out data --verify   # check against data/split_manifest.json
"""

import argparse
import hashlib
import io
import json
import os
import random
import tarfile
import urllib.request

SOURCE_URL = "https://scifact.s3-us-west-2.amazonaws.com/release/latest/data.tar.gz"
SOURCE_SHA256 = "11c621288d41ac144d29b13b0f8503b3820b7d6e8b1f6ff24dff335c196d76be"
SEED = 5300
N_DEV = 100


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def read_jsonl_from_tar(tar, name):
    member = tar.getmember(name)
    text = tar.extractfile(member).read().decode("utf-8")
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def to_jsonl(records):
    # Compact separators, one record per line. This matches the files we submitted for M1.
    lines = [json.dumps(r, separators=(",", ":"), ensure_ascii=False) for r in records]
    return ("\n".join(lines) + "\n").encode("utf-8")


def label_counts(claims):
    """Count claim-abstract pairs per label (cited abstracts only)."""
    counts = {"SUPPORT": 0, "CONTRADICT": 0, "NEI": 0}
    for c in claims:
        for doc_id in c["cited_doc_ids"]:
            groups = c["evidence"].get(str(doc_id))
            counts[groups[0]["label"] if groups else "NEI"] += 1
    return counts


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="data", help="output directory")
    ap.add_argument("--source", help="local copy of the official data.tar.gz (downloaded if missing)")
    ap.add_argument("--verify", action="store_true",
                    help="compare the rebuilt files to the checksums in <out>/split_manifest.json instead of writing")
    args = ap.parse_args()

    if args.source:
        with open(args.source, "rb") as f:
            raw = f.read()
    else:
        print(f"Downloading {SOURCE_URL}")
        with urllib.request.urlopen(SOURCE_URL) as r:
            raw = r.read()
    if sha256(raw) != SOURCE_SHA256:
        raise SystemExit(f"Source archive checksum mismatch: got {sha256(raw)}, expected {SOURCE_SHA256}")

    with tarfile.open(fileobj=io.BytesIO(raw), mode="r:gz") as tar:
        official_train = read_jsonl_from_tar(tar, "data/claims_train.jsonl")
        official_dev = read_jsonl_from_tar(tar, "data/claims_dev.jsonl")
        corpus = read_jsonl_from_tar(tar, "data/corpus.jsonl")

    shuffled = sorted(official_train, key=lambda c: c["id"])
    random.Random(SEED).shuffle(shuffled)
    splits = {
        "train": shuffled[N_DEV:],
        "dev": shuffled[:N_DEV],
        "test": official_dev,
    }

    # No claim id may appear in more than one split.
    ids = [set(c["id"] for c in v) for v in splits.values()]
    assert not (ids[0] & ids[1] or ids[0] & ids[2] or ids[1] & ids[2]), "claim id appears in two splits"

    files = {f"claims_{k}.jsonl": to_jsonl(v) for k, v in splits.items()}
    files["corpus.jsonl"] = to_jsonl(corpus)

    if args.verify:
        with open(os.path.join(args.out, "split_manifest.json")) as f:
            expected = json.load(f)["files_sha256"]
        ok = True
        for name, data in files.items():
            match = sha256(data) == expected[name]
            ok &= match
            print(f"{name:22s} {'OK' if match else 'MISMATCH'}")
        raise SystemExit(0 if ok else 1)

    os.makedirs(args.out, exist_ok=True)
    for name, data in files.items():
        with open(os.path.join(args.out, name), "wb") as f:
            f.write(data)
    manifest = {
        "dataset": "SciFact",
        "source_url": SOURCE_URL,
        "source_archive_sha256": SOURCE_SHA256,
        "local_split_seed": SEED,
        "local_train": f"{len(splits['train'])} claims selected from original train {len(official_train)}",
        "local_dev": f"{len(splits['dev'])} claims selected from original train {len(official_train)}",
        "local_test": f"original labeled SciFact dev {len(official_dev)}",
        "official_hidden_label_test": "300 unlabeled claims; intentionally excluded",
        "counts": {**{k: len(v) for k, v in splits.items()}, "corpus": len(corpus)},
        "cited_pair_label_counts": {k: label_counts(v) for k, v in splits.items()},
        "files_sha256": {name: sha256(data) for name, data in files.items()},
    }
    with open(os.path.join(args.out, "split_manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)
        f.write("\n")
    for k, v in splits.items():
        print(f"{k:5s} {len(v):4d} claims  pairs={label_counts(v)}")
    print(f"corpus {len(corpus)} abstracts. Wrote files to {args.out}")


if __name__ == "__main__":
    main()
