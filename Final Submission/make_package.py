"""Build the submission zip with top-level data/, code/ and output/ folders.

Copies files from the milestone folders of this repository into the layout described in
package/README.md, adds the READMEs from package/, writes small gold-label files, and zips it all.
Needs only Python 3. From the repository root:

  python "Final Submission/make_package.py"

Writes "Final Submission/cis5300_claim_verifiers.zip" (zip files are not committed).
"""

import argparse
import glob
import json
import os
import shutil
import tempfile

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
M2 = os.path.join(ROOT, "Milestone 2")
M3 = os.path.join(ROOT, "Milestone 3")
FS = os.path.join(ROOT, "Final Submission")
NAME = "cis5300_claim_verifiers"


def copy(pattern, dest_dir, required=True):
    paths = sorted(glob.glob(pattern))
    if required and not paths:
        raise SystemExit(f"nothing matches {pattern}")
    os.makedirs(dest_dir, exist_ok=True)
    for p in paths:
        shutil.copy2(p, dest_dir)
    return len(paths)


def write_gold(src, dest, fields):
    with open(src) as f, open(dest, "w") as out:
        for line in f:
            if line.strip():
                r = json.loads(line)
                out.write(json.dumps({k: r[k] for k in fields}) + "\n")


def build(pkg):
    readmes = os.path.join(FS, "package")
    os.makedirs(pkg)
    shutil.copy2(os.path.join(readmes, "README.md"), os.path.join(pkg, "README.md"))
    for part in ["data", "code", "output"]:
        os.makedirs(os.path.join(pkg, part))
        shutil.copy2(os.path.join(readmes, f"{part}_README.md"), os.path.join(pkg, part, "README.md"))

    # data/
    d = os.path.join(pkg, "data")
    copy(os.path.join(M2, "data", "*"), d)
    copy(os.path.join(M3, "data", "pairs_train_*.jsonl"), os.path.join(d, "overlap_removal"))
    ce = os.path.join(d, "claim_edits")
    copy(os.path.join(M3, "data", "pairs_edits.jsonl"), ce)
    copy(os.path.join(M3, "edits", "*"), ce)

    # code/ (flat, so scripts that import score.py find it next to them)
    c = os.path.join(pkg, "code")
    for folder in [os.path.join(M2, "code"), os.path.join(M3, "code"), os.path.join(FS, "code")]:
        copy(os.path.join(folder, "*.py"), c)
    copy(os.path.join(M2, "code", "*.sh"), c)
    copy(os.path.join(M3, "*.ipynb"), c)
    copy(os.path.join(FS, "*.ipynb"), c)
    copy(os.path.join(FS, "make_package.py"), c)

    # output/
    o = os.path.join(pkg, "output")
    g = os.path.join(o, "gold")
    os.makedirs(g)
    for s in ["dev", "test"]:
        write_gold(os.path.join(M2, "data", f"pairs_{s}.jsonl"), os.path.join(g, f"{s}_gold.jsonl"),
                   ["id", "label", "train_abstract_overlap"])
    write_gold(os.path.join(M3, "data", "pairs_edits.jsonl"), os.path.join(g, "edits_gold.jsonl"),
               ["id", "label", "variant", "edit_of", "original_label"])
    copy(os.path.join(M2, "output", "*.jsonl"), os.path.join(o, "predictions"))
    copy(os.path.join(FS, "output", "ensemble", "*.jsonl"), os.path.join(o, "predictions"))
    copy(os.path.join(M3, "output", "strong_*.jsonl"), os.path.join(o, "overlap_removal"))
    copy(os.path.join(M3, "output", "edit_pilot", "*.jsonl"), os.path.join(o, "claim_edits"))
    q = os.path.join(FS, "output", "qwen")
    n_qwen = 0
    if os.path.isdir(q):  # includes the nooverlap/ subfolder
        shutil.copytree(q, os.path.join(o, "qwen"))
        n_qwen = sum(len(files) for _, _, files in os.walk(q))
    copy(os.path.join(M2, "output", "scores", "*.json"), os.path.join(o, "scores"))
    copy(os.path.join(FS, "output", "ensemble", "*.json"), os.path.join(o, "scores"))
    a = os.path.join(o, "analysis")
    copy(os.path.join(M2, "output", "*.md"), a)
    copy(os.path.join(M2, "output", "*.txt"), a)
    copy(os.path.join(M3, "output", "*.txt"), a)
    copy(os.path.join(FS, "output", "*.txt"), a)
    copy(os.path.join(FS, "output", "ensemble", "*.txt"), a)
    copy(os.path.join(M2, "train_logs", "*"), os.path.join(o, "train_logs", "baselines"))
    copy(os.path.join(M3, "train_logs", "*"), os.path.join(o, "train_logs", "overlap_removal"))
    return n_qwen


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=os.path.join(FS, f"{NAME}.zip"))
    args = ap.parse_args()

    with tempfile.TemporaryDirectory() as tmp:
        pkg = os.path.join(tmp, NAME)
        n_qwen = build(pkg)
        if not n_qwen:
            print("note: output/qwen is empty, so the zip has no Qwen results yet")
        n_files = sum(len(files) for _, _, files in os.walk(pkg))
        base = args.out[:-4] if args.out.endswith(".zip") else args.out
        path = shutil.make_archive(base, "zip", root_dir=tmp, base_dir=NAME)
    print(f"wrote {path}: {n_files} files, {os.path.getsize(path) / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
