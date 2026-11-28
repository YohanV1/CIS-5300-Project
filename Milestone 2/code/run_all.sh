#!/usr/bin/env bash
# Rebuild the data, run the simple baseline, and score everything in output/.
# Run from the Milestone 2 folder:  bash code/run_all.sh
# Training the strong baseline needs a GPU and is a separate step (see strong-baseline.md).
set -euo pipefail

python code/prepare_scifact.py --out data --verify   # check data/ against the M1 checksums
python code/make_pairs.py --data data
python code/test_score.py

for split in dev test; do
  python code/simple-baseline.py --train data/pairs_train.jsonl \
    --input data/pairs_$split.jsonl --output output/simple_baseline_$split.jsonl
done

# Score every prediction file we have, and save the scores as JSON.
for pred in output/*_dev.jsonl output/*_test.jsonl; do
  [ -e "$pred" ] || continue
  split=${pred##*_}; split=${split%.jsonl}
  name=$(basename "$pred" .jsonl)
  python code/score.py --gold data/pairs_$split.jsonl --pred "$pred" \
    --by train_abstract_overlap --json output/scores/$name.json > /dev/null
  echo "scored $pred"
done

python code/make_results.py --data data --output output > output/results_tables.md
cat output/results_tables.md

python code/overlap_analysis.py --data data --output output > output/overlap_analysis.txt
cat output/overlap_analysis.txt
