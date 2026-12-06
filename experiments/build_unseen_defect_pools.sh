#!/usr/bin/env bash
# Build the unseen-defect evaluation pools from files already in the repository.
# The families keep generic renaming as the rewrite. The mutant is made by a
# comparison-operator flip or an integer off-by-one, in place of the arithmetic
# flip used in training. Every family passes the same execution gate.
# CPU only. Run from anywhere; output goes to rebuild/cf_compare/ so the
# shipped pools stay untouched.
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PY:-python}"
D=data/processed/codecritic_scoring
O=rebuild/cf_compare
export PYTHONPATH="experiments/scripts:.${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p $O

for mut in compare constant; do
  for spec in "test:test.jsonl:--allow-test" "mbppall:mbpp_correct_one_per_task.jsonl:"; do
    IFS=: read name src flag <<< "$spec"
    "$PY" experiments/scripts/build_counterfactual_families.py $flag \
      --transforms identifier --mutation $mut \
      --source-file $D/$src \
      --families-output $O/${name}_${mut}_families.jsonl \
      --flat-output $O/${name}_${mut}_rows.jsonl \
      --manifest $O/${name}_${mut}_manifest.json | tail -1
  done
done
