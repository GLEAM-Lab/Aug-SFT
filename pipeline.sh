#!/usr/bin/env bash
# The whole loop, from the raw corpus to the reported numbers, for one seed.
#
# This is the path that regenerates the predictions themselves rather than
# reading the shipped ones. It needs a GPU and a local copy of the base model;
# the rq*.sh entry points need neither.
#
# Usage:
#   MODEL_DIR=/path/to/Qwen2.5-Coder-7B-Instruct SEED=42 bash pipeline.sh
#
# One seed is several GPU-hours on a single 48 GiB card: a few minutes to build
# the families, well under an hour to train, and the rest to score the
# evaluation splits. The paper averages four seeds (42, 7, 2027, 3407); rerun
# with SEED set to each. The supervised-initialization configs in the package
# cover 42, 2027 and 3407.

set -euo pipefail
cd "$(dirname "$0")"

: "${MODEL_DIR:?set MODEL_DIR to a local copy of Qwen2.5-Coder-7B-Instruct}"
SEED="${SEED:-42}"
PY="${PY:-python}"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"

D=data/processed/codecritic_scoring
S=experiments/scripts
C=experiments/configs

if [ ! -f "$C/multiseed/train_sft_seed$SEED.yaml" ]; then
  echo "no supervised-initialization config for seed $SEED. Available:" >&2
  ls "$C"/multiseed/train_sft_seed*.yaml >&2
  exit 1
fi

# --- 1. Families -------------------------------------------------------------
# Build the counterfactual families from the training split. Every candidate
# passes through the execution gate: the task's own tests must pass both
# correct candidates and fail both mutants, or the family is discarded and the
# reason recorded in the manifest.
#
# The gate runs each task's tests on this machine, so the admitted set depends
# on the platform: the same source rows can yield a different family count
# under a different OS, Python or timeout. The rebuild therefore goes to
# rebuild/ and training below uses the shipped families, which are the ones the
# paper trained on. Compare the two to see what your machine's gate admits.
echo "== 1/4  building counterfactual families"
mkdir -p rebuild
"$PY" $S/build_counterfactual_families.py \
  --source-file      $D/train.jsonl \
  --families-output  rebuild/train_families.jsonl \
  --flat-output      rebuild/train_rows.jsonl \
  --manifest         rebuild/train_manifest.json
echo "   shipped families: $(wc -l < $D/cf/train_families.jsonl)"
echo "   rebuilt families: $(wc -l < rebuild/train_families.jsonl)"

# The evaluation pools are built the same way from the held-out splits. They
# ship prebuilt; --allow-test is the guard that keeps a training run from
# quietly constructing families out of test data.
#   "$PY" $S/build_counterfactual_families.py --allow-test \
#     --source-file $D/test.jsonl --families-output rebuild/test_families.jsonl \
#     --flat-output rebuild/test_rows.jsonl --manifest rebuild/test_manifest.json

# --- 2. Training -------------------------------------------------------------
# Each config names its supervised initialization, its families file and its
# hyperparameters. The adapter it writes is what the inference configs load.
# Train the supervised initialization first, then the method on top of it.
echo "== 2/4  training"
sed "s|^model_id:.*|model_id: $MODEL_DIR|" \
  "$C/multiseed/train_sft_seed$SEED.yaml" > /tmp/train_sft.yaml
"$PY" $S/train_cresft.py --config /tmp/train_sft.yaml

sed "s|^model_id:.*|model_id: $MODEL_DIR|" \
  "$C/multiseed/train_aug_sft_seed$SEED.yaml" > /tmp/train_aug.yaml
"$PY" $S/train_cresft.py --config /tmp/train_aug.yaml

# The control and the ablation arms are the same command with a different
# config; each ablation arm differs from the full method by one weight:
#   $C/multiseed/train_continued_sft_seed$SEED.yaml
#   $C/bf16/train_ablation_{noanchor,nofamily,nomutant,norewrite}_seed$SEED.yaml

# --- 3. Judging --------------------------------------------------------------
# One inference config per judge-by-split cell. Decoding is greedy, so the
# predictions do not depend on batch size or on the number of GPUs.
echo "== 3/4  judging"
for cfg in "$C"/bf16/infer_aug_sft_seed${SEED}_*.yaml; do
  echo "   $(basename "$cfg")"
  sed "s|^model_id:.*|model_id: $MODEL_DIR|" "$cfg" > /tmp/infer.yaml
  "$PY" $S/run_codecritic_scoring.py --config /tmp/infer.yaml
done

# The calibration baseline is fit on the training-split scores of the same
# backbone and then applied frozen to each evaluation split:
#   "$PY" $S/fit_saja_cv_codecritic.py --train-predictions <traincc> ...
#   "$PY" $S/apply_saja_codecritic.py  --model-input <fitted> --input <split> ...

# --- 4. Numbers --------------------------------------------------------------
echo "== 4/4  metrics and tables"
bash rq1.sh
bash rq2.sh
bash rq3.sh
bash rq4.sh
