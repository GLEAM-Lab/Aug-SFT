#!/usr/bin/env bash
# RQ-3  Do the effects generalize to unseen operators, an untouched benchmark,
#       and other backbones?
#
# Four held-out directions, each a different way of not having been trained on:
#   * operators first seen at evaluation (docstring insertion, synonym
#     renaming), in the docfam and mbpp_synfam blocks below;
#   * an untouched benchmark, the humaneval block, which shares no task or
#     answer with training;
#   * other backbones and scales, Llama-3.1-8B as a table and the 3B and 14B
#     ladder in the blocks below;
#   * the reverse holdout, which trains on renaming and holds the style
#     operators out, the mirror image of the run the main tables report;
#   * a hosted commercial judge and 2 defect classes never used in training,
#     printed last by analysis/new_results.py.
#
# Runtime about three minutes, CPU only.
. "$(dirname "$0")/common.sh"

echo "RQ-3: generalization"
tables sft_backbone_main
show sft_backbone_main

# columns: BAcc  Acc@ok  FA-rate  invalid  [all-four  FR  FA]
echo
echo "Unseen operators: docstring insertion and synonym renaming."
block docfam       '^(base|continued_sft|aug_sft)$'
block mbpp_synfam  '^(base|continued_sft|aug_sft)$'

echo
echo "Untouched benchmark: HumanEval+."
block humaneval    '^(base|continued_sft|aug_sft)$'

echo
echo "Other scales: the 3B and 14B ladders, trained and evaluated end to end."
block testfam        '^q(3b|14)_(base|continued_sft|aug_sft)$'
block mbpp_identfam  '^q(3b|14)_(base|continued_sft|aug_sft)$'
block humaneval      '^q(3b|14)_(base|continued_sft|aug_sft)$'

echo
echo "Reverse holdout: trained on renaming, style operators held out."
echo "  identfam and mbpp_identfam are now the trained axis, testfam the held-out one."
block identfam       '^(base|continued_sft|aug_sft|aug_sft_rev)$'
block mbpp_identfam  '^(base|continued_sft|aug_sft|aug_sft_rev)$'
block testfam        '^(base|continued_sft|aug_sft|aug_sft_rev)$'
block humaneval      '^(base|continued_sft|aug_sft|aug_sft_rev)$'

echo
echo "Hosted commercial judge and unseen defect classes."
"$PY" analysis/new_results.py --out "$OUT"
show sft_commercial sft_unseen_defects
