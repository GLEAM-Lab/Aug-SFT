#!/usr/bin/env bash
# RQ-4  Which components carry the effect, and can training-free defenses
#       match it?
#
# The ablation table: each arm removes exactly one thing from the full
# method and changes nothing else. The blocks after it cover the training-free
# alternatives the paper compares against, calibration (the saja_cv judge,
# which also appears in the main tables) and input normalization, whose
# canon-prefixed splits are the same pools rewritten at judge input.
#
# Runtime about three minutes, CPU only.
. "$(dirname "$0")/common.sh"

echo "RQ-4: components and training-free alternatives"
tables sft_ablation
show sft_ablation

echo
echo "Input normalization: the canon-prefixed splits are the same pools,"
echo "parsed and printed back with identifiers renamed at judge input."
block canonidentfam  '^(base|continued_sft|aug_sft)$'
block identfam       '^(base|continued_sft|aug_sft)$'
block canontest      '^(base|continued_sft|aug_sft)$'
block test           '^(base|continued_sft|aug_sft|saja_cv)$'
