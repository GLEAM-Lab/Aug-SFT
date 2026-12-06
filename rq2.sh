#!/usr/bin/env bash
# RQ-2  Does counterfactual family supervision remove the paired failure, and
#       at what cost?
#
# Rebuilds the core-results table (per benchmark: endpoint balanced accuracy,
# false positive rate, family consistency), the decomposition of family
# consistency into its correct-pair and error-pair halves that the text quotes,
# and the matched-acceptance table (false rejection, which holds the acceptance rate fixed across judges before
# comparing flips, so the gain cannot be a threshold artifact).
#
# Runtime a few minutes, CPU only; the matched-acceptance sweep is the slow part.
. "$(dirname "$0")/common.sh"

echo "RQ-2: effectiveness and cost"
tables sft_main,sft_decompose
"$PY" analysis/matched_op.py --root . --out "$OUT"
show sft_main sft_decompose sft_matchedop
