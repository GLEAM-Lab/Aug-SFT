#!/usr/bin/env bash
# RQ-1  How does presentation change a code judge's verdict?
#
# Rebuilds the paired-flip table (paired false rejection and false acceptance,
# per operator, with the per-pool averages) and the flip-direction table
# (forward flips against reverse flips). Both read the family splits, where the gold verdict
# comes from the input row's cf_gold_verdict rather than from the prediction.
#
# Runtime about a minute, CPU only.
. "$(dirname "$0")/common.sh"

echo "RQ-1: the structure of presentation bias"
tables sft_paired,sft_direction
show sft_paired sft_direction
