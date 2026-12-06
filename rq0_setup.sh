#!/usr/bin/env bash
# Setup section: the numbers that describe the data rather than the judges.
#
# Prints the corpus statistics (how often each presentation surface occurs in
# the judging corpus), the coverage statistic (what share of the natural
# variation between same-task correct solutions the four tested operators
# account for), the per-operator family counts behind the operator inventory
# table, and the data for the score-shift figure.
#
# Runtime under a minute, CPU only.
. "$(dirname "$0")/common.sh"

echo "Setup: corpus statistics"
"$PY" analysis/corpus_stats.py --root .

echo
echo "Setup: operator coverage of natural variation"
"$PY" analysis/coverage_stats.py --root .

echo
echo "Setup: candidates per operator, by pool (four candidates per family)"
"$PY" - <<'EOF'
import collections, json, os
d = 'data/processed/codecritic_scoring/cf'
for f in sorted(os.listdir(d)):
    if not f.endswith('_rows.jsonl') or f.startswith('canon_'):
        continue
    c = collections.Counter()
    with open(os.path.join(d, f), encoding='utf-8') as fh:
        for line in fh:
            c[json.loads(line).get('cf_transform')] += 1
    print('  %-28s %s' % (f, dict(c)))
EOF

echo
echo "Setup: score-shift figure data"
"$PY" analysis/make_figures.py --root . --out .
