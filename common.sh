# Shared by rq1.sh .. rq4.sh. Not meant to be run on its own.
#
# Every entry point reads the shipped predictions and writes into tables/.
# Nothing here needs a GPU, a model, or a network: the predictions are the
# measured quantities, and every reported number is a pure function of them.

set -euo pipefail
cd "$(dirname "$0")"

PY="${PY:-python}"
OUT="${OUT:-tables}"
mkdir -p "$OUT"

# the analysis scripts import each other by module name
export PYTHONPATH="$PWD/analysis${PYTHONPATH:+:$PYTHONPATH}"

# Rebuild named tables. Table names are the file names without .tex.
tables() {
  "$PY" analysis/make_paper_tables.py --root . --out "$OUT" --tables "$1"
}

show() {
  for t in "$@"; do
    printf '\n----- %s/%s.tex -----\n' "$OUT" "$t"
    cat "$OUT/$t.tex"
  done
}

# The metric report: every judge by every split, one row each. Some numbers the
# paper states in prose are read from here rather than from a table. It takes a
# couple of minutes, so it is computed once and reused by later calls.
REPORT="$OUT/metrics_report.txt"
metrics() {
  if [ ! -s "$REPORT" ]; then
    echo "computing the metric report over all judges and splits (~2 min)"
    "$PY" analysis/analyse_bf16.py \
      results/codecritic_scoring/cf/bf16_study \
      experiments/configs/bf16 . > "$REPORT"
  fi
}

# Print one split's block from the report, keeping the header and the rows
# whose judge matches the given extended regular expression.
block() {
  metrics
  printf '\n----- %s -----\n' "$1"
  awk -v want="--- $1 ---" -v judges="$2" '
    $0 == want { inblock = 1; next }
    inblock && /^--- / { inblock = 0 }
    inblock && ($1 == "judge" || $1 ~ judges) { print }
  ' "$REPORT"
}
