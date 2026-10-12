#!/usr/bin/env bash
# One shot on the rented A100. A failed config does not skip the report.
set -u
cd "$(dirname "$0")"

python run_experiments.py
train_status=$?

python make_report.py
report_status=$?

if [ "$train_status" -ne 0 ]; then
  echo "queue finished with failures (exit $train_status); see results/*/summary.json" >&2
fi
if [ "$report_status" -ne 0 ]; then
  echo "make_report.py failed (exit $report_status)" >&2
fi
exit $(( train_status || report_status ))
