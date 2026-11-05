#!/usr/bin/env bash
# Run from HomeWork4 on the rented GPU. Torch is not reinstalled.
set -euo pipefail
cd "$(dirname "$0")"

if ! command -v python >/dev/null 2>&1; then
  echo "python is not on PATH" >&2
  exit 1
fi

python - <<'PY'
import torch
if not torch.cuda.is_available():
    raise SystemExit("CUDA is not available. Run this on the rented GPU.")
print(f"torch {torch.__version__}  cuda {torch.version.cuda}  {torch.cuda.get_device_name(0)}")
PY

python -m pip install --disable-pip-version-check --upgrade-strategy only-if-needed -r requirements.txt

python formatting.py
python metrics.py
python experiments.py
python prepare_data.py

mode="${1:-all}"
if [ "$#" -gt 0 ]; then
  shift
fi
status=0

case "$mode" in
  smoke)
    python run_experiments.py --smoke "$@" || status=$?
    ;;
  all)
    python run_experiments.py "$@" || status=$?
    python eval.py --all || status=$?
    python plot_results.py || status=$?
    python make_report.py || status=$?
    ;;
  only)
    python run_experiments.py --only "$@" || status=$?
    python eval.py --all || status=$?
    python plot_results.py || status=$?
    python make_report.py || status=$?
    ;;
  *)
    echo "usage: bash run_on_a100.sh [smoke|all|only name ...]" >&2
    exit 2
    ;;
esac

exit "$status"
