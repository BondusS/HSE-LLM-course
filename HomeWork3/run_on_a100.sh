#!/usr/bin/env bash
# One shot on the rented GPU. Installs the venv, then executes the notebook.
set -euo pipefail
cd "$(dirname "$0")"

if ! command -v nvidia-smi >/dev/null 2>&1; then
  echo "Нужна NVIDIA GPU: nvidia-smi не найден." >&2
  exit 1
fi

python3 -m venv .venv
# shellcheck disable=SC1091
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install nbclient
python -m ipykernel install --sys-prefix --name seminar-sft --display-name "Python (seminar-sft)"
export JUPYTER_PATH="${VIRTUAL_ENV}/share/jupyter${JUPYTER_PATH:+:$JUPYTER_PATH}"

python execute_notebook.py
