#!/usr/bin/env bash
# Полный прогон на машине с GPU. Модели скачиваются здесь, не на ноутбуке.
set -uo pipefail
cd "$(dirname "$0")"
export HF_HOME="${HF_HOME:-/hf-cache}"
export HF_HUB_DISABLE_TELEMETRY=1
mkdir -p "$HF_HOME" results

echo "$(date +%Y-%m-%dT%H:%M:%S) measure prompts"
python3 scripts/measure_prompts.py || exit 1

echo "$(date +%Y-%m-%dT%H:%M:%S) check vllm flags"
bash scripts/check_vllm_flags.sh || exit 1

source lib/common.sh
echo "$(date +%Y-%m-%dT%H:%M:%S) smoke"
mkdir -p results/smoke
start_server configs/00_baseline.sh results/smoke/server.log
if ! wait_healthy "http://localhost:8000" 2400; then
  echo "smoke server failed, see results/smoke/server.log" >&2
  stop_server
  exit 1
fi
if ! bash scripts/smoke_one.sh; then
  echo "smoke failed: ответ содержит thinking. См. RUN.md" >&2
  stop_server
  exit 1
fi
stop_server

bash run_task1.sh || echo "task1 finished with errors" >&2
bash run_task2.sh || echo "task2 finished with errors" >&2
bash run_task3.sh || echo "task3 finished with errors" >&2

mkdir -p results/figures
python3 scripts/plot_task2.py || true
python3 scripts/plot_task3.py || true
echo "$(date +%Y-%m-%dT%H:%M:%S) done"
echo "results/task1/summary.csv"
echo "results/task2/summary.csv"
echo "results/task3/summary.csv"
echo "results/figures/"
