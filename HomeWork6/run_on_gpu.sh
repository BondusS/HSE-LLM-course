#!/usr/bin/env bash
# Единственная команда на арендованной Linux-машине с GPU.
set -euo pipefail
cd "$(dirname "$0")"

if ! command -v nvidia-smi >/dev/null 2>&1; then
  echo "nvidia-smi not found" >&2
  exit 1
fi
nvidia-smi
docker build -t hw6-vllm .
mkdir -p .hf-cache results
docker run --rm --gpus all --shm-size=16g --ipc=host --network host \
  -e HF_HOME=/hf-cache \
  -e HF_HUB_DISABLE_TELEMETRY=1 \
  -e PYTHONUNBUFFERED=1 \
  -v "$PWD/.hf-cache:/hf-cache" \
  -v "$PWD:/homework" \
  -w /homework \
  hw6-vllm bash run_all.sh
