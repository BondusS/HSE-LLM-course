#!/usr/bin/env bash
# Опционально. Поднимает SGLang и не входит в run_all.sh.
set -euo pipefail
cd "$(dirname "$0")"
docker build -f Dockerfile.sglang -t hw6-sglang .
mkdir -p .hf-cache
docker run --rm --gpus all --shm-size=16g --ipc=host --network host \
  -e HF_HOME=/hf-cache \
  -e HF_HUB_DISABLE_TELEMETRY=1 \
  -v "$PWD/.hf-cache:/hf-cache" \
  -v "$PWD:/homework" \
  -w /homework \
  hw6-sglang bash serve_sglang.sh
