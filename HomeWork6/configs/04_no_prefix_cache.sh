#!/usr/bin/env bash
# COMMON без prefix cache. Пара для сравнения со spec decode в task 2.
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
exec bash "$root/serve.sh" \
  --max-num-seqs 32 \
  --max-num-batched-tokens 8192 \
  --gpu-memory-utilization 0.90 \
  --no-enable-prefix-caching \
  "$@"
