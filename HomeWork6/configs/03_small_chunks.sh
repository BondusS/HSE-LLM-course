#!/usr/bin/env bash
# Мелкие чанки chunked prefill.
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
exec bash "$root/serve.sh" \
  --max-num-seqs 32 \
  --max-num-batched-tokens 2048 \
  --gpu-memory-utilization 0.90 \
  "$@"
