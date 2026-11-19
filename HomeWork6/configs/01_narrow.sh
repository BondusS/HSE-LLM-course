#!/usr/bin/env bash
# Мало последовательностей и меньший чанк prefill.
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
exec bash "$root/serve.sh" \
  --max-num-seqs 8 \
  --max-num-batched-tokens 4096 \
  --gpu-memory-utilization 0.90 \
  "$@"
