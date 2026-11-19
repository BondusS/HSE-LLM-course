#!/usr/bin/env bash
# Высокая concurrency. На 47 ГБ может не стартовать: это тоже результат замера.
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
exec bash "$root/serve.sh" \
  --max-num-seqs 64 \
  --max-num-batched-tokens 16384 \
  --gpu-memory-utilization 0.92 \
  "$@"
