#!/usr/bin/env bash
# До матрицы убеждаемся, что в этой сборке vLLM есть нужные флаги.
set -uo pipefail

help="$(vllm serve --help=all 2>&1 || true)"
missing=0
for flag in --speculative-config --max-num-batched-tokens --no-enable-prefix-caching; do
  if ! grep -F -q -- "$flag" <<<"$help"; then
    echo "missing flag: $flag" >&2
    missing=1
  fi
done
if [[ "$missing" -ne 0 ]]; then
  echo "vllm serve --help=all does not list the flags used by configs/" >&2
  exit 1
fi
echo "vllm flags ok"
