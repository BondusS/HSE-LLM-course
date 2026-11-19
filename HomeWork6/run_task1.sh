#!/usr/bin/env bash
# Task 1: один проход датасета при 120 RPM для каждой конфигурации сервера.
set -uo pipefail
cd "$(dirname "$0")"
source lib/common.sh

CONFIGS=(
  00_baseline.sh
  01_narrow.sh
  02_wide.sh
  03_small_chunks.sh
  04_no_prefix_cache.sh
  05_enforce_eager.sh
  06_spec_ngram.sh
  07_spec_draft.sh
  08_spec_draft_k3.sh
)

mark() {
  local dir="$1" status="$2" note="$3"
  mkdir -p "$dir"
  printf '%s\n' "$status" > "$dir/status"
  printf '%s\n' "$note" > "$dir/note"
}

run_one() {
  local config="$1"
  local name="${config%.sh}"
  local dir="results/task1/$name"
  if [[ -f "$dir/status" && "$(cat "$dir/status")" == "ok" ]]; then
    echo "skip $name"
    return 0
  fi
  rm -rf "$dir"
  mkdir -p "$dir"
  local log="$dir/server.log"
  echo "$(date +%Y-%m-%dT%H:%M:%S) start $name"
  start_server "configs/$config" "$log"
  if ! wait_healthy "http://localhost:8000" 2400; then
    echo "health failed: $log" >&2
    mark "$dir" fail health_failed
    stop_server
    return 0
  fi
  echo "$(date +%Y-%m-%dT%H:%M:%S) benchmark $name"
  if bash benchmark.sh "$dir"; then
    mark "$dir" ok ""
  else
    mark "$dir" fail benchmark_failed
  fi
  stop_server
}

mkdir -p results/task1
for config in "${CONFIGS[@]}"; do
  run_one "$config"
done

manifest="results/task1/manifest.tsv"
{
  printf 'config\tstatus\tprofile_dir\tnote\n'
  for config in "${CONFIGS[@]}"; do
    name="${config%.sh}"
    dir="results/task1/$name"
    status="$(cat "$dir/status" 2>/dev/null || echo missing)"
    note="$(cat "$dir/note" 2>/dev/null || true)"
    printf '%s\t%s\t%s\t%s\n' "$config" "$status" "$dir/profile" "$note"
  done
} > "$manifest"

python3 scripts/parse_results.py \
  --manifest "$manifest" \
  --output results/task1/summary.csv \
  --baseline 00_baseline.sh \
  --sla-seconds 15 \
  || echo "task1 parse failed" >&2

echo "task1 done: results/task1/summary.csv"
