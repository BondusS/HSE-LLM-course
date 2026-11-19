#!/usr/bin/env bash
# Task 3: максимальный RPM при P90 E2E < 15 с, каждый прогон 300 с.
set -uo pipefail
cd "$(dirname "$0")"
source lib/common.sh

if [[ ! -f results/task1/summary.csv ]]; then
  echo "run task1 first: results/task1/summary.csv is missing" >&2
  exit 1
fi
WINNER="$(python3 scripts/select_config.py --summary results/task1/summary.csv || true)"
if [[ -z "$WINNER" ]]; then
  echo "task1 has no successful config" >&2
  exit 1
fi

extra=()
flags="$WINNER"
if [[ "$WINNER" != "04_no_prefix_cache.sh" ]]; then
  extra=(--no-enable-prefix-caching)
  flags="$WINNER --no-enable-prefix-caching"
fi
mkdir -p results/task3
printf '%s\n' "$flags" > results/task3/flags.txt

mark() {
  local dir="$1" status="$2" note="$3"
  mkdir -p "$dir"
  printf '%s\n' "$status" > "$dir/status"
  printf '%s\n' "$note" > "$dir/note"
}

ensure_server() {
  if curl -fsS "http://localhost:8000/health" >/dev/null 2>&1; then
    return 0
  fi
  echo "$(date +%Y-%m-%dT%H:%M:%S) start task3 $flags"
  if [[ ${#extra[@]} -gt 0 ]]; then
    start_server "configs/$WINNER" results/task3/server.log "${extra[@]}"
  else
    start_server "configs/$WINNER" results/task3/server.log
  fi
  wait_healthy "http://localhost:8000" 2400
}

run_rpm() {
  local rpm="$1"
  local dir="results/task3/rpm${rpm}"
  local data
  if [[ -f "$dir/status" && "$(cat "$dir/status")" == "ok" ]]; then
    echo "skip rpm $rpm"
    return 0
  fi
  rm -rf "$dir"
  mkdir -p "$dir"
  if ! ensure_server; then
    echo "health failed, see results/task3/server.log" >&2
    mark "$dir" fail health_failed
    stop_server
    return 0
  fi
  data="$(prepare_load_data "$rpm")" || {
    mark "$dir" fail data_prepare_failed
    return 0
  }
  echo "$(date +%Y-%m-%dT%H:%M:%S) load rpm=$rpm"
  if DATA="$data" bash load_test.sh "$rpm" "$dir"; then
    mark "$dir" ok ""
  else
    mark "$dir" fail benchmark_failed
  fi
  rm -f "$data"
}

write_manifest() {
  local manifest="results/task3/manifest.tsv"
  local dir rpm status note
  shopt -s nullglob
  {
    printf 'config\trpm\tstatus\tprofile_dir\tnote\tflags\n'
    for dir in results/task3/rpm*; do
      [[ -d "$dir" ]] || continue
      rpm="${dir##*/rpm}"
      status="$(cat "$dir/status" 2>/dev/null || echo missing)"
      note="$(cat "$dir/note" 2>/dev/null || true)"
      printf '%s\t%s\t%s\t%s\t%s\t%s\n' \
        "$WINNER" "$rpm" "$status" "$dir/profile" "$note" "$flags"
    done
  } > "$manifest"
  shopt -u nullglob
}

parse_now() {
  write_manifest
  python3 scripts/parse_results.py \
    --manifest results/task3/manifest.tsv \
    --output results/task3/summary.csv \
    --sla-seconds 15 \
    || echo "task3 parse failed" >&2
}

for rpm in 60 120 180 240 360 480 720; do
  run_rpm "$rpm"
done
parse_now
while read -r rpm; do
  [[ -n "$rpm" ]] || continue
  run_rpm "$rpm"
done < <(python3 scripts/task3_extras.py --summary results/task3/summary.csv --phase conditional)
parse_now
while read -r rpm; do
  [[ -n "$rpm" ]] || continue
  run_rpm "$rpm"
done < <(python3 scripts/task3_extras.py --summary results/task3/summary.csv --phase midpoint)
parse_now
stop_server
python3 scripts/plot_task3.py || echo "task3 plot skipped" >&2
echo "task3 done: results/task3/summary.csv flags=$flags"
