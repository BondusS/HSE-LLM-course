#!/usr/bin/env bash
# Task 2: P90 E2E от RPM, одна база с prefix cache выключенным и со spec decode.
set -uo pipefail
cd "$(dirname "$0")"
source lib/common.sh

NOSPEC="04_no_prefix_cache.sh"
SPEC="07_spec_draft.sh"
if [[ -f results/task1/summary.csv ]]; then
  picked="$(python3 scripts/select_config.py \
    --summary results/task1/summary.csv \
    --among "06_spec_ngram.sh,07_spec_draft.sh,08_spec_draft_k3.sh" || true)"
  if [[ -n "$picked" ]]; then
    SPEC="$picked"
  else
    echo "no successful spec config in task1, using $SPEC" >&2
  fi
else
  echo "missing results/task1/summary.csv, using $SPEC" >&2
fi

RPMS=(30 60 90 120 180 240 360 480)
mkdir -p results/task2
printf '%s\n' "$SPEC" > results/task2/spec_config.txt

mark() {
  local dir="$1" status="$2" note="$3"
  mkdir -p "$dir"
  printf '%s\n' "$status" > "$dir/status"
  printf '%s\n' "$note" > "$dir/note"
}

run_role() {
  local role="$1" config="$2"
  local -a extra=()
  local -a pending=()
  local rpm dir log data
  if [[ "$role" == "spec" ]]; then
    extra=(--no-enable-prefix-caching)
  fi
  for rpm in "${RPMS[@]}"; do
    dir="results/task2/$role/rpm${rpm}"
    if [[ -f "$dir/status" && "$(cat "$dir/status")" == "ok" ]]; then
      echo "skip $role $rpm"
      continue
    fi
    rm -rf "$dir"
    pending+=("$rpm")
  done
  if [[ ${#pending[@]} -eq 0 ]]; then
    return 0
  fi
  log="results/task2/$role/server.log"
  echo "$(date +%Y-%m-%dT%H:%M:%S) start $role $config"
  if [[ ${#extra[@]} -gt 0 ]]; then
    start_server "configs/$config" "$log" "${extra[@]}"
  else
    start_server "configs/$config" "$log"
  fi
  if ! wait_healthy "http://localhost:8000" 2400; then
    echo "health failed for $role, see $log" >&2
    for rpm in "${pending[@]}"; do
      mark "results/task2/$role/rpm${rpm}" fail health_failed
    done
    stop_server
    return 0
  fi
  for rpm in "${pending[@]}"; do
    dir="results/task2/$role/rpm${rpm}"
    mkdir -p "$dir"
    if ! curl -fsS "http://localhost:8000/health" >/dev/null 2>&1; then
      echo "server died before rpm $rpm, restarting" >&2
      if [[ ${#extra[@]} -gt 0 ]]; then
        start_server "configs/$config" "$log" "${extra[@]}"
      else
        start_server "configs/$config" "$log"
      fi
      if ! wait_healthy "http://localhost:8000" 2400; then
        mark "$dir" fail health_failed
        continue
      fi
    fi
    data="$(prepare_load_data "$rpm")" || {
      mark "$dir" fail data_prepare_failed
      continue
    }
    echo "$(date +%Y-%m-%dT%H:%M:%S) load $role rpm=$rpm"
    if DATA="$data" bash load_test.sh "$rpm" "$dir"; then
      mark "$dir" ok ""
    else
      mark "$dir" fail benchmark_failed
    fi
    rm -f "$data"
  done
  stop_server
}

mkdir -p results/task2
run_role nospec "$NOSPEC"
run_role spec "$SPEC"

manifest="results/task2/manifest.tsv"
{
  printf 'role\tconfig\trpm\tstatus\tprofile_dir\tnote\n'
  for role in nospec spec; do
    config="$NOSPEC"
    [[ "$role" == "spec" ]] && config="$SPEC"
    for rpm in "${RPMS[@]}"; do
      dir="results/task2/$role/rpm${rpm}"
      status="$(cat "$dir/status" 2>/dev/null || echo missing)"
      note="$(cat "$dir/note" 2>/dev/null || true)"
      printf '%s\t%s\t%s\t%s\t%s\t%s\n' \
        "$role" "$config" "$rpm" "$status" "$dir/profile" "$note"
    done
  done
} > "$manifest"

python3 scripts/parse_results.py \
  --manifest "$manifest" \
  --output results/task2/summary.csv \
  --baseline-role nospec \
  --sla-seconds 15 \
  || echo "task2 parse failed" >&2
python3 scripts/plot_task2.py || echo "task2 plot skipped" >&2
echo "task2 done: results/task2/summary.csv spec=$SPEC"
