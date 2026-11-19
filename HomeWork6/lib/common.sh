#!/usr/bin/env bash
# Общие функции прогонов. set -e здесь не включается: ошибку одного конфига обрабатывает вызывающий скрипт.

hw6_root() {
  local here
  here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
  (cd "$(dirname "$here")" && pwd)
}

_kill_group() {
  local sig="$1" pid="$2"
  kill "-$sig" -- "-$pid" 2>/dev/null || kill "-$sig" "$pid" 2>/dev/null || true
}

release_gpu() {
  local pid
  command -v nvidia-smi >/dev/null 2>&1 || return 0
  while read -r pid; do
    [[ "$pid" =~ ^[0-9]+$ ]] || continue
    kill -KILL "$pid" 2>/dev/null || true
  done < <(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null || true)
}

sweep_vllm() {
  local pid args
  command -v ps >/dev/null 2>&1 || return 0
  while read -r pid args; do
    case "$args" in
      *"vllm serve"*|*VLLM::EngineCore*)
        kill -TERM "$pid" 2>/dev/null || true
        ;;
    esac
  done < <(ps -eo pid=,args= 2>/dev/null || true)
}

stop_server() {
  local root pid i
  root="$(hw6_root)"
  pid=""
  if [[ -f "$root/.vllm.pid" ]]; then
    pid="$(cat "$root/.vllm.pid" 2>/dev/null || true)"
  fi
  if [[ "$pid" =~ ^[0-9]+$ ]] && kill -0 "$pid" 2>/dev/null; then
    _kill_group TERM "$pid"
    i=0
    while [[ "$i" -lt 30 ]] && kill -0 "$pid" 2>/dev/null; do
      sleep 1
      i=$((i + 1))
    done
    if kill -0 "$pid" 2>/dev/null; then
      _kill_group KILL "$pid"
    fi
    wait "$pid" 2>/dev/null || true
  fi
  rm -f "$root/.vllm.pid"
  sweep_vllm
  sleep 2
  release_gpu
  sleep 3
  return 0
}

start_server() {
  local config="$1" log="$2"
  shift 2
  local root abs
  root="$(hw6_root)"
  if [[ "$config" = /* ]]; then
    abs="$config"
  else
    abs="$root/$config"
  fi
  stop_server
  mkdir -p "$(dirname "$log")"
  {
    printf '%q ' bash "$abs" "$@"
    printf '\n'
  } > "$(dirname "$log")/server.argv"
  set -m
  bash "$abs" "$@" >"$log" 2>&1 &
  echo $! > "$root/.vllm.pid"
  return 0
}

wait_healthy() {
  local url="${1:-http://localhost:8000}"
  local timeout="${2:-2400}"
  local root pid start now
  root="$(hw6_root)"
  pid="$(cat "$root/.vllm.pid" 2>/dev/null || true)"
  start="$(date +%s)"
  while true; do
    if curl -fsS "$url/health" >/dev/null 2>&1; then
      return 0
    fi
    if [[ "$pid" =~ ^[0-9]+$ ]] && ! kill -0 "$pid" 2>/dev/null; then
      echo "server exited before /health" >&2
      return 1
    fi
    now="$(date +%s)"
    if [[ $((now - start)) -ge "$timeout" ]]; then
      echo "health timeout after ${timeout}s" >&2
      return 1
    fi
    sleep 5
  done
}

# Повторяет непустые строки датасета во временный файл.
# Запас считает warmup=40 и duration=300, как в load_test.sh.
# Путь к файлу печатается в stdout, сообщения — в stderr.
prepare_load_data() {
  local rpm="$1"
  local root src out
  root="$(hw6_root)"
  src="${2:-$root/data/requests.jsonl}"
  out="${3:-/tmp/hw6-requests-${rpm}.jsonl}"
  python3 - "$rpm" "$src" "$out" <<'PY'
import math
import sys

rpm = float(sys.argv[1])
src, out = sys.argv[2], sys.argv[3]
warmup = 40
duration = 300
need = math.ceil(warmup + (rpm / 60.0) * duration * 1.25) + 20
rows = [line for line in open(src, encoding="utf-8") if line.strip()]
if not rows:
    raise SystemExit("empty dataset")
copies = math.ceil(need / len(rows))
with open(out, "w", encoding="utf-8") as fh:
    for _ in range(copies):
        fh.writelines(rows)
print(
    f"repeated {len(rows)} rows x {copies} = {len(rows) * copies} (need {need})",
    file=sys.stderr,
)
print(out)
PY
}
