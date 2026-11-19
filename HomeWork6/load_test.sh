#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

# Пример: bash load_test.sh 240 results/load-240
# DATA можно указать на временную копию, исходный jsonl не меняется.
# RESET_PATH по умолчанию — эндпоинт vLLM. Для SGLang обычно /flush_cache.
rpm="${1:-120}"
url="${URL:-http://localhost:8000}"
data="${DATA:-data/requests.jsonl}"
reset_path="${RESET_PATH:-/reset_prefix_cache}"
output="${2:-results/load-${rpm}rpm-$(date +%Y%m%d-%H%M%S)}"
mkdir -p "$output"

if ! [[ "$rpm" =~ ^[0-9]+([.][0-9]+)?$ ]]; then
  echo "rpm must be a positive number" >&2
  exit 1
fi

# Очищаем кеш
trap 'curl -fsS -X POST "${url}${reset_path}" >/dev/null || true' EXIT
curl -fsS -X POST "${url}${reset_path}" >/dev/null

rps="$(awk -v rpm="$rpm" 'BEGIN { print rpm / 60 }')"

aiperf profile --url "$url" --model Qwen/Qwen3-8B \
  --endpoint-type chat --custom-dataset-type raw_payload \
  --input-file "$data" --dataset-sampling-strategy sequential \
  --warmup-request-count 40 --warmup-concurrency 8 \
  --benchmark-duration 300 --benchmark-grace-period inf \
  --request-rate "$rps" --arrival-pattern constant \
  --streaming --request-timeout-seconds 120 \
  --export-outputs-json --output-artifact-dir "$output/profile"
