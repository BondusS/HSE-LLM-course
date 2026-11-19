#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

url="${URL:-http://localhost:8000}"
data="${DATA:-data/requests.jsonl}"
reset_path="${RESET_PATH:-/reset_prefix_cache}"
output="${1:-results/$(date +%Y%m%d-%H%M%S)}"
mkdir -p "$output"

# Очищаем кеш
trap 'curl -fsS -X POST "${url}${reset_path}" >/dev/null || true' EXIT
curl -fsS -X POST "${url}${reset_path}" >/dev/null

request_count="$(grep -cve '^[[:space:]]*$' "$data" || true)"
if [[ "$request_count" -lt 1 ]]; then
  echo "no requests in $data" >&2
  exit 1
fi

aiperf profile --url "$url" --model Qwen/Qwen3-8B \
  --endpoint-type chat --custom-dataset-type raw_payload \
  --input-file "$data" --dataset-sampling-strategy sequential \
  --warmup-request-count 40 --warmup-concurrency 8 \
  --request-count "$request_count" \
  --request-rate 2 --arrival-pattern constant \
  --streaming --request-timeout-seconds 120 \
  --export-outputs-json --output-artifact-dir "$output/profile"
