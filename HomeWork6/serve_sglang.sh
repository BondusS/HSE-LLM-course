#!/usr/bin/env bash
# Опциональный сервер SGLang. В run_all.sh не вызывается.
set -euo pipefail
export HF_HOME="${HF_HOME:-/hf-cache}"
export HF_HUB_DISABLE_TELEMETRY=1
py="$(PATH="/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin" \
  python3 -c 'import sglang, sys; print(sys.executable)')"
exec "$py" -m sglang.launch_server \
  --model-path Qwen/Qwen3-8B \
  --host 0.0.0.0 \
  --port 8000 \
  "$@"
