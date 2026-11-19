#!/usr/bin/env bash
# Дефолтный vLLM 0.22.0, без дополнительных флагов.
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
exec bash "$root/serve.sh" "$@"
