#!/usr/bin/env bash
set -euo pipefail
trap 'trap - ERR; touch /root/hw6-failed; echo HW6_FAILED; exit 1' ERR
cd /root/HomeWork6
rm -f /root/hw6-failed /root/hw6-done
echo "launcher v3 help=all $(date -Is)"
unset PIP_CONSTRAINT
unset PYTHONPATH
export PYTHONUNBUFFERED=1
echo "PIP_CONSTRAINT=${PIP_CONSTRAINT-<unset>}"
nvidia-smi
df -h /
export DEBIAN_FRONTEND=noninteractive
export CUDA_VISIBLE_DEVICES=0
ulimit -n 65535 || true
if ! command -v curl >/dev/null 2>&1 || ! python3 -c 'import ensurepip' >/dev/null 2>&1; then
  apt-get update
  apt-get install -y --no-install-recommends curl python3-venv
fi
if [[ ! -x /opt/vllm/bin/vllm ]]; then
  rm -rf /opt/vllm
  python3 -m venv /opt/vllm
  /opt/vllm/bin/python -c "import os; print('child_constraint', os.environ.get('PIP_CONSTRAINT'))"
  /opt/vllm/bin/pip install --isolated -U pip
  /opt/vllm/bin/pip install --isolated --progress-bar off --prefer-binary --timeout 300 'vllm==0.22.0'
fi
/opt/vllm/bin/python -c "import sys, torch; ok = torch.cuda.is_available(); print(torch.__version__, torch.version.cuda, ok); sys.exit(0 if ok else 1)"
if [[ ! -x /opt/benchmark/bin/aiperf ]]; then
  rm -rf /opt/benchmark
  python3 -m venv /opt/benchmark
  /opt/benchmark/bin/pip install --isolated -U pip
  if ! /opt/benchmark/bin/pip install --isolated --progress-bar off --prefer-binary --timeout 300 'aiperf==0.13.0' 'matplotlib==3.10.1' 'transformers==5.22.1'; then
    /opt/benchmark/bin/pip install --isolated --progress-bar off --prefer-binary --timeout 300 'aiperf==0.13.0' 'matplotlib==3.10.1'
  fi
fi
shm_kb=$(df -k /dev/shm | awk 'NR==2 {print $2}' || true)
if [[ "${shm_kb:-0}" -lt 8000000 ]]; then
  mount -o remount,size=16G /dev/shm || true
fi
export PATH="/opt/benchmark/bin:/opt/vllm/bin:${PATH}"
export HF_HOME=/root/hf-cache
export HF_HUB_DISABLE_TELEMETRY=1
export PYTHONUNBUFFERED=1
export VLLM_WORKER_MULTIPROC_METHOD=spawn
mkdir -p "$HF_HOME" results /root/tmp
export TMPDIR=/root/tmp
chmod +x ./*.sh configs/*.sh scripts/*.sh lib/common.sh || true
echo "checking vllm flags"
help=$(vllm serve --help=all 2>&1 || true)
for flag in --speculative-config --max-num-batched-tokens --no-enable-prefix-caching; do
  if ! grep -F -q -- "$flag" <<<"$help"; then
    echo "missing flag $flag"
    touch /root/hw6-failed
    exit 1
  fi
done
echo "vllm flags ok"
command -v aiperf
command -v curl
vllm --version || true
bash run_all.sh
touch /root/hw6-done
echo HW6_RUN_ALL_DONE
