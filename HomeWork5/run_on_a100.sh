#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
ln -sfn Task/evaluate.py evaluate.py
ln -sfn Task/bfcl.jsonl bfcl.jsonl
export PYTHONUNBUFFERED=1
python3 tests/test_reward.py
python3 tests/test_prepare.py
python3 prepare_data.py
python3 check_parser.py
python3 train.py --config configs/rl1_grpo_shaped.json --output-dir outputs/smoke --max-steps 1 --eval-steps 1 --max-train-examples 8 --max-eval-examples 2
python3 evaluate.py Qwen/Qwen3.5-2B --output results/base
python3 train.py --config configs/rl1_grpo_shaped.json
python3 merge_lora.py --run-dir outputs/rl1 --output checkpoints/rl1
python3 evaluate.py checkpoints/rl1 --output results/rl1
python3 train.py --config configs/rl2_drgrpo_shaped.json
python3 merge_lora.py --run-dir outputs/rl2 --output checkpoints/rl2
python3 evaluate.py checkpoints/rl2 --output results/rl2
python3 train.py --config configs/rl3_grpo_binary.json
python3 merge_lora.py --run-dir outputs/rl3 --output checkpoints/rl3
python3 evaluate.py checkpoints/rl3 --output results/rl3
